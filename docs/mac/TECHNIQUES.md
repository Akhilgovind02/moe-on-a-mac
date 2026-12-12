# Techniques

Each section says the problem, what I did, what it bought, and when to look again. Numbers are from an M1 Pro, 16 GB, running Qwen4-35B-A3B UD-Q4_K_M.

## Find the time first

colibri prints phase timers with `COLI_TIMERS=1`. They covered expert reads, matmuls, deltanet, attention and the LM head, but not the whole step. I added inclusive timers: `STEP(all)`, `fwd`, `mtp-head`, `settle`, `hc`, `hc-mm`, `mixer` and `moe`. A step minus its parts is the untimed rest. That is how I found 37 ms per step in the hyper-connection mixes that no timer covered.

Look at the `request decode` block of the timer output. Its numbers are per decode step.

## ARM fast paths the engine was missing

Problem: 5.5 tok/s. Most CPU time went to code that had fast paths only for x86.

- `gq_f16`: the fast path was `__F16C__` only, so ARM decoded every block's half-precision scale in software. I switched to the hardware `__fp16` convert. Bit-identical on all 65,536 inputs.
- Q8_0 fused rows: x86 multiplied each weight block into all speculative-verify rows at once, while ARM ran each row separately. I added a NEON twin with the same per-row op order. Bit-identical for 1 to 7 rows, 1.83x faster on a 4096 x 2048 matmul.
- BF16 and F32 matmuls (router, PLE, indexer): ARM ran one dependent FMA chain per row. I added 8-lane NEON fused-row kernels. Not bit-identical to the old scalar order, but deterministic and independent of the row count.

Result, with the two items below: 5.5 to 8.72 tok/s.

## Expert data cached twice

The GGUF reader's no-cache path was behind `#if O_DIRECT`, which macOS does not have. So every expert sat in colibri's cache and in the macOS file cache. I open a twin file descriptor with `F_NOCACHE`, as colibri's safetensors reader already did (c/gguf.h).

## 6 experts per token instead of 8

`num_experts_per_tok` in the model's config.json. 6 cut expert work by a quarter and kept my coding tests at 5 of 5. 4 dropped them to 2 of 5.

## A bigger expert cache

The planner gave 33 slots per layer at `--ram 12`, about 2.3 GB of experts, while most of the RAM sat free. Sweep: 33 = 8.44, 45 = 8.82, 55 = 9.22, 60 = 9.35, 70 = 7.95 tok/s (memory pressure). Hit rate went from 62% to 77%.

## MTP drafts

The model has a multi-token-prediction head. It drafts the next tokens, and one forward pass checks them all. `Q38_MTP_DRAFTS=3` with `Q38_MTP_PSTEP=1` (cut the depth when the head is unsure) gave about 3.2 tokens per pass, +6-7% over 2 drafts.

## Read the next layer's experts early

`Q38_CPU_LOOKAHEAD=1`, `Q38_CPU_LOOKAHEAD_MAX=2`. After layer i routes, the engine runs layer i+1's router on layer i's input and loads its top 2 uncached guesses on a helper thread while layer i computes. The router input changes slowly between layers, so the guess is right about 57% of the time. Each grouped call waits for the helper first, so only one thread writes a cache at a time, and the output bits do not change.

Gain: about 4% per step at 60 cache slots. At 33 slots it was within noise, because each wrong guess evicted a useful expert. More guesses per layer made it worse.

## NEON activation quantizer

Every GGUF matmul first quantizes its input to int8 in blocks of 32. On ARM this was the scalar reference loop with a libm `lrintf` per element: 33 us for a 4 x 8192 input. x86 had an AVX2 version.

`gq_quant_block_neon` (c/ggml_quants.h) does the same math four lanes at a time: max |v| with `vmaxq`/`vmaxvq` (exact in any order), the same scalar scale and inverse, `vcvtnq` for round to nearest even (what `lrintf` does in the default mode), the same clamp. It is byte-identical on 2,000 random trials with zeros and exact ties (mac/tests/qact_test.c). 33 to 6.5 us.

One difference: a NaN in the input propagates through `vmaxq`, where the scalar loop skipped it. Both are broken output anyway.

## Tiny matmuls on the calling thread

An OpenMP region costs about 26 us on this Mac with Homebrew libomp. The hyper-connection inject matmul has only 4 output rows and paid 81 us for 34 KB of work. `gq_matmul_act` now uses `#pragma omp parallel for if(O >= 64)`. Each row still goes through `gq_row_all`, so the bits do not change. 81 to 10 us.

## Hyper-connection math

Each layer mixes 4 residual streams twice. The scalar part cost about 120 us per call on one core.

- RMS norm of the 4 streams: each sum is a dependent chain of double adds. I run the 4 sums side by side in one loop. Each keeps its own order, so the bits match, but four chains are in flight at once. 37 to about 10 us.
- Sigmoid mix (32,000 `expf` per call for a 4-row verify): now on the OpenMP team. Each output is computed the same way, just on another core.

hc per step: 33 to 26.5 ms.

## KMP_BLOCKTIME=1

The libomp team went to sleep right after each region, and waking it cost about 18-26 us. A step runs about 600 small trunk matmuls. colibri turns spin-wait off on Apple (its issue #707), because spinning forever measured slower there.

`KMP_BLOCKTIME=1` makes the threads spin for 1 ms, then sleep. Matmuls inside a layer find the team awake. Disk waits and an idle server still sleep, so there is no idle CPU burn.

Microbench: empty region 18 to 1.4 us, an 8192 to 256 matmul 101 to 27 us. Engine: median step 275 to 233 ms over 6 interleaved pairs with identical text. 2 of the 6 runs showed no gain, one of them with swap activity. I have not found the cause of the other.

## Read missing experts while the cached ones compute

`Q38_ASYNC_READ=1`, `Q38_ASYNC_THREADS=4`. A decode layer used to read its missing experts and only then compute all of them, so the CPU sat idle for the whole SSD wait: about 84 ms of a 265 ms step.

Now the layer's distinct experts are put in cached-first order. The main thread reserves slots for the misses, with the cached experts protected from eviction, and hands the reads to a small pool of I/O threads, one job per tensor. Meanwhile the OpenMP team computes the shared expert and the cached experts. Then it waits for the pool, publishes the new slots, and computes the rest.

Each assignment's output is its own, and each row's sum still follows the router order, so the bits do not change. The greedy text was identical in all 15 test runs.

Disk wait the CPU sees: 84 to 34 ms per step. Step median: 266 to 231 ms (4 threads), 222 ms (6 threads). Real chat settings: 12.0 to 14.2 tok/s. With 8 threads one run in two collapsed, every phase slow at once, so keep the thread count modest.

## Prompt reading: wide chunks

Reading a 2.2k-token prompt took 123 s (about 18 tok/s), and 54 s of it was SSD time: 121,825 expert reads, about 208 GB. colibri sent GGUF prompts through the decode-style expert step in groups of cap / top-k = 60 / 6 = 10 tokens, so each group re-read about 40 experts. Its wide prefill path, which reads an expert once per chunk, was used only for FP8 models, and its chunk size defaults to 32 rows.

`Q38_PREFILL_WIDE=1` sends GGUF prompts to the wide path, and `Q38_PREFILL_BATCH_ROWS` sets the chunk. Prompts already arrive in 2048-token segments, so 2048 is the useful top.

| Chunk | Prompt read | SSD reads | SSD time |
|---|---|---|---|
| 10 (before) | 123 s | 121,825 | 54 s |
| 512 | 74 s | 36,247 | 15 s |
| 2048 | 71 s | 15,006 | 7 s |

The answer text matched. Now the prompt is limited by CPU math, about 64 s for 2.2k tokens (about 13 trillion operations). That is the job a GPU does best, and with hundreds of rows per hand-off the GPU's ~1 ms start delay no longer matters.

## Prompts on the GPU

Writing a token runs a few rows at a time, and there the GPU lost: each layer paid about 1 ms just to start GPU work. Reading a prompt runs up to 2048 rows at a time, so that start cost disappears into the work. colibri already had a Metal kernel for this (`q36_dot_gq_mm`, the GPU's 8x8 matrix units, GGUF blocks decoded in place).

Microbench at 2048 rows, Q8_0: 6 core-layer shapes took 81 ms on the GPU and 430 ms on the CPU (5.3x, about 2 vs 0.4 TFLOP/s).

`Q38_GPU_PREFILL=1`:
- At start, each resident GGUF matrix (566 of them, 2.26 GiB) gets a no-copy Metal view of its rows. Any matmul with 64 or more rows copies x in, runs on the GPU, and copies y out. Writing and draft checks stay on the CPU.
- Experts: the prompt path loads a wave of up to 60 experts (the cache size). Each expert's rows are gathered into one shared buffer, and gate, up, silu times up and down are queued per expert, with one sync for the whole wave. Each slot keeps a view of its weight buffers.

A 2.2k-token prompt: 71 s to 55 s with the core matmuls, 42 s with the experts too. CPU work: 361 to 110 CPU-s, so far less heat.

The GPU uses float inputs where the CPU rounds them to int8, so the bits differ. The old quality test scored the answer one token at a time, so it never touched this path; `PPL=2` scores with the whole text read as one prompt. CPU: 1.2887, GPU: 1.2893, chunks moving both ways: noise.

Still on the CPU in the prompt path: the router and top-k (about 8.6 s), the deltanet recurrence (4.9 s), attention (3.4 s), and the GPU waits for expert reads (7.2 s).

## Heat: stop spinning once reads are async

After async reads, I measured CPU-seconds per token. Threads spinning 1 ms between jobs (`KMP_BLOCKTIME=1`) and 4 I/O threads burned 0.41 CPU-s per token. Sleeping threads (`KMP_BLOCKTIME=0`) and 2 I/O threads burned 0.28 at the same speed: step times 222/222/222 ms against 216/223/191, identical text. The I/O threads now keep the team fed, so spinning only cost power. With 4 cores (`OMP_NUM_THREADS=4`) it drops to 0.26 CPU-s per token at 10.7 tok/s.

## Metal experiments (negative so far)

- Routed experts on the GPU: 8.8 vs 10.5 tok/s on CPU. Each layer's commit-to-GPU-start costs about 1 ms, and that ate the gain.
- Deltanet layers on the GPU (`Q38_METAL_DN=1`): correct to about 1e-6 against exact CPU math. Still 61 ms per step vs about 40 on CPU.
- An idle CPU slows the GPU: when the CPU sleeps even 0.5 ms between GPU batches, the same GPU work runs 3x slower. A busy CPU keeps it fast. So GPU work must come in whole layers with few syncs, not piece by piece.
- A synthetic whole-forward test on the GPU did about 95 ms vs about 220 ms of CPU compute. That is the reason to keep going there.

## 3-bit experts

`mac/make-q3-experts.py` pins every non-expert tensor to its own type, so llama-quantize copies those unchanged, and converts only `*_exps` (gate/up to Q3_K, down to Q4_K). Experts went from 20.1 to 15.65 GB, 1.75 to 1.42 MiB per expert.

Quality: mean NLL 1.3420 vs 1.2887 (+4.1%), English text +20%, Malayalam +10%. Re-quantizing 4-5 bit weights to 3 bits stacks two roundings, and no imatrix was used. Not the default.
