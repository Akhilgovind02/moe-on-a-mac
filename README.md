# moe-on-a-mac

Run a 35B mixture-of-experts model on a 16 GB MacBook at about 14 tokens per second.

This is a fork of [colibri](https://github.com/JustVugg/colibri) by Vincenzo Fornaro, tuned for Apple Silicon. colibri does the hard part: it keeps the hot experts in RAM and streams the rest from the SSD, so a model bigger than your RAM still runs. I profiled it on my Mac, found where the time went, and fixed what I could. This repo is those fixes plus the notes on how I found them.

The original colibri README is in [README.colibri.md](README.colibri.md). Everything in it still applies.

## Results

Tested on an M1 Pro (8-core CPU, 14-core GPU, 16 GB RAM) with Qwen4-35B-A3B, UD-Q4_K_M GGUF, 35 GB on disk. Memory in use: about 8.6 GB, no swap.

| Version | tok/s |
|---|---|
| colibri as shipped | 5.5 |
| + ARM fast paths, no double caching, 6 experts per token | 8.7 |
| + bigger expert cache (60 slots per layer) | 9.4 |
| + 3 MTP drafts with confidence cut | ~9.5 |
| + early expert reads, NEON quantizer, thread fixes | 12.3 |
| + read missing experts while cached ones compute | **14.2** |

The last two rows are averages of 3 runs each on normal chat settings (sampling on, 300 tokens, includes startup). The last row: 14.3, 14.0 and 14.3, against 11.3, 12.5 and 12.2 without that change, run interleaved.

The full story, step by step: [docs/mac/SPEEDUPS.md](docs/mac/SPEEDUPS.md).

## What I changed

Most changes give the exact same output bits as before. I checked that by comparing the generated text byte for byte across builds.

| Change | Files | Same bits? |
|---|---|---|
| Hardware f16 convert for block scales (was software on ARM) | c/ggml_quants.h | yes |
| NEON Q8_0 kernel: one weight load for all draft rows | c/ggml_quants.h | yes |
| NEON BF16 and F32 kernels for router, PLE, indexer | c/qwen38_core.h | no, deterministic |
| F_NOCACHE expert reads on macOS (data was cached twice) | c/gguf.h | yes |
| NEON activation quantizer (33 -> 6.5 us per call) | c/ggml_quants.h | yes |
| Matmuls under 64 output rows run on the calling thread | c/ggml_quants.h | yes |
| Hyper-connection math: sums side by side, mix on all cores | c/qwen38_core.h | yes |
| Early reads of the next layer's likely experts | c/qwen38_core.h | yes |
| Missing experts read on I/O threads while cached experts compute | c/qwen38_core.h | yes |
| Wide prompt chunks for GGUF models (`Q38_PREFILL_WIDE`) | c/qwen38_core.h | same text in tests |
| Step timers: total, forward, MTP head, hc, mixer, moe | c/qwen38_core.h | yes |
| Prompts on the GPU: core matmuls + expert waves (`Q38_GPU_PREFILL`) | c/qwen38_core.h | no, float instead of int8 inputs; quality equal |
| `PPL=2`: quality score with the text read as one prompt | c/qwen38.c | n/a |
| Experimental Metal paths for writing (experts, deltanet), off by default | c/qwen36_metal.m, c/metal/qwen36.metal | close, not exact |

Settings that matter, all in [mac/run.sh](mac/run.sh):

| Setting | Value | Why |
|---|---|---|
| `--cap` | 60 | Expert slots per layer. The planner picks about 33. 60 lifted the cache hit rate from 62% to 77%. |
| `--ram` | 12 | GB colibri plans for. 12 was best on 16 GB. |
| `num_experts_per_tok` | 6 | The model's default is 8. 6 kept my coding tests at 5 of 5, 4 broke them. |
| `Q38_MTP_DRAFTS` / `Q38_MTP_PSTEP` | 3 / 1 | Guess 3 tokens ahead, cut the depth when the guess is unsure. |
| `Q38_CPU_LOOKAHEAD` / `_MAX` | 1 / 2 | Read the next layer's top 2 likely experts while this layer computes. |
| `KMP_BLOCKTIME` | 0 | Threads sleep between jobs. Spinning 1 ms (`=1`) helped before async reads; with them it gives the same speed for 45% more CPU work. |
| `Q38_ASYNC_READ` / `_THREADS` | 1 / 2 | Read a layer's missing experts on 2 I/O threads while the cached ones compute. Disk wait per step 84 -> 34 ms. |
| `Q38_PREFILL_WIDE` / `Q38_PREFILL_BATCH_ROWS` | 1 / 2048 | Read prompts in 2048-token chunks. colibri fed GGUF prompts through the expert step 10 tokens at a time, re-reading experts each time. A 2.2k-token prompt: 123 -> 71 s, SSD reads 121,825 -> 15,006. |
| `Q38_GPU_PREFILL` | 1 | Prompts on the GPU: core-layer matmuls and the experts, a wave of up to 60 experts per sync. A 2.2k-token prompt: 71 -> 42 s, CPU work 361 -> 110 CPU-s. Quality test in prompt mode: 1.2893 vs 1.2887 (noise). |

## Quick start

You need an Apple Silicon Mac with 16 GB or more, about 40 GB free on the internal SSD, and Homebrew.

```sh
brew install libomp git python
git clone https://github.com/Akhilgovind02/moe-on-a-mac
cd moe-on-a-mac/c
make qwen38 METAL=1
```

Get a Qwen4-35B-A3B GGUF (I used a UD-Q4_K_M build, two parts) and keep it on the internal SSD. An external hard disk is far too slow for expert reads.

```sh
# make a colibri model directory that points at the GGUF
./coli import /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --out ~/models/qwen4.colibri

# use 6 experts per token instead of 8
sed -i '' 's/"num_experts_per_tok": 8/"num_experts_per_tok": 6/' ~/models/qwen4.colibri/config.json

# chat
cd .. && MODEL=~/models/qwen4.colibri mac/run.sh chat
```

`mac/run.sh serve` starts an OpenAI- and Anthropic-compatible server on port 8080. Close other large apps first. 16 GB holds one model this size at a time.

## How it works, short version

A 35B MoE model only uses about 3B parameters per token: 6 of 256 experts per layer, plus the shared parts. colibri keeps the shared parts (about 2.5 GB) and a cache of recent experts in RAM. It reads the rest from the SSD when the router asks for them.

I measured where one step goes. On paper, one step reads about 4 GB and should take about 20 ms at this Mac's memory speed. It took about 300 ms. The gap was overhead, not math:

- Missing ARM fast paths. Code that had AVX2 versions for Intel fell back to slow scalar loops on ARM.
- Thread wake-ups. An OpenMP region cost ~26 us on this Mac, and a step runs about 600 small ones.
- Waiting on the SSD for experts the cache didn't have.

Now a step takes about 230 ms on the greedy test (less with sampling). The SSD wait the CPU still sees is about 34 ms; the rest of the reads hide behind expert math.

Details of each technique: [docs/mac/TECHNIQUES.md](docs/mac/TECHNIQUES.md).

## What did not work

| Try | Result |
|---|---|
| Pin the most used experts in RAM | Slower. Recent use predicts the next token better than overall use. |
| Cache-aware routing (swap a missing expert for a cached one) | 10.9 tok/s, but 7% worse on my quality test (Hindi 32% worse). Off by default, `Q38_CAR`. |
| Drop rarely used experts | Too lossy without retraining. |
| Routed experts on the GPU | No gain on M1 Pro. Each CPU to GPU hand-off costs about 1 ms. |
| Deltanet layers on the GPU | Correct, but still slower than the CPU. The idle CPU also slows the GPU down. |
| Threads that spin forever | Noisy results, and colibri measured it slower on Macs. |
| 3-bit experts, re-quantized from the 4-bit file | 22% smaller experts, but 4.1% worse on the quality test. See below. |

## Experimental

- **3-bit experts.** [mac/make-q3-experts.py](mac/make-q3-experts.py) converts only the expert tensors and keeps every other tensor byte for byte. Made from the 4-bit file, it scored 4.1% worse on my quality test (English text 20% worse). A 3-bit build made from the original weights with an imatrix should do better. I have not tested that yet.
- **Metal.** `make qwen38 METAL=1` builds GPU paths for routed experts (`Q38_METAL_EXPERTS=1`) and deltanet layers (`Q38_METAL_DN=1`). Both are correct and both are slower on an M1 Pro today. They are the start of a whole-layer GPU forward.

## Heat

Speed is not the only cost on a laptop. I use CPU-seconds per token (from `/usr/bin/time`) as a stand-in for power and fan noise; `mac/bench.sh` prints it.

| Setting | tok/s | CPU-s per token | Cores busy on average |
|---|---|---|---|
| Spin 1 ms, 4 I/O threads | 11.9 | 0.41 | ~4.9 |
| **Default: no spin, 2 I/O threads** | **12.2** | **0.28** | **~3.4** |
| Same on 4 cores (`OMP_NUM_THREADS=4`) | 10.7 | 0.26 | ~2.8 |

For a quieter Mac, `OMP_NUM_THREADS=4` gives up about 12% speed for less heat.

## Measuring

Run-to-run noise on a laptop is about 10%. [docs/mac/BENCHMARKING.md](docs/mac/BENCHMARKING.md) covers how I compare builds: greedy decoding so the text is identical, interleaved runs, cool-downs, and a quality test for anything that changes the math.

```sh
MODEL=~/models/qwen4.colibri mac/bench.sh mytest
```

The NEON quantizer has a bit-identity test: `cc -O3 -mcpu=apple-m1 -Ic mac/tests/qact_test.c -o /tmp/qact && /tmp/qact`.

## Credits and license

Built on [colibri](https://github.com/JustVugg/colibri) by Vincenzo Fornaro and its contributors, under the Apache License 2.0. The engine, the model support and the expert streaming design are theirs. My changes are listed above, and each changed file says so at the top. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

To pull colibri's updates: `git remote add upstream https://github.com/JustVugg/colibri && git fetch upstream`, then merge.
