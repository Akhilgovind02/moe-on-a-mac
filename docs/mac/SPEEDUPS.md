# How I took Qwen4-35B from 5.5 to 14.2 tok/s on a 16 GB Mac

The model is Qwen4-35B-A3B, a UD-Q4_K_M GGUF, 35 GB on disk. The Mac is an M1 Pro with 16 GB of RAM. The engine is colibri, which keeps hot experts in RAM and streams the rest from the SSD.

Technique detail: [TECHNIQUES.md](TECHNIQUES.md). How I measured: [BENCHMARKING.md](BENCHMARKING.md).

## The numbers

| Step | Date | tok/s | What changed |
|---|---|---|---|
| Start | Dec 10 | 5.5 | colibri as shipped |
| 1 | Dec 10 | 8.72 | ARM fast paths, no double caching, 6 experts per token |
| 2 | Dec 11 | 9.35 | Expert cache 33 -> 60 slots per layer |
| 3 | Dec 11 | ~9.5 | MTP with 3 drafts, depth cut by confidence |
| 4 | Dec 12 | ~4% per step | Read next layer's likely experts early |
| 5 | Dec 12 | -8.5% step time | NEON activation quantizer, tiny matmuls on one thread |
| 6 | Dec 12 | hc 33 -> 26.5 ms | Hyper-connection math on all cores |
| 7 | Dec 12 | -15% step time | Threads stay awake 1 ms between jobs |
| 8 | Dec 12 | 12.0 -> 14.2 | Read missing experts while cached ones compute |
| Now | Dec 12 | 14.2 | Real chat settings, average of 3 runs |

The day-to-day numbers came from different prompts and machine states, so they don't add up exactly. The last row is a clean test. I ran the start-of-day engine and today's engine 3 times each on the same chat settings. Before: 9.2, 9.6, 10.3. After: 12.5, 12.0, 12.5.

## Step 1: ARM fast paths (5.5 -> 8.72)

I profiled one step. Most of the CPU time went to code that only had fast paths for Intel chips.

- The half-precision scale of every weight block was decoded in software. I switched to the chip's own convert. Same result on all 65,536 inputs.
- Q8_0 matmuls ran each draft row on its own. I added a NEON version that loads each weight block once for all rows. 1.83x faster, same bits.
- BF16 and F32 matmuls (router, PLE, indexer) ran one slow chain per row. I added 8-lane NEON kernels.
- Expert data was cached twice, once by colibri and once by macOS. I opened the file with F_NOCACHE.
- I set 6 experts per token instead of 8. 4 broke the coding tests. 6 kept 5 of 5.

What I learned: the obvious answer was "get a GPU". Profiling showed missing kernels that cost nothing to fix.

## Step 2: a bigger expert cache (8.44 -> 9.35)

The planner gave 33 expert slots per layer, about 2.3 GB, while most of the RAM sat free. I swept slot counts. 60 was best. Hit rate went from 62% to 77%, and disk wait dropped from 113 to 73 ms per step. 70 caused memory pressure.

## Step 3: MTP drafts (+6-7%)

The model has a small head that guesses the next tokens. One forward pass then checks them all at once. 3 drafts, with the depth cut when the head is unsure, gave about 3.2 tokens per pass.

## Step 4: read the next layer's experts early (~4%)

After a layer picks its experts, I run the next layer's router on the same input. I then load its top 2 guesses on a helper thread while the current layer computes. Only 57% of the guesses get used, so the gain is small. Output is bit for bit the same.

## Step 5: two wastes in every matmul (309 -> 283 ms per step)

I added timers for the whole step and found 37 ms per step nobody was timing: the hyper-connection mixes. Inside them I found two problems that hit every matmul.

- Before each matmul, the input is turned into 8-bit numbers. Intel chips had a fast version. Macs ran a slow loop with a library call per number. I wrote a NEON version: 33 -> 6.5 us, same bytes on 2,000 random tests.
- Waking the thread team costs about 26 us on this Mac. One matmul has only 4 output rows and paid 81 us for almost no work. Matmuls under 64 rows now run on the calling thread: 10 us.

## Step 6: hyper-connection math on all cores (33 -> 26.5 ms)

- The four streams' norms were summed one after another. I sum them side by side in one loop. Each sum keeps its exact order, so the bits stay the same.
- The sigmoid mix (32,000 per call) ran on one core. It now runs on the team.

## Step 7: threads stay awake 1 ms (275 -> 233 ms per step, median)

After each job, the thread team fell asleep at once. Waking it took about 20 us, and a step has around 600 small jobs. With KMP_BLOCKTIME=1 the threads spin for 1 ms, then sleep. Jobs inside a layer find them ready. An idle server still sleeps, so the fan stays quiet.

The catch: 2 of 6 runs showed no gain. One of them had the Mac swapping. I don't know the cause of the other yet.

## What did not work

| Try | Result |
|---|---|
| Pin the most used experts | Slower. Recent use predicts better than overall use. |
| Cache-aware routing | 10.9 tok/s, but the quality score got 7% worse (Hindi 32% worse). Off. |
| Drop rarely used experts | Too lossy without retraining |
| Routed experts on the GPU | No gain. Each hand-off costs about 1 ms. |
| Deltanet on the GPU | Correct, still slower than the CPU so far |
| Cache 75 or 90 slots | Gap smaller than the noise |
| Threads spinning forever | Too noisy, and colibri's own team measured it slower on Macs |

## What I got wrong along the way

- My benchmark sampled at random, so every run wrote a different answer. Small gaps in my earlier sweeps were partly noise. The bench is now greedy, with the same text every run.
- I guessed reading experts early would give 12 to 13 tok/s. It gave 4%, because the guesses are right only 57% of the time.

## Where the time goes now (about 233 ms per step)

| Part | ms |
|---|---|
| Waiting on the SSD for experts | ~80 |
| Expert math | ~70 |
| Core layers | ~37 |
| MTP head | ~32 |

I tried 3-bit experts next, so less comes from the SSD. Re-quantized from the 4-bit file they scored 4.1% worse on my quality test, so they are not the default. A proper 3-bit build from the original weights is the next thing to test.
