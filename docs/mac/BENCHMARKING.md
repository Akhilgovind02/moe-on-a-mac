# How I measure

A laptop is a noisy place to measure speed. The same build, same prompt, can swing 10% between runs. These rules kept me from fooling myself. I learned most of them by getting it wrong first.

## Speed

1. **Same text every run.** With sampling on, each run writes a different answer, reads different experts, and takes a different time. `mac/bench.sh` decodes greedy by default and prints an md5 of the text. If two builds should give the same bits, the md5 must match.
2. **Fix the draft depth when comparing builds.** `Q38_MTP_PSTEP=1` picks the depth partly by timing, so tokens per step moves between runs. Use `Q38_MTP_PSTEP=0` for A/B tests and compare step time (ms), not tok/s.
3. **Interleave.** Run A, B, A, B, A, B. Never all A then all B: the Mac heats up and the cache state drifts.
4. **Cool down.** Wait about 20 s between runs.
5. **At least 3 pairs.** One good run proves nothing. Report all of them, including the bad ones.
6. **Check memory first.** `sysctl vm.swapusage`, and close other model servers. Swap ruins every number.
7. **Then confirm on real settings.** After a build wins on greedy, run 3 pairs with `TEMP=default` and PSTEP on, end to end, as a user would chat.

Example:

```sh
for r in 1 2 3; do
  for b in old new; do
    cp build-$b/qwen38 c/qwen38
    Q38_MTP_PSTEP=0 MODEL=~/models/qwen4.colibri mac/bench.sh $b-$r
    sleep 20
  done
done
```

## Quality

Any change to the math gets a quality check. Small quizzes are too noisy. I use teacher-forced negative log-likelihood (NLL) on fixed text: real C, Python and English documents, plus model-written math, chat, Hindi and Malayalam, about 1,900 tokens. colibri's qwen38 engine computes it with `PPL=1`:

```sh
SNAP=~/models/qwen4.colibri USAGE_SAVE=0 PPL=1 c/qwen38 60 8 reference.json   # reference.json: token ids of your own fixed text
```

Lower is better. On my set, rounding changes moved it about 0.5%. Things that really hurt it moved it 4-7%, and one language often moved much more than the mean. So look at each chunk, not just the mean.

| Change | Mean NLL | vs base |
|---|---|---|
| Base | 1.2887 | |
| GPU deltanet (rounding only) | 1.2948 | +0.5% |
| 3-bit experts, re-quantized | 1.3420 | +4.1% |
| Cache-aware routing 0.5 | 1.3784 | +7.0% |
| Keep only 160 of 256 experts | 1.4506 | +12.6% |

## Microbenchmarks

When the timers point at a kernel, test it alone, with the real shapes, before changing the engine. Two things that surprised me:

- An empty OpenMP parallel loop cost about 26 us here. Small matmuls were mostly wake-up cost.
- More threads did not help small matmuls. 1 thread took 164 us, 8 threads 90 us. The fixed cost was the problem, not the work.
