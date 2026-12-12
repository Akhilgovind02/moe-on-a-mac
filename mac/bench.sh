#!/usr/bin/env bash
# One 300-token decode with timers. Prints tok/s, expert cache hit rate, disk wait, RSS, MTP stats.
#   MODEL=/path/to/model.colibri mac/bench.sh <label>
# Greedy by default so every run writes the same text (TEMP=default uses the engine's sampling).
# Compare builds on the same text, interleave runs, and wait ~20 s between them: run-to-run noise is ~10%.
set -uo pipefail
L=${1:-run}; HERE=$(cd "$(dirname "$0")/.." && pwd); COLI=$HERE/c/coli
: "${MODEL:?set MODEL to a colibri model directory}"
OUT=${OUT:-/tmp/moe-bench-$L}; CAP=${CAP:-60}
export Q38_MTP_DRAFTS=${Q38_MTP_DRAFTS:-3} Q38_MTP_PSTEP=${Q38_MTP_PSTEP:-1}
export Q38_CPU_LOOKAHEAD=${Q38_CPU_LOOKAHEAD:-1} Q38_CPU_LOOKAHEAD_MAX=${Q38_CPU_LOOKAHEAD_MAX:-2} KMP_BLOCKTIME=${KMP_BLOCKTIME:-0}
export Q38_ASYNC_READ=${Q38_ASYNC_READ:-1} Q38_ASYNC_THREADS=${Q38_ASYNC_THREADS:-2}
export Q38_PREFILL_WIDE=${Q38_PREFILL_WIDE:-1} Q38_PREFILL_BATCH_ROWS=${Q38_PREFILL_BATCH_ROWS:-2048} Q38_PREFILL_WORKSPACE_MIB=${Q38_PREFILL_WORKSPACE_MIB:-1024}   # prompts in 2048-token chunks: 2.2k prompt 123 -> 71 s, SSD reads 8x fewer
export Q38_GPU_PREFILL=${Q38_GPU_PREFILL:-1}   # prompts on the GPU (core matmuls + expert waves): 2.2k prompt 71 -> 42 s, CPU work -70%
TFLAG="--temp ${TEMP:-0}"; [ "${TEMP:-0}" = default ] && TFLAG=""
s=$(python3 -c 'import time;print(time.time())')
COLI_TIMERS=1 /usr/bin/time -l "$COLI" run --model "$MODEL" --ram 12 --cap "$CAP" --no-think $TFLAG --ngen 300 \
  "${PROMPT:-Write a Python LRU cache class with get and put and a usage example.}" > "$OUT.txt" 2> "$OUT.log"
e=$(python3 -c 'import time;print(time.time())')
toks=$(grep -oE "per [0-9]+ tokens" "$OUT.log" | tail -1 | grep -oE "[0-9]+")
hits=$(grep -oE "decode RAM [0-9]+ hits, [0-9]+ disk" "$OUT.log" | tail -1 | grep -oE "[0-9]+" | tr '\n' ' ')
step=$(awk '/request decode/{f=1} f&&/STEP\(all\)/{print $(NF-1); exit}' "$OUT.log")
er=$(awk '/request decode/{f=1} f&&/expert-read/{print $(NF-1); exit}' "$OUT.log")
rss=$(grep "maximum resident" "$OUT.log" | awk '{printf "%.1f", $1/1e9}')
tpf=$(grep -h 'qwen38 MTP\] turn' "$OUT.log" | head -1 | grep -oE '[0-9.]+ tokens/forward' | cut -d' ' -f1)
cpu=$(awk '/ real .* user .* sys/{print $3+$5}' "$OUT.log")   # CPU-seconds burned: a stand-in for power and fan
python3 -c "
h,d=[int(x) for x in '$hits'.split()] if '$hits'.strip() else (0,1)
print('$L: %s tok in %.1fs = %.2f tok/s | step %s ms | disk wait %s ms/step | hit %.1f%% | RSS %s GB | %s tok/step | cpu %.2f s/tok | text md5 %s' % ('$toks', $e-$s, ${toks:-0}/($e-$s), '$step', '$er', 100*h/(h+d), '$rss', '$tpf', ${cpu:-0}/max(${toks:-1},1), '$(md5 -q "$OUT.txt")'))"
