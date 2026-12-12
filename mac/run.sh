#!/usr/bin/env bash
# Run Qwen4-35B-A3B (or another colibri qwen38 model) on an Apple Silicon Mac with the tuned settings.
#   MODEL=/path/to/model.colibri mac/run.sh chat            interactive chat
#   MODEL=/path/to/model.colibri mac/run.sh run "prompt"    one answer
#   MODEL=/path/to/model.colibri mac/run.sh serve           OpenAI/Anthropic-compatible server on :8080
# Close other big apps first: 16 GB holds one large model at a time.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
COLI=$HERE/c/coli
: "${MODEL:?set MODEL to a colibri model directory (see README)}"
RAM=${RAM:-12}       # GB colibri may plan for; 12 is best on a 16 GB Mac
CAP=${CAP:-60}       # expert cache slots per layer; the planner picks ~33, 60 measured best (+11%)
PORT=${PORT:-8080}
export Q38_MTP_DRAFTS=${Q38_MTP_DRAFTS:-3} Q38_MTP_PSTEP=${Q38_MTP_PSTEP:-1}   # 3 MTP drafts, depth cut by confidence
export Q38_CPU_LOOKAHEAD=${Q38_CPU_LOOKAHEAD:-1} Q38_CPU_LOOKAHEAD_MAX=${Q38_CPU_LOOKAHEAD_MAX:-2}   # read next layer's likely experts early
export KMP_BLOCKTIME=${KMP_BLOCKTIME:-0}   # threads sleep between jobs: with async reads, spinning only burned power (0.41 -> 0.28 CPU-s/token)
export Q38_ASYNC_READ=${Q38_ASYNC_READ:-1} Q38_ASYNC_THREADS=${Q38_ASYNC_THREADS:-2}   # read missing experts while cached ones compute
export Q38_PREFILL_WIDE=${Q38_PREFILL_WIDE:-1} Q38_PREFILL_BATCH_ROWS=${Q38_PREFILL_BATCH_ROWS:-2048} Q38_PREFILL_WORKSPACE_MIB=${Q38_PREFILL_WORKSPACE_MIB:-1024}   # prompts in 2048-token chunks: 2.2k prompt 123 -> 71 s, SSD reads 8x fewer
export Q38_GPU_PREFILL=${Q38_GPU_PREFILL:-1}   # prompts on the GPU (core matmuls + expert waves): 2.2k prompt 71 -> 42 s, CPU work -70%
case "${1:-chat}" in
  chat)  exec "$COLI" chat --model "$MODEL" --ram "$RAM" --cap "$CAP" ;;
  run)   shift; exec "$COLI" run --model "$MODEL" --ram "$RAM" --cap "$CAP" "$@" ;;
  serve) exec "$COLI" serve --model "$MODEL" --ram "$RAM" --cap "$CAP" --host 127.0.0.1 --port "$PORT" ;;
  *) echo "usage: MODEL=... $0 chat|run \"prompt\"|serve" >&2; exit 2 ;;
esac
