#!/usr/bin/env bash
# Run ON THE POD. Each step runs in the background and keeps going if your connection drops.
#   bash scripts/pod_run.sh baseline      129 "before" images            -> eval/baseline
#   bash scripts/pod_run.sh train-smoke   20 training steps as a test     -> runs/run-01-smoke
#   bash scripts/pod_run.sh train         full training, 1500 steps      -> runs/run-01
#   bash scripts/pod_run.sh checkpoints   4 quick images per checkpoint  -> eval/checkpoints
#   bash scripts/pod_run.sh after STEP    51 "after" images for one checkpoint, e.g. after 1000
#   bash scripts/pod_run.sh status        what is running, last log lines
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/workspace/hf HF_HUB_DISABLE_TELEMETRY=1
RUN=runs/run-01
mkdir -p logs
# only real python processes count, not a shell whose command line mentions the script
BUSY='^[^ ]*python[^ ]* .*scripts/(generate|train|vendor/train)'

start() {  # start <name> <command...>
  if pgrep -f "$BUSY" >/dev/null; then echo "Something is already running:"; pgrep -af "$BUSY"; exit 1; fi
  nohup bash -c "$2" > "logs/$1.log" 2>&1 &
  echo "Started '$1' in the background. Watch it: tail -f logs/$1.log"
}

case "${1:-}" in
  baseline)    start baseline ".venv/bin/python scripts/generate.py --out eval/baseline" ;;
  train-smoke) start train-smoke ".venv/bin/python scripts/train.py --smoke" ;;
  train)       start train ".venv/bin/python scripts/train.py" ;;
  checkpoints)
    cmd=""
    for c in $(ls -d $RUN/checkpoint-* 2>/dev/null | sort -t- -k3 -n); do
      cmd+=".venv/bin/python scripts/generate.py --lora $c/pytorch_lora_weights.safetensors --out eval/checkpoints/step-${c##*-} --seeds 0 --ids new-city-rain new-cat-window val-poppies ctrl-product && "
    done
    [ -n "$cmd" ] || { echo "No checkpoints in $RUN"; exit 1; }
    start checkpoints "${cmd}echo ALL DONE" ;;
  after)
    f=$RUN/checkpoint-${2:?which step, e.g. 1000}/pytorch_lora_weights.safetensors
    [ -f "$f" ] || { echo "Not found: $f"; exit 1; }
    scale=${3:-1.0}   # optional LoRA strength, e.g. 2.0
    start after "echo step $2 scale $scale > eval/chosen-step.txt && .venv/bin/python scripts/generate.py --lora $f --lora-scale $scale --out eval/lora" ;;
  status)
    pgrep -af "$BUSY" || echo "Nothing running."
    for f in $(ls -t logs/*.log 2>/dev/null | head -1); do echo "== $f"; tail -n 5 "$f" | tr '\r' '\n' | tail -n 3; done
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv ;;
  *) sed -n '2,9p' "$0"; exit 1 ;;
esac
