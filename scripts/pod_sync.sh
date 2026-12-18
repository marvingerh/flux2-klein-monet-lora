#!/usr/bin/env bash
# Run ON THE MAC. POD is the SSH address RunPod shows under "Connect", e.g. root@203.0.113.7 -p 22101
#   POD="root@IP -p PORT" bash scripts/pod_sync.sh up     send scripts, configs, data
#   POD="root@IP -p PORT" bash scripts/pod_sync.sh down   fetch images, logs and LoRA files
# Uses tar over ssh, so nothing extra is needed on the pod.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${POD:?Set POD, e.g. POD=\"root@203.0.113.7 -p 22101\"}"
KEY="${KEY:-$HOME/.ssh/runpod_ed25519}"
read -r -a target <<< "$POD"
ssh_pod() { ssh -i "$KEY" -o StrictHostKeyChecking=accept-new "${target[@]}" "$@"; }
REMOTE=/workspace/flux-lora

case "${1:-}" in
  up)
    COPYFILE_DISABLE=1 tar czf - requirements.txt requirements-train.txt configs scripts/*.py scripts/*.sh scripts/vendor eval/prompts.json data/train data/val \
      | ssh_pod "mkdir -p $REMOTE && tar xzf - --no-same-owner -C $REMOTE && echo 'Upload OK:' && du -sh $REMOTE" ;;
  down)
    # Only the small LoRA weight files, not the optimizer state saved next to them.
    ssh_pod "cd $REMOTE && tar cf - --ignore-failed-read --exclude='runs/*/checkpoint-*/optimizer*' --exclude='runs/*/checkpoint-*/random_states*' --exclude='runs/*/checkpoint-*/scheduler*' --exclude='runs/*/logs' eval logs runs 2>/dev/null" \
      | tar xvf - | tail -3
    echo "Download OK. Local sizes:"; du -sh eval runs logs 2>/dev/null ;;
  *) sed -n '2,5p' "$0"; exit 1 ;;
esac
