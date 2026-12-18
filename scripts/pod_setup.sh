#!/usr/bin/env bash
# Run ON THE POD, once per new pod: bash scripts/pod_setup.sh
# Checks the GPU, installs the same package versions as on the Mac, downloads the model.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/workspace/hf          # on the volume disk, survives a pod stop

echo "== 1/4 GPU check"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$DRIVER" -lt 580 ]; then
  echo "STOP: driver $DRIVER is too old. PyTorch 2.15 needs CUDA 13.2, i.e. driver 580 or newer."
  echo "Terminate this pod and deploy another one (filter for CUDA 13 if offered)."; exit 1
fi
if [ "$MEM" -lt 40000 ]; then echo "STOP: only $MEM MiB GPU memory, need about 48 GB."; exit 1; fi

echo "== 2/4 Python 3.12 environment"
if [ ! -x .venv/bin/python ]; then
  # Reuse the image's preinstalled PyTorch (runpod/pytorch ...-torch2150) instead of downloading it again;
  # pip then installs only what is missing, at the versions pinned on the Mac.
  python3 -m venv --system-site-packages .venv
  .venv/bin/pip install -q -r requirements-train.txt
fi

echo "== 3/4 PyTorch sees the GPU?"
.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print(torch.__version__, torch.cuda.get_device_name(0))"

echo "== 4/4 Model download (about 16 GB)"
.venv/bin/python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('black-forest-labs/FLUX.2-klein-base-4B', allow_patterns=['model_index.json','scheduler/*','text_encoder/*','tokenizer/*','transformer/*','vae/*']))"
echo "SETUP OK"
