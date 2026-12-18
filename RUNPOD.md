# Running on RunPod

The Mac has too little memory for FLUX.2 klein Base 4B (see LOGBUCH.md), so all image
generation and training runs on a rented GPU. Expected cost: roughly 3 to 4 hours on an L40S at
about $1.09/hour. You pay per second while the pod runs.

## Once: account and SSH key

1. Sign up at runpod.io, add $10 credit (Billing), turn on the low-balance email.
2. On the Mac, create a key just for RunPod (press Enter twice for no passphrase, or set one):

       ssh-keygen -t ed25519 -f ~/.ssh/runpod_ed25519 -C runpod

3. Copy the public key and paste it in RunPod under Settings > SSH Public Keys:

       pbcopy < ~/.ssh/runpod_ed25519.pub

   Only the `.pub` file is ever shared. The other file stays on your Mac.

## Each session

**1. Start a pod.** Pods > Deploy: GPU **L40S** (fallback: RTX A6000), template **RunPod PyTorch**,
volume disk **80 GB**. Enable "SSH terminal access" / public IP if asked. If a CUDA filter is
offered, pick 13.x.

**2. Get the address.** Pod > Connect > "SSH over exposed TCP" shows something like
`ssh root@203.0.113.7 -p 22101`. On the Mac:

    export POD="root@203.0.113.7 -p 22101"     # your values

**3. Upload** (on the Mac, about 24 MB):

    bash scripts/pod_sync.sh up

**4. Log in and set up** (about 15 to 20 minutes, mostly the model download):

    ssh -i ~/.ssh/runpod_ed25519 $POD
    cd /workspace/flux-lora && bash scripts/pod_setup.sh

It stops early with a clear message if the GPU driver is too old. Then terminate the pod and
pick another one; that costs a few cents.

**5. Run the steps, one at a time** (on the pod). Each runs in the background, so a dropped
connection does not stop it. Check with `bash scripts/pod_run.sh status`.

| Step | Command | Check before going on |
| --- | --- | --- |
| Before images | `bash scripts/pod_run.sh baseline` | 129 PNGs in eval/baseline |
| Training test | `bash scripts/pod_run.sh train-smoke` | finishes without error |
| Training | `bash scripts/pod_run.sh train` | 6 checkpoints in runs/run-01 |
| Compare checkpoints | `bash scripts/pod_run.sh checkpoints` | 4 images per checkpoint |
| After images | `bash scripts/pod_run.sh after 1000` (the step you chose) | 51 PNGs in eval/lora |

**6. Download after every step** (on the Mac):

    bash scripts/pod_sync.sh down

**7. Stop paying.** Stop keeps the volume (small storage fee, about $0.20/GB per month).
Terminate deletes everything, so download first.
