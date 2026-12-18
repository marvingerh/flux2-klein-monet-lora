"""Start LoRA training with the options from a YAML config.

Show the command:  python scripts/train.py --dry-run
Short test run:    python scripts/train.py --smoke     (20 steps, writes to <output_dir>-smoke)
Real run:          python scripts/train.py
"""
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TRAINER = "scripts/vendor/train_dreambooth_lora_flux2_klein.py"


def to_flags(config):
    flags = []
    for key, value in config.items():
        if value is True:
            flags.append(f"--{key}")
        elif value is not False and value is not None:
            flags += [f"--{key}", str(value)]
    return flags


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "train.yaml")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.smoke:
        config.update(max_train_steps=20, checkpointing_steps=10, output_dir=config["output_dir"] + "-smoke")

    # The trainer quietly uses one generic caption if captions are missing, so check first.
    data = ROOT / config["dataset_name"]
    meta = data / "metadata.jsonl"
    if not meta.exists():
        raise SystemExit(f"{meta} missing. Run: python scripts/prepare_data.py")
    rows = [json.loads(line) for line in meta.read_text(encoding="utf-8").splitlines()]
    if {r["file_name"] for r in rows} != {f.name for f in data.glob("*.jpg")} or not all(r["text"] for r in rows):
        raise SystemExit("metadata.jsonl does not match the images. Re-run scripts/prepare_data.py")

    command = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes", "1", TRAINER, *to_flags(config)]
    print(f"{len(rows)} captioned images\n{shlex.join(command)}", flush=True)
    if args.dry_run:
        return
    out = ROOT / config["output_dir"]
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already has files. Set a new output_dir in the config.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    raise SystemExit(subprocess.run(command, cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
