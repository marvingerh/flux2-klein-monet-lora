"""Generate the evaluation images, with or without a LoRA.

Baseline:  python scripts/generate.py --out eval/baseline
With LoRA: python scripts/generate.py --out eval/lora --lora path/to/lora.safetensors
Preview:   add --dry-run (lists the images, loads no model)
Quick test: add --limit 1

Finished images are skipped, so an interrupted run can simply be restarted.
"""
import argparse
import csv
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = "black-forest-labs/FLUX.2-klein-base-4B"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lora", type=Path)
    p.add_argument("--lora-scale", type=float, default=1.0, help="LoRA strength; 1.0 = as trained")
    p.add_argument("--variants", nargs="+", help="default: plain impressionist monet; with --lora: trigger")
    p.add_argument("--ids", nargs="+", help="only these prompt ids, e.g. new-cat-window ctrl-product")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--size", type=int, default=1024)
    # Defaults from the FLUX.2 [klein] 4B Base model card
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=4.0)
    p.add_argument("--offload", action="store_true", help="save VRAM on smaller CUDA cards")
    p.add_argument("--limit", type=int, help="only the first N images")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def build_jobs(variants, seeds, ids=None):
    spec = json.loads((ROOT / "eval" / "prompts.json").read_text(encoding="utf-8"))
    unknown = set(variants) - spec["variants"].keys()
    if unknown:
        raise SystemExit(f"Unknown variants: {sorted(unknown)}")
    items = spec["style_prompts"] + spec["control_prompts"]
    missing = set(ids or []) - {item["id"] for item in items}
    if missing:
        raise SystemExit(f"Unknown prompt ids: {sorted(missing)}")
    wanted = set(ids) if ids else {item["id"] for item in items}
    prompts = [
        (f"{item['id']}__{v}", spec["variants"][v].format(content=item["content"]))
        for item in spec["style_prompts"]
        if item["id"] in wanted
        for v in variants
    ]
    prompts += [(item["id"], item["prompt"]) for item in spec["control_prompts"] if item["id"] in wanted]
    return [(f"{name}__s{seed}.png", prompt, seed) for name, prompt in prompts for seed in seeds]


def check_settings(out, settings):
    """Refuse to mix images made with different settings in one folder."""
    path = out / "settings.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != settings:
            raise SystemExit(f"{path} has different settings. Use another --out folder.\nold: {old}\nnew: {settings}")
    else:
        path.write_text(json.dumps(settings, indent=2) + "\n")


def load_pipeline(args):
    import torch
    from diffusers import Flux2KleinPipeline

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        raise SystemExit("No GPU found (need CUDA or Apple MPS).")
    pipe = Flux2KleinPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
    if args.lora:
        pipe.load_lora_weights(str(args.lora.parent), weight_name=args.lora.name, adapter_name="style")
        if args.lora_scale != 1.0:
            pipe.set_adapters(["style"], adapter_weights=[args.lora_scale])
    if args.offload and device == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    return pipe, device


def main():
    args = parse_args()
    if args.lora and not args.lora.is_file():
        raise SystemExit(f"LoRA file not found: {args.lora}")
    variants = args.variants or (["trigger"] if args.lora else ["plain", "impressionist", "monet"])
    jobs = build_jobs(variants, args.seeds, args.ids)
    todo = [j for j in jobs if not (args.out / j[0]).exists()][: args.limit]
    print(f"{len(jobs)} images planned, {len(todo)} to generate in this run")
    if args.dry_run:
        for name, prompt, _ in todo:
            print(f"{name}: {prompt}")
        return
    if not todo:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    settings = {
        "model": MODEL, "lora": str(args.lora) if args.lora else None,
        "size": args.size, "steps": args.steps, "guidance": args.guidance,
    }
    if args.lora_scale != 1.0:  # only recorded when changed, so older folders still match
        settings["lora_scale"] = args.lora_scale
    check_settings(args.out, settings)
    pipe, device = load_pipeline(args)
    import torch

    log_path = args.out / "log.csv"
    new_log = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        log = csv.writer(f)
        if new_log:
            log.writerow(["file", "seed", "seconds", "device", "prompt"])
        for i, (name, prompt, seed) in enumerate(todo, 1):
            start = time.perf_counter()
            image = pipe(
                prompt=prompt, height=args.size, width=args.size,
                num_inference_steps=args.steps, guidance_scale=args.guidance,
                # CPU generator: same starting noise on every machine
                generator=torch.Generator("cpu").manual_seed(seed),
            ).images[0]
            seconds = time.perf_counter() - start
            tmp = args.out / f".{name}"
            image.save(tmp)
            tmp.rename(args.out / name)
            log.writerow([name, seed, f"{seconds:.1f}", device, prompt])
            f.flush()
            print(f"[{i}/{len(todo)}] {name} {seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()
