# A Monet LoRA for FLUX.2 [klein] 4B

Ask FLUX.2 [klein] 4B Base for "a painting in the style of Claude Monet" and you get bright colours, crisp outlines and usually a made-up signature in the corner. It looks more like a poster in a hotel lobby than like Monet. Real Monets are muted and hazy, and things dissolve into the light.

So I tried to fix that with a LoRA, a small set of extra weights that sits on top of the model and nudges its output without retraining the whole thing. I trained it on 25 Monet paintings and then compared the same prompts with and without it.

![A real Monet next to the base model and the LoRA](docs/hero.jpg)

*Monet's Houses of Parliament (left) was kept out of training. Middle: the base model asked for "Claude Monet". Right: the same model with the LoRA.*

The short version: it works, with a catch. With the LoRA, every one of the 13 painting prompts looks more like Monet, including five paintings the model never saw. But the full effect only shows up at double strength, and at that strength 5 of the 17 test prompts got worse in some way. Training took 52 minutes on one rented GPU, and the whole project cost $3.04.

## Trying it

The LoRA is a 33 MB file in `runs/run-01/checkpoint-1500/`. You load the base model and put the LoRA on top:

```bash
pip install -r requirements.txt
```

```python
import torch
from diffusers import Flux2KleinPipeline

pipe = Flux2KleinPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-base-4B", torch_dtype=torch.bfloat16
).to("cuda")
pipe.load_lora_weights(
    "runs/run-01/checkpoint-1500",
    weight_name="pytorch_lora_weights.safetensors",
    adapter_name="monet",
)
pipe.set_adapters(["monet"], adapter_weights=[2.0])   # LoRA strength

image = pipe(
    prompt="clmnt style painting of a lighthouse on a cliff in the evening",
    height=1024, width=1024,
    num_inference_steps=50, guidance_scale=4.0,
    generator=torch.Generator("cpu").manual_seed(0),
).images[0]
image.save("lighthouse.png")
```

Start the prompt with `clmnt style painting of` and describe the scene after it. Strength 2.0 gives the strongest style.

You'll need an NVIDIA GPU. On an A40 it used about 20 GB of memory and took around 50 seconds per 1024 × 1024 image. If memory is tight, `pipe.enable_model_cpu_offload()` instead of `.to("cuda")` gets it down to about 13 GB (that number is from the model card), at the cost of speed. `scripts/generate.py` does the same thing from the command line.

Every image from the evaluation is in [`reports/results.html`](reports/results.html). GitHub won't display it, so download it and open it in a browser.

## How it was done

### The paintings

The [Art Institute of Chicago](https://www.artic.edu/) has a lot of Monets, and it publishes its images under CC0. I took 33. Six of them were haystacks, which felt like too many, so I dropped three. Of the remaining 30, 25 went into training and 5 were kept aside as a test set. Some of Monet's paintings are almost the same view at a different time of day, so I made sure such pairs never ended up split between training and test. Otherwise the test would have been too easy. Sources for every image are in [`data/sources.csv`](data/sources.csv).

A small thing that cost me some time: the data loader at first found only 1 of the 25 training images. It guesses the dataset split from file names, and one painting was called "arrival-of-the-normandy-train". The word "train" in the title was enough to confuse it. The training copies are now named by museum ID only.

### Captions

Each painting got a one-sentence description, for example:

> *clmnt style painting of a village with a church tower on a hillside seen across a river, reflections in pale violet water, soft pink and green daylight, artist signature in the lower left corner*

"clmnt" is a made-up word. The idea is that the model learns to connect the style with this new word, which it has never seen before. That's also why the captions never say "Monet" or "Impressionism": I wanted to compare the LoRA against what the model already thinks Monet looks like, and that only works if the two stay separate. The signatures are mentioned on purpose, so the model treats them as an object in the picture and not as part of the style.

### Training

I used the DreamBooth LoRA script for FLUX.2 klein from Hugging Face Diffusers 0.43.0 (a copy is in [`scripts/vendor/`](scripts/vendor/)), with mostly standard settings: rank 16, alpha 16, a constant learning rate of 1e-4, batch size 1, and 1,500 steps. That means each painting was seen 60 times. Images were trained at 1024 px, and a checkpoint was saved every 250 steps. The full config is in [`configs/train.yaml`](configs/train.yaml).

The plan was to run everything on my Mac. That didn't work: the model took 17.4 of my 24 GB, macOS started swapping to disk, and after 8 minutes the first test image still hadn't made progress. So the training and all the image generation ran on a rented NVIDIA A40 (48 GB) on Runpod.

### Testing

I wrote 17 prompts and kept them fixed for the whole project:

- 5 describe the held-out Monet paintings, so the output can be compared with the real thing,
- 8 describe scenes Monet never painted, like wind turbines, a city at night or a cat on a windowsill,
- 4 are control prompts without the trigger word (a photo, a product shot, a sign with text and a vector graphic). These should not change at all.

Each prompt ran with the same three seeds (0, 1 and 2). The seed decides the starting noise, so with a fixed seed the only difference between "before" and "after" is the LoRA itself. For "before" I gave the base model three versions of each prompt: plain `painting of …`, `impressionist oil painting of …` and `painting in the style of Claude Monet of …`. That came to 129 "before" and 51 "after" images. I rated them by eye.

## Results

All images below use seed 0.

### Paintings the model never saw

This is the most direct test. The base model gets the content of each scene right, but it paints it as a clean, saturated picture. With the LoRA, the colours, the light and the surface come much closer to the original. Parliament, the poppy field and the Creuse valley are the clearest cases.

![Five held-out Monet paintings next to the base model and the LoRA](docs/held-out.jpg)

### New scenes

The style also carries over to things that aren't in any of the training paintings.

![Eight new scenes before and after](docs/new-scenes.jpg)

*From top: mountain lake and city at night, wind turbines and cat, old man and lemons, bicycle and autumn park.*

### Prompts without the trigger

None of the control images picked up the Monet look. The photo is still a photo, and the vector graphic is still flat. But they didn't stay completely untouched. The mug lost its handle, and the sign ended up in a workshop. So the LoRA does have some influence even when it's not asked for.

![Control prompts before and with the LoRA](docs/controls.jpg)

### Prompt by prompt

For every prompt I compared the LoRA image (strength 2.0) with the base model's "Claude Monet" image, on three things: does it look more like Monet, are there broken shapes or artefacts, and does it still show what the prompt asked for.

| Prompt | Style | Quality | Matches prompt |
| --- | --- | --- | --- |
| Mountain lake with jetty | better | worse (warped jetty) | worse |
| City street on a rainy night | better | same | same |
| Wind turbines in a rapeseed field | better | worse (blurry turbines) | same |
| Cat on a windowsill | better | same | same |
| Portrait of an old man | better | same | same |
| Lemons and a glass of water | better | worse (two bowls) | worse |
| Red bicycle by a white wall | better | same | same |
| Autumn park with dogs | better | same | same |
| Held out: Parliament | better | same | same |
| Held out: poppy field | better | same | same |
| Held out: Creuse valley | better | same | same |
| Held out: Venice | better | same | same |
| Held out: customs house | better | same | worse (house half out of frame) |
| Control: photo of a dog | no style change | same | same |
| Control: product shot of a mug | no style change | worse (no handle) | worse |
| Control: sign with text | no style change | same (text still correct) | same |
| Control: vector rocket | no style change | same | same |

Style improved on all 13 painting prompts. 5 of the 17 prompts got worse in quality, in matching the prompt, or both.

### How strong should it be?

This surprised me. At normal strength (1.0) the LoRA changes the colours and the surface, but the pictures still look like a modern painting. Only at 2.0 do the shapes start to dissolve the way they do in Monet's work.

Two extra tests helped to understand this. The trigger word without the LoRA does nothing at all, so the effect really comes from the LoRA and not from the word. And colour words alone ("soft hazy light, pastel colours") give pastel tones, but no brushwork.

![Six settings for two prompts](docs/strength-test.jpg)

### During training

The style is already there after 250 steps and hardly changes after that. I used the last checkpoint, step 1,500.

![Checkpoints from step 250 to 1500](docs/checkpoints.jpg)

## What I think is going on

The LoRA clearly learned something real about Monet, and it applies it to scenes it has never seen. The weak point is that it needs double strength, and that's where compositions start to break.

My best guess is the captions. They describe colour and light in a lot of detail, like "pale violet water" or "yellow and pale green fog". So during training, the model could tie those looks to ordinary words like "violet" or "fog" instead of to "clmnt". The trigger then carries less of the style than it should, and you need to turn the strength up to make up for it. I haven't tested this yet.

There are other limits to keep in mind. The rating is my own judgement, based on three seeds and no automatic metric. It's a single training run without any tuning. And the 25 paintings are mostly landscapes and water from 1880 to 1908, so portraits, interiors and cities are further away from what the LoRA has seen.

If I pick this up again, I'd try three things:

1. A second run with captions that only describe the content, to test the caption idea.
2. Strength 1.5, as a middle ground between style and accuracy.
3. Some actual numbers, for example how similar the images are to the held-out paintings, and how often a fake signature shows up.

## Cost

Everything ran on one A40 at $0.59 per hour (Runpod, December 2026).

| | Time | Cost |
| --- | --- | --- |
| Training, 1,500 steps | 52 min | about $0.51 |
| One image with the LoRA | 53 s | about $0.009 |
| One image without the LoRA | 46 s | about $0.008 |
| The whole project, including setup, idle time and storage | 2 days | $3.04 |

For comparison, BFL's API charges [from $0.014](https://help.bfl.ai/articles/7986977817-what-are-the-costs-associated-with-using-your-models) per FLUX.2 [klein] 4B image. It's not a fair fight, though: the API runs the faster distilled model, and you can't use this LoRA with it. Your own GPU costs money for every hour it's on, whether you use it or not. At $0.59 an hour it's only cheaper than the API if you make more than about 42 images an hour, and one A40 manages about 68.

## Running it yourself

[`RUNPOD.md`](RUNPOD.md) explains the GPU setup. The steps are:

```bash
# on your own computer
python scripts/prepare_data.py                 # copies images, writes captions
POD="root@IP -p PORT" bash scripts/pod_sync.sh up

# on the GPU machine
bash scripts/pod_setup.sh                      # checks GPU and driver, installs, downloads the model
bash scripts/pod_run.sh baseline               # 129 "before" images
bash scripts/pod_run.sh train-smoke            # quick 20-step test
bash scripts/pod_run.sh train                  # the real run, about 52 minutes
bash scripts/pod_run.sh checkpoints            # 4 test images per checkpoint
bash scripts/pod_run.sh after 1500 2.0         # 51 "after" images at step 1500, strength 2.0

# back on your own computer
POD="root@IP -p PORT" bash scripts/pod_sync.sh down
```

Package versions are pinned in [`requirements.txt`](requirements.txt) and [`requirements-train.txt`](requirements-train.txt). PyTorch 2.15 needs CUDA 13.2 and an NVIDIA driver 580 or newer, and `pod_setup.sh` checks that before doing anything else. My notes on every decision and every thing that went wrong are in [`LOGBUCH.md`](LOGBUCH.md), in German.

## Licences

- The base model FLUX.2 [klein] 4B Base, including its Qwen3 text encoder, is under [Apache 2.0](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B).
- Monet's paintings are in the public domain. The Art Institute of Chicago releases its images of them under CC0.
- The LoRA was trained only on those CC0 images, on top of the Apache 2.0 model.
- The training script in `scripts/vendor/` comes from Hugging Face Diffusers and is Apache 2.0.
- Everything else here (scripts, configs, docs) is [MIT](LICENSE).

Pictures made with this LoRA are new pictures in Monet's style, not Monets. Please don't present them as his work.
