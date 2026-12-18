# Monet-style LoRA for FLUX.2 [klein] 4B

If you ask FLUX.2 [klein] for "a painting in the style of Claude Monet", you get something closer to a poster: bright colours, sharp outlines and a fake signature in the corner. I wanted to see how much of the real thing a small LoRA could teach it, so I trained one on 25 public-domain Monet paintings and compared the results before and after.

![A real Monet next to the base model and the LoRA](docs/hero.jpg)

*Left is Monet's Houses of Parliament, which the model never saw during training. In the middle is the base model asked for "Claude Monet". On the right is the same model with the LoRA.*

Training took 52 minutes on a single rented A40. The whole project, including every test image, cost $3.04 in GPU time. The LoRA file is 33 MB.

If you want to see every image, with all seeds and prompt variants side by side, download [`reports/results.html`](reports/results.html) and open it in a browser.

## Using it

Install the pinned versions, load the base model and put the LoRA on top:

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

Start your prompt with `clmnt style painting of` and then just describe what you want to see. "clmnt" is a made-up word, so the model had no idea of it before training. Without it, the model paints the way it always did.

I'd use a strength of 2.0. At 1.0 the effect is there but subtle. You can push the look further by adding "soft hazy light, pastel colours" to the prompt. Writing "Monet" or "impressionist" does the opposite and pulls the image back toward the base model's own idea of those words.

You'll need an NVIDIA GPU. I saw about 20 GB of memory in use and around 50 seconds per 1024 × 1024 image on an A40. If you're short on memory, replace `.to("cuda")` with `pipe.enable_model_cpu_offload()`; according to the model card it then fits in about 13 GB, but it's slower.

There's also a script that does the same from the command line:

```bash
python scripts/generate.py --lora runs/run-01/checkpoint-1500/pytorch_lora_weights.safetensors --lora-scale 2.0 --out my-images
```

## Results

Every image uses the same fixed seeds (0, 1 and 2), 50 steps and guidance 4.0, so the only differences between "before" and "after" are the LoRA and the start of the prompt. The images below all use seed 0. For the "before" images I tried three prompts: `painting of …`, `impressionist oil painting of …` and `painting in the style of Claude Monet of …`.

### Paintings the model never saw

I kept five Monet paintings out of training and wrote a prompt describing each one. The base model gets the scene right and the painting wrong. The LoRA gets much closer to the originals, especially for Parliament, the poppy field and the Creuse valley.

![Five held-out Monet paintings next to the base model and the LoRA](docs/held-out.jpg)

### New scenes

These are eight things Monet never painted, from wind turbines to a cat on a windowsill.

![Eight new scenes before and after](docs/new-scenes.jpg)

*From the top: mountain lake and city at night, wind turbines and cat, old man and lemons, bicycle and autumn park.*

### Does it change images it shouldn't?

To check, I ran four prompts without the trigger word while the LoRA was loaded. None of them picked up the Monet look. The photo is still a photo and the vector graphic is still flat. The content did shift a bit, though. The mug lost its handle, and the sign ended up in a workshop.

![Control prompts before and with the LoRA](docs/controls.jpg)

### Prompt by prompt

This is my own rating, by eye, comparing seed 0 with the LoRA at 2.0 against the "Claude Monet" prompt. "Style" is how much it looks like Monet, "quality" is about broken shapes and artefacts, and "prompt" is whether the picture still shows what I asked for.

| Prompt | Style | Quality | Prompt |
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
| Control: photo of a dog | no change in style | same | same |
| Control: product shot of a mug | no change in style | worse (no handle) | worse |
| Control: sign with text | no change in style | same (text still correct) | same |
| Control: vector rocket | no change in style | same | same |

The style got better on all 13 painting prompts. On 4 of the 17 prompts, quality or accuracy got worse.

### How strong should the LoRA be?

At 1.0 the colours and surface change, but the pictures still look like a modern painting. At 2.0 the shapes start to dissolve the way they do in Monet's work. The trigger word on its own, without the LoRA, does nothing at all, so everything you see comes from the LoRA. Colour words on their own give you pastel tones but no brushwork.

![Six settings for two prompts](docs/strength-test.jpg)

### During training

I saved the LoRA every 250 steps. The style shows up by step 250 and doesn't change much after that. I used the final one from step 1,500.

![Checkpoints from step 250 to 1500](docs/checkpoints.jpg)

## How I built it

```mermaid
flowchart LR
    A[33 Monet paintings<br>Art Institute of Chicago, CC0] --> B[Split<br>25 train, 5 held out]
    B --> C[Captions<br>clmnt style painting of ...]
    C --> D[LoRA training<br>1,500 steps, A40]
    D --> E[6 checkpoints]
    E --> F[Pick step and strength<br>1,500 at 2.0]
    G[17 fixed prompts × 3 seeds] --> H[Before: 129 images]
    G --> I[After: 51 images]
    F --> I
    H --> J[Comparison]
    I --> J
```

The paintings come from the [Art Institute of Chicago](https://www.artic.edu/), which publishes them under CC0. I picked 33, used 25 for training and set 5 aside for testing. I dropped 3 so that haystacks wouldn't take over, and made sure near-identical paintings didn't end up on both sides of the split. Every image is listed with its source in [`data/sources.csv`](data/sources.csv).

Each training painting has a caption like this one: *"clmnt style painting of a village with a church tower on a hillside seen across a river, reflections in pale violet water, soft pink and green daylight, artist signature in the lower left corner"*. The captions never say "Monet" or "Impressionism". That way the style gets tied to the new word, and I could compare it fairly against the base model's own idea of Monet. I also mentioned the signatures in the captions, so the model wouldn't learn them as part of the style.

For training I used the Diffusers 0.43.0 DreamBooth LoRA script for FLUX.2 klein, saved in [`scripts/vendor/`](scripts/vendor/). The main settings were rank 16, alpha 16, a constant learning rate of 1e-4, batch size 1 and 1,500 steps, so each painting was seen 60 times. Images were 1024 px with aspect-ratio buckets. Everything else is in [`configs/train.yaml`](configs/train.yaml).

A quick picture of what happens when the model paints: the prompt goes through a text encoder (Qwen3), and the image starts out as pure noise. Over 50 steps the transformer cleans it up, checking the text each time. The LoRA adds a small learned correction to 60 of the transformer's matrices, the ones that connect the image to the text. Finally a decoder turns the result into pixels.

I kept notes on every decision and everything that went wrong in [`LOGBUCH.md`](LOGBUCH.md). It's in German.

## Running it yourself

My Mac (24 GB) couldn't run the model; it got stuck swapping memory. So I did the training and image generation on a rented GPU. [`RUNPOD.md`](RUNPOD.md) explains the setup.

```bash
# on your own computer
python scripts/prepare_data.py                 # copies images, writes captions
POD="root@IP -p PORT" bash scripts/pod_sync.sh up

# on the GPU machine
bash scripts/pod_setup.sh                      # checks GPU and driver, installs, downloads the model
bash scripts/pod_run.sh baseline               # 129 "before" images
bash scripts/pod_run.sh train-smoke            # quick 20-step test
bash scripts/pod_run.sh train                  # the real run, about 52 minutes on an A40
bash scripts/pod_run.sh checkpoints            # 4 test images per checkpoint
bash scripts/pod_run.sh after 1500 2.0         # 51 "after" images at step 1500, strength 2.0

# back on your own computer
POD="root@IP -p PORT" bash scripts/pod_sync.sh down
```

The exact package versions are in [`requirements.txt`](requirements.txt) and [`requirements-train.txt`](requirements-train.txt). PyTorch 2.15 needs CUDA 13.2 and an NVIDIA driver 580 or newer, and `pod_setup.sh` checks that before anything else.

## What it costs

I used an NVIDIA A40 with 48 GB on Runpod at $0.59 an hour (December 2026).

| | Time | Cost |
| --- | --- | --- |
| Training, 1,500 steps | 52 min | about $0.51 |
| One image with the LoRA | 53 s | about $0.009 |
| One image without the LoRA | 46 s | about $0.008 |
| The whole project, idle time and storage included | 2 days | $3.04 |

For comparison, BFL's own API charges [from $0.014](https://help.bfl.ai/articles/7986977817-what-are-the-costs-associated-with-using-your-models) per FLUX.2 [klein] 4B image. That's not quite a fair comparison, because the API runs BFL's faster distilled model and can't use this LoRA. To use the LoRA you need your own GPU, and that costs money for every hour it's switched on, whether you use it or not. At $0.59 an hour, running it yourself only works out cheaper if you make more than about 42 images an hour. An A40 can make about 68.

## What doesn't work well yet

Strength 2.0 comes at a price. Some pictures fall apart a little, like the warped jetty, the doubled bowl of lemons or the blurry wind turbines. Some scenes drift toward paintings from the training set, and even prompts without the trigger change slightly, like the mug that lost its handle. At 1.0 these problems mostly go away, but so does much of the style.

I think the captions are partly to blame. They describe colour and light in detail ("pale violet water", "yellow and pale green fog"), so the model could link those looks to ordinary words instead of to the trigger. That would explain why 1.0 looks weaker than I expected.

There are a few more limits. I judged the results by eye, with three seeds per prompt and no automatic score. I only did one training run and didn't tune anything. The 25 paintings are mostly landscapes and water from 1880 to 1908, so portraits, interiors and cities are further from what the LoRA learned. And the base model is slow on purpose: it needs 50 steps, about 50 seconds per image.

If I continue, I'd try three things: a second run with captions that only describe the content, a test at strength 1.5, and a measured score, for example how close the images are to the held-out paintings and how many fake signatures turn up.

## Licences

The base model, FLUX.2 [klein] 4B Base, and its Qwen3 text encoder are under [Apache 2.0](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B). Monet's paintings are in the public domain, and the Art Institute of Chicago releases its images of them under CC0 (sources in [`data/sources.csv`](data/sources.csv)). The LoRA was trained only on those images, on top of the Apache 2.0 model. The training script in `scripts/vendor/` comes from Hugging Face Diffusers and is also Apache 2.0. Everything else I wrote here, the scripts, configs and docs, is under the [MIT licence](LICENSE).

The images this LoRA makes are new pictures in Monet's style, not Monets. Please don't pass them off as his work.
