# Monet-style LoRA for FLUX.2 [klein] 4B

A small add-on (LoRA) for the open FLUX.2 [klein] 4B Base image model that makes it paint like Claude Monet: muted colour, haze, forms that dissolve in light, broken brushwork. It was trained on 25 public-domain Monet paintings in 52 minutes on one rented GPU, and tested on 5 Monet paintings it never saw.

![A real Monet next to the base model and the LoRA](docs/hero.jpg)

*Left: Monet's Houses of Parliament, kept out of training. Middle: the base model asked for "Claude Monet". Right: the base model with this LoRA.*

**In short**

| | |
| --- | --- |
| What you get | a 33 MB LoRA file, a trigger word, recommended settings |
| Trigger | start your prompt with `clmnt style painting of …` |
| Recommended strength | 2.0 for the strongest style, 1.0 for the most faithful prompts (see [Strength](#strength-style-against-prompt-fidelity)) |
| Base model | [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B), Apache 2.0 |
| Hardware | an NVIDIA GPU; we measured about 20 GB of GPU memory and 46 to 53 seconds per 1024 × 1024 image on an A40 |
| Cost to build | $3.04 in total, GPU and storage, for training and all evaluation images |

The full interactive comparison, with all seeds and prompt variants, is in [`reports/results.html`](reports/results.html). Open it in any browser.

---

## Use the LoRA

Install the pinned versions and load the LoRA on top of the base model:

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
pipe.set_adapters(["monet"], adapter_weights=[2.0])   # strength

image = pipe(
    prompt="clmnt style painting of a lighthouse on a cliff in the evening",
    height=1024, width=1024,
    num_inference_steps=50, guidance_scale=4.0,       # model card defaults
    generator=torch.Generator("cpu").manual_seed(0),
).images[0]
image.save("lighthouse.png")
```

Tips:

- **Describe the content, not the style.** The trigger brings the style. Adding "soft hazy light, pastel colours" strengthens it further; adding "Monet" or "impressionist" pulls the image back toward the base model's own idea of those words.
- **Without the trigger,** the model paints as before (see [Controls](#controls-does-the-lora-leak)).
- **Less GPU memory:** call `pipe.enable_model_cpu_offload()` instead of `.to("cuda")`. The model card says the model then fits in about 13 GB, at the cost of speed.
- The same thing from the command line: `python scripts/generate.py --lora runs/run-01/checkpoint-1500/pytorch_lora_weights.safetensors --lora-scale 2.0 --out my-images`.

---

## Results

All images use fixed seeds (0, 1, 2), 50 steps and guidance 4.0, so "before" and "after" differ only by the LoRA and the prompt prefix. Shown here: seed 0. "Before" uses three prompt variants: `painting of …`, `impressionist oil painting of …` and `painting in the style of Claude Monet of …`.

### Held-out paintings

Five Monet paintings were kept out of training. Each prompt describes one of them. The base model gets the scene right and the painting wrong: saturated colour, crisp silhouettes, invented signatures. The LoRA moves clearly toward the originals, most of all Parliament, the poppy field and the Creuse valley.

![Five held-out Monet paintings next to the base model and the LoRA](docs/held-out.jpg)

### New scenes

Eight subjects Monet never painted.

![Eight new scenes before and after](docs/new-scenes.jpg)

*Rows from top: mountain lake and city at night, wind turbines and cat, old man and lemons, bicycle and autumn park.*

### Controls: does the LoRA leak?

Four prompts without the trigger, with the LoRA loaded at strength 2.0. No Monet style leaks into them: the photos stay photos and the vector graphic stays flat. The content does shift, though: the mug loses its handle, the sign moves into a workshop.

![Control prompts before and with the LoRA](docs/controls.jpg)

### Rating per prompt

One reviewer, by eye, seed 0, LoRA at strength 2.0 against the "Claude Monet" prompt. **Style**: how much it looks like Monet. **Quality**: artefacts and broken shapes. **Prompt**: whether the image still shows what was asked.

| Prompt | Style | Quality | Prompt |
| --- | --- | --- | --- |
| Mountain lake with jetty | better | worse: warped jetty | worse |
| City street, rainy night | better | same | same |
| Wind turbines, rapeseed field | better | worse: blurred turbines | same |
| Cat on a windowsill | better | same | same |
| Portrait of an old man | better | same | same |
| Lemons and a glass of water | better | worse: two bowls | worse |
| Red bicycle, white wall | better | same | same |
| Autumn park with dogs | better | same | same |
| *Held out:* Parliament | better | same | same |
| *Held out:* Poppy field | better | same | same |
| *Held out:* Creuse valley | better | same | same |
| *Held out:* Venice | better | same | same |
| *Held out:* Customs house | better | same | worse: house half out of frame |
| *Control:* photo of a dog | no style leak | same | same |
| *Control:* product shot of a mug | no style leak | worse: no handle | worse |
| *Control:* sign with text | no style leak | same: text still correct | same |
| *Control:* vector rocket | no style leak | same | same |

Style improves on all 13 style prompts. Image quality or prompt fidelity drops on 4 of the 17 prompts.

### Strength: style against prompt fidelity

At strength 1.0 the LoRA already changes colour and surface, but the scenes still look like a modern painting. At 2.0 the forms dissolve the way they do in Monet. The trigger word alone, without the LoRA, changes nothing, so every difference comes from the LoRA. Colour words alone give pastel tones but no brushwork.

![Six settings for two prompts](docs/strength-test.jpg)

### Training progress

Six checkpoints at strength 1.0. The style appears by step 250 and changes little afterwards. We chose step 1,500.

![Checkpoints from step 250 to 1500](docs/checkpoints.jpg)

---

## How it was built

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

**Inside one generated image:** the prompt goes through the model's text encoder (Qwen3). The image starts as random noise and is cleaned up in 50 steps by the transformer, which looks at the text in every step. The LoRA adds a small learned correction to 60 of the transformer's matrices, the ones that compute attention between image and text. A VAE decoder turns the result into pixels.

**Data.** 33 paintings from the [Art Institute of Chicago](https://www.artic.edu/), all marked CC0. 25 train the LoRA, 5 are held out for testing, and 3 were dropped so that haystacks would not dominate. Similar pairs never span the split. Sources and credits: [`data/sources.csv`](data/sources.csv).

**Captions.** Each training painting has a caption such as *"clmnt style painting of a village with a church tower on a hillside seen across a river, reflections in pale violet water, soft pink and green daylight, artist signature in the lower left corner"*. The made-up trigger `clmnt style` starts clean, so the result can be compared fairly against the word "Monet". Captions never contain "Monet" or "Impressionism". Signatures are described so they are not learned as part of the style.

**Training settings** ([`configs/train.yaml`](configs/train.yaml)): rank 16, alpha 16, learning rate 1e-4 constant, batch size 1, 1,500 steps (each painting seen 60 times), 1024 px with aspect-ratio buckets, bf16, gradient checkpointing, cached latents, seed 0. Training script: the Diffusers 0.43.0 DreamBooth LoRA script for FLUX.2 klein, pinned in [`scripts/vendor/`](scripts/vendor/).

**What did not work at first,** and other decisions, are recorded in [`LOGBUCH.md`](LOGBUCH.md) (German).

---

## Reproduce it

The model does not run on a 24 GB Mac (it stalled while swapping), so training and image generation ran on a rented GPU. [`RUNPOD.md`](RUNPOD.md) describes the GPU setup step by step.

```bash
# on your machine
python scripts/prepare_data.py                 # copies images, writes captions
POD="root@IP -p PORT" bash scripts/pod_sync.sh up

# on the GPU machine
bash scripts/pod_setup.sh                      # checks GPU and driver, installs, downloads the model
bash scripts/pod_run.sh baseline               # 129 "before" images
bash scripts/pod_run.sh train-smoke            # 20-step test
bash scripts/pod_run.sh train                  # the real run, about 52 minutes on an A40
bash scripts/pod_run.sh checkpoints            # 4 test images per checkpoint
bash scripts/pod_run.sh after 1500 2.0         # 51 "after" images: step 1500, strength 2.0

# back on your machine
POD="root@IP -p PORT" bash scripts/pod_sync.sh down
```

Versions are pinned in [`requirements.txt`](requirements.txt) and [`requirements-train.txt`](requirements-train.txt). PyTorch 2.15 needs CUDA 13.2 and an NVIDIA driver 580 or newer; `pod_setup.sh` checks this first.

---

## Cost

Measured on one NVIDIA A40 48 GB at $0.59 per hour (Runpod, December 2026).

| Item | Time | Cost |
| --- | --- | --- |
| Training, 1,500 steps | 52 min | about $0.51 |
| One 1024 × 1024 image, LoRA at 2.0 | 53 s | about $0.009 |
| One image without the LoRA | 46 s | about $0.008 |
| Whole project: setup, 129 + 51 + 32 images, training, storage, idle time | 2 days | **$3.04** |

**Compared with the BFL API:** BFL's own API charges [from $0.014](https://help.bfl.ai/articles/7986977817-what-are-the-costs-associated-with-using-your-models) per FLUX.2 [klein] 4B image. That is not a like-for-like comparison: the API serves BFL's fast distilled model, not this LoRA. To use this LoRA you host the model yourself, and a rented GPU costs money every hour it runs, busy or not. At $0.59 per hour, self-hosting is cheaper than $0.014 per image only while you generate more than about 42 images an hour. One A40 manages about 68 an hour with the LoRA.

---

## Limitations

- **Strength 2.0 has side effects.** Some compositions break (a warped jetty, a doubled bowl of lemons, blurred wind turbines), some scenes drift toward the training paintings, and even prompts without the trigger change content, such as the mug that lost its handle. At strength 1.0 these problems mostly disappear, and so does much of the style.
- **The captions probably absorbed part of the style.** They describe colour and light ("pale violet water", "yellow and pale green fog"), so the model can attribute those features to ordinary words instead of the trigger. That would explain why strength 1.0 looks weaker than expected.
- **The evaluation is visual.** One reviewer, three seeds, no automatic score yet.
- **One training run.** No settings were tuned. Changing one setting at a time could improve the result.
- **Small, narrow data set.** 25 paintings, mostly landscapes and water from 1880 to 1908. Portraits, interiors and cities are further from what the LoRA saw.
- **Slow by design.** The undistilled base model needs 50 steps, about 50 seconds per image on an A40.

**Next steps** that would address these: a second run with content-only captions, a test at strength 1.5, and a measured score such as image-embedding similarity to the held-out paintings plus a count of invented signatures.

---

## Licences

| Part | Licence |
| --- | --- |
| Base model FLUX.2 [klein] 4B Base, including its Qwen3 text encoder | [Apache 2.0](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) |
| Training and test paintings by Claude Monet (1840–1926) | public domain; images released by the Art Institute of Chicago under CC0, see [`data/sources.csv`](data/sources.csv) |
| LoRA weights in `runs/` | trained only on the CC0 images above, on top of the Apache 2.0 model |
| Scripts, configs and documentation in this repository | [MIT](LICENSE) |
| Pinned training script `scripts/vendor/train_dreambooth_lora_flux2_klein.py` | Apache 2.0 (Hugging Face Diffusers) |

The trigger is a made-up word, and generated images are new works in the style of a painter whose works are in the public domain. Do not present generated images as works by Claude Monet.
