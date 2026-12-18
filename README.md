# Teaching FLUX.2 [klein] 4B to paint like Monet with a LoRA

## Abstract

When asked for a painting "in the style of Claude Monet", the open image model FLUX.2 [klein] 4B Base produces saturated colours, sharp outlines and invented signatures. This project tests whether a small add-on to the model, a LoRA, can teach it Monet's actual style from only 25 paintings. The LoRA was trained for 52 minutes on one GPU and evaluated on 17 fixed prompts, including 5 Monet paintings that were not used in training. With the LoRA, the generated images come clearly closer to Monet on all 13 painting prompts. The best results need the LoRA at double strength, which damages composition or content in 4 of 17 prompts. The total cost was $3.04.

![A real Monet next to the base model and the LoRA](docs/hero.jpg)

*Figure 1. Left: Monet, Houses of Parliament (not used in training). Middle: base model, prompted with "Claude Monet". Right: base model with the LoRA.*

## Quick start

The trained LoRA is the file `runs/run-01/checkpoint-1500/pytorch_lora_weights.safetensors` (33 MB). It is loaded on top of the base model:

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

Prompts should start with the trigger `clmnt style painting of`, followed by a description of the content. The recommended strength is 2.0. The model needs an NVIDIA GPU; about 20 GB of GPU memory were used on an A40, and one 1024 × 1024 image took about 50 seconds. With `pipe.enable_model_cpu_offload()` instead of `.to("cuda")`, the model fits in about 13 GB according to the model card, but runs slower. The same is possible from the command line:

```bash
python scripts/generate.py --lora runs/run-01/checkpoint-1500/pytorch_lora_weights.safetensors --lora-scale 2.0 --out my-images
```

All result images, with every seed and prompt variant, are collected in [`reports/results.html`](reports/results.html). Download it and open it in a browser.

## 1. Question

Large image models know many painters by name, but they often reproduce a cliché of the style rather than the style itself. A LoRA (Low-Rank Adaptation) is a small set of extra weights that slightly adjusts an existing model without retraining it. The question of this project is:

*Can a LoRA trained on 25 paintings move FLUX.2 [klein] 4B Base noticeably closer to Monet's style, without breaking prompts that have nothing to do with Monet?*

## 2. Method

### 2.1 Data

33 Monet paintings were taken from the [Art Institute of Chicago](https://www.artic.edu/), which publishes them under CC0 (no rights reserved). 25 were used for training and 5 were held out for testing. 3 were removed so that haystack paintings would not dominate the training set. Very similar paintings were always kept on the same side of the split, so the test paintings are truly new to the model. All sources are listed in [`data/sources.csv`](data/sources.csv).

### 2.2 Captions

Every training painting received a short text description (caption), for example:

> *clmnt style painting of a village with a church tower on a hillside seen across a river, reflections in pale violet water, soft pink and green daylight, artist signature in the lower left corner*

The captions begin with the made-up trigger word "clmnt", which the model has never seen. They never contain "Monet" or "Impressionism". This links the learned style to the new word and allows a fair comparison with the model's existing idea of "Monet". Signatures are mentioned in the captions so that the model does not learn them as part of the style.

### 2.3 Training

Training used the DreamBooth LoRA script for FLUX.2 klein from Hugging Face Diffusers 0.43.0 (copy in [`scripts/vendor/`](scripts/vendor/)). The main settings were:

| Setting | Value |
| --- | --- |
| LoRA rank and alpha | 16 and 16 |
| Learning rate | 1e-4, constant |
| Batch size | 1 |
| Steps | 1,500 (each painting seen 60 times) |
| Image size | 1024 px, grouped by aspect ratio |
| Checkpoints | saved every 250 steps |
| Hardware | one NVIDIA A40 (48 GB), 52 minutes |

All settings are in [`configs/train.yaml`](configs/train.yaml).

In short, the model works as follows. A text encoder (Qwen3) turns the prompt into numbers. The image starts as random noise and is cleaned up in 50 steps by a transformer, which reads the text at every step. A decoder then turns the result into pixels. The LoRA changes 60 matrices inside the transformer, namely those that connect image and text.

### 2.4 Evaluation

The evaluation uses 17 fixed prompts:

- 5 prompts describing the held-out Monet paintings,
- 8 prompts with new scenes Monet never painted (for example wind turbines or a cat on a windowsill),
- 4 control prompts without the trigger (a photo, a product shot, a sign with text, a vector graphic). They test whether the LoRA changes images it should not affect.

Every prompt was generated with three fixed seeds (0, 1 and 2). A seed fixes the starting noise, so "before" and "after" images differ only by the LoRA and the prompt. All images use 50 steps and guidance 4.0, the defaults from the model card.

For the "before" images, the base model received three prompt versions: `painting of …`, `impressionist oil painting of …` and `painting in the style of Claude Monet of …`. In total, 129 "before" and 51 "after" images were generated. The results were rated by eye by one person.

## 3. Results

All figures show seed 0.

### 3.1 Held-out paintings

The base model reproduces the content of the scenes but not the painting style. With the LoRA, colour, light and surface come much closer to the originals. The effect is strongest for Parliament, the poppy field and the Creuse valley (Figure 2).

![Five held-out Monet paintings next to the base model and the LoRA](docs/held-out.jpg)

*Figure 2. Held-out paintings. Columns: original, base model with "painting of", base model with "Claude Monet", LoRA.*

### 3.2 New scenes

The style also transfers to subjects that do not appear in the training data (Figure 3).

![Eight new scenes before and after](docs/new-scenes.jpg)

*Figure 3. New scenes, base model with "Claude Monet" next to the LoRA. Rows from top: mountain lake and city at night, wind turbines and cat, old man and lemons, bicycle and autumn park.*

### 3.3 Control prompts

Without the trigger, no Monet style appears: the photo stays a photo and the vector graphic stays flat. However, the content changes slightly. The mug loses its handle, and the sign is moved into a workshop (Figure 4).

![Control prompts before and with the LoRA](docs/controls.jpg)

*Figure 4. Control prompts without the trigger, before and with the LoRA loaded at strength 2.0.*

### 3.4 Rating per prompt

Each LoRA image (strength 2.0) was compared with the base model's "Claude Monet" image on three criteria: style (similarity to Monet), quality (broken shapes or artefacts) and prompt fidelity (does the image show what was asked).

| Prompt | Style | Quality | Prompt fidelity |
| --- | --- | --- | --- |
| Mountain lake with jetty | better | worse (warped jetty) | worse |
| City street on a rainy night | better | same | same |
| Wind turbines in a rapeseed field | better | worse (blurred turbines) | same |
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

Style improved on 13 of 13 painting prompts. Quality or prompt fidelity decreased on 4 of 17 prompts.

### 3.5 LoRA strength

The strength scales the effect of the LoRA. At 1.0, colour and surface change, but the images still look like modern paintings. At 2.0, shapes dissolve in the way typical of Monet. Two further tests help to explain the effect. The trigger word alone, without the LoRA, changes nothing, so all differences come from the LoRA. Colour words alone ("soft hazy light, pastel colours") produce pastel tones but no brushwork (Figure 5).

![Six settings for two prompts](docs/strength-test.jpg)

*Figure 5. Two prompts under six settings, from the plain base model to the LoRA combined with colour words.*

### 3.6 Training progress

The style is already visible after 250 steps and changes little afterwards (Figure 6). The final checkpoint at step 1,500 was used for all results.

![Checkpoints from step 250 to 1500](docs/checkpoints.jpg)

*Figure 6. Checkpoints every 250 steps, at strength 1.0.*

## 4. Discussion

The LoRA reliably transfers Monet's colour, light and brushwork, including to paintings and subjects it has never seen. The main weakness is that the full effect requires strength 2.0, and at this strength some compositions break and content drifts, even in prompts without the trigger.

A likely cause lies in the captions. They describe colour and light in detail ("pale violet water", "yellow and pale green fog"). The model can therefore attach these features to ordinary words instead of to the trigger. As a result, the trigger carries less of the style, and a higher strength is needed. This is a hypothesis and has not been tested yet.

### Limitations

- The rating was done by eye by one person, with three seeds per prompt and no automatic metric.
- Only one training run was done, and no settings were tuned.
- The 25 training paintings are mostly landscapes and water scenes from 1880 to 1908. Portraits, interiors and cities are further from the training data.
- The undistilled base model needs 50 steps, about 50 seconds per image.

### Next steps

1. A second training run with captions that describe only the content, to test the caption hypothesis.
2. A test at strength 1.5 as a compromise between style and fidelity.
3. Measurable scores, for example the similarity of generated images to the held-out paintings and the number of invented signatures.

## 5. Cost

All work ran on an NVIDIA A40 (48 GB) rented from Runpod at $0.59 per hour (December 2026).

| Item | Time | Cost |
| --- | --- | --- |
| Training, 1,500 steps | 52 min | about $0.51 |
| One image with the LoRA | 53 s | about $0.009 |
| One image without the LoRA | 46 s | about $0.008 |
| Whole project, including idle time and storage | 2 days | $3.04 |

For comparison, the BFL API charges [from $0.014](https://help.bfl.ai/articles/7986977817-what-are-the-costs-associated-with-using-your-models) per FLUX.2 [klein] 4B image. The comparison is limited, because the API runs the faster distilled model and cannot use this LoRA. A self-hosted GPU costs money for every hour it runs, whether it is used or not. At $0.59 per hour, self-hosting is cheaper only above about 42 images per hour. One A40 produces about 68 images per hour with the LoRA.

## 6. Reproduction

The model did not run on a Mac with 24 GB of memory, so training and image generation were done on a rented GPU. [`RUNPOD.md`](RUNPOD.md) describes the setup. The full pipeline:

```bash
# on your own computer
python scripts/prepare_data.py                 # copies images, writes captions
POD="root@IP -p PORT" bash scripts/pod_sync.sh up

# on the GPU machine
bash scripts/pod_setup.sh                      # checks GPU and driver, installs, downloads the model
bash scripts/pod_run.sh baseline               # 129 "before" images
bash scripts/pod_run.sh train-smoke            # short 20-step test
bash scripts/pod_run.sh train                  # full training, about 52 minutes on an A40
bash scripts/pod_run.sh checkpoints            # 4 test images per checkpoint
bash scripts/pod_run.sh after 1500 2.0         # 51 "after" images at step 1500, strength 2.0

# back on your own computer
POD="root@IP -p PORT" bash scripts/pod_sync.sh down
```

Package versions are fixed in [`requirements.txt`](requirements.txt) and [`requirements-train.txt`](requirements-train.txt). PyTorch 2.15 requires CUDA 13.2 and an NVIDIA driver 580 or newer; `pod_setup.sh` checks this first. All decisions and failed attempts are documented in [`LOGBUCH.md`](LOGBUCH.md) (in German).

## 7. Licences

| Part | Licence |
| --- | --- |
| Base model FLUX.2 [klein] 4B Base, with its Qwen3 text encoder | [Apache 2.0](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) |
| Monet's paintings | public domain; images by the Art Institute of Chicago under CC0 ([`data/sources.csv`](data/sources.csv)) |
| LoRA weights | trained only on the CC0 images above, on top of the Apache 2.0 model |
| Training script in `scripts/vendor/` | Apache 2.0 (Hugging Face Diffusers) |
| All other scripts, configs and documentation | [MIT](LICENSE) |

Images made with this LoRA are new images in Monet's style, not works by Monet, and should not be presented as such.
