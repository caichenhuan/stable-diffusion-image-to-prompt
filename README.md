# Stable Diffusion Image-to-Prompt

Clean public version of my Kaggle `Stable Diffusion - Image to Prompts` project.

The original workspace mixed together many experiments, cluster-only paths, local notebooks, copied third-party code, generated data, and private tokens. This repository keeps the project logic that is worth publishing:

- build a clean image/prompt manifest
- cache prompt embeddings with `all-MiniLM-L6-v2`
- train an OpenCLIP image encoder to regress the prompt embedding
- predict 384-d prompt embeddings for new images
- optionally generate synthetic training images with Stable Diffusion

## Core idea

Instead of decoding text directly, the model predicts the prompt embedding used by the competition pipeline. In practice:

1. encode prompts with `SentenceTransformer`
2. encode images with an OpenCLIP visual backbone
3. learn a lightweight projection head from image features to the 384-d text embedding space
4. optimize with cosine embedding loss

This matches the main structure used in the private research version, but removes environment-specific engineering and redundant branches.

## What is intentionally not included

- raw competition data
- generated image corpora
- trained checkpoints
- copied `stable-diffusion` source trees
- slurm helpers and cluster paths
- `wandb` login tokens and local secrets
- dozens of one-off experiment scripts

## Repository layout

```text
stable-diffusion-image-to-prompt/
├── pyproject.toml
├── README.md
├── scripts/
│   ├── build_manifest.py
│   ├── cache_text_embeddings.py
│   └── generate_synthetic_images.py
└── src/sd_image_to_prompt/
    ├── __init__.py
    ├── data.py
    ├── metrics.py
    ├── model.py
    ├── predict.py
    └── train.py
```

## Installation

Install PyTorch for your platform first, then install the project:

```bash
pip install -e .
```

If you want the synthetic image generation script as well:

```bash
pip install -e .[generate]
```

## Manifest format

Training expects a CSV with at least these columns:

```csv
image_path,prompt
images/000000.png,"a watercolor painting of a red fox in snow"
images/000001.png,"cinematic portrait of an astronaut, studio lighting"
```

`image_path` can be absolute or relative to the manifest file.

## Quick start

### 1. Build a manifest

If you already have images and a prompt table, build a clean manifest:

```bash
python scripts/build_manifest.py \
  --image-dir /path/to/images \
  --prompt-file /path/to/prompts.csv \
  --prompt-column prompt \
  --output data/train_manifest.csv
```

The script also supports parquet prompt files and recursive image discovery.

### 2. Cache prompt embeddings

```bash
python scripts/cache_text_embeddings.py \
  --manifest data/train_manifest.csv \
  --output artifacts/train_embeddings.h5 \
  --model sentence-transformers/all-MiniLM-L6-v2
```

### 3. Train

```bash
python -m sd_image_to_prompt.train \
  --manifest data/train_manifest.csv \
  --embeddings artifacts/train_embeddings.h5 \
  --output-dir outputs/vit_l14_fold0 \
  --backbone ViT-L-14 \
  --pretrained openai \
  --image-size 224 \
  --batch-size 32 \
  --epochs 5 \
  --folds 4 \
  --fold 0
```

### 4. Predict embeddings

```bash
python -m sd_image_to_prompt.predict \
  --manifest data/test_manifest.csv \
  --checkpoint outputs/vit_l14_fold0/best.pt \
  --output-dir outputs/test_predictions
```

This writes:

- `outputs/test_predictions/predictions.npy`
- `outputs/test_predictions/predictions.csv`

## Optional: generate synthetic training images

This is the cleaned replacement for the old async image generation notebooks and scripts.

```bash
python scripts/generate_synthetic_images.py \
  --prompt-file /path/to/prompts.csv \
  --prompt-column prompt \
  --output-dir data/synthetic \
  --model-id stabilityai/stable-diffusion-2
```

The script saves generated PNG files and a matching `manifest.csv`.

## Notes on the public cleanup

- The original research folder contained multiple backbones, AWP variants, mixup experiments, checkpoint-resume scripts, and cluster-specific optimizations.
- This public repo keeps one maintainable baseline instead of publishing every branch.
- If you want to extend it, the cleanest next steps are multi-backbone ensembling, retrieval over a prompt bank, and stronger synthetic data curation.
