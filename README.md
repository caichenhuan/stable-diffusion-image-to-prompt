# Stable Diffusion Image-to-Prompt

[中文说明](README.zh-CN.md)

Public baseline for Kaggle `Stable Diffusion - Image to Prompts`.

This project predicts the 384-d prompt embedding from an input image instead of generating prompt text directly.

The repository includes:

- manifest building for image/prompt pairs
- prompt embedding caching with `all-MiniLM-L6-v2`
- OpenCLIP-based embedding regression
- inference for new images
- optional synthetic image generation with Stable Diffusion

## Pipeline

1. encode prompts with `SentenceTransformer`
2. encode images with an OpenCLIP visual backbone
3. learn a lightweight projection head from image features to the 384-d text embedding space
4. optimize with cosine embedding loss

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

```bash
python scripts/build_manifest.py \
  --image-dir /path/to/images \
  --prompt-file /path/to/prompts.csv \
  --prompt-column prompt \
  --output data/train_manifest.csv
```

```bash
python scripts/cache_text_embeddings.py \
  --manifest data/train_manifest.csv \
  --output artifacts/train_embeddings.h5 \
  --model sentence-transformers/all-MiniLM-L6-v2
```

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

```bash
python -m sd_image_to_prompt.predict \
  --manifest data/test_manifest.csv \
  --checkpoint outputs/vit_l14_fold0/best.pt \
  --output-dir outputs/test_predictions
```

This writes `predictions.npy` and `predictions.csv` to the output directory.

## Optional: generate synthetic training images

```bash
python scripts/generate_synthetic_images.py \
  --prompt-file /path/to/prompts.csv \
  --prompt-column prompt \
  --output-dir data/synthetic \
  --model-id stabilityai/stable-diffusion-2
```

The script saves generated PNG files and a matching `manifest.csv`.
