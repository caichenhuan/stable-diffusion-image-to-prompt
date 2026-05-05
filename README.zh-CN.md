# Stable Diffusion Image-to-Prompt

[English README](README.md)

这是一个面向 Kaggle `Stable Diffusion - Image to Prompts` 的公开基线仓库。

这个项目不是直接生成文本 prompt，而是从图像预测对应的 384 维 prompt embedding。

仓库包含：

- 构建图像 / prompt manifest
- 使用 `all-MiniLM-L6-v2` 缓存文本嵌入
- 基于 OpenCLIP 的 embedding 回归训练
- 新图像的 embedding 预测
- 按需生成合成训练图像

## 主流程

1. 用 `SentenceTransformer` 编码 prompt
2. 用 OpenCLIP backbone 编码图像
3. 用一个轻量投影头把图像特征映射到 384 维文本嵌入空间
4. 用 cosine embedding loss 做训练

## 仓库结构

```text
stable-diffusion-image-to-prompt/
├── pyproject.toml
├── README.md
├── README.zh-CN.md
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

## 安装

先按你的平台安装 PyTorch，再安装当前项目：

```bash
pip install -e .
```

如果还需要合成图像生成脚本：

```bash
pip install -e .[generate]
```

## Manifest 格式

训练需要一个至少包含下面字段的 CSV：

```csv
image_path,prompt
images/000000.png,"a watercolor painting of a red fox in snow"
images/000001.png,"cinematic portrait of an astronaut, studio lighting"
```

`image_path` 可以是绝对路径，也可以是相对 manifest 文件的相对路径。

## 快速开始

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

会在输出目录下生成 `predictions.npy` 和 `predictions.csv`。

## 可选：生成合成训练图像

```bash
python scripts/generate_synthetic_images.py \
  --prompt-file /path/to/prompts.csv \
  --prompt-column prompt \
  --output-dir data/synthetic \
  --model-id stabilityai/stable-diffusion-2
```

脚本会保存生成图片，以及对应的 `manifest.csv`。
