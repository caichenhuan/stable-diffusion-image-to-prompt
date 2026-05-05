from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from sd_image_to_prompt.data import PredictionDataset, load_manifest
from sd_image_to_prompt.model import ModelConfig, OpenClipEmbeddingRegressor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict prompt embeddings for a manifest of images.")
    parser.add_argument("--manifest", type=Path, required=True, help="Manifest CSV with image_path.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Model checkpoint from training.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save predictions.")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size.")
    parser.add_argument("--num-workers", type=int, default=4, help="Dataloader workers.")
    parser.add_argument("--device", type=str, default="auto", help="cuda, cpu, or auto.")
    return parser.parse_args()


def resolve_device(device_argument: str) -> torch.device:
    if device_argument == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_argument)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    use_amp = device.type == "cuda"

    manifest = load_manifest(args.manifest, require_prompt=False)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_config = ModelConfig(**checkpoint["model_config"])

    model = OpenClipEmbeddingRegressor(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    dataset = PredictionDataset(manifest, model.build_transform(is_train=False))
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_amp,
        drop_last=False,
    )

    predictions = []
    with torch.no_grad():
        for images in tqdm(loader, desc="Predicting"):
            images = images.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                batch_predictions = model(images).cpu().numpy()
            predictions.append(batch_predictions)

    prediction_array = np.concatenate(predictions, axis=0).astype(np.float32)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "predictions.npy", prediction_array)

    column_names = [f"dim_{index:03d}" for index in range(prediction_array.shape[1])]
    prediction_frame = pd.DataFrame(prediction_array, columns=column_names)
    prediction_frame.insert(0, "row_id", manifest["row_id"].to_numpy())
    prediction_frame.to_csv(args.output_dir / "predictions.csv", index=False)
    print(f"Saved predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
