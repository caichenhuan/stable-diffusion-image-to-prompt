from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold, KFold, train_test_split
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from sd_image_to_prompt.data import ImageEmbeddingDataset, load_manifest
from sd_image_to_prompt.metrics import mean_cosine_similarity
from sd_image_to_prompt.model import ModelConfig, OpenClipEmbeddingRegressor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an OpenCLIP prompt-embedding regressor.")
    parser.add_argument("--manifest", type=Path, required=True, help="Training manifest CSV.")
    parser.add_argument("--embeddings", type=Path, required=True, help="Cached prompt embeddings .h5 file.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for checkpoints and metadata.")
    parser.add_argument("--backbone", type=str, required=True, help="OpenCLIP model name.")
    parser.add_argument("--pretrained", type=str, required=True, help="OpenCLIP pretrained tag or local checkpoint.")
    parser.add_argument("--image-size", type=int, default=None, help="Override image size.")
    parser.add_argument("--output-dim", type=int, default=384, help="Target embedding dimension.")
    parser.add_argument("--dropout", type=float, default=0.0, help="Projection head dropout.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay.")
    parser.add_argument("--num-workers", type=int, default=4, help="Dataloader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--folds", type=int, default=1, help="Number of folds. Use 1 for holdout.")
    parser.add_argument("--fold", type=int, default=0, help="Selected fold when folds > 1.")
    parser.add_argument("--group-column", type=str, default=None, help="Optional GroupKFold column.")
    parser.add_argument("--val-size", type=float, default=0.1, help="Validation ratio for holdout mode.")
    parser.add_argument("--device", type=str, default="auto", help="cuda, cpu, or auto.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_argument: str) -> torch.device:
    if device_argument == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_argument)


def build_split(dataframe, folds: int, fold: int, group_column: str | None, val_size: float, seed: int):
    if folds <= 1:
        train_df, val_df = train_test_split(dataframe, test_size=val_size, random_state=seed, shuffle=True)
        return train_df.reset_index(drop=True), val_df.reset_index(drop=True)

    if fold < 0 or fold >= folds:
        raise ValueError(f"Fold must be in [0, {folds - 1}]")

    if group_column is not None:
        if group_column not in dataframe.columns:
            raise ValueError(f"Missing group column: {group_column}")
        splitter = GroupKFold(n_splits=folds)
        split_iterator = splitter.split(dataframe, groups=dataframe[group_column])
    else:
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
        split_iterator = splitter.split(dataframe)

    for split_index, (train_indices, val_indices) in enumerate(split_iterator):
        if split_index == fold:
            train_df = dataframe.iloc[train_indices].reset_index(drop=True)
            val_df = dataframe.iloc[val_indices].reset_index(drop=True)
            return train_df, val_df

    raise RuntimeError("Could not build the requested fold split.")


def evaluate(
    model: OpenClipEmbeddingRegressor,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_cos = 0.0
    total_samples = 0

    with torch.no_grad():
        for images, targets in tqdm(loader, desc="Validation", leave=False):
            images = images.to(device, non_blocking=True)
            targets = F.normalize(targets.to(device, non_blocking=True), p=2, dim=1)
            labels = torch.ones(images.size(0), device=device)

            with torch.cuda.amp.autocast(enabled=use_amp):
                predictions = model(images)
                loss = criterion(predictions, targets, labels)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_cos += mean_cosine_similarity(predictions, targets) * batch_size
            total_samples += batch_size

    return total_loss / total_samples, total_cos / total_samples


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    use_amp = device.type == "cuda"

    manifest = load_manifest(args.manifest, require_prompt=True)
    train_df, val_df = build_split(
        dataframe=manifest,
        folds=args.folds,
        fold=args.fold,
        group_column=args.group_column,
        val_size=args.val_size,
        seed=args.seed,
    )

    model_config = ModelConfig(
        backbone=args.backbone,
        pretrained=args.pretrained,
        output_dim=args.output_dim,
        image_size=args.image_size,
        dropout=args.dropout,
    )
    model = OpenClipEmbeddingRegressor(model_config).to(device)

    train_dataset = ImageEmbeddingDataset(train_df, model.build_transform(is_train=True), args.embeddings)
    val_dataset = ImageEmbeddingDataset(val_df, model.build_transform(is_train=False), args.embeddings)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_amp,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=max(args.batch_size, 64),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_amp,
        drop_last=False,
    )

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    criterion = nn.CosineEmbeddingLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_val_cos = float("-inf")
    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_cos = 0.0
        seen_samples = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for images, targets in progress:
            images = images.to(device, non_blocking=True)
            targets = F.normalize(targets.to(device, non_blocking=True), p=2, dim=1)
            labels = torch.ones(images.size(0), device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                predictions = model(images)
                loss = criterion(predictions, targets, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_size = images.size(0)
            batch_cos = mean_cosine_similarity(predictions, targets)
            running_loss += loss.item() * batch_size
            running_cos += batch_cos * batch_size
            seen_samples += batch_size

            progress.set_postfix(
                train_loss=f"{running_loss / seen_samples:.4f}",
                train_cos=f"{running_cos / seen_samples:.4f}",
            )

        scheduler.step()
        val_loss, val_cos = evaluate(model, val_loader, criterion, device, use_amp)
        train_loss = running_loss / seen_samples
        train_cos = running_cos / seen_samples

        epoch_summary = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_cos": train_cos,
            "val_loss": val_loss,
            "val_cos": val_cos,
        }
        history.append(epoch_summary)
        print(json.dumps(epoch_summary, ensure_ascii=False))

        latest_checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "model_config": model_config.to_dict(),
            "training_args": vars(args),
            "best_val_cos": best_val_cos,
            "history": history,
        }
        torch.save(latest_checkpoint, args.output_dir / "last.pt")

        if val_cos > best_val_cos:
            best_val_cos = val_cos
            latest_checkpoint["best_val_cos"] = best_val_cos
            torch.save(latest_checkpoint, args.output_dir / "best.pt")

    summary = {
        "best_val_cos": best_val_cos,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "output_dir": str(args.output_dir.resolve()),
    }
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
