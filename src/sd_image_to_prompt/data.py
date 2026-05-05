from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


def resolve_path(raw_path: str | Path, base_dir: Path) -> Path:
    path = Path(raw_path).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


def load_manifest(path: str | Path, require_prompt: bool = True) -> pd.DataFrame:
    manifest_path = Path(path).resolve()
    dataframe = pd.read_csv(manifest_path).copy()

    required_columns = ["image_path"]
    if require_prompt:
        required_columns.append("prompt")
    missing_columns = [column for column in required_columns if column not in dataframe.columns]
    if missing_columns:
        raise ValueError(f"Manifest is missing columns: {missing_columns}")

    if "row_id" not in dataframe.columns:
        dataframe.insert(0, "row_id", np.arange(len(dataframe), dtype=np.int64))

    dataframe["image_path"] = dataframe["image_path"].map(lambda value: str(resolve_path(value, manifest_path.parent)))
    if require_prompt:
        dataframe["prompt"] = dataframe["prompt"].astype(str)

    return dataframe


class ImageEmbeddingDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, transform, embeddings_path: str | Path) -> None:
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform
        self.embeddings_path = Path(embeddings_path)
        self._embedding_file: h5py.File | None = None

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.dataframe.iloc[index]
        image = Image.open(row["image_path"]).convert("RGB")
        image_tensor = self.transform(image)

        if self._embedding_file is None:
            self._embedding_file = h5py.File(self.embeddings_path, "r")
        embedding = self._embedding_file["embeddings"][int(row["row_id"])]
        embedding_tensor = torch.tensor(embedding, dtype=torch.float32)
        return image_tensor, embedding_tensor

    def __del__(self) -> None:
        if self._embedding_file is not None:
            self._embedding_file.close()


class PredictionDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, transform) -> None:
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int) -> torch.Tensor:
        image_path = self.dataframe.iloc[index]["image_path"]
        image = Image.open(image_path).convert("RGB")
        return self.transform(image)
