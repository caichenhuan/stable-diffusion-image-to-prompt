from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import open_clip
import torch
from torch import nn
import torch.nn.functional as F


@dataclass(slots=True)
class ModelConfig:
    backbone: str
    pretrained: str
    output_dim: int = 384
    image_size: int | None = None
    dropout: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class OpenClipEmbeddingRegressor(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        pretrained_path = Path(config.pretrained).expanduser()
        if pretrained_path.exists():
            self.clip_model = open_clip.create_model(config.backbone, pretrained=None)
            open_clip.load_checkpoint(self.clip_model, str(pretrained_path))
        else:
            self.clip_model = open_clip.create_model(config.backbone, pretrained=config.pretrained)

        feature_dim = getattr(self.clip_model.visual, "output_dim", None)
        if feature_dim is None:
            feature_dim = getattr(self.clip_model, "embed_dim", None)
        if feature_dim is None:
            raise ValueError("Could not infer the OpenCLIP image feature dimension.")

        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()
        self.head = nn.Linear(feature_dim, config.output_dim, bias=False)
        self.layer_norm = nn.LayerNorm(config.output_dim)

        nn.init.kaiming_normal_(self.head.weight)

    def build_transform(self, is_train: bool):
        image_size = self.config.image_size or getattr(self.clip_model.visual, "image_size", 224)
        return open_clip.image_transform(
            image_size,
            is_train=is_train,
            mean=getattr(self.clip_model.visual, "image_mean", None),
            std=getattr(self.clip_model.visual, "image_std", None),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.clip_model.encode_image(images, normalize=False)
        outputs = self.head(self.dropout(features))
        outputs = self.layer_norm(outputs)
        return F.normalize(outputs, p=2, dim=1)
