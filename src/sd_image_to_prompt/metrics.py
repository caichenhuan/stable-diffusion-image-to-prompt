from __future__ import annotations

import torch
import torch.nn.functional as F


def mean_cosine_similarity(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    normalized_predictions = F.normalize(predictions.detach(), p=2, dim=1)
    normalized_targets = F.normalize(targets.detach(), p=2, dim=1)
    return float((normalized_predictions * normalized_targets).sum(dim=1).mean().item())
