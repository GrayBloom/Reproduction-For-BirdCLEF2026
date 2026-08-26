from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SoftTargetCrossEntropy(nn.Module):
    """Cross Entropy for multi-label soft targets.

    When normalize_targets=True, labels such as [1, 1, 0, ...] become a
    probability distribution over the positive classes. This matches the
    normalized target convention used in the 2026 fine-tuning stage.
    """

    def __init__(self, normalize_targets: bool = True) -> None:
        super().__init__()
        self.normalize_targets = normalize_targets

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.normalize_targets:
            targets = targets / targets.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        log_probs = torch.log_softmax(logits, dim=-1)
        return -(targets * log_probs).sum(dim=-1).mean()


def waveform_mixup(
    waveforms: torch.Tensor,
    targets: torch.Tensor,
    probability: float = 0.5,
    lam: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mix samples along the batch dimension before Mel conversion."""
    if probability <= 0.0 or torch.rand((), device=waveforms.device).item() >= probability:
        return waveforms, targets

    permutation = torch.randperm(waveforms.shape[0], device=waveforms.device)
    mixed_waveforms = lam * waveforms + (1.0 - lam) * waveforms[permutation]
    mixed_targets = lam * targets + (1.0 - lam) * targets[permutation]
    return mixed_waveforms.clamp(-1.0, 1.0), mixed_targets


def cosine_distillation_loss(
    student_embedding: torch.Tensor,
    teacher_embedding: torch.Tensor,
) -> torch.Tensor:
    """Cosine loss used to align Student and Perch Teacher embeddings."""
    student_embedding = F.normalize(student_embedding, dim=-1)
    teacher_embedding = F.normalize(teacher_embedding.detach(), dim=-1)
    return 1.0 - F.cosine_similarity(student_embedding, teacher_embedding, dim=-1).mean()
