from __future__ import annotations

import torch


def normalize_label_sum(targets: torch.Tensor, target_sum: float) -> torch.Tensor:
    """Normalize each non-empty label vector to a specified total mass."""
    sums = targets.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return targets / sums * target_sum


class CyclingLoader:
    """Restart a DataLoader automatically after its final batch."""

    def __init__(self, loader) -> None:
        self.loader = loader
        self.iterator = iter(loader)

    def next(self):
        try:
            return next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.loader)
            return next(self.iterator)


def inject_lss_waveforms(
    focal_waveforms: torch.Tensor,
    focal_targets: torch.Tensor,
    lss_waveforms: torch.Tensor,
    lss_targets: torch.Tensor,
    ratio: float,
    mix_lambda: float,
    lss_label_sum: float,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Inject LSS into a random subset of focal waveforms.

    Focal targets are prepared with total mass 1.0. LSS targets have smaller
    total mass (normally 0.5) and are combined with element-wise maximum so
    confirmed focal labels remain dominant.
    """
    focal_targets = normalize_label_sum(focal_targets, target_sum=1.0)
    mixed_count = min(
        len(lss_waveforms),
        max(0, int(round(focal_waveforms.shape[0] * ratio))),
    )
    if mixed_count == 0:
        return focal_waveforms, focal_targets, 0

    mixed_indices = torch.randperm(focal_waveforms.shape[0], device=focal_waveforms.device)[:mixed_count]
    capped_lss_targets = normalize_label_sum(lss_targets[:mixed_count], target_sum=lss_label_sum)
    focal_waveforms = focal_waveforms.clone()
    focal_targets = focal_targets.clone()
    focal_waveforms[mixed_indices] = (
        mix_lambda * focal_waveforms[mixed_indices]
        + (1.0 - mix_lambda) * lss_waveforms[:mixed_count]
    ).clamp(-1.0, 1.0)
    focal_targets[mixed_indices] = torch.maximum(
        focal_targets[mixed_indices],
        capped_lss_targets,
    )
    return focal_waveforms, focal_targets, mixed_count
