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
    blocked_indices: torch.Tensor | None = None,
    return_indices: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int] | tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Inject LSS into a random subset of focal waveforms.

    Focal targets are prepared with total mass 1.0. LSS targets have smaller
    total mass (normally 0.5) and are combined with element-wise maximum so
    confirmed focal labels remain dominant.
    """
    focal_targets = normalize_label_sum(focal_targets, target_sum=1.0)
    eligible_indices = torch.arange(focal_waveforms.shape[0], device=focal_waveforms.device)
    if blocked_indices is not None and len(blocked_indices) > 0:
        blocked = torch.zeros(focal_waveforms.shape[0], dtype=torch.bool, device=focal_waveforms.device)
        blocked[blocked_indices] = True
        eligible_indices = eligible_indices[~blocked]
    mixed_count = min(
        len(lss_waveforms),
        len(eligible_indices),
        max(0, int(round(focal_waveforms.shape[0] * ratio))),
    )
    if mixed_count == 0:
        empty = torch.empty(0, dtype=torch.long, device=focal_waveforms.device)
        if return_indices:
            return focal_waveforms, focal_targets, 0, empty
        return focal_waveforms, focal_targets, 0

    mixed_indices = eligible_indices[
        torch.randperm(len(eligible_indices), device=focal_waveforms.device)[:mixed_count]
    ]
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
    if return_indices:
        return focal_waveforms, focal_targets, mixed_count, mixed_indices
    return focal_waveforms, focal_targets, mixed_count


def inject_pseudo_waveforms(
    focal_waveforms: torch.Tensor,
    focal_targets: torch.Tensor,
    pseudo_waveforms: torch.Tensor,
    pseudo_targets: torch.Tensor,
    ratio: float,
    mix_lambda: float,
    blocked_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Mix soft USS pseudo-label windows into focal samples not used by LSS.

    ``pseudo_targets`` are expected to already contain the chosen power transform
    and label-mass cap. Element-wise maximum preserves the original focal label.
    """
    eligible_indices = torch.arange(focal_waveforms.shape[0], device=focal_waveforms.device)
    if blocked_indices is not None and len(blocked_indices) > 0:
        blocked = torch.zeros(focal_waveforms.shape[0], dtype=torch.bool, device=focal_waveforms.device)
        blocked[blocked_indices] = True
        eligible_indices = eligible_indices[~blocked]
    mixed_count = min(
        len(pseudo_waveforms),
        len(eligible_indices),
        max(0, int(round(focal_waveforms.shape[0] * ratio))),
    )
    if mixed_count == 0:
        return focal_waveforms, focal_targets, 0, torch.empty(
            0, dtype=torch.long, device=focal_waveforms.device
        )

    mixed_indices = eligible_indices[
        torch.randperm(len(eligible_indices), device=focal_waveforms.device)[:mixed_count]
    ]
    focal_waveforms = focal_waveforms.clone()
    focal_targets = focal_targets.clone()
    focal_waveforms[mixed_indices] = (
        mix_lambda * focal_waveforms[mixed_indices]
        + (1.0 - mix_lambda) * pseudo_waveforms[:mixed_count]
    ).clamp(-1.0, 1.0)
    focal_targets[mixed_indices] = torch.maximum(
        focal_targets[mixed_indices], pseudo_targets[:mixed_count]
    )
    return focal_waveforms, focal_targets, mixed_count, mixed_indices
