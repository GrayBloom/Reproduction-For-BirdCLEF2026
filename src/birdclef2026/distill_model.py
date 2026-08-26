from __future__ import annotations

import torch
from torch import nn

from .config import AudioConfig
from .model import SEDModel


class DistillableSEDModel(nn.Module):
    """SED Student with a projection head for Perch embedding distillation."""

    def __init__(
        self,
        num_classes: int,
        teacher_dim: int = 1536,
        backbone_name: str = "tf_efficientnetv2_s.in21k_ft_in1k",
        audio_config: AudioConfig | None = None,
        pretrained: bool = True,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.student = SEDModel(
            num_classes=num_classes,
            backbone_name=backbone_name,
            audio_config=audio_config,
            pretrained=pretrained,
            drop_path_rate=drop_path_rate,
            train_pooling="mean",
            eval_pooling="attention",
        )
        student_dim = int(self.student.backbone.num_features)
        self.projection = nn.Sequential(
            nn.LayerNorm(student_dim),
            nn.Linear(student_dim, teacher_dim),
        )

    def forward(self, waveform: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs = self.student(waveform)
        outputs["student_embedding"] = self.projection(outputs["embedding"])
        return outputs


def load_distilled_student_into_sed(
    model: SEDModel,
    checkpoint_path: str,
) -> dict[str, object]:
    """Initialize an SED classifier from a Perch-distilled Student checkpoint.

    Only the frontend, backbone and feature normalization are transferred.
    The projection head is Perch-specific and the two SED classification heads
    must begin fresh for the 234-class supervised fine-tuning phase.
    """
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    source_state = checkpoint["model_state"]
    transferable_prefixes = ("frontend.", "backbone.", "feature_norm.")
    transfer_state = {
        key.removeprefix("student."): value
        for key, value in source_state.items()
        if key.startswith("student.")
        and key.removeprefix("student.").startswith(transferable_prefixes)
    }
    if not transfer_state:
        raise ValueError("No Student backbone weights found in distillation checkpoint")

    incompatible = model.load_state_dict(transfer_state, strict=False)
    return {
        "checkpoint_args": checkpoint.get("args", {}),
        "loaded_keys": sorted(transfer_state),
        "missing_keys": incompatible.missing_keys,
        "unexpected_keys": incompatible.unexpected_keys,
        "best_valid_distill_loss": checkpoint.get("best_valid_distill_loss"),
    }
