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
