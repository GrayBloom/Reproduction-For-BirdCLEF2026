from __future__ import annotations

import torch
from torch import nn
import torchaudio
import timm

from .config import AudioConfig


class LogMelFrontend(nn.Module):
    """5-second waveform to a 3-channel normalized log-Mel image."""

    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=config.sample_rate,
            n_fft=config.n_fft,
            win_length=config.n_fft,
            hop_length=config.hop_length,
            n_mels=config.n_mels,
            f_min=config.f_min,
            f_max=config.f_max,
            power=1.0,
            center=True,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 3:
            waveform = waveform.squeeze(1)
        mel = self.mel(waveform)
        mel = torch.log(mel.clamp_min(1e-6))
        low = mel.amin(dim=(-2, -1), keepdim=True)
        high = mel.amax(dim=(-2, -1), keepdim=True)
        mel = (mel - low) / (high - low).clamp_min(1e-6)
        return mel.unsqueeze(1).repeat(1, 3, 1, 1)


class SEDModel(nn.Module):
    """EfficientNet feature extractor plus a framewise SED attention head."""

    def __init__(
        self,
        num_classes: int,
        backbone_name: str = "tf_efficientnet_b0.ns_jft_in1k",
        audio_config: AudioConfig | None = None,
        pretrained: bool = False,
        drop_path_rate: float = 0.0,
        train_pooling: str = "mean",
        eval_pooling: str = "attention",
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.frontend = LogMelFrontend(audio_config or AudioConfig())
        self.train_pooling = train_pooling
        self.eval_pooling = eval_pooling

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
            drop_path_rate=drop_path_rate,
        )
        feature_dim = int(self.backbone.num_features)
        self.feature_norm = nn.BatchNorm1d(feature_dim)
        self.dropout = nn.Dropout(dropout)
        self.frame_head = nn.Conv1d(feature_dim, num_classes, kernel_size=1)
        self.attention_head = nn.Conv1d(feature_dim, num_classes, kernel_size=1)

    def forward(self, waveform: torch.Tensor) -> dict[str, torch.Tensor]:
        image = self.frontend(waveform)
        features = self.backbone(image)
        if features.ndim != 4:
            features = self.backbone.forward_features(image)

        # Collapse frequency while preserving the time axis.
        features = features.mean(dim=2)
        features = self.feature_norm(features)
        features = self.dropout(features)

        frame_logits = self.frame_head(features).transpose(1, 2)
        attention_logits = self.attention_head(features).transpose(1, 2)
        attention = torch.softmax(attention_logits, dim=1)
        attention_clip_logits = (frame_logits * attention).sum(dim=1)
        mean_clip_logits = frame_logits.mean(dim=1)
        embedding = features.mean(dim=-1)

        pooling = self.train_pooling if self.training else self.eval_pooling
        if pooling == "mean":
            clip_logits = mean_clip_logits
        elif pooling == "attention":
            clip_logits = attention_clip_logits
        else:
            raise ValueError(f"Unknown pooling mode: {pooling}")

        return {
            "clip_logits": clip_logits,
            "mean_clip_logits": mean_clip_logits,
            "attention_clip_logits": attention_clip_logits,
            "frame_logits": frame_logits,
            "attention_logits": attention_logits,
            "embedding": embedding,
        }
