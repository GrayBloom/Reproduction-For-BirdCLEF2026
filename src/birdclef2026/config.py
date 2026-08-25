from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AudioConfig:
    sample_rate: int = 32_000
    clip_seconds: float = 5.0
    n_fft: int = 2_048
    hop_length: int = 417
    n_mels: int = 128
    f_min: float = 0.0
    f_max: float = 16_000.0

    @property
    def num_samples(self) -> int:
        return int(self.sample_rate * self.clip_seconds)


@dataclass
class BaselineConfig:
    data_root: Path = Path(r"D:\RaceNew2026\BridCLEF\data")
    output_dir: Path = Path(r"D:\RaceNew2026\BridCLEF\outputs\sed_baseline")
    backbone: str = "tf_efficientnet_b0.ns_jft_in1k"
    pretrained: bool = False
    drop_path_rate: float = 0.0
    train_pooling: str = "mean"
    eval_pooling: str = "attention"
    batch_size: int = 8
    num_workers: int = 0
    epochs: int = 15
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    val_fraction: float = 0.1
    seed: int = 2026
    mixup_probability: float = 0.5
    mixup_lambda: float = 0.5
    normalize_targets: bool = True
    amp: bool = True
    grad_clip_norm: float = 5.0

    audio: AudioConfig = field(default_factory=AudioConfig)
