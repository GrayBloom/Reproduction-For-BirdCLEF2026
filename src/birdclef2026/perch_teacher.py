from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class PerchONNXTeacher:
    """Small adapter for a Perch v2 ONNX embedding model.

    The exact input/output names can differ between exported Perch artifacts,
    so the adapter inspects the ONNX signature and selects the embedding output
    by name or by its final dimension.
    """

    def __init__(self, model_path: Path, provider: str = "CPUExecutionProvider") -> None:
        try:
            import onnxruntime as ort
        except ImportError as error:  # pragma: no cover
            raise ImportError(
                "Install requirements-perch-distill.txt before extracting Perch embeddings."
            ) from error

        providers = [provider]
        if provider != "CPUExecutionProvider":
            providers.append("CPUExecutionProvider")
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_meta = self.session.get_inputs()[0]
        self.output_metas = self.session.get_outputs()

    @property
    def input_name(self) -> str:
        return self.input_meta.name

    @property
    def output_names(self) -> list[str]:
        return [meta.name for meta in self.output_metas]

    def _prepare_audio(self, waveforms: torch.Tensor) -> np.ndarray:
        audio = waveforms.detach().cpu().numpy().astype(np.float32)
        shape = self.input_meta.shape
        if len(shape) == 2:
            return audio[:, 0, :]
        if len(shape) == 3:
            return audio
        raise ValueError(f"Unsupported Perch ONNX input shape: {shape}")

    def _select_embedding(self, outputs: list[np.ndarray], batch_size: int) -> np.ndarray:
        named = list(zip(self.output_names, outputs))
        candidates = [
            value for name, value in named if "embed" in name.lower()
        ] or outputs
        for value in candidates:
            array = np.asarray(value)
            if array.shape[0] != batch_size:
                continue
            while array.ndim > 2:
                array = array.mean(axis=1)
            if array.ndim == 2:
                return array.astype(np.float32)
        raise ValueError(
            "Could not identify a Perch embedding output. "
            f"Outputs: {[(name, np.asarray(value).shape) for name, value in named]}"
        )

    def encode(self, waveforms: torch.Tensor) -> np.ndarray:
        audio = self._prepare_audio(waveforms)
        outputs = self.session.run(None, {self.input_name: audio})
        return self._select_embedding(outputs, batch_size=audio.shape[0])
