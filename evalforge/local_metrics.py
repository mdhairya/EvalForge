"""Optional offline Sentence Transformers adapters with conservative device policy."""

import logging
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

from evalforge.metrics import NLIProbabilities

logger = logging.getLogger(__name__)


def batch_for_memory(free_bytes: int | None) -> int:
    """Use smaller inference batches on CPU or when another process occupies CUDA."""
    if free_bytes is None:
        return 8
    return max(1, min(32, free_bytes // (256 * 1024**2)))


def _runtime(device: str):
    try:
        import torch
    except ImportError as error:
        raise ValueError(
            "install evalforge-local[local] to use neural metrics"
        ) from error
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this PyTorch build")
    return torch, device


def _model_path(path: Path) -> str:
    if not path.is_dir():
        raise ValueError(f"expected a local checkpoint directory: {path}")
    return str(path.resolve())


class _Inference:
    def __init__(self, device: str):
        self.torch, self.device = _runtime(device)

    def settings(self):
        if self.device == "cpu":
            return batch_for_memory(None), nullcontext()
        free_bytes, _ = self.torch.cuda.mem_get_info()
        return batch_for_memory(free_bytes), self.torch.autocast(
            device_type="cuda",
            dtype=self.torch.bfloat16,
            enabled=self.torch.cuda.is_bf16_supported(including_emulation=False),
        )


class LocalEmbedder:
    def __init__(self, directory: Path, device: str):
        self.runtime = _Inference(device)
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            _model_path(directory),
            device=self.runtime.device,
            local_files_only=True,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )
        logger.info("Loaded local embedding checkpoint on %s", self.runtime.device)

    def __call__(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        batch, precision = self.runtime.settings()
        with precision:
            vectors = self.model.encode(
                list(texts),
                batch_size=batch,
                show_progress_bar=False,
                convert_to_tensor=True,
            )
        return vectors.float().cpu().tolist()


class LocalEntailmentModel:
    def __init__(
        self,
        directory: Path,
        device: str,
        entailment_index: int,
        contradiction_index: int,
    ):
        if {entailment_index, contradiction_index} - {0, 1, 2}:
            raise ValueError("NLI class indices must be in the range 0 to 2")
        if entailment_index == contradiction_index:
            raise ValueError("NLI class indices must be distinct")
        self.runtime = _Inference(device)
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(
            _model_path(directory),
            device=self.runtime.device,
            local_files_only=True,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )
        self.entailment_index = entailment_index
        self.contradiction_index = contradiction_index
        logger.info("Loaded local NLI checkpoint on %s", self.runtime.device)

    def __call__(self, pairs: Sequence[tuple[str, str]]) -> Sequence[NLIProbabilities]:
        batch, precision = self.runtime.settings()
        with precision:
            probabilities = self.model.predict(
                list(pairs),
                batch_size=batch,
                activation_fn=self.runtime.torch.nn.Identity(),
                apply_softmax=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        if probabilities.ndim != 2 or probabilities.shape[1] != 3:
            raise ValueError("the NLI checkpoint must predict three classes")
        return [
            NLIProbabilities(
                float(row[self.entailment_index]), float(row[self.contradiction_index])
            )
            for row in probabilities
        ]
