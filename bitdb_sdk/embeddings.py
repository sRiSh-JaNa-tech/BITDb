"""Pluggable embedding function interfaces for BitDB SDK (decoupled from C++ core).

Includes hardware-accelerated AutoEmbeddingFunction with priority:
  1. NVIDIA CUDA (if available, preferred over iGPU)
  2. Intel OpenVINO GPU / iGPU (if available)
  3. CPU fallback
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence

import numpy as np


class EmbeddingFunction(Protocol):
    """Protocol compatible with ChromaDB-style embedding functions."""

    dimension: int

    def __call__(self, texts: Sequence[str]) -> List[List[float]]:
        ...


class HashEmbeddingFunction:
    """Deterministic lightweight bag-of-words hashed embedding function (zero ML deps)."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.backend = "hash_cpu"
        self.device_name = "cpu"

    def __call__(self, texts: Sequence[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for text in texts:
            vec = [0.0] * self.dimension
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            for tok in tokens:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                idx = val % self.dimension
                sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(x * x for x in vec))
            if norm > 1e-12:
                vec = [x / norm for x in vec]
            out.append(vec)
        return out


class SentenceTransformerEmbeddingFunction:
    """HuggingFace SentenceTransformer embedding adapter (CUDA / MPS / CPU)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        local_files_only: bool = False,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device=device, local_files_only=local_files_only)
        self._model.eval()
        for param in self._model.parameters():
            param.requires_grad = False
        self.dimension = int(self._model.get_sentence_embedding_dimension())
        self.backend = device
        self.device_name = device

    def __call__(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        arr = self._model.encode(list(texts), normalize_embeddings=True)
        return [row.astype(float).tolist() for row in arr]


def _default_model_dirs() -> tuple[Optional[Path], Optional[Path]]:
    repo_root = Path(__file__).resolve().parent.parent
    ov_dir = repo_root / "BitDB" / "models" / "openvino_minilm"
    st_dir = repo_root / "BitDB" / "models" / "local_minilm"
    ov_path = ov_dir if ov_dir.is_dir() else None
    st_path = st_dir if (st_dir.is_dir() and (st_dir / "config.json").is_file()) else None
    return ov_path, st_path


def _enumerate_openvino_gpus(core: Any) -> List[Dict[str, Any]]:
    gpu_ids: List[str] = []
    for dev in core.available_devices:
        if dev.startswith("GPU"):
            gpu_ids.append(dev)
    try:
        for sub in core.get_property("GPU", "AVAILABLE_DEVICES"):
            cand = f"GPU.{sub}"
            if cand not in gpu_ids:
                gpu_ids.append(cand)
    except Exception:
        pass
    if any("." in d for d in gpu_ids) and "GPU" in gpu_ids:
        gpu_ids.remove("GPU")
    if not gpu_ids and "GPU" in core.available_devices:
        gpu_ids.append("GPU")

    infos: List[Dict[str, Any]] = []
    for dev_id in gpu_ids:
        try:
            name = str(core.get_property(dev_id, "FULL_DEVICE_NAME"))
        except Exception:
            name = dev_id
        try:
            dev_type = str(core.get_property(dev_id, "DEVICE_TYPE")).upper()
        except Exception:
            dev_type = ""
        name_u = name.upper()
        is_discrete = ("DISCRETE" in dev_type) or ("DGPU" in name_u) or ("ARC" in name_u)
        is_integrated = ("INTEGRATED" in dev_type) or ("IGPU" in name_u) or (not is_discrete)
        infos.append(
            {
                "id": dev_id,
                "name": name,
                "is_discrete": is_discrete,
                "is_integrated": is_integrated,
            }
        )
    # Prefer discrete OpenVINO GPU over iGPU if multiple OpenVINO GPUs exist
    infos.sort(key=lambda d: (not d["is_discrete"], d["id"]))
    return infos


class OpenVINOEmbeddingFunction:
    """Intel OpenVINO GPU (iGPU / dGPU) or CPU embedding function with mean pooling + L2 norm."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "GPU",
        dimension: int = 384,
    ) -> None:
        from optimum.intel.openvino import OVModelForFeatureExtraction
        from transformers import AutoTokenizer

        ov_default, _ = _default_model_dirs()
        resolved = model_path or (str(ov_default) if ov_default else "sentence-transformers/all-MiniLM-L6-v2")
        local_only = Path(resolved).is_dir()

        self._tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=local_only)
        self._model = OVModelForFeatureExtraction.from_pretrained(
            resolved,
            export=not local_only,
            device=device,
        )
        self.dimension = int(getattr(self._model.config, "hidden_size", dimension))
        self.backend = f"openvino_{device.lower()}"
        self.device_name = device

    def __call__(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        inputs = self._tokenizer(list(texts), padding=True, truncation=True, max_length=512, return_tensors="np")
        outputs = self._model(**inputs)
        last_hidden = outputs.last_hidden_state
        mask = np.expand_dims(inputs["attention_mask"], -1).astype(np.float32)
        mean_emb = np.sum(last_hidden * mask, axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        norms = np.linalg.norm(mean_emb, ord=2, axis=1, keepdims=True)
        normalized = mean_emb / np.clip(norms, 1e-12, None)
        return normalized.astype(np.float32).tolist()


def _detect_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _detect_openvino_gpu() -> Optional[Dict[str, Any]]:
    try:
        import openvino as ov

        core = ov.Core()
        gpus = _enumerate_openvino_gpus(core)
        return gpus[0] if gpus else None
    except Exception:
        return None


class AutoEmbeddingFunction:
    """Hardware-aware embedding function with strict priority:

    1. NVIDIA CUDA (preferred over iGPU when present)
    2. Intel OpenVINO GPU / iGPU (used when CUDA is absent and iGPU/GPU is present)
    3. CPU fallback (when neither CUDA nor iGPU is available)

    Can be overridden via `device` arg or `BITDB_DEVICE` env var (`cuda`, `igpu`, `openvino`, `cpu`).
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        ov_model_path: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        ov_default, st_default = _default_model_dirs()
        self._st_model_name = model_name or (str(st_default) if st_default else "sentence-transformers/all-MiniLM-L6-v2")
        self._st_local_only = Path(self._st_model_name).is_dir()
        self._ov_model_path = ov_model_path or (str(ov_default) if ov_default else None)

        requested = (device or os.environ.get("BITDB_DEVICE", "")).strip().lower()
        self._impl = self._select_backend(requested)
        self.dimension = int(self._impl.dimension)
        self.backend = getattr(self._impl, "backend", "unknown")
        self.device_name = getattr(self._impl, "device_name", "unknown")

    def _init_cuda(self) -> Optional[EmbeddingFunction]:
        if not _detect_cuda_available():
            return None
        try:
            return SentenceTransformerEmbeddingFunction(
                self._st_model_name,
                device="cuda",
                local_files_only=self._st_local_only,
            )
        except Exception:
            return None

    def _init_igpu(self) -> Optional[EmbeddingFunction]:
        gpu_info = _detect_openvino_gpu()
        if gpu_info is None:
            return None
        try:
            fn = OpenVINOEmbeddingFunction(model_path=self._ov_model_path, device=gpu_info["id"])
            tier = "dgpu" if gpu_info["is_discrete"] else "igpu"
            fn.backend = f"openvino_{tier}"
            fn.device_name = f"{gpu_info['id']} ({gpu_info['name']})"
            return fn
        except Exception:
            return None

    def _init_cpu(self) -> EmbeddingFunction:
        try:
            return SentenceTransformerEmbeddingFunction(
                self._st_model_name,
                device="cpu",
                local_files_only=self._st_local_only,
            )
        except Exception:
            if self._ov_model_path:
                return OpenVINOEmbeddingFunction(model_path=self._ov_model_path, device="CPU")
            raise

    def _select_backend(self, requested: str) -> EmbeddingFunction:
        if requested in ("cuda", "nvidia"):
            return self._init_cuda() or self._init_igpu() or self._init_cpu()
        if requested in ("igpu", "openvino", "openvino_gpu", "gpu"):
            return self._init_igpu() or self._init_cuda() or self._init_cpu()
        if requested == "cpu":
            return self._init_cpu()

        # Default strict priority: CUDA -> iGPU (OpenVINO) -> CPU
        return self._init_cuda() or self._init_igpu() or self._init_cpu()

    def __call__(self, texts: Sequence[str]) -> List[List[float]]:
        return self._impl(texts)
