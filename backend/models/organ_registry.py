"""Strict multi-organ registry: zero silent fallback across organs."""
from __future__ import annotations

import os
from typing import Any, Dict, List

import onnxruntime as ort

ORGAN_RESOLUTIONS: Dict[str, tuple[int, int]] = {
    "BRAIN": (256, 256),
    "LUNG": (512, 512),
    "LIVER": (256, 256),
    "PROSTATE": (320, 320),
}

ORGAN_DISPLAY_NAMES: Dict[str, str] = {
    "BRAIN": "Brain Tumor Segmentation (MRI)",
    "LUNG": "Lung Nodule Detection (CT)",
    "LIVER": "Liver Lesion Mapping (CT)",
    "PROSTATE": "Prostate Screening (MRI)",
}

# Candidate model filenames per organ in priority order.
# Never falls back across organs!
ORGAN_MODEL_FILES: Dict[str, List[str]] = {
    "BRAIN": ["brain_unet.onnx", "unet.onnx"],
    "LUNG": ["lung_unet.onnx", "unet_lung.onnx"],
    "LIVER": ["liver_unet.onnx", "unet_liver.onnx"],
    "PROSTATE": ["prostate_unet.onnx", "unet_prostate.onnx"],
}


class OrganNotFoundError(Exception):
    """Raised when an organ is unsupported or its dedicated ONNX weights are missing."""


class OrganRouter:
    """Strict ONNX session registry with zero cross-organ fallback."""

    def __init__(self, models_dir: str | None = None) -> None:
        self._models_dir = models_dir or os.path.abspath(os.path.dirname(__file__))
        self._sessions: Dict[str, ort.InferenceSession] = {}
        self._model_paths: Dict[str, str] = {}

    def _resolve_path(self, organ: str) -> str:
        organ_key = organ.upper().strip()
        if organ_key not in ORGAN_MODEL_FILES:
            raise OrganNotFoundError(
                f"Unsupported organ '{organ_key}'. Supported: {', '.join(ORGAN_MODEL_FILES)}."
            )
        for fname in ORGAN_MODEL_FILES[organ_key]:
            path = os.path.abspath(os.path.join(self._models_dir, fname))
            if os.path.exists(path):
                return path
        expected = ", ".join(ORGAN_MODEL_FILES[organ_key])
        raise OrganNotFoundError(
            f"Dedicated ONNX weights unavailable for organ '{organ_key}' "
            f"(expected one of: {expected}). Silent fallback to Brain weights is disabled."
        )

    def get_session(self, organ: str) -> ort.InferenceSession:
        organ_key = organ.upper().strip()
        path = self._resolve_path(organ_key)
        if organ_key not in self._sessions or self._model_paths.get(organ_key) != path:
            sess_options = ort.SessionOptions()
            # Keep thread count low and disable spinning so constrained containers
            # (e.g. Render Free Tier 0.1 vCPU / 512 MB RAM) do not thrash or OOM.
            intra_threads = int(os.environ.get("ORT_INTRA_OP_NUM_THREADS", "1"))
            inter_threads = int(os.environ.get("ORT_INTER_OP_NUM_THREADS", "1"))
            sess_options.intra_op_num_threads = max(1, intra_threads)
            sess_options.inter_op_num_threads = max(1, inter_threads)
            sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sess_options.enable_cpu_mem_arena = False
            sess_options.enable_mem_pattern = False
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            sess_options.add_session_config_entry("session.inter_op.allow_spinning", "0")

            providers = ["CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers():
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self._sessions[organ_key] = ort.InferenceSession(
                path, sess_options=sess_options, providers=providers
            )
            self._model_paths[organ_key] = path
        return self._sessions[organ_key]

    def get_model_path(self, organ: str) -> str:
        return self._resolve_path(organ)

    def get_display_name(self, organ: str) -> str:
        organ_key = organ.upper().strip()
        return ORGAN_DISPLAY_NAMES.get(organ_key, f"{organ_key} Tumor Detection")

    def get_registry_status(self) -> List[Dict[str, Any]]:
        statuses: List[Dict[str, Any]] = []
        for organ_key, candidates in ORGAN_MODEL_FILES.items():
            resolved = None
            for fname in candidates:
                candidate_path = os.path.abspath(os.path.join(self._models_dir, fname))
                if os.path.exists(candidate_path):
                    resolved = fname
                    break
            res_h, res_w = ORGAN_RESOLUTIONS[organ_key]
            statuses.append({
                "organ": organ_key,
                "display_name": ORGAN_DISPLAY_NAMES[organ_key],
                "available": resolved is not None,
                "model_file": resolved,
                "resolution": [res_h, res_w],
            })
        return statuses


organ_router = OrganRouter()
