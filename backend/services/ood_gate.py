"""
Out-of-Distribution (OOD) / Non-Scan Gate.

Checks decoded image pixel statistics rather than raw compressed bytes:
- Blank / constant-intensity image rejection
- Extreme saturation / chromaticity rejection (flags natural RGB photos vs medical grayscale/MRI)
- Low dynamic-range / corrupted buffer rejection
"""
from __future__ import annotations

from typing import Any, Dict

import cv2
import numpy as np


def check_ood(image_bytes: bytes | np.ndarray) -> Dict[str, Any]:
    """
    Analyze an image (encoded bytes or decoded ndarray) for obvious OOD/non-scan properties.
    Returns:
        {"is_ood": bool, "reason": str | None, "metrics": dict}
    """
    if isinstance(image_bytes, np.ndarray):
        img = image_bytes
    else:
        if not image_bytes:
            return {"is_ood": True, "reason": "Empty upload buffer", "metrics": {}}
        img = None
        if image_bytes.startswith((b"II*\x00", b"MM\x00*")):
            try:
                import io, tifffile
                raw = tifffile.imread(io.BytesIO(image_bytes))
                if raw.ndim == 3 and raw.shape[-1] == 3:
                    img = cv2.cvtColor(raw.astype(np.uint8) if raw.dtype == np.uint8 else np.clip(raw / (raw.max() + 1e-6) * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                else:
                    img = raw.astype(np.uint8) if raw.dtype == np.uint8 else np.clip(raw / (raw.max() + 1e-6) * 255, 0, 255).astype(np.uint8)
            except Exception:
                img = None
        if img is None:
            nparr = np.frombuffer(image_bytes, dtype=np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            # Could be a raw DICOM preamble without JPEG/PNG header — allow DICOM parser downstream
            if len(image_bytes) >= 132 and image_bytes[128:132] == b"DICM":
                return {
                    "is_ood": False,
                    "reason": None,
                    "metrics": {"source": "dicom_raw"},
                }
            return {
                "is_ood": True,
                "reason": "Corrupted or undecodable image bytes",
                "metrics": {},
            }

    if img.size == 0:
        return {"is_ood": True, "reason": "Empty image array", "metrics": {}}

    img_f = img.astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) if img.ndim == 3 else img_f
    pixel_std = float(np.std(gray))
    dynamic_range = float(np.max(gray) - np.min(gray))

    # Chromaticity + background check:
    # Real multimodal MRIs (e.g., pre/FLAIR/post) can have elevated channel spread,
    # so combine high chromaticity with low dark-air background fraction.
    color_diff = 0.0
    bg_fraction = float(np.mean(gray < 10.0))
    if img.ndim == 3 and img.shape[2] == 3:
        b, g, r = img_f[:, :, 0], img_f[:, :, 1], img_f[:, :, 2]
        color_diff = float(np.mean(np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / 3.0)

    metrics = {
        "pixel_std": round(pixel_std, 3),
        "dynamic_range": round(dynamic_range, 2),
        "mean_channel_spread": round(color_diff, 3),
        "dark_bg_fraction": round(bg_fraction, 3),
    }

    if pixel_std < 1.0 or dynamic_range < 5.0:
        return {
            "is_ood": True,
            "reason": "Blank or near-constant image (insufficient diagnostic signal).",
            "metrics": metrics,
        }

    # Extreme vivid color (>80 spread) OR moderate-high color with no dark scan background
    if color_diff > 80.0 or (color_diff > 35.0 and bg_fraction < 0.10):
        return {
            "is_ood": True,
            "reason": (
                f"High RGB chromaticity ({color_diff:.1f}) with bg_fraction={bg_fraction:.2f} "
                "suggests a non-radiology color photograph. Routed out of diagnostic inference."
            ),
            "metrics": metrics,
        }

    return {"is_ood": False, "reason": None, "metrics": metrics}


def is_ood(image_bytes: bytes | np.ndarray) -> bool:
    """Boolean wrapper preserved for backwards compatibility."""
    return bool(check_ood(image_bytes)["is_ood"])
