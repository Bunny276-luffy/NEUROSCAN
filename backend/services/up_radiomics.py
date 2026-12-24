"""
Uncertainty-Propagated Perturbation Radiomics (UP-Radiomics).
Pure NumPy/SciPy/OpenCV implementation — zero external pyradiomics dependency.

Computes first-order intensity and GLCM texture features across perturbed masks
(e.g., CRC core, mean, outer safety, morphological erosion/dilation, or MC sample masks),
reporting per-feature mean ± std, CV%, and automatically flagging/filtering
boundary-unstable features (CV > cv_threshold, default 10%).
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import cv2
import numpy as np


FEATURE_META: Dict[str, Dict[str, str]] = {
    "mean_intensity": {"label": "Mean Intensity", "unit": "norm", "high_desc": "Hyperintense lesion signal", "low_desc": "Hypointense tissue"},
    "std_intensity": {"label": "Intensity Std", "unit": "norm", "high_desc": "Heterogeneous signal spread", "low_desc": "Uniform signal"},
    "energy": {"label": "Energy", "unit": "a.u.", "high_desc": "Dense, bright tissue", "low_desc": "Sparse signal"},
    "entropy": {"label": "Entropy", "unit": "bits", "high_desc": "High heterogeneity — suspicious", "low_desc": "Homogeneous tissue"},
    "variance": {"label": "Variance", "unit": "a.u.", "high_desc": "Wide intensity variance", "low_desc": "Narrow intensity band"},
    "kurtosis": {"label": "Kurtosis", "unit": "—", "high_desc": "Heavy tails / outlier voxels", "low_desc": "Flat intensity distribution"},
    "glcm_contrast": {"label": "GLCM Contrast", "unit": "a.u.", "high_desc": "Sharp edges / aggressive margin", "low_desc": "Smooth transition"},
    "glcm_homogeneity": {"label": "GLCM Homogeneity", "unit": "—", "high_desc": "Uniform internal texture", "low_desc": "Irregular matrix"},
    "area": {"label": "ROI Area", "unit": "px", "high_desc": "Larger lesion footprint", "low_desc": "Smaller lesion footprint"},
}


def _extract_single_mask_features(image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    img = np.asarray(image, dtype=np.float64)
    if img.ndim == 3:
        img = np.mean(img, axis=-1)
    if img.max() > 1.0 + 1e-6:
        img = img / 255.0

    m = (np.asarray(mask) > 0).astype(np.uint8)
    if m.shape != img.shape and img.size > 0:
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

    area = float(m.sum())
    roi = img[m == 1] if area >= 4 else img.flatten()
    if roi.size == 0:
        return {k: 0.0 for k in FEATURE_META}

    mean_val = float(np.mean(roi))
    std_val = float(np.std(roi))
    var_val = float(np.var(roi))
    energy = float(np.mean(roi * roi))

    hist, _ = np.histogram(roi, bins=64, range=(0.0, 1.0))
    p = hist.astype(np.float64)
    p_sum = p.sum()
    if p_sum > 0:
        p = p[p > 0] / p_sum
        entropy = float(-np.sum(p * np.log2(p + 1e-12)))
    else:
        entropy = 0.0

    if std_val > 1e-8:
        kurtosis = float(np.mean(((roi - mean_val) / std_val) ** 4))
    else:
        kurtosis = 3.0

    # Lightweight 16-level horizontal GLCM over ROI
    G = 16
    q = np.clip((img * (G - 1)).astype(np.int32), 0, G - 1)
    if area >= 4:
        ys, xs = np.where(m == 1)
        valid = xs + 1 < img.shape[1]
        ys_v, xs_v = ys[valid], xs[valid]
        in_mask_next = m[ys_v, xs_v + 1] == 1
        ys_v, xs_v = ys_v[in_mask_next], xs_v[in_mask_next]
        if ys_v.size > 0:
            i_idx = q[ys_v, xs_v]
            j_idx = q[ys_v, xs_v + 1]
            glcm = np.zeros((G, G), dtype=np.float64)
            np.add.at(glcm, (i_idx, j_idx), 1.0)
            glcm_sym = glcm + glcm.T
            P = glcm_sym / (glcm_sym.sum() + 1e-12)
        else:
            P = np.eye(G, dtype=np.float64) / G
    else:
        P = np.eye(G, dtype=np.float64) / G

    idx = np.arange(G, dtype=np.float64)
    I, J = np.meshgrid(idx, idx, indexing="ij")
    contrast = float(np.sum(P * ((I - J) ** 2)))
    homogeneity = float(np.sum(P / (1.0 + (I - J) ** 2)))

    return {
        "mean_intensity": mean_val,
        "std_intensity": std_val,
        "energy": energy,
        "entropy": entropy,
        "variance": var_val,
        "kurtosis": kurtosis,
        "glcm_contrast": contrast,
        "glcm_homogeneity": homogeneity,
        "area": area,
    }


def generate_perturbed_masks(
    core_mask: np.ndarray,
    mean_mask: np.ndarray,
    outer_mask: np.ndarray,
) -> List[np.ndarray]:
    """
    Build a perturbation ensemble from the 3-zone CRC masks plus morphological
    erosion/dilation around the mean mask.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mean_u8 = (np.asarray(mean_mask) > 0).astype(np.uint8)
    eroded = cv2.erode(mean_u8, kernel, iterations=1)
    dilated = cv2.dilate(mean_u8, kernel, iterations=1)
    return [
        (np.asarray(core_mask) > 0).astype(np.uint8),
        eroded,
        mean_u8,
        dilated,
        (np.asarray(outer_mask) > 0).astype(np.uint8),
    ]


def up_radiomics(
    masks: Sequence[np.ndarray],
    image: np.ndarray,
    cv_threshold: float = 10.0,
) -> Dict[str, Any]:
    """
    Compute Uncertainty-Propagated Perturbation Radiomics across multiple masks.

    Returns dict compatible with existing unit tests AND UI/PDF report needs:
        {
          "features": {name: {mean, std, cv_percent, stable, status, label, unit, high_desc, low_desc}},
          "feature_list": [...],
          "retained_features": [...],
          "filtered_features": [...],
          "retention_percent": float,
          "cv_threshold": float,
          "num_perturbations": int,
        }
    """
    if not masks:
        raise ValueError("At least one mask is required for UP-Radiomics.")

    vals_per_mask = [_extract_single_mask_features(image, m) for m in masks]
    keys = list(vals_per_mask[0].keys())

    result: Dict[str, Dict[str, Any]] = {}
    feature_list: List[Dict[str, Any]] = []
    retained: List[str] = []
    filtered: List[str] = []

    for k in keys:
        arr = np.array([v[k] for v in vals_per_mask], dtype=np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        denom = abs(mean)
        if denom < 1e-12:
            cv = 0.0 if std < 1e-12 else 100.0
        else:
            cv = (std / denom) * 100.0
        stable = bool(cv <= cv_threshold)
        status = "Stable" if stable else "Filtered: Boundary-Unstable"
        meta = FEATURE_META.get(k, {"label": k, "unit": "", "high_desc": "", "low_desc": ""})

        entry = {
            "name": k,
            "label": meta["label"],
            "unit": meta["unit"],
            "mean": round(mean, 6),
            "std": round(std, 6),
            "value": round(mean, 4),
            "cv_percent": round(cv, 2),
            "stable": stable,
            "status": status,
            "color": "green" if (stable and cv <= 5.0) else ("amber" if stable else "red"),
            "high_desc": meta["high_desc"],
            "low_desc": meta["low_desc"],
        }
        result[k] = entry
        feature_list.append(entry)
        if stable:
            retained.append(k)
        else:
            filtered.append(k)

    retention_pct = (len(retained) / len(keys)) * 100.0 if keys else 0.0
    return {
        "features": result,
        "feature_list": feature_list,
        "retained_features": retained,
        "filtered_features": filtered,
        "retention_percent": round(retention_pct, 2),
        "cv_threshold": float(cv_threshold),
        "num_perturbations": len(masks),
    }
