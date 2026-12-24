"""
Conformal Risk Control (CRC) producing mathematically nested 3-zone tumor masks
with finite-sample False Negative Rate control: E[FNR(C_lambda_hat(X))] <= alpha.

Reference: Angelopoulos et al. (2024), "Conformal Risk Control".
"""
from __future__ import annotations

import base64
import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

CALIBRATION_PARAMS_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "models", "calibration_params.json")
)


def load_calibration_params(path: str = CALIBRATION_PARAMS_PATH) -> Dict[str, Any]:
    """Load persisted CRC calibration parameters if available."""
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def save_calibration_params(params: Dict[str, Any], path: str = CALIBRATION_PARAMS_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)


def compute_sample_fnr(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """Per-sample False Negative Rate on tumor-positive slices."""
    gt = (np.asarray(true_mask) > 0.5).astype(np.uint8)
    pred = (np.asarray(pred_mask) > 0.5).astype(np.uint8)
    pos = int(gt.sum())
    if pos == 0:
        return 0.0
    fn = int(np.logical_and(gt == 1, pred == 0).sum())
    return float(fn / pos)


def calibrate_crc_lambda(
    prob_maps: Sequence[np.ndarray],
    true_masks: Sequence[np.ndarray],
    alpha: float = 0.10,
    num_grid: int = 200,
    only_positive: bool = True,
) -> Dict[str, Any]:
    """
    Exact finite-sample Conformal Risk Control calibration for FNR <= alpha.

    Set construction: C_lambda(x) = {pixel : p(x) >= 1 - lambda}
    Risk per calibration sample: L_i(lambda) = FNR(C_lambda(x_i), y_i)
    Non-increasing in lambda. Choose smallest lambda_hat such that:
        (n / (n + 1)) * R_hat_n(lambda) + 1 / (n + 1) <= alpha
    """
    if len(prob_maps) != len(true_masks) or len(prob_maps) == 0:
        raise ValueError("prob_maps and true_masks must be non-empty and equal length.")

    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for p, m in zip(prob_maps, true_masks):
        gt = (np.asarray(m) > 0.5).astype(np.uint8)
        if only_positive and int(gt.sum()) == 0:
            continue
        pairs.append((np.asarray(p, dtype=np.float32), gt))

    if not pairs:
        raise ValueError("No tumor-positive calibration samples found.")

    n = len(pairs)
    lambdas = np.linspace(0.0, 1.0, num_grid + 1)
    selected_lambda = 1.0
    selected_emp_fnr = 0.0
    selected_ucb_fnr = 1.0 / (n + 1)

    for lam in lambdas:
        tau = 1.0 - float(lam)
        fnrs = [compute_sample_fnr(p >= tau, gt) for p, gt in pairs]
        r_hat = float(np.mean(fnrs))
        # Finite-sample CRC upper risk bound (B=1 since FNR in [0, 1])
        crc_risk = (n / (n + 1.0)) * r_hat + (1.0 / (n + 1.0))
        if crc_risk <= alpha:
            selected_lambda = float(lam)
            selected_emp_fnr = r_hat
            selected_ucb_fnr = crc_risk
            break

    tau_outer = float(max(0.01, min(0.50, 1.0 - selected_lambda)))
    # If lambda_hat happens to be tiny (e.g., easy model), still compute exact tau
    tau_outer_exact = float(1.0 - selected_lambda)

    return {
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "lambda_hat": round(selected_lambda, 6),
        "tau_outer": round(tau_outer_exact, 6),
        "tau_mean": 0.50,
        "tau_core": 0.70,
        "calibration_n": n,
        "calibration_empirical_fnr": round(selected_emp_fnr, 6),
        "calibration_crc_bound": round(selected_ucb_fnr, 6),
        "clamped_tau_outer_preview": round(tau_outer, 6),
    }


def conformal_masks(
    prob_map: np.ndarray,
    alpha: float = 0.10,
    lambda_hat: Optional[float] = None,
    tau_core: float = 0.70,
    tau_mean: float = 0.50,
) -> Dict[str, Any]:
    """
    Produce strictly nested 3-zone masks:
        core_mask (Definite Core, Red) <= mean_mask (Expected Mean, Amber) <= outer_safety_mask (CRC Safety Margin, Emerald)

    Uses calibrated lambda_hat from `calibration_params.json` when available,
    so outer threshold = min(tau_mean, 1.0 - lambda_hat).
    NOTE: Lower probability threshold => LARGER safety mask => LOWER FNR!
    """
    p = np.asarray(prob_map, dtype=np.float64)
    p = np.clip(p, 0.0, 1.0)

    calibrated = False
    if lambda_hat is None:
        params = load_calibration_params()
        if "lambda_hat" in params and abs(float(params.get("alpha", alpha)) - alpha) < 1e-6:
            lambda_hat = float(params["lambda_hat"])
            calibrated = True
        else:
            # Conservative uncalibrated fallback: lower threshold as alpha gets smaller
            # (e.g., alpha=0.10 -> lambda=0.80 -> tau_outer=0.20; alpha=0.05 -> tau_outer=0.10)
            lambda_hat = float(np.clip(1.0 - 2.0 * alpha, 0.50, 0.95))
    else:
        calibrated = True

    tau_outer = float(np.clip(1.0 - lambda_hat, 0.0, tau_mean))

    core = (p >= tau_core).astype(np.uint8)
    mean = (p >= tau_mean).astype(np.uint8)
    outer = (p >= tau_outer).astype(np.uint8)

    # Guarantee strict nesting: core <= mean <= outer
    mean = np.logical_or(mean, core).astype(np.uint8)
    outer = np.logical_or(outer, mean).astype(np.uint8)

    # Estimate expected FNR from unmasked probability mass inside probability field
    total_mass = float(np.sum(p))
    if total_mass > 1e-8:
        missed_mass = float(np.sum(p * (1 - outer)))
        estimated_fnr = float(np.clip(missed_mass / total_mass, 0.0, 1.0))
    else:
        estimated_fnr = 0.0

    h, w = p.shape if p.ndim == 2 else (0, 0)
    return {
        "core_mask": core,
        "mean_mask": mean,
        "outer_safety_mask": outer,
        "alpha": float(alpha),
        "coverage": round(1.0 - float(alpha), 4),
        "lambda_hat": round(float(lambda_hat), 6),
        "calibrated": calibrated,
        "thresholds": {
            "core": round(float(tau_core), 4),
            "mean": round(float(tau_mean), 4),
            "outer": round(float(tau_outer), 4),
        },
        "zone_areas_px": {
            "core": int(core.sum()),
            "mean": int(mean.sum()),
            "outer": int(outer.sum()),
            "margin_band": int(np.logical_and(outer == 1, core == 0).sum()),
            "total_px": int(h * w),
        },
        "estimated_fnr": round(estimated_fnr, 6),
    }


def render_three_zone_overlay_png_b64(
    core_mask: np.ndarray,
    mean_mask: np.ndarray,
    outer_mask: np.ndarray,
    alpha_fill: float = 0.35,
) -> str:
    """
    Encode a transparent RGBA PNG showing the 3 nested CRC zones:
      - Outer safety margin (outer \\ mean): Emerald (#10B981)
      - Expected mean (mean \\ core):        Amber   (#F59E0B)
      - Definite core (core):                Red     (#EF4444)
    """
    h, w = outer_mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    band_outer = np.logical_and(outer_mask > 0, mean_mask == 0)
    band_mean = np.logical_and(mean_mask > 0, core_mask == 0)
    band_core = core_mask > 0

    fill_a = int(np.clip(alpha_fill * 255, 0, 255))
    # OpenCV uses BGRA
    rgba[band_outer] = [129, 185, 16, fill_a]    # Emerald #10B981
    rgba[band_mean] = [11, 158, 245, fill_a + 25] # Amber #F59E0B
    rgba[band_core] = [68, 68, 239, min(255, fill_a + 60)] # Red #EF4444

    # Crisp contours
    for mask, color in [
        (outer_mask, (129, 185, 16, 235)),
        (mean_mask, (11, 158, 245, 240)),
        (core_mask, (68, 68, 239, 255)),
    ]:
        contours, _ = cv2.findContours(
            (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(rgba, contours, -1, color, 2)

    ok, buf = cv2.imencode(".png", rgba)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")
