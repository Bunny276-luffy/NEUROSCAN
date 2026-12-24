"""
Temporal Scan Comparison Router.
Accepts two scan uploads, validates magic bytes, routes strictly by organ,
runs independent inference on each, and computes progression metrics including VDT.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from models.inference import inference_model
from models.organ_registry import OrganNotFoundError
from services.upload_validator import validate_upload

router = APIRouter()


class HeatmapPoint(BaseModel):
    x: float
    y: float
    value: float


class ComparisonMetrics(BaseModel):
    probability_delta: float
    volume_delta_percent: float
    uncertainty_delta: float
    vdt_days: Optional[float]
    vdt_interpretation: Optional[str]
    severity: str  # "stable" | "moderate" | "critical"


class CompareResponse(BaseModel):
    status: str
    scan_a: Dict[str, Any]
    scan_b: Dict[str, Any]
    metrics: ComparisonMetrics


def _estimate_volume(result: Dict[str, Any]) -> float:
    """Prefer CRC expected mean mask pixel area; fall back to bounding boxes."""
    zone_areas = result.get("conformal", {}).get("zone_areas_px", {})
    if "mean" in zone_areas and "total_px" in zone_areas and zone_areas["total_px"] > 0:
        return float(zone_areas["mean"]) / float(zone_areas["total_px"])
    bounding_boxes = result.get("visualizations", {}).get("bounding_boxes", [])
    if not bounding_boxes:
        return 0.0
    return float(sum(box[2] * box[3] for box in bounding_boxes))


def _compute_vdt(
    volume_a: float,
    volume_b: float,
    date_a: Optional[str],
    date_b: Optional[str],
) -> tuple[Optional[float], Optional[str]]:
    if not date_a or not date_b:
        return None, None
    if volume_a <= 0 or volume_b <= 0 or volume_b <= volume_a:
        return None, None
    try:
        fmt = "%Y-%m-%d"
        t_a = datetime.strptime(date_a, fmt).replace(tzinfo=timezone.utc)
        t_b = datetime.strptime(date_b, fmt).replace(tzinfo=timezone.utc)
        T = (t_b - t_a).days
        if T <= 0:
            return None, None
        vdt = round(T * math.log(2) / math.log(volume_b / volume_a), 1)
        if vdt < 100:
            interp = f"Fast growth — VDT {vdt} days. Urgent clinical review recommended."
        elif vdt < 300:
            interp = f"Moderate growth — VDT {vdt} days. Close monitoring advised."
        elif vdt < 600:
            interp = f"Slow growth — VDT {vdt} days. Routine follow-up sufficient."
        else:
            interp = f"Very slow or indolent — VDT {vdt} days. Low immediate risk."
        return vdt, interp
    except ValueError:
        return None, None


def _severity_label(delta: float) -> str:
    abs_d = abs(delta)
    if abs_d < 5:
        return "stable"
    if abs_d < 20:
        return "moderate"
    return "critical"


@router.post("/compare", response_model=CompareResponse)
async def compare_scans(
    scan_a: UploadFile = File(..., description="Baseline scan"),
    scan_b: UploadFile = File(..., description="Follow-up scan"),
    timestamp_a: str = Form("", description="Baseline date YYYY-MM-DD (optional)"),
    timestamp_b: str = Form("", description="Follow-up date YYYY-MM-DD (optional)"),
    organ: str = Form("BRAIN", description="Target organ (strict routing)"),
) -> CompareResponse:
    bytes_a = await scan_a.read()
    bytes_b = await scan_b.read()

    if not bytes_a or not bytes_b:
        raise HTTPException(status_code=400, detail="Both scan files must be non-empty.")

    try:
        validate_upload(bytes_a, scan_a.filename or "scan_a.png")
        validate_upload(bytes_b, scan_b.filename or "scan_b.png")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        result_a = inference_model.analyze_scan(bytes_a, require_calibration=False, organ=organ)
        result_b = inference_model.analyze_scan(bytes_b, require_calibration=False, organ=organ)
    except OrganNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    prob_a = result_a["prediction"]["tumor_probability"]
    prob_b = result_b["prediction"]["tumor_probability"]
    unc_a = result_a["uncertainty"]["total"]
    unc_b = result_b["uncertainty"]["total"]
    vol_a = _estimate_volume(result_a)
    vol_b = _estimate_volume(result_b)

    probability_delta = round(prob_b - prob_a, 2)
    volume_delta_percent = round(((vol_b - vol_a) / vol_a) * 100, 2) if vol_a > 0 else 0.0
    uncertainty_delta = round(unc_b - unc_a, 2)

    vdt_days, vdt_interpretation = _compute_vdt(
        vol_a, vol_b, timestamp_a or None, timestamp_b or None
    )

    metrics = ComparisonMetrics(
        probability_delta=probability_delta,
        volume_delta_percent=volume_delta_percent,
        uncertainty_delta=uncertainty_delta,
        vdt_days=vdt_days,
        vdt_interpretation=vdt_interpretation,
        severity=_severity_label(probability_delta),
    )

    return CompareResponse(
        status="success",
        scan_a={
            "prediction": result_a["prediction"],
            "uncertainty": result_a["uncertainty"],
            "heatmap_data": result_a["visualizations"]["heatmap_data"],
            "bounding_boxes": result_a["visualizations"]["bounding_boxes"],
            "overlay_png_base64": result_a["conformal"]["overlay_png_base64"],
            "base_image_png": result_a["visualizations"]["base_image_png"],
            "estimated_volume": round(vol_a, 5),
        },
        scan_b={
            "prediction": result_b["prediction"],
            "uncertainty": result_b["uncertainty"],
            "heatmap_data": result_b["visualizations"]["heatmap_data"],
            "bounding_boxes": result_b["visualizations"]["bounding_boxes"],
            "overlay_png_base64": result_b["visualizations"]["overlay_png_base64"],
            "base_image_png": result_b["visualizations"]["base_image_png"],
            "estimated_volume": round(vol_b, 5),
        },
        metrics=metrics,
    )
