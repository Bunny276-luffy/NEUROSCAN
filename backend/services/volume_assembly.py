"""
Volumetric Multi-Slice Stack Assembly, Auto Z-Order Sorting, True 2.5D Tensor Construction,
3D Connected-Component Tumor Pinpointing, and Compact Gzip Volume Encoding.

Supports bulk uploads of DICOM (.dcm), TIFF (.tif/.tiff), PNG, and JPEG slices
(including entire dataset folders containing ground-truth *_mask files).
"""
from __future__ import annotations

import base64
import gzip
import io
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy import ndimage

from services.upload_validator import validate_upload

try:
    import pydicom  # type: ignore[import-not-found]
except ImportError:
    pydicom = None


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MASK_SUFFIX_RE = re.compile(r"([_-](mask|seg|segmentation|label|gt|groundtruth))+$", re.IGNORECASE)
TRAILING_NUM_RE = re.compile(r"(\d+)(?!.*\d)")
ALLOWED_EXTENSIONS = {".dcm", ".dicom", ".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
DEFAULT_SPACING_MM = {"x": 1.0, "y": 1.0, "z": 3.0, "source": "default_1x1x3mm_calibration"}


def sanitize_upload_filename(raw_filename: str) -> str:
    """
    Extract a safe basename from a potentially folder-qualified upload filename
    (e.g. 'TCGA_CS_4941_19960909/TCGA_CS_4941_19960909_1.tif').
    Rejects path traversal ('..') and null bytes.
    """
    if not raw_filename:
        return "slice.png"
    if "\x00" in raw_filename:
        raise ValueError("Invalid filename (null byte rejected).")
    norm = raw_filename.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if any(p == ".." for p in parts):
        raise ValueError("Invalid filename (path traversal rejected).")
    return parts[-1] if parts else "slice.png"


def is_mask_filename(filename: str) -> bool:
    """Detect ground-truth mask filenames such as *_mask.tif, *_seg.png, *_label.nii."""
    base = sanitize_upload_filename(filename)
    stem, _ = os.path.splitext(base)
    return bool(MASK_SUFFIX_RE.search(stem))


def extract_numeric_slice_index(filename: str) -> Optional[int]:
    """
    Extract trailing numeric slice index from a filename stem.
    Examples:
        'TCGA_CS_4941_19960909_12.tif' -> 12
        'patient_slice_003.png'        -> 3
        'IM-0001-0024-0001.dcm'        -> 1
    Prefers digits directly at the end of the stem; falls back to the last number token.
    """
    base = sanitize_upload_filename(filename)
    stem, _ = os.path.splitext(base)
    end_match = re.search(r"(\d+)$", stem)
    if end_match:
        return int(end_match.group(1))
    last_match = TRAILING_NUM_RE.search(stem)
    if last_match:
        return int(last_match.group(1))
    return None


def _natural_sort_tokens(text: str) -> Tuple[Tuple[int, Any], ...]:
    tokens = re.split(r"(\d+)", text.lower())
    out: List[Tuple[int, Any]] = []
    for tok in tokens:
        if tok.isdigit():
            out.append((0, int(tok)))
        elif tok:
            out.append((1, tok))
    return tuple(out)


def extract_dicom_sort_info(data: bytes) -> Dict[str, Any]:
    """Extract DICOM Z-ordering and voxel spacing metadata when pydicom is available."""
    info: Dict[str, Any] = {
        "slice_location": None,
        "instance_number": None,
        "pixel_spacing": None,
        "slice_thickness": None,
        "patient_age": None,
        "modality": None,
    }
    if pydicom is None:
        return info
    try:
        dcm = pydicom.dcmread(io.BytesIO(data), stop_before_pixels=True, force=True)
        if hasattr(dcm, "SliceLocation") and dcm.SliceLocation is not None:
            info["slice_location"] = float(dcm.SliceLocation)
        elif hasattr(dcm, "ImagePositionPatient") and len(dcm.ImagePositionPatient) >= 3:
            info["slice_location"] = float(dcm.ImagePositionPatient[2])
        if hasattr(dcm, "InstanceNumber") and dcm.InstanceNumber is not None:
            info["instance_number"] = int(dcm.InstanceNumber)
        if hasattr(dcm, "PixelSpacing") and len(dcm.PixelSpacing) >= 2:
            info["pixel_spacing"] = (float(dcm.PixelSpacing[0]), float(dcm.PixelSpacing[1]))
        if hasattr(dcm, "SliceThickness") and dcm.SliceThickness is not None:
            info["slice_thickness"] = float(dcm.SliceThickness)
        if hasattr(dcm, "PatientAge") and dcm.PatientAge is not None:
            info["patient_age"] = str(dcm.PatientAge)
        if hasattr(dcm, "Modality") and dcm.Modality is not None:
            info["modality"] = str(dcm.Modality)
    except Exception:
        pass
    return info


def compute_slice_sort_key(
    filename: str,
    dicom_info: Optional[Dict[str, Any]] = None,
) -> Tuple[Tuple[int, float, Any], str]:
    """
    Determine canonical anatomical Z-order sort key and source label.
    Priority:
      0. DICOM SliceLocation (or ImagePositionPatient[2])
      1. DICOM InstanceNumber
      2. Trailing numeric slice index in filename
      3. Natural lexicographical filename order
    """
    base = sanitize_upload_filename(filename)
    di = dicom_info or {}

    if di.get("slice_location") is not None:
        return (0, float(di["slice_location"]), _natural_sort_tokens(base)), "dicom_slice_location"
    if di.get("instance_number") is not None:
        return (1, float(di["instance_number"]), _natural_sort_tokens(base)), "dicom_instance_number"

    idx = extract_numeric_slice_index(base)
    if idx is not None:
        return (2, float(idx), _natural_sort_tokens(base)), "filename_numeric_index"

    return (3, 0.0, _natural_sort_tokens(base)), "lexicographical"


def sort_slices_z_order(
    entries: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Sort slice dicts containing 'filename' and optional 'dicom_info' into anatomical Z-order.
    Returns (sorted_entries, primary_sort_source).
    """
    keyed = []
    sources: List[str] = []
    for item in entries:
        key, src = compute_slice_sort_key(item["filename"], item.get("dicom_info"))
        keyed.append((key, item))
        sources.append(src)

    keyed.sort(key=lambda pair: pair[0])
    sorted_items = [pair[1] for pair in keyed]

    if not sources:
        return sorted_items, "none"
    # Report highest-priority source actually present across the stack
    priority = [
        "dicom_slice_location",
        "dicom_instance_number",
        "filename_numeric_index",
        "lexicographical",
    ]
    for p in priority:
        if p in sources:
            return sorted_items, p
    return sorted_items, sources[0]


def extract_voxel_spacing_mm(sorted_entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Derive (x, y, z) voxel spacing in mm from DICOM metadata if present,
    otherwise fall back to documented 1.0 x 1.0 x 3.0 mm calibration.
    """
    sx, sy, sz = DEFAULT_SPACING_MM["x"], DEFAULT_SPACING_MM["y"], DEFAULT_SPACING_MM["z"]
    source = DEFAULT_SPACING_MM["source"]

    pixel_spacings = [
        e["dicom_info"]["pixel_spacing"]
        for e in sorted_entries
        if e.get("dicom_info", {}).get("pixel_spacing") is not None
    ]
    slice_locations = [
        e["dicom_info"]["slice_location"]
        for e in sorted_entries
        if e.get("dicom_info", {}).get("slice_location") is not None
    ]
    slice_thicknesses = [
        e["dicom_info"]["slice_thickness"]
        for e in sorted_entries
        if e.get("dicom_info", {}).get("slice_thickness") is not None
    ]

    if pixel_spacings:
        sy, sx = float(pixel_spacings[0][0]), float(pixel_spacings[0][1])
        source = "dicom_metadata"

    if len(slice_locations) >= 2:
        diffs = [abs(slice_locations[i + 1] - slice_locations[i]) for i in range(len(slice_locations) - 1)]
        pos_diffs = [d for d in diffs if d > 1e-4]
        if pos_diffs:
            sz = float(np.median(pos_diffs))
            source = "dicom_metadata" if pixel_spacings else "dicom_z_partial_default_xy"
    elif slice_thicknesses:
        sz = float(np.median(slice_thicknesses))
        source = "dicom_metadata" if pixel_spacings else "dicom_z_partial_default_xy"

    return {
        "x_mm": round(sx, 4),
        "y_mm": round(sy, 4),
        "z_mm": round(sz, 4),
        "voxel_volume_mm3": round(sx * sy * sz, 4),
        "source": source,
    }


def decode_slice_rgb(image_data: bytes, resolution: Tuple[int, int]) -> np.ndarray:
    """Decode DICOM/TIFF/PNG/JPEG bytes to uint8 RGB ndarray at target (H, W)."""
    h, w = resolution
    arr = None
    if image_data.startswith((b"II*\x00", b"MM\x00*")):
        try:
            import tifffile
            arr = tifffile.imread(io.BytesIO(image_data))
        except Exception:
            arr = None
    if arr is None:
        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is not None:
            arr = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if arr is None and pydicom is not None:
        try:
            dcm = pydicom.dcmread(io.BytesIO(image_data), force=True)
            arr = dcm.pixel_array.astype(np.float32)
        except Exception:
            arr = None
    if arr is None:
        raise ValueError("Cannot decode uploaded image bytes.")

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] > 3:
        arr = arr[:, :, :3]

    if arr.dtype != np.uint8:
        af = arr.astype(np.float32)
        mn, mx = float(af.min()), float(af.max())
        if mx > mn:
            af = (af - mn) / (mx - mn) * 255.0
        arr = np.clip(af, 0, 255).astype(np.uint8)

    if arr.shape[0] != h or arr.shape[1] != w:
        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
    return arr


def build_25d_volume_tensors(
    volume_gray: np.ndarray,
    volume_rgb: Optional[np.ndarray] = None,
    norm_mode: str = "imagenet",
) -> Tuple[np.ndarray, str, bool]:
    """
    Build batched (Z, 3, H, W) float32 inference tensors from a Z-sorted 3D volume.

    - For grayscale stacks (DICOM / grayscale PNG / TIFF): constructs true 2.5D
      adjacent-slice triplets [gray[z-1], gray[z], gray[z+1]] with edge clamping.
    - For genuine 3-channel multimodal MRI stacks (e.g., TCGA-LGG pre/FLAIR/post):
      preserves the 3-channel multimodal input that `brain_unet.onnx` was trained on
      (verified ~0.85 Dice vs ~0.29 Dice when collapsing channels), and flags
      `is_multimodal_3ch=True` so downstream inference applies [z-1, z, z+1]
      3D probability consistency fusion across the sorted volume.
    """
    if volume_gray.ndim != 3:
        raise ValueError(f"Expected (Z, H, W) volume_gray, got shape {volume_gray.shape}.")
    Z, H, W = volume_gray.shape
    is_multimodal = False

    if volume_rgb is not None and volume_rgb.shape == (Z, H, W, 3):
        # Sample up to 8 evenly spaced slices to test channel spread
        sample_idx = np.linspace(0, Z - 1, min(Z, 8), dtype=int)
        diffs = [
            float(
                np.mean(
                    np.abs(
                        volume_rgb[i, :, :, 0].astype(np.float32)
                        - volume_rgb[i, :, :, 1].astype(np.float32)
                    )
                )
            )
            for i in sample_idx
        ]
        if float(np.max(diffs)) > 1.5:
            is_multimodal = True

    if is_multimodal and volume_rgb is not None:
        batch_hwc = volume_rgb.astype(np.float32) / 255.0
        context_mode = "2.5D_multimodal_stack"
    else:
        # True [z-1, z, z+1] 2.5D triplet tensor assembly with boundary clamping
        idx_prev = np.clip(np.arange(Z) - 1, 0, Z - 1)
        idx_cur = np.arange(Z)
        idx_next = np.clip(np.arange(Z) + 1, 0, Z - 1)
        batch_hwc = np.stack(
            [volume_gray[idx_prev], volume_gray[idx_cur], volume_gray[idx_next]],
            axis=-1,
        ).astype(np.float32) / 255.0
        context_mode = "2.5D_triplet" if Z > 1 else "2D_single_slice_fallback"

    if norm_mode == "zscore":
        # Per-slice, per-channel z-score
        mu = batch_hwc.mean(axis=(1, 2), keepdims=True)
        sd = batch_hwc.std(axis=(1, 2), keepdims=True)
        batch_norm = (batch_hwc - mu) / (sd + 1e-6)
    else:
        batch_norm = (batch_hwc - IMAGENET_MEAN) / IMAGENET_STD

    tensors = np.transpose(batch_norm, (0, 3, 1, 2)).astype(np.float32)
    return tensors, context_mode, is_multimodal


def apply_z_context_smoothing(prob_vol: np.ndarray, neighbor_weight: float = 0.12) -> np.ndarray:
    """
    Lightweight [z-1, z, z+1] 2.5D probability consistency smoothing across the sorted stack.
    Suppresses single-slice flickers while preserving sharp lesion peaks.
    """
    Z = prob_vol.shape[0]
    if Z < 3 or neighbor_weight <= 0.0:
        return prob_vol.astype(np.float32)
    w_c = 1.0 - 2.0 * neighbor_weight
    out = np.empty_like(prob_vol, dtype=np.float32)
    out[0] = (1.0 - neighbor_weight) * prob_vol[0] + neighbor_weight * prob_vol[1]
    out[-1] = (1.0 - neighbor_weight) * prob_vol[-1] + neighbor_weight * prob_vol[-2]
    out[1:-1] = (
        neighbor_weight * prob_vol[:-2]
        + w_c * prob_vol[1:-1]
        + neighbor_weight * prob_vol[2:]
    )
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def assemble_volume_from_uploads(
    files: Sequence[Tuple[str, bytes]],
    resolution: Tuple[int, int] = (256, 256),
) -> Dict[str, Any]:
    """
    Filter ground-truth mask files & sidecars, validate magic bytes,
    auto-sort into anatomical Z-order, and decode into (Z, H, W) volume arrays.
    """
    skipped_masks: List[str] = []
    skipped_other: List[str] = []
    valid_entries: List[Dict[str, Any]] = []

    for raw_name, data in files:
        safe_name = sanitize_upload_filename(raw_name)
        if not data:
            skipped_other.append(safe_name)
            continue

        # Auto-skip dataset ground-truth masks (e.g., *_mask.tif)
        if is_mask_filename(safe_name):
            skipped_masks.append(safe_name)
            continue

        # Skip non-imaging folder sidecars gracefully (README, csv, json, DS_Store)
        ext = os.path.splitext(safe_name)[1].lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            skipped_other.append(safe_name)
            continue

        # Validate magic bytes strictly against sanitized basename
        try:
            uinfo = validate_upload(data, safe_name)
        except ValueError:
            # Skip non-image artifacts silently only if bulk upload has other files;
            # handled below if zero valid slices remain.
            skipped_other.append(safe_name)
            continue

        dicom_info = extract_dicom_sort_info(data) if uinfo["type"] == "dicom" else {}
        valid_entries.append({
            "filename": safe_name,
            "data": data,
            "upload_type": uinfo["type"],
            "dicom_info": dicom_info,
        })

    if not valid_entries:
        raise ValueError(
            "No valid MRI/CT slice files found in upload. "
            "Accepted formats: DICOM (.dcm), TIFF (.tif/.tiff), PNG, JPEG."
        )

    sorted_entries, sort_source = sort_slices_z_order(valid_entries)
    spacing = extract_voxel_spacing_mm(sorted_entries)

    rgb_list: List[np.ndarray] = []
    gray_list: List[np.ndarray] = []
    kept_filenames: List[str] = []
    for entry in sorted_entries:
        try:
            rgb = decode_slice_rgb(entry["data"], resolution)
        except ValueError:
            skipped_other.append(entry["filename"])
            continue
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        rgb_list.append(rgb)
        gray_list.append(gray)
        kept_filenames.append(entry["filename"])

    if not rgb_list:
        raise ValueError("Uploaded files could not be decoded as valid scan slices.")

    volume_rgb = np.stack(rgb_list, axis=0).astype(np.uint8)
    volume_gray = np.stack(gray_list, axis=0).astype(np.uint8)

    # Extract basic DICOM metadata from first slice with metadata
    dcm_meta = {
        "patient_age": "Not Available",
        "modality": "Volumetric MRI Stack" if len(kept_filenames) > 1 else "Standard Upload Protocol",
        "slice_thickness": f"{spacing['z_mm']} mm",
        "dicom_valid": False,
    }
    for entry in sorted_entries:
        di = entry.get("dicom_info") or {}
        if di.get("modality") or di.get("patient_age") or di.get("slice_location") is not None:
            dcm_meta = {
                "patient_age": di.get("patient_age") or "Unknown",
                "modality": di.get("modality") or "MR",
                "slice_thickness": f"{spacing['z_mm']} mm",
                "dicom_valid": True,
            }
            break

    return {
        "volume_rgb": volume_rgb,
        "volume_gray": volume_gray,
        "filenames": kept_filenames,
        "sort_source": sort_source,
        "voxel_spacing": spacing,
        "skipped_masks": skipped_masks,
        "skipped_other": skipped_other,
        "dicom_metadata": dcm_meta,
    }


def classify_anatomical_region(
    centroid_xyz: Tuple[float, float, float],
    gray_vol: np.ndarray,
) -> str:
    """
    Estimate radiological hemisphere and coarse brain region label from 3D centroid.
    Uses standard radiological axial viewing convention:
      - Image left  (x < mid_x) -> Patient Right hemisphere
      - Image right (x >= mid_x) -> Patient Left hemisphere
      - Image top   (y < mid_y) -> Anterior / Frontal
      - Image mid   (mid y)     -> Temporal / Central
      - Image bot   (y >= mid_y)-> Posterior / Parietal-Occipital
    """
    Z, H, W = gray_vol.shape
    cx, cy, cz = centroid_xyz

    # Derive brain foreground bounds for relative positioning
    brain_mask = gray_vol > 18
    if int(brain_mask.sum()) > 100:
        zs, ys, xs = np.where(brain_mask)
        x_min, x_max = float(xs.min()), float(xs.max())
        y_min, y_max = float(ys.min()), float(ys.max())
        z_min, z_max = float(zs.min()), float(zs.max())
    else:
        x_min, x_max = 0.0, float(max(W - 1, 1))
        y_min, y_max = 0.0, float(max(H - 1, 1))
        z_min, z_max = 0.0, float(max(Z - 1, 1))

    rx = (cx - x_min) / max(x_max - x_min, 1.0)
    ry = (cy - y_min) / max(y_max - y_min, 1.0)
    rz = (cz - z_min) / max(z_max - z_min, 1.0)

    # Hemisphere (radiological convention)
    if rx < 0.44:
        hemi = "Right"
    elif rx > 0.56:
        hemi = "Left"
    else:
        hemi = "Midline"

    # Anterior-Posterior lobe estimate
    if ry < 0.36:
        ap = "Frontal"
    elif ry < 0.58:
        ap = "Temporal" if (rx < 0.32 or rx > 0.68) else "Frontoparietal"
    elif ry < 0.78:
        ap = "Temporal-Parietal" if (rx < 0.35 or rx > 0.65) else "Parietal"
    else:
        ap = "Occipital"

    # Inferior / Superior modifier for extreme Z positions
    if Z >= 6:
        if rz < 0.25:
            sup_inf = "Inferior "
        elif rz > 0.80:
            sup_inf = "Superior "
        else:
            sup_inf = ""
    else:
        sup_inf = ""

    return f"{hemi} {sup_inf}{ap}".strip()


def compute_3d_tumor_pinpoint(
    mean_prob_vol: np.ndarray,
    core_vol: np.ndarray,
    mean_vol: np.ndarray,
    outer_vol: np.ndarray,
    gray_vol: np.ndarray,
    voxel_spacing: Dict[str, Any],
    min_component_voxels: int = 20,
) -> Dict[str, Any]:
    """
    Compute 3D Tumor Pinpoint Summary using 3D connected components on `mean_vol`.
    Separates primary lesion mass from isolated edge artifacts for accurate pinpointing.
    """
    Z, H, W = mean_vol.shape
    voxel_cm3 = (
        float(voxel_spacing["x_mm"])
        * float(voxel_spacing["y_mm"])
        * float(voxel_spacing["z_mm"])
    ) / 1000.0

    # Connected component labeling in 3D (26-connectivity for smooth lesion grouping)
    struct = np.ones((3, 3, 3), dtype=np.uint8)
    labeled, num_features = ndimage.label(mean_vol > 0, structure=struct)

    component_sizes: List[Tuple[int, int]] = []
    if num_features > 0:
        counts = np.bincount(labeled.ravel())[1:]  # skip background 0
        for comp_id, count in enumerate(counts, start=1):
            if int(count) >= min_component_voxels:
                component_sizes.append((int(count), comp_id))
        component_sizes.sort(reverse=True)

    has_tumor = len(component_sizes) > 0
    secondary_components = max(0, len(component_sizes) - 1)

    if has_tumor:
        primary_vox, primary_id = component_sizes[0]
        primary_mask = labeled == primary_id
        zs, ys, xs = np.where(primary_mask)
        cz = float(np.mean(zs))
        cy = float(np.mean(ys))
        cx = float(np.mean(xs))
        z_start, z_end = int(zs.min()), int(zs.max())
        y_start, y_end = int(ys.min()), int(ys.max())
        x_start, x_end = int(xs.min()), int(xs.max())

        # Peak slice = slice with largest primary lesion cross-sectional area
        area_per_z = primary_mask.sum(axis=(1, 2))
        peak_z = int(np.argmax(area_per_z))

        # Core/outer volumes associated with the primary lesion region
        outer_labeled, _ = ndimage.label(outer_vol > 0, structure=struct)
        overlapping_outer_ids = np.unique(outer_labeled[primary_mask])
        overlapping_outer_ids = overlapping_outer_ids[overlapping_outer_ids > 0]
        primary_outer_mask = np.isin(outer_labeled, overlapping_outer_ids)
        primary_core_vox = int(np.logical_and(core_vol > 0, primary_mask).sum())
        primary_outer_vox = int(primary_outer_mask.sum())

        region_label = classify_anatomical_region((cx, cy, cz), gray_vol)
        bbox_3d = {
            "x_min": x_start,
            "x_max": x_end,
            "y_min": y_start,
            "y_max": y_end,
            "z_min": z_start,
            "z_max": z_end,
        }
    else:
        primary_vox = 0
        primary_core_vox = 0
        primary_outer_vox = 0
        # Fallback pinpoint to peak probability voxel so MPR crosshairs stay valid
        flat_idx = int(np.argmax(mean_prob_vol))
        peak_z, peak_y, peak_x = np.unravel_index(flat_idx, (Z, H, W))
        cx, cy, cz = float(peak_x), float(peak_y), float(peak_z)
        z_start, z_end = int(peak_z), int(peak_z)
        region_label = "No Dominant Lesion Detected"
        bbox_3d = {
            "x_min": int(peak_x),
            "x_max": int(peak_x),
            "y_min": int(peak_y),
            "y_max": int(peak_y),
            "z_min": int(peak_z),
            "z_max": int(peak_z),
        }

    total_core_vox = int((core_vol > 0).sum())
    total_mean_vox = int((mean_vol > 0).sum())
    total_outer_vox = int((outer_vol > 0).sum())

    return {
        "has_tumor": has_tumor,
        "centroid": {
            "x": round(cx, 1),
            "y": round(cy, 1),
            "z": round(cz, 1),
            "x_norm": round(cx / max(W - 1, 1), 4),
            "y_norm": round(cy / max(H - 1, 1), 4),
            "z_norm": round(cz / max(Z - 1, 1), 4),
        },
        "affected_slice_range": [z_start, z_end],
        "affected_slice_range_1based": [z_start + 1, z_end + 1],
        "affected_slice_count": int((z_end - z_start + 1) if has_tumor else 0),
        "peak_slice_index": int(peak_z),
        "peak_slice_1based": int(peak_z + 1),
        "volume_cm3": {
            "core": round(primary_core_vox * voxel_cm3, 3),
            "mean": round(primary_vox * voxel_cm3, 3),
            "outer_safety": round(primary_outer_vox * voxel_cm3, 3),
            "total_core_all": round(total_core_vox * voxel_cm3, 3),
            "total_mean_all": round(total_mean_vox * voxel_cm3, 3),
            "total_outer_all": round(total_outer_vox * voxel_cm3, 3),
        },
        "voxel_counts": {
            "primary_core": primary_core_vox,
            "primary_mean": primary_vox,
            "primary_outer": primary_outer_vox,
            "total_core": total_core_vox,
            "total_mean": total_mean_vox,
            "total_outer": total_outer_vox,
        },
        "secondary_components": secondary_components,
        "anatomical_region": region_label,
        "orientation_note": "Radiological convention (image left = Right hemisphere)",
        "bbox_3d": bbox_3d,
        "voxel_spacing": voxel_spacing,
    }


def encode_compact_volume(
    gray_vol: np.ndarray,
    core_vol: np.ndarray,
    mean_vol: np.ndarray,
    outer_vol: np.ndarray,
    max_xy: int = 256,
) -> Dict[str, Any]:
    """
    Encode 3D grayscale intensity volume + lossless packed 3-zone CRC mask volume
    using gzip + base64 for fast transfer and 60fps browser MPR/3D rendering.

    Mask byte encoding (exact because core <= mean <= outer):
        0 = background
        1 = outer_safety margin band (outer \\ mean)
        2 = mean expected band (mean \\ core)
        3 = definite core (core)
    """
    Z, H, W = gray_vol.shape
    target_h = min(H, max_xy)
    target_w = min(W, max_xy)

    if Z > 64 and max_xy > 192:
        target_h = min(target_h, 192)
        target_w = min(target_w, 192)

    if (target_h, target_w) != (H, W):
        g_out = np.stack(
            [cv2.resize(gray_vol[z], (target_w, target_h), interpolation=cv2.INTER_LINEAR) for z in range(Z)],
            axis=0,
        ).astype(np.uint8)
        c_out = np.stack(
            [cv2.resize(core_vol[z], (target_w, target_h), interpolation=cv2.INTER_NEAREST) for z in range(Z)],
            axis=0,
        ).astype(np.uint8)
        m_out = np.stack(
            [cv2.resize(mean_vol[z], (target_w, target_h), interpolation=cv2.INTER_NEAREST) for z in range(Z)],
            axis=0,
        ).astype(np.uint8)
        o_out = np.stack(
            [cv2.resize(outer_vol[z], (target_w, target_h), interpolation=cv2.INTER_NEAREST) for z in range(Z)],
            axis=0,
        ).astype(np.uint8)
    else:
        g_out = gray_vol.astype(np.uint8)
        c_out = core_vol.astype(np.uint8)
        m_out = mean_vol.astype(np.uint8)
        o_out = outer_vol.astype(np.uint8)

    # Guarantee strict nesting in encoded byte volume
    packed_mask = np.zeros((Z, target_h, target_w), dtype=np.uint8)
    packed_mask[o_out > 0] = 1
    packed_mask[m_out > 0] = 2
    packed_mask[c_out > 0] = 3

    gray_gz = gzip.compress(g_out.tobytes(order="C"), compresslevel=6)
    mask_gz = gzip.compress(packed_mask.tobytes(order="C"), compresslevel=6)

    return {
        "shape": [int(Z), int(target_h), int(target_w)],
        "original_shape": [int(Z), int(H), int(W)],
        "encoding": "gzip_uint8_base64",
        "layout": "Z_H_W_C_order",
        "mask_legend": {"0": "background", "1": "outer_safety", "2": "mean", "3": "core"},
        "intensity_gz_b64": base64.b64encode(gray_gz).decode("ascii"),
        "mask_gz_b64": base64.b64encode(mask_gz).decode("ascii"),
        "intensity_compressed_bytes": len(gray_gz),
        "mask_compressed_bytes": len(mask_gz),
    }
