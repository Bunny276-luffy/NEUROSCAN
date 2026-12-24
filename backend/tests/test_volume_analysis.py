"""
Tests for Bulk Multi-Slice Volumetric Stack Assembly, Auto Z-Order Sorting,
True [z-1, z, z+1] 2.5D Inference, 3D Tumor Pinpointing, and POST /api/v1/analyze-volume.
"""
from __future__ import annotations

import base64
import gzip
import os

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from services.volume_assembly import (
    apply_z_context_smoothing,
    assemble_volume_from_uploads,
    build_25d_volume_tensors,
    classify_anatomical_region,
    compute_3d_tumor_pinpoint,
    encode_compact_volume,
    extract_numeric_slice_index,
    is_mask_filename,
    sanitize_upload_filename,
    sort_slices_z_order,
)


def _make_mri_png_bytes(brightness: int = 120, tumor_xy: tuple[int, int] | None = None) -> bytes:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    cv2.circle(img, (32, 32), 22, (brightness, brightness, brightness), -1)
    if tumor_xy is not None:
        cv2.circle(img, tumor_xy, 7, (235, 235, 235), -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_mask_filename_detection_and_folder_sanitization():
    assert is_mask_filename("TCGA_CS_4941_19960909_12_mask.tif") is True
    assert is_mask_filename("patient/sub/slice_05_MASK.png") is True
    assert is_mask_filename("case1_seg.png") is True
    assert is_mask_filename("case1_label.tif") is True
    assert is_mask_filename("TCGA_CS_4941_19960909_12.tif") is False
    assert is_mask_filename("scan_001.dcm") is False

    assert sanitize_upload_filename("TCGA_CS_4941/TCGA_CS_4941_1.tif") == "TCGA_CS_4941_1.tif"
    assert sanitize_upload_filename("folder\\sub\\IM_003.dcm") == "IM_003.dcm"
    with pytest.raises(ValueError):
        sanitize_upload_filename("../../etc/passwd")
    with pytest.raises(ValueError):
        sanitize_upload_filename("bad\x00file.png")


def test_out_of_order_filename_z_sorting():
    entries = [
        {"filename": "TCGA_CS_4941_19960909_25.tif"},
        {"filename": "TCGA_CS_4941_19960909_2.tif"},
        {"filename": "TCGA_CS_4941_19960909_10.tif"},
        {"filename": "TCGA_CS_4941_19960909_1.tif"},
        {"filename": "TCGA_CS_4941_19960909_11.tif"},
    ]
    sorted_items, source = sort_slices_z_order(entries)
    assert source == "filename_numeric_index"
    indices = [extract_numeric_slice_index(e["filename"]) for e in sorted_items]
    assert indices == [1, 2, 10, 11, 25]


def test_dicom_slice_location_and_instance_priority_sorting():
    entries = [
        {"filename": "z_99.dcm", "dicom_info": {"slice_location": 15.0, "instance_number": 99}},
        {"filename": "a_01.dcm", "dicom_info": {"slice_location": 30.0, "instance_number": 1}},
        {"filename": "m_50.dcm", "dicom_info": {"slice_location": -5.0, "instance_number": 50}},
    ]
    sorted_items, source = sort_slices_z_order(entries)
    assert source == "dicom_slice_location"
    assert [e["dicom_info"]["slice_location"] for e in sorted_items] == [-5.0, 15.0, 30.0]

    inst_entries = [
        {"filename": "slice_10.dcm", "dicom_info": {"slice_location": None, "instance_number": 3}},
        {"filename": "slice_02.dcm", "dicom_info": {"slice_location": None, "instance_number": 1}},
        {"filename": "slice_99.dcm", "dicom_info": {"slice_location": None, "instance_number": 2}},
    ]
    sorted_inst, src_inst = sort_slices_z_order(inst_entries)
    assert src_inst == "dicom_instance_number"
    assert [e["dicom_info"]["instance_number"] for e in sorted_inst] == [1, 2, 3]


def test_bulk_assembly_skips_masks_and_sorts_out_of_order():
    files = [
        ("TCGA_TEST/TCGA_TEST_10.png", _make_mri_png_bytes(110)),
        ("TCGA_TEST/TCGA_TEST_10_mask.png", _make_mri_png_bytes(20)),
        ("TCGA_TEST/TCGA_TEST_2.png", _make_mri_png_bytes(90)),
        ("TCGA_TEST/TCGA_TEST_2_mask.png", _make_mri_png_bytes(20)),
        ("TCGA_TEST/TCGA_TEST_1.png", _make_mri_png_bytes(70)),
        ("TCGA_TEST/README.txt", b"metadata sidecar"),
    ]
    assembled = assemble_volume_from_uploads(files, resolution=(64, 64))
    assert assembled["filenames"] == ["TCGA_TEST_1.png", "TCGA_TEST_2.png", "TCGA_TEST_10.png"]
    assert len(assembled["skipped_masks"]) == 2
    assert assembled["sort_source"] == "filename_numeric_index"
    assert assembled["volume_gray"].shape == (3, 64, 64)
    assert assembled["voxel_spacing"]["source"] == "default_1x1x3mm_calibration"
    # Verify slice order matches brightness values encoded above
    means = [float(assembled["volume_gray"][z].mean()) for z in range(3)]
    assert means[0] < means[1] < means[2]


def test_true_25d_triplet_tensor_assembly_and_edge_clamping():
    # Grayscale volume where each slice z has constant intensity (z+1)*40
    gray = np.zeros((4, 8, 8), dtype=np.uint8)
    for z in range(4):
        gray[z] = (z + 1) * 40  # 40, 80, 120, 160

    tensors, mode, is_mm = build_25d_volume_tensors(gray, volume_rgb=None, norm_mode="zscore")
    assert mode == "2.5D_triplet"
    assert is_mm is False
    assert tensors.shape == (4, 3, 8, 8)

    # Verify with imagenet normalization we can invert exactly to raw [0..255] values
    tensors_im, _, _ = build_25d_volume_tensors(gray, volume_rgb=None, norm_mode="imagenet")
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    raw = np.round((tensors_im * std + mean) * 255.0).astype(np.int32)

    # Edge clamp z=0 -> [0, 0, 1] = [40, 40, 80]
    assert raw[0, 0, 0, 0] == 40
    assert raw[0, 1, 0, 0] == 40
    assert raw[0, 2, 0, 0] == 80
    # Interior z=2 -> [1, 2, 3] = [80, 120, 160]
    assert raw[2, 0, 0, 0] == 80
    assert raw[2, 1, 0, 0] == 120
    assert raw[2, 2, 0, 0] == 160
    # Edge clamp z=3 -> [2, 3, 3] = [120, 160, 160]
    assert raw[3, 0, 0, 0] == 120
    assert raw[3, 1, 0, 0] == 160
    assert raw[3, 2, 0, 0] == 160


def test_multimodal_3ch_preserved_and_z_smoothing():
    Z, H, W = 5, 16, 16
    rgb = np.zeros((Z, H, W, 3), dtype=np.uint8)
    rgb[:, :, :, 0] = 60
    rgb[:, :, :, 1] = 110
    rgb[:, :, :, 2] = 80
    gray = cv2.cvtColor(rgb[0], cv2.COLOR_RGB2GRAY)
    gray_vol = np.stack([gray] * Z, axis=0)
    tensors, mode, is_mm = build_25d_volume_tensors(gray_vol, volume_rgb=rgb, norm_mode="imagenet")
    assert is_mm is True
    assert mode == "2.5D_multimodal_stack"
    assert tensors.shape == (Z, 3, H, W)

    probs = np.zeros((Z, H, W), dtype=np.float32)
    probs[2, 4:8, 4:8] = 1.0
    smoothed = apply_z_context_smoothing(probs, neighbor_weight=0.15)
    assert smoothed[2, 5, 5] == pytest.approx(0.70, abs=1e-4)
    assert smoothed[1, 5, 5] == pytest.approx(0.15, abs=1e-4)
    assert smoothed[3, 5, 5] == pytest.approx(0.15, abs=1e-4)


def test_3d_tumor_pinpoint_centroid_volume_and_region():
    Z, H, W = 12, 64, 64
    gray = np.zeros((Z, H, W), dtype=np.uint8)
    for z in range(1, Z - 1):
        cv2.circle(gray[z], (32, 32), 24, 100, -1)

    core = np.zeros((Z, H, W), dtype=np.uint8)
    mean = np.zeros((Z, H, W), dtype=np.uint8)
    outer = np.zeros((Z, H, W), dtype=np.uint8)
    prob = np.zeros((Z, H, W), dtype=np.float32)

    # Primary tumor on patient Left hemisphere (image right: x=42..50), slices z=4..7 (peak z=5)
    for z, r_mean, r_core, r_outer in [(4, 3, 2, 4), (5, 6, 4, 7), (6, 5, 3, 6), (7, 3, 1, 4)]:
        cv2.circle(mean[z], (46, 36), r_mean, 1, -1)
        cv2.circle(core[z], (46, 36), r_core, 1, -1)
        cv2.circle(outer[z], (46, 36), r_outer, 1, -1)
        prob[z] = mean[z].astype(np.float32) * 0.85

    # Small disconnected artifact near skull vertex (z=10) should be ignored for centroid
    mean[10, 10:15, 10:15] = 1

    spacing = {"x_mm": 1.0, "y_mm": 1.0, "z_mm": 3.0, "voxel_volume_mm3": 3.0, "source": "default_1x1x3mm_calibration"}
    pinpoint = compute_3d_tumor_pinpoint(prob, core, mean, outer, gray, spacing)

    assert pinpoint["has_tumor"] is True
    assert pinpoint["affected_slice_range"] == [4, 7]
    assert pinpoint["peak_slice_index"] == 5
    assert 44.0 <= pinpoint["centroid"]["x"] <= 48.0
    assert 34.0 <= pinpoint["centroid"]["y"] <= 38.0
    assert 4.8 <= pinpoint["centroid"]["z"] <= 6.2
    assert pinpoint["volume_cm3"]["core"] < pinpoint["volume_cm3"]["mean"] < pinpoint["volume_cm3"]["outer_safety"]
    assert pinpoint["secondary_components"] == 1
    assert "Left" in pinpoint["anatomical_region"]

    # Radiological left/right sanity check
    assert "Right" in classify_anatomical_region((16.0, 20.0, 5.0), gray)
    assert "Left" in classify_anatomical_region((48.0, 20.0, 5.0), gray)


def test_compact_gzip_volume_roundtrip_and_nesting():
    Z, H, W = 6, 32, 32
    gray = np.random.default_rng(1).integers(0, 255, size=(Z, H, W), dtype=np.uint8)
    outer = np.zeros((Z, H, W), dtype=np.uint8)
    mean = np.zeros((Z, H, W), dtype=np.uint8)
    core = np.zeros((Z, H, W), dtype=np.uint8)
    outer[2:4, 8:24, 8:24] = 1
    mean[2:4, 11:21, 11:21] = 1
    core[2:4, 14:18, 14:18] = 1

    enc = encode_compact_volume(gray, core, mean, outer, max_xy=32)
    assert enc["encoding"] == "gzip_uint8_base64"
    assert enc["shape"] == [Z, H, W]

    dec_gray = np.frombuffer(gzip.decompress(base64.b64decode(enc["intensity_gz_b64"])), dtype=np.uint8).reshape(Z, H, W)
    dec_mask = np.frombuffer(gzip.decompress(base64.b64decode(enc["mask_gz_b64"])), dtype=np.uint8).reshape(Z, H, W)

    assert np.array_equal(dec_gray, gray)
    assert set(np.unique(dec_mask).tolist()) == {0, 1, 2, 3}
    assert (dec_mask == 3).sum() == core.sum()
    assert (dec_mask >= 2).sum() == mean.sum()
    assert (dec_mask >= 1).sum() == outer.sum()


def test_api_analyze_volume_end_to_end_and_organ_guard():
    from main import app

    client = TestClient(app)
    patient_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "data", "mri_dataset", "kaggle_3m", "TCGA_DU_7298_19910324")
    )
    if not os.path.isdir(patient_dir):
        pytest.skip("TCGA_DU_7298_19910324 dataset folder not present locally.")

    # Upload an out-of-order subset of 12 slices + 4 ground-truth *_mask.tif files
    subset = [
        "TCGA_DU_7298_19910324_18.tif",
        "TCGA_DU_7298_19910324_14_mask.tif",
        "TCGA_DU_7298_19910324_10.tif",
        "TCGA_DU_7298_19910324_16.tif",
        "TCGA_DU_7298_19910324_12_mask.tif",
        "TCGA_DU_7298_19910324_13.tif",
        "TCGA_DU_7298_19910324_15.tif",
        "TCGA_DU_7298_19910324_11.tif",
        "TCGA_DU_7298_19910324_14.tif",
        "TCGA_DU_7298_19910324_12.tif",
        "TCGA_DU_7298_19910324_17.tif",
        "TCGA_DU_7298_19910324_19.tif",
        "TCGA_DU_7298_19910324_9.tif",
        "TCGA_DU_7298_19910324_8.tif",
        "TCGA_DU_7298_19910324_13_mask.tif",
        "TCGA_DU_7298_19910324_15_mask.tif",
    ]
    multipart = []
    for fname in subset:
        with open(os.path.join(patient_dir, fname), "rb") as f:
            multipart.append(("files", (fname, f.read(), "image/tiff")))

    # Strict zero-fallback guard on LUNG
    lung_res = client.post("/api/v1/analyze-volume", files=multipart[:3], data={"organ": "LUNG"})
    assert lung_res.status_code == 404
    assert "fallback" in lung_res.text.lower()

    res = client.post("/api/v1/analyze-volume", files=multipart, data={"organ": "BRAIN", "alpha": "0.10"})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "success"
    assert body["stack_info"]["num_slices"] == 12
    assert body["stack_info"]["skipped_masks_count"] == 4
    assert body["stack_info"]["first_slice"] == "TCGA_DU_7298_19910324_8.tif"
    assert body["stack_info"]["last_slice"] == "TCGA_DU_7298_19910324_19.tif"

    results = body["results"]
    pinpoint = results["tumor_pinpoint"]
    assert pinpoint["has_tumor"] is True
    assert pinpoint["volume_cm3"]["core"] <= pinpoint["volume_cm3"]["mean"] <= pinpoint["volume_cm3"]["outer_safety"]
    assert 0 <= pinpoint["peak_slice_index"] < 12
    assert len(results["slice_stats"]) == 12

    vol = results["volume"]
    Z, H, W = vol["shape"]
    assert Z == 12
    mask_bytes = np.frombuffer(gzip.decompress(base64.b64decode(vol["mask_gz_b64"])), dtype=np.uint8)
    assert mask_bytes.size == Z * H * W
    assert set(np.unique(mask_bytes).tolist()).issubset({0, 1, 2, 3})
