import json
import os
import tempfile

import cv2
import numpy as np
import pytest

from evaluation.benchmark import run
from models.organ_registry import OrganNotFoundError, OrganRouter
from services.abstention_queue import enqueue, list_queue, resolve_item
from services.conformal_crc import calibrate_crc_lambda, conformal_masks
from services.ood_gate import check_ood, is_ood
from services.report_generator import report_generator
from services.up_radiomics import generate_perturbed_masks, up_radiomics
from services.upload_validator import validate_upload
from services.vdt import compare_scans
from services.vqa import answer


def _make_png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_crc_keys():
    p = np.random.rand(16, 16)
    r = conformal_masks(p, 0.1)
    assert {"core_mask", "mean_mask", "outer_safety_mask", "alpha", "estimated_fnr", "lambda_hat", "thresholds", "zone_areas_px"}.issubset(r.keys())


def test_crc_nesting_and_threshold_direction():
    rng = np.random.default_rng(7)
    p = rng.random((32, 32))
    r = conformal_masks(p, alpha=0.10, lambda_hat=0.80)
    c, m, o = r["core_mask"], r["mean_mask"], r["outer_safety_mask"]
    assert np.all((c <= m) & (m <= o))
    # Crucial regression test: outer threshold must be <= mean <= core!
    assert r["thresholds"]["outer"] <= r["thresholds"]["mean"] <= r["thresholds"]["core"]
    assert o.sum() >= m.sum() >= c.sum()


def test_crc_fnr_calibration_guarantees_bound():
    rng = np.random.default_rng(0)
    probs, masks = [], []
    for _ in range(40):
        gt = np.zeros((32, 32), dtype=np.uint8)
        gt[8:24, 8:24] = 1
        p = np.clip(gt * 0.72 + rng.normal(0.0, 0.15, size=(32, 32)), 0.0, 1.0)
        probs.append(p)
        masks.append(gt)
    cal = calibrate_crc_lambda(probs, masks, alpha=0.10)
    assert 0.0 <= cal["lambda_hat"] <= 1.0
    assert cal["calibration_crc_bound"] <= 0.10 or cal["lambda_hat"] == 1.0
    assert cal["calibration_empirical_fnr"] <= 0.10


def test_crc_alpha_effect():
    p = np.linspace(0, 1, 64).reshape(8, 8)
    r1 = conformal_masks(p, alpha=0.05)
    r2 = conformal_masks(p, alpha=0.25)
    assert r1["alpha"] != r2["alpha"]
    # Tighter alpha (smaller allowed FNR) must yield larger or equal outer safety mask
    assert r1["outer_safety_mask"].sum() >= r2["outer_safety_mask"].sum()


def test_upradiomics_retained_and_cv():
    masks = [np.ones((16, 16)), np.ones((16, 16))]
    img = np.random.rand(16, 16)
    r = up_radiomics(masks, img)
    assert "retained_features" in r
    assert "filtered_features" in r
    assert r["retention_percent"] == 100.0
    for k, v in r["features"].items():
        assert "cv_percent" in v and "stable" in v and "status" in v


def test_upradiomics_filters_boundary_unstable_features():
    img = np.zeros((64, 64), dtype=np.float32)
    img[24:40, 24:40] = 0.9
    m_small = np.zeros((64, 64), dtype=np.uint8)
    m_small[28:36, 28:36] = 1
    m_large = np.zeros((64, 64), dtype=np.uint8)
    m_large[10:54, 10:54] = 1
    r = up_radiomics([m_small, m_large], img, cv_threshold=10.0)
    assert "area" in r["filtered_features"]
    assert r["features"]["area"]["stable"] is False
    assert r["features"]["area"]["status"] == "Filtered: Boundary-Unstable"
    assert r["retention_percent"] < 100.0


def test_upradiomics_generate_perturbed_masks():
    core = np.zeros((32, 32), dtype=np.uint8)
    core[12:20, 12:20] = 1
    mean = np.zeros((32, 32), dtype=np.uint8)
    mean[10:22, 10:22] = 1
    outer = np.zeros((32, 32), dtype=np.uint8)
    outer[8:24, 8:24] = 1
    masks = generate_perturbed_masks(core, mean, outer)
    assert len(masks) == 5


def test_upload_valid_png_and_tiff():
    data = b"\x89PNG\r\n\x1a\n" + b"0" * 10
    assert validate_upload(data, "a.png")["valid"] is True
    tiff = b"II*\x00" + b"0" * 10
    assert validate_upload(tiff, "slice.tif")["type"] == "tiff"
    dcm = b"\x00" * 128 + b"DICM" + b"0" * 10
    assert validate_upload(dcm, "scan.dcm")["type"] == "dicom"


def test_upload_invalid_magic_and_path_traversal():
    with pytest.raises(ValueError):
        validate_upload(b"NOTPNG" + b"0" * 10, "a.png")
    with pytest.raises(ValueError):
        validate_upload(b"\x89PNG\r\n\x1a\n" + b"0" * 10, "../../etc/passwd")


def test_ood_detects_blank_and_color_photo():
    blank = np.full((64, 64, 3), 10, dtype=np.uint8)
    assert is_ood(_make_png_bytes(blank)) is True

    # Vivid saturated RGB color photo (non-medical)
    color = np.zeros((64, 64, 3), dtype=np.uint8)
    color[:, :32, 2] = 255  # bright red
    color[:, 32:, 0] = 255  # bright blue
    res = check_ood(_make_png_bytes(color))
    assert res["is_ood"] is True

    # Realistic grayscale-like MRI slice
    mri = np.zeros((64, 64, 3), dtype=np.uint8)
    cv2.circle(mri, (32, 32), 20, (120, 120, 120), -1)
    cv2.circle(mri, (38, 28), 6, (220, 220, 220), -1)
    assert is_ood(_make_png_bytes(mri)) is False


def test_review_queue_sqlite_persistence_and_resolve():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name
    try:
        item_id = enqueue({"filename": "case1.png", "organ": "BRAIN", "epistemic_percent": 18.2}, db_path=db_path)
        items = list_queue(status="pending", db_path=db_path)
        assert any(i["id"] == item_id for i in items)
        updated = resolve_item(item_id, decision="confirmed_tumor", notes="Verified", db_path=db_path)
        assert updated is not None and updated["status"] == "reviewed"
        assert updated["decision"] == "confirmed_tumor"
    finally:
        if os.path.exists(db_path):
            os.remove(db_path)


def test_organ_router_zero_silent_fallback():
    with tempfile.TemporaryDirectory() as tmpdir:
        router = OrganRouter(models_dir=tmpdir)
        for organ in ("BRAIN", "LUNG", "LIVER", "PROSTATE", "NONEXISTENT"):
            with pytest.raises(OrganNotFoundError):
                router.get_session(organ)
        # Even if BRAIN model exists, LUNG must NEVER fall back to it
        fake_brain = os.path.join(tmpdir, "brain_unet.onnx")
        with open(fake_brain, "wb") as f:
            f.write(b"dummy")
        with pytest.raises(OrganNotFoundError):
            router.get_session("LUNG")
        status = router.get_registry_status()
        by_organ = {s["organ"]: s["available"] for s in status}
        assert by_organ["BRAIN"] is True
        assert by_organ["LUNG"] is False
        assert by_organ["LIVER"] is False
        assert by_organ["PROSTATE"] is False


def test_organ_resolutions():
    from models.organ_registry import ORGAN_RESOLUTIONS
    assert "BRAIN" in ORGAN_RESOLUTIONS


def test_report_generator_pdf_bytes():
    sample_payload = {
        "results": {
            "prediction": {"has_tumor": True, "tumor_probability": 88.2, "confidence_score": 81.4},
            "uncertainty": {"total": 24.5, "aleatoric": 15.1, "epistemic": 9.4, "abstain": True, "review_queue_id": 1},
            "conformal": {
                "coverage": 0.9,
                "alpha": 0.1,
                "lambda_hat": 0.82,
                "calibrated": True,
                "thresholds": {"core": 0.7, "mean": 0.5, "outer": 0.18},
                "zone_areas_px": {"core": 120, "mean": 210, "outer": 380, "margin_band": 260, "total_px": 65536},
                "estimated_fnr": 0.04,
                "lower_bound": 0.7,
                "upper_bound": 0.98,
                "prediction_set": ["TUMOR"],
            },
            "metadata": {"organ": "BRAIN", "model_used": "2.5D DropBlock U-Net (ONNX)", "context_mode": "2.5D_triplet", "inference_time_ms": 45},
        },
        "radiomics": [
            {"label": "Mean Intensity", "mean": 0.52, "std": 0.02, "cv_percent": 3.85, "stable": True, "status": "Stable"},
            {"label": "ROI Area", "mean": 240.0, "std": 80.0, "cv_percent": 33.33, "stable": False, "status": "Filtered: Boundary-Unstable"},
        ],
        "up_radiomics": {"retention_percent": 50.0},
    }
    buf = report_generator.generate_pdf_report(sample_payload)
    pdf_bytes = buf.read()
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 800


def test_vdt_keys():
    a = np.zeros((4, 4))
    b = np.ones((4, 4))
    r = compare_scans(a, b)
    assert "mean_change" in r


def test_vdt_zero_change():
    a = np.ones((4, 4))
    b = np.ones((4, 4))
    r = compare_scans(a, b)
    assert abs(r["mean_change"]) < 1e-9


def test_vdt_shape():
    a = np.zeros((4, 4))
    b = np.ones((4, 4))
    r = compare_scans(a, b)
    assert isinstance(r, dict)


def test_vqa_answer_and_fallback():
    assert isinstance(answer("what is tumor?"), (str, dict))
    assert answer("") is not None


def test_vqa_router_stream_no_nameerror():
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    res = client.post(
        "/api/v1/vqa/stream",
        json={
            "question": "Explain uncertainty",
            "scan_context": {
                "tumor_probability": 75.0,
                "epistemic_uncertainty": 12.0,
                "aleatoric_uncertainty": 18.0,
                "total_uncertainty": 30.0,
                "has_tumor": True,
                "confidence_score": 82.0,
                "organ": "BRAIN",
                "abstain": True,
                "crc_coverage": 0.9,
                "crc_estimated_fnr": 0.05,
                "up_radiomics_retention_percent": 77.8,
            },
        },
    )
    assert res.status_code == 200
    assert "[DONE]" in res.text


def test_api_strict_organ_404_and_invalid_upload():
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    # Invalid magic bytes rejected
    bad = client.post(
        "/api/v1/analyze",
        files={"file": ("spoof.png", b"NOT_A_PNG_AT_ALL", "image/png")},
        data={"organ": "BRAIN"},
    )
    assert bad.status_code == 400

    # Valid grayscale MRI sent to LUNG must return 404 (ZERO silent fallback to BRAIN!)
    mri = np.zeros((64, 64, 3), dtype=np.uint8)
    cv2.circle(mri, (32, 32), 20, (120, 120, 120), -1)
    cv2.circle(mri, (36, 30), 6, (230, 230, 230), -1)
    png_bytes = _make_png_bytes(mri)
    lung_res = client.post(
        "/api/v1/analyze",
        files={"file": ("slice.png", png_bytes, "image/png")},
        data={"organ": "LUNG"},
    )
    assert lung_res.status_code == 404
    assert "fallback" in lung_res.text.lower()


def test_benchmark_keys():
    m = run()
    assert "Dice" in m and "FNR" in m


def test_benchmark_report():
    assert os.path.exists("evaluation/benchmark_report.json")
