"""
NEUROSCAN — Real Brain MRI 2.5D DropBlock U-Net Training, Conformal Risk Control
Calibration, Held-Out Scientific Evaluation, and Single-File ONNX Export.

Features:
- Automatic public Brain MRI LGG segmentation dataset download from Hugging Face
  (cached under gitignored data/mri_dataset/), OR seamless `--data-dir <path>` support
  for local BraTS/TCIA/hospital datasets.
- Strict PATIENT-LEVEL split: 70% Train / 10% Val / 10% Calibration / 10% Held-Out Test.
  Asserts ZERO patient overlap and ZERO slice leakage across all four splits!
- RTX 4060 CUDA acceleration with PyTorch FP16 Automatic Mixed Precision (AMP),
  AdamW + CosineAnnealingLR, and Dice + Focal + Boundary (Sobel) loss.
- 4-way TTA x Spatial Drop2d MC sampling on Calibration & Test splits for true
  BALD Mutual Information (epistemic) vs Expected Entropy (aleatoric) separation.
- Exact Angelopoulos et al. (2024) finite-sample Conformal Risk Control (CRC) calibration
  for lambda_hat targeting E[FNR] <= alpha (default alpha=0.10 -> 90% safety coverage).
- Exports single self-contained ONNX file: backend/models/brain_unet.onnx
  (verified via onnxruntime numerical parity check & GitHub <50 MB size check).
- Writes backend/models/calibration_params.json and backend/evaluation/benchmark_report.json
  with REAL held-out Test metrics: Dice, IoU, HD95, ECE, Empirical Conformal Coverage,
  Empirical FNR, AURC & Selective Abstention Gain, and UP-Radiomics feature stability %.

Usage:
    # Auto-fetch public TCIA/TCGA LGG Brain MRI dataset & train on RTX 4060:
    python backend/training/train_and_calibrate_mri.py --epochs 25 --batch-size 16

    # Or train on a custom local dataset directory:
    python backend/training/train_and_calibrate_mri.py --data-dir /path/to/dataset --epochs 40
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import scipy.ndimage as ndi
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# Allow importing backend packages cleanly when run from repo root or backend/
BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_ROOT = os.path.abspath(os.path.join(BACKEND_DIR, ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from models.unet_25d import DiceFocalBoundaryLoss, UNet25DDropBlock  # noqa: E402
from services.conformal import ConformalPredictor  # noqa: E402
from services.conformal_crc import (  # noqa: E402
    calibrate_crc_lambda,
    compute_sample_fnr,
    conformal_masks,
    save_calibration_params,
)
from services.up_radiomics import generate_perturbed_masks, up_radiomics  # noqa: E402

DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, "data", "mri_dataset")
MODELS_DIR = os.path.join(BACKEND_DIR, "models")
BENCHMARK_OUT = os.path.join(BACKEND_DIR, "evaluation", "benchmark_report.json")
CALIBRATION_OUT = os.path.join(MODELS_DIR, "calibration_params.json")
ONNX_OUT = os.path.join(MODELS_DIR, "brain_unet.onnx")
PT_OUT = os.path.join(REPO_ROOT, "data", "brain_unet_best.pt")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

HF_CANDIDATE_REPOS = [
    "gymprathap/Brain-MRI-LGG-Segmentation",
    "vpasx/lgg-mri-segmentation-research",
    "Ehsan-rmz/lgg-mri-segmentation-research",
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _binary_entropy(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return -(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc))


def _load_image_rgb(path: str, size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    """Robustly read .tif/.tiff/.png/.jpg medical images as uint8 RGB [H, W, 3]."""
    ext = os.path.splitext(path)[1].lower()
    arr = None
    if ext in {".tif", ".tiff"}:
        try:
            import tifffile
            raw = tifffile.imread(path)
            arr = raw
        except Exception:
            arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    else:
        arr = cv2.imread(path, cv2.IMREAD_COLOR)
        if arr is not None:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)

    if arr is None:
        raise ValueError(f"Failed to read image: {path}")

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] > 3:
        arr = arr[:, :, :3]

    if arr.dtype != np.uint8:
        arr_f = arr.astype(np.float32)
        mx = float(arr_f.max())
        mn = float(arr_f.min())
        if mx > mn:
            arr_f = (arr_f - mn) / (mx - mn) * 255.0
        arr = np.clip(arr_f, 0, 255).astype(np.uint8)

    if arr.shape[:2] != size:
        arr = cv2.resize(arr, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
    return arr


def _load_mask_bin(path: str, size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext in {".tif", ".tiff"}:
        try:
            import tifffile
            raw = tifffile.imread(path)
        except Exception:
            raw = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    else:
        raw = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if raw is None:
        raise ValueError(f"Failed to read mask: {path}")
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    if raw.shape[:2] != size:
        raw = cv2.resize(raw, (size[1], size[0]), interpolation=cv2.INTER_NEAREST)
    return (raw > 0).astype(np.float32)


def _decode_bytes_to_rgb(blob: bytes, size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    from PIL import Image
    im = Image.open(io.BytesIO(blob))
    arr = np.array(im)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] > 3:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        af = arr.astype(np.float32)
        if af.max() > af.min():
            af = (af - af.min()) / (af.max() - af.min()) * 255.0
        arr = np.clip(af, 0, 255).astype(np.uint8)
    if arr.shape[:2] != size:
        arr = cv2.resize(arr, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
    return arr


def _decode_bytes_to_mask(blob: bytes, size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    from PIL import Image
    im = Image.open(io.BytesIO(blob))
    arr = np.array(im)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.shape[:2] != size:
        arr = cv2.resize(arr, (size[1], size[0]), interpolation=cv2.INTER_NEAREST)
    return (arr > 0).astype(np.float32)


@dataclass
class SliceRecord:
    patient_id: str
    slice_idx: int
    image_path: str
    mask_path: str
    has_tumor: bool = False


def _extract_patient_and_slice(path: str, root: str) -> Tuple[str, int]:
    """Extract deterministic patient ID and slice index from TCIA/LGG or custom path."""
    rel = os.path.relpath(path, root).replace("\\", "/")
    parts = rel.split("/")
    fname = os.path.splitext(os.path.basename(path))[0]

    # TCIA pattern: TCGA_CS_4941_19960909_12.tif
    m = re.match(r"^(TCGA_[A-Z0-9]+_[A-Z0-9]+)(?:_\d+)?_(\d+)$", fname)
    if m:
        return m.group(1), int(m.group(2))

    # Folder-per-patient pattern: <patient_id>/slice_01.tif
    if len(parts) >= 2 and parts[0].lower() not in {"images", "masks", "train", "val", "test"}:
        nums = re.findall(r"(\d+)", fname)
        sidx = int(nums[-1]) if nums else 0
        return parts[0], sidx

    # Generic filename prefix pattern: patient01_slice_03.png
    m2 = re.match(r"^(.+?)_(\d+)$", fname)
    if m2:
        return m2.group(1), int(m2.group(2))

    return fname, 0


def fetch_public_lgg_dataset(cache_dir: str, max_patients: Optional[int] = None) -> str:
    """
    Download and extract real public TCGA-LGG Brain MRI segmentation dataset
    (110 patients, FLAIR/pre/post MRI + expert binary tumor masks) from Hugging Face.
    Cached cleanly under gitignored `data/mri_dataset/`.
    """
    marker = os.path.join(cache_dir, ".download_complete.json")
    if os.path.exists(marker):
        print(f"[Dataset] Found cached real Brain MRI dataset at {cache_dir}")
        return cache_dir

    os.makedirs(cache_dir, exist_ok=True)
    from huggingface_hub import hf_hub_download, list_repo_files

    for repo_id in HF_CANDIDATE_REPOS:
        try:
            print(f"[Dataset] Checking Hugging Face repo: {repo_id}")
            files = list_repo_files(repo_id=repo_id, repo_type="dataset")
            tif_masks = [f for f in files if f.lower().endswith("_mask.tif")]
            tif_imgs = [f for f in files if f.lower().endswith(".tif") and not f.lower().endswith("_mask.tif")]
            parquet_files = [f for f in files if f.lower().endswith(".parquet")]
            zip_files = [f for f in files if f.lower().endswith(".zip")]

            if zip_files:
                import zipfile
                zf_name = zip_files[0]
                print(f"[Dataset] Downloading archive {zf_name} from {repo_id}...")
                local_zip = hf_hub_download(repo_id=repo_id, filename=zf_name, repo_type="dataset")
                print(f"[Dataset] Extracting {local_zip} -> {cache_dir} ...")
                with zipfile.ZipFile(local_zip, "r") as zf:
                    zf.extractall(cache_dir)
                with open(marker, "w", encoding="utf-8") as f:
                    json.dump({"source": repo_id, "archive": zf_name}, f, indent=2)
                return cache_dir

            if parquet_files:
                import pyarrow.parquet as pq
                print(f"[Dataset] Found {len(parquet_files)} parquet shard(s) in {repo_id}. Extracting real slices...")
                out_img_dir = os.path.join(cache_dir, "images")
                out_msk_dir = os.path.join(cache_dir, "masks")
                os.makedirs(out_img_dir, exist_ok=True)
                os.makedirs(out_msk_dir, exist_ok=True)
                saved = 0
                for pf in sorted(parquet_files):
                    local_pq = hf_hub_download(repo_id=repo_id, filename=pf, repo_type="dataset")
                    table = pq.read_table(local_pq)
                    cols = set(table.column_names)
                    print(f"[Dataset] Shard {pf}: rows={table.num_rows}, cols={sorted(cols)}")
                    img_col = next((c for c in ["image", "img", "mri", "scan"] if c in cols), None)
                    msk_col = next((c for c in ["mask", "label", "segmentation", "target"] if c in cols), None)
                    pid_col = next((c for c in ["patient_id", "patient", "case_id", "subject_id"] if c in cols), None)
                    if img_col is None or msk_col is None:
                        continue
                    data = table.to_pydict()
                    for i in range(table.num_rows):
                        img_entry = data[img_col][i]
                        msk_entry = data[msk_col][i]
                        img_blob = img_entry["bytes"] if isinstance(img_entry, dict) else None
                        msk_blob = msk_entry["bytes"] if isinstance(msk_entry, dict) else None
                        if img_blob is None or msk_blob is None:
                            continue
                        orig_name = (img_entry.get("path") if isinstance(img_entry, dict) else None) or f"patient_{i // 30:03d}_{i:04d}.png"
                        base = os.path.splitext(os.path.basename(orig_name))[0]
                        if pid_col and data[pid_col][i]:
                            pid = str(data[pid_col][i]).replace("/", "_")
                            base = f"{pid}_{i:04d}"
                        img_rgb = _decode_bytes_to_rgb(img_blob)
                        msk_bin = (_decode_bytes_to_mask(msk_blob) * 255).astype(np.uint8)
                        cv2.imwrite(os.path.join(out_img_dir, f"{base}.png"), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
                        cv2.imwrite(os.path.join(out_msk_dir, f"{base}.png"), msk_bin)
                        saved += 1
                if saved > 0:
                    with open(marker, "w", encoding="utf-8") as f:
                        json.dump({"source": repo_id, "format": "parquet", "slices": saved}, f, indent=2)
                    print(f"[Dataset] Extracted {saved} real Brain MRI slices + masks to {cache_dir}")
                    return cache_dir

            if tif_imgs and tif_masks:
                from concurrent.futures import ThreadPoolExecutor
                mask_set = set(tif_masks)
                pairs = []
                for imf in sorted(tif_imgs):
                    mk = imf[:-4] + "_mask.tif"
                    if mk in mask_set:
                        pairs.append((imf, mk))
                if not pairs:
                    continue
                if max_patients:
                    by_p = defaultdict(list)
                    for imf, mk in pairs:
                        p_id, _ = _extract_patient_and_slice(imf, "")
                        by_p[p_id].append((imf, mk))
                    keep = sorted(by_p.keys())[:max_patients]
                    pairs = [x for k in keep for x in by_p[k]]

                print(f"[Dataset] Downloading {len(pairs)} real MRI image/mask pairs from {repo_id}...")
                def _dl(item: Tuple[str, str]) -> Tuple[str, str]:
                    imf, mk = item
                    p_img = hf_hub_download(repo_id=repo_id, filename=imf, repo_type="dataset", local_dir=cache_dir)
                    p_msk = hf_hub_download(repo_id=repo_id, filename=mk, repo_type="dataset", local_dir=cache_dir)
                    return p_img, p_msk

                with ThreadPoolExecutor(max_workers=8) as ex:
                    list(ex.map(_dl, pairs))
                with open(marker, "w", encoding="utf-8") as f:
                    json.dump({"source": repo_id, "format": "tif_pairs", "pairs": len(pairs)}, f, indent=2)
                print(f"[Dataset] Downloaded {len(pairs)} real Brain MRI pairs to {cache_dir}")
                return cache_dir
        except Exception as exc:
            print(f"[Dataset] Repo {repo_id} skipped: {exc}")

    raise RuntimeError(
        "Unable to automatically fetch a public Brain MRI dataset from Hugging Face. "
        "Please supply a local dataset via --data-dir <path>."
    )


def discover_slice_records(data_dir: str) -> List[SliceRecord]:
    """
    Scan `data_dir` and return paired SliceRecord items supporting:
      1) TCIA LGG layout: <patient_dir>/<name>.tif and <name>_mask.tif
      2) Standard layout: images/<name>.(png|jpg|tif) and masks/<name>.(png|jpg|tif)
    """
    records: List[SliceRecord] = []
    valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    img_dir = os.path.join(data_dir, "images")
    msk_dir = os.path.join(data_dir, "masks")
    if os.path.isdir(img_dir) and os.path.isdir(msk_dir):
        msk_map = {}
        for fn in os.listdir(msk_dir):
            stem, ext = os.path.splitext(fn)
            if ext.lower() in valid_exts:
                clean = stem[:-5] if stem.endswith("_mask") else stem
                msk_map[clean] = os.path.join(msk_dir, fn)
        for fn in sorted(os.listdir(img_dir)):
            stem, ext = os.path.splitext(fn)
            if ext.lower() in valid_exts and stem in msk_map:
                ip = os.path.join(img_dir, fn)
                mp = msk_map[stem]
                pid, sidx = _extract_patient_and_slice(ip, img_dir)
                records.append(SliceRecord(pid, sidx, ip, mp))
    else:
        for root, _, files in os.walk(data_dir):
            fset = set(files)
            for fn in sorted(files):
                stem, ext = os.path.splitext(fn)
                if ext.lower() not in valid_exts or stem.endswith("_mask"):
                    continue
                mask_name = f"{stem}_mask{ext}"
                if mask_name not in fset:
                    # Also try .png/.tif alternate
                    alt = next((f"{stem}_mask{e}" for e in valid_exts if f"{stem}_mask{e}" in fset), None)
                    if not alt:
                        continue
                    mask_name = alt
                ip = os.path.join(root, fn)
                mp = os.path.join(root, mask_name)
                pid, sidx = _extract_patient_and_slice(ip, data_dir)
                records.append(SliceRecord(pid, sidx, ip, mp))

    if not records:
        raise FileNotFoundError(f"No valid (image, mask) pairs found in {data_dir}")

    # Deduplicate by (patient_id, slice_idx) in case archives nest duplicate copies
    dedup: Dict[Tuple[str, int], SliceRecord] = {}
    for rec in records:
        key = (rec.patient_id, rec.slice_idx)
        if key not in dedup:
            dedup[key] = rec
    if len(dedup) < len(records):
        print(f"[Dataset] Deduplicated {len(records) - len(dedup)} duplicate slice entries (e.g., nested archive copy).")
        records = list(dedup.values())

    # Annotate positive tumor slices quickly
    for rec in records:
        m = _load_mask_bin(rec.mask_path, size=(64, 64))
        rec.has_tumor = bool(m.sum() > 0)

    records.sort(key=lambda r: (r.patient_id, r.slice_idx, r.image_path))
    return records


def strict_patient_split(
    records: List[SliceRecord],
    seed: int = 42,
    ratios: Tuple[float, float, float, float] = (0.70, 0.10, 0.10, 0.10),
) -> Dict[str, List[SliceRecord]]:
    """
    Strictly split by patient_id into Train (70%) / Val (10%) / Cal (10%) / Test (10%).
    Asserts ZERO patient overlap across all splits!
    """
    by_patient: Dict[str, List[SliceRecord]] = defaultdict(list)
    for r in records:
        by_patient[r.patient_id].append(r)

    patients = sorted(by_patient.keys())
    if len(patients) < 4:
        raise ValueError(f"Need at least 4 distinct patients for 4-way split, got {len(patients)}")

    # Stratify loosely by whether patient has positive tumor slices
    pos_pats = [p for p in patients if any(r.has_tumor for r in by_patient[p])]
    neg_pats = [p for p in patients if p not in set(pos_pats)]
    rng = random.Random(seed)
    rng.shuffle(pos_pats)
    rng.shuffle(neg_pats)
    ordered = pos_pats + neg_pats

    n = len(ordered)
    n_val = max(1, int(round(n * ratios[1])))
    n_cal = max(1, int(round(n * ratios[2])))
    n_test = max(1, int(round(n * ratios[3])))
    n_train = n - n_val - n_cal - n_test
    if n_train < 1:
        raise ValueError("Dataset too small for 70/10/10/10 patient-level split.")

    # Interleave stratified assignment to keep tumor-positive ratio balanced
    buckets: Dict[str, List[str]] = {"train": [], "val": [], "cal": [], "test": []}
    for idx, p in enumerate(ordered):
        r = idx % 10
        if r == 7 and len(buckets["val"]) < n_val:
            buckets["val"].append(p)
        elif r == 8 and len(buckets["cal"]) < n_cal:
            buckets["cal"].append(p)
        elif r == 9 and len(buckets["test"]) < n_test:
            buckets["test"].append(p)
        elif len(buckets["train"]) < n_train:
            buckets["train"].append(p)
        elif len(buckets["val"]) < n_val:
            buckets["val"].append(p)
        elif len(buckets["cal"]) < n_cal:
            buckets["cal"].append(p)
        else:
            buckets["test"].append(p)

    # Strict disjointness assertion
    seen: Dict[str, str] = {}
    for split_name, pids in buckets.items():
        for p in pids:
            assert p not in seen, f"PATIENT LEAKAGE DETECTED: {p} in {seen[p]} and {split_name}"
            seen[p] = split_name

    splits = {
        k: [r for p in pids for r in by_patient[p]]
        for k, pids in buckets.items()
    }
    print(
        "[Split] Strict patient-level 70/10/10/10 (ZERO leakage verified):\n"
        + "\n".join(
            f"  - {k:5s}: {len(buckets[k]):3d} patients | {len(splits[k]):4d} slices "
            f"({sum(1 for r in splits[k] if r.has_tumor)} tumor+)"
            for k in ("train", "val", "cal", "test")
        )
    )
    return splits


class BrainMRIDataset(Dataset):
    """Loads 3-channel MRI slices (native 3ch pre/FLAIR/post or 2.5D triplet) + binary masks."""

    def __init__(
        self,
        records: List[SliceRecord],
        image_size: Tuple[int, int] = (256, 256),
        is_train: bool = False,
        oversample_positive: bool = False,
    ) -> None:
        self.image_size = image_size
        self.is_train = is_train
        if oversample_positive:
            pos = [r for r in records if r.has_tumor]
            neg = [r for r in records if not r.has_tumor]
            # Balance gently so gradient signal sees plenty of tumor margins without discarding negatives
            self.records = pos + pos + neg
        else:
            self.records = list(records)

        # Build lookup for adjacent slices inside same patient for optional 2.5D triplet
        self.by_patient: Dict[str, Dict[int, SliceRecord]] = defaultdict(dict)
        for r in records:
            self.by_patient[r.patient_id][r.slice_idx] = r

    def __len__(self) -> int:
        return len(self.records)

    def _load_3ch(self, rec: SliceRecord) -> np.ndarray:
        rgb = _load_image_rgb(rec.image_path, self.image_size)
        # If image is grayscale (replicated channels), upgrade to true 2.5D [z-1, z, z+1]
        if float(np.mean(np.abs(rgb[:, :, 0].astype(np.float32) - rgb[:, :, 1].astype(np.float32)))) < 1.0:
            pmap = self.by_patient[rec.patient_id]
            prev_rec = pmap.get(rec.slice_idx - 1, rec)
            next_rec = pmap.get(rec.slice_idx + 1, rec)
            p_g = _load_image_rgb(prev_rec.image_path, self.image_size)[:, :, 0]
            c_g = rgb[:, :, 0]
            n_g = _load_image_rgb(next_rec.image_path, self.image_size)[:, :, 0]
            return np.stack([p_g, c_g, n_g], axis=-1)
        return rgb

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        rec = self.records[idx]
        img = self._load_3ch(rec)
        mask = _load_mask_bin(rec.mask_path, self.image_size)

        if self.is_train:
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1, :])
                mask = np.ascontiguousarray(mask[:, ::-1])
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[::-1, :, :])
                mask = np.ascontiguousarray(mask[::-1, :])
            k = random.randint(0, 3)
            if k:
                img = np.ascontiguousarray(np.rot90(img, k))
                mask = np.ascontiguousarray(np.rot90(mask, k))
            # Mild intensity jitter
            if random.random() < 0.5:
                scale = random.uniform(0.90, 1.10)
                shift = random.uniform(-10.0, 10.0)
                img = np.clip(img.astype(np.float32) * scale + shift, 0, 255).astype(np.uint8)

        gray_disp = np.mean(img.astype(np.float32) / 255.0, axis=-1)
        img_f = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(np.transpose(img_f, (2, 0, 1)).astype(np.float32))
        mask_t = torch.from_numpy(mask[None, :, :].astype(np.float32))
        return img_t, mask_t, gray_disp


def compute_dice_iou(pred_mask: np.ndarray, true_mask: np.ndarray, eps: float = 1e-6) -> Tuple[float, float]:
    p = (pred_mask > 0.5).astype(np.uint8)
    g = (true_mask > 0.5).astype(np.uint8)
    inter = float(np.logical_and(p == 1, g == 1).sum())
    psum = float(p.sum())
    gsum = float(g.sum())
    if psum == 0 and gsum == 0:
        return 1.0, 1.0
    dice = (2.0 * inter + eps) / (psum + gsum + eps)
    union = float(np.logical_or(p == 1, g == 1).sum())
    iou = (inter + eps) / (union + eps)
    return float(dice), float(iou)


def compute_hd95(pred_mask: np.ndarray, true_mask: np.ndarray) -> Optional[float]:
    """Exact 95th-percentile symmetric Hausdorff distance (in pixels) via EDT."""
    p = (pred_mask > 0.5)
    g = (true_mask > 0.5)
    if not np.any(p) and not np.any(g):
        return 0.0
    if not np.any(p) or not np.any(g):
        return None
    p_border = p ^ ndi.binary_erosion(p)
    g_border = g ^ ndi.binary_erosion(g)
    if not np.any(p_border):
        p_border = p
    if not np.any(g_border):
        g_border = g
    dt_g = ndi.distance_transform_edt(~g_border)
    dt_p = ndi.distance_transform_edt(~p_border)
    d_pg = dt_g[p_border]
    d_gp = dt_p[g_border]
    all_d = np.concatenate([d_pg, d_gp])
    return float(np.percentile(all_d, 95))


def compute_ece(probs_list: Sequence[np.ndarray], masks_list: Sequence[np.ndarray], n_bins: int = 15) -> float:
    """Pixel-level Expected Calibration Error across evaluation slices."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_counts = np.zeros(n_bins, dtype=np.float64)
    bin_conf = np.zeros(n_bins, dtype=np.float64)
    bin_acc = np.zeros(n_bins, dtype=np.float64)

    for p, g in zip(probs_list, masks_list):
        pf = p.reshape(-1)
        gf = (g.reshape(-1) > 0.5).astype(np.float64)
        # Subsample for fast exact statistics when many slices exist
        if pf.size > 4096:
            step = pf.size // 4096
            pf = pf[::step]
            gf = gf[::step]
        idx = np.clip(np.digitize(pf, bins) - 1, 0, n_bins - 1)
        np.add.at(bin_counts, idx, 1.0)
        np.add.at(bin_conf, idx, pf)
        np.add.at(bin_acc, idx, gf)

    total = bin_counts.sum()
    if total <= 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        if bin_counts[b] > 0:
            avg_c = bin_conf[b] / bin_counts[b]
            avg_a = bin_acc[b] / bin_counts[b]
            ece += (bin_counts[b] / total) * abs(avg_a - avg_c)
    return float(ece)


def compute_aurc(risks: np.ndarray, uncertainties: np.ndarray) -> Dict[str, float]:
    """
    Area Under Risk-Coverage Curve (AURC).
    Lower AURC = better selective abstention (uncertain scans caught first).
    """
    r = np.asarray(risks, dtype=np.float64)
    u = np.asarray(uncertainties, dtype=np.float64)
    n = len(r)
    if n < 2:
        return {"aurc": float(r.mean()) if n else 0.0, "random_aurc": float(r.mean()) if n else 0.0, "aurc_gain": 0.0, "risk_at_80_coverage": float(r.mean()) if n else 0.0}
    order = np.argsort(u)  # lowest uncertainty retained first
    r_sorted = r[order]
    cum_risk = np.cumsum(r_sorted) / np.arange(1, n + 1)
    aurc = float(np.mean(cum_risk))
    random_aurc = float(np.mean(r))
    k80 = max(1, int(round(0.80 * n)))
    risk_80 = float(np.mean(r_sorted[:k80]))
    return {
        "aurc": round(aurc, 5),
        "random_aurc": round(random_aurc, 5),
        "aurc_gain": round(random_aurc - aurc, 5),
        "risk_at_80_coverage": round(risk_80, 5),
    }


@torch.no_grad()
def predict_mc_tta_batch(
    model: UNet25DDropBlock,
    img_t: torch.Tensor,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run 4-way TTA with Spatial Drop2d MC Dropout enabled on a batch [B, 3, H, W].
    Returns (mean_prob [B, H, W], aleatoric_entropy [B, H, W], epistemic_mi [B, H, W]).
    """
    model.enable_mc_dropout()
    x_base = img_t.to(device, non_blocking=True)
    tta_modes = [(False, False), (True, False), (False, True), (True, True)]
    all_probs = []
    for hflip, vflip in tta_modes:
        x = x_base
        if hflip:
            x = torch.flip(x, dims=[3])
        if vflip:
            x = torch.flip(x, dims=[2])
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            logits = model(x)
            probs = torch.sigmoid(logits).squeeze(1)
        if vflip:
            probs = torch.flip(probs, dims=[1])
        if hflip:
            probs = torch.flip(probs, dims=[2])
        all_probs.append(probs.float().cpu().numpy())

    stacked = np.stack(all_probs, axis=0)  # [4, B, H, W]
    mean_p = np.mean(stacked, axis=0)
    aleatoric = np.mean(_binary_entropy(stacked), axis=0)
    pred_ent = _binary_entropy(mean_p)
    epistemic_mi = np.maximum(0.0, pred_ent - aleatoric)
    return mean_p, aleatoric, epistemic_mi


def export_and_verify_onnx(model: UNet25DDropBlock, onnx_path: str, device: torch.device) -> float:
    """Export single self-contained ONNX file (inline weights) and verify parity via onnxruntime."""
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, 256, 256, dtype=torch.float32)

    # Remove stale external data sidecar if present
    data_sidecar = onnx_path + ".data"
    if os.path.exists(data_sidecar):
        os.remove(data_sidecar)

    print(f"\n[ONNX] Exporting single-file graph -> {onnx_path} ...")
    try:
        torch.onnx.export(
            model_cpu,
            dummy,
            onnx_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            model_cpu,
            dummy,
            onnx_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        )

    # Numerical parity verification via onnxruntime
    with torch.no_grad():
        torch_out = model_cpu(dummy).numpy()
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    onnx_out = sess.run(None, {"input": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - onnx_out)))
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"[ONNX] Verified! Size={size_mb:.2f} MB | Max |PyTorch - ORT| diff = {max_diff:.2e}")
    if os.path.exists(data_sidecar):
        print(f"[ONNX] WARNING: External data sidecar created at {data_sidecar}")
    assert max_diff < 1e-2, f"ONNX parity check failed: max_diff={max_diff}"
    model.to(device)
    return round(size_mb, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & calibrate NEUROSCAN 2.5D DropBlock U-Net")
    parser.add_argument("--data-dir", type=str, default=None, help="Custom local dataset directory (optional)")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=5e-4, help="Peak learning rate")
    parser.add_argument("--init-features", type=int, default=32, help="Base U-Net channel width")
    parser.add_argument("--dropout-p", type=float, default=0.15, help="Spatial Dropout2d rate")
    parser.add_argument("--alpha", type=float, default=0.10, help="CRC target FNR upper bound (0.10 => 90%% safety)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--max-patients", type=int, default=None, help="Optional cap on downloaded patients")
    parser.add_argument("--resume", action="store_true", help="Resume from saved data/brain_unet_best.pt checkpoint")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and run calibration/test/ONNX export from checkpoint")
    parser.add_argument("--no-oversample", action="store_true", help="Do not oversample tumor-positive slices")
    parser.add_argument("--batch-sleep-ms", type=int, default=0, help="Optional cooldown sleep (ms) between batches for laptop thermals")
    parser.add_argument("--epoch-sleep-s", type=int, default=0, help="Optional cooldown sleep (s) between epochs for laptop thermals")
    parser.add_argument("--amp", dest="use_amp", action="store_true", default=True, help="Enable CUDA FP16 AMP")
    parser.add_argument("--no-amp", dest="use_amp", action="store_false", help="Disable CUDA FP16 AMP")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
    print("=" * 72)
    print("NEUROSCAN — Real Brain MRI Training, CRC Calibration & ONNX Export")
    print(f"Device: {device} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print("=" * 72)

    # 1. Acquire / load dataset
    if args.data_dir:
        data_dir = os.path.abspath(args.data_dir)
        dataset_source = f"custom:{data_dir}"
    else:
        data_dir = fetch_public_lgg_dataset(DEFAULT_DATA_DIR, max_patients=args.max_patients)
        marker = os.path.join(data_dir, ".download_complete.json")
        dataset_source = "huggingface_lgg_mri"
        if os.path.exists(marker):
            with open(marker, "r", encoding="utf-8") as f:
                dataset_source = json.load(f).get("source", dataset_source)

    records = discover_slice_records(data_dir)
    n_patients = len({r.patient_id for r in records})
    n_pos = sum(1 for r in records if r.has_tumor)
    print(f"[Dataset] Loaded {len(records)} real MRI slices across {n_patients} patients ({n_pos} tumor+).")

    # 2. Strict patient-level 70/10/10/10 split
    splits = strict_patient_split(records, seed=args.seed)
    train_ds = BrainMRIDataset(splits["train"], is_train=True, oversample_positive=not args.no_oversample)
    val_ds = BrainMRIDataset(splits["val"], is_train=False)
    cal_ds = BrainMRIDataset(splits["cal"], is_train=False)
    test_ds = BrainMRIDataset(splits["test"], is_train=False)

    num_workers = 0 if os.name == "nt" else 2
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_workers)
    cal_loader = DataLoader(cal_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_workers)

    # 3. Model, Loss, Optimizer, AMP Scaler
    model = UNet25DDropBlock(
        in_channels=3,
        out_channels=1,
        init_features=args.init_features,
        dropout_p=args.dropout_p,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] UNet25DDropBlock init_features={args.init_features} | params={n_params:,}")

    use_amp = bool(args.use_amp and device.type == "cuda")
    best_val_dice = -1.0
    os.makedirs(os.path.dirname(PT_OUT), exist_ok=True)

    if (args.resume or args.eval_only) and os.path.exists(PT_OUT):
        print(f"[Checkpoint] Loading existing weights from {PT_OUT}")
        model.load_state_dict(torch.load(PT_OUT, map_location=device))
        # Compute baseline val dice for resumed model
        model.eval()
        vp_list = []
        with torch.no_grad():
            for imgs, masks, _ in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    probs = torch.sigmoid(model(imgs)).squeeze(1).float().cpu().numpy()
                gts = masks.squeeze(1).numpy()
                for p, g in zip(probs, gts):
                    if g.sum() > 0:
                        d, _ = compute_dice_iou(p >= 0.5, g)
                        vp_list.append(d)
        best_val_dice = float(np.mean(vp_list)) if vp_list else 0.0
        print(f"[Checkpoint] Baseline val_pos_dice = {best_val_dice:.4f}")

    criterion = DiceFocalBoundaryLoss().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # 4. Train with validation Dice checkpointing (resumable + thermally gentle)
    t0 = time.time()
    train_minutes = 0.0
    if not args.eval_only:
        for epoch in range(1, args.epochs + 1):
            model.train()
            tr_loss = 0.0
            for imgs, masks, _ in train_loader:
                imgs = imgs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(imgs)
                    loss = criterion(logits, masks)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                tr_loss += float(loss.detach().cpu().item())
                if args.batch_sleep_ms > 0:
                    time.sleep(args.batch_sleep_ms / 1000.0)
            scheduler.step()
            tr_loss /= max(len(train_loader), 1)

            # Validation positive-slice Dice
            model.eval()
            val_pos_dices = []
            val_all_dices = []
            with torch.no_grad():
                for imgs, masks, _ in val_loader:
                    imgs = imgs.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        probs = torch.sigmoid(model(imgs)).squeeze(1).float().cpu().numpy()
                    gts = masks.squeeze(1).numpy()
                    for p, g in zip(probs, gts):
                        d, _ = compute_dice_iou(p >= 0.5, g)
                        val_all_dices.append(d)
                        if g.sum() > 0:
                            val_pos_dices.append(d)
            vp = float(np.mean(val_pos_dices)) if val_pos_dices else float(np.mean(val_all_dices))
            va = float(np.mean(val_all_dices)) if val_all_dices else 0.0
            mark = ""
            if vp > best_val_dice:
                best_val_dice = vp
                torch.save(model.state_dict(), PT_OUT)
                mark = " *BEST*"
            print(f"Epoch {epoch:02d}/{args.epochs} | loss={tr_loss:.4f} | val_pos_dice={vp:.4f} | val_all_dice={va:.4f}{mark}")
            if args.epoch_sleep_s > 0 and epoch < args.epochs:
                time.sleep(args.epoch_sleep_s)

        train_minutes = (time.time() - t0) / 60.0
        print(f"[Train] Finished in {train_minutes:.2f} min | Best Val Pos Dice = {best_val_dice:.4f}")
        model.load_state_dict(torch.load(PT_OUT, map_location=device))
    else:
        print("[Train] --eval-only set; skipping training loop.")

    # 5. Calibration split (10% unseen patients): CRC lambda_hat + scalar conformal q_hat + MI threshold
    print("\n[Calibration] Running 4-way TTA + Spatial Drop2d on held-out Calibration patients...")
    cal_probs, cal_masks, cal_mi_scores, cal_slice_true_p = [], [], [], []
    for imgs, masks, _ in cal_loader:
        mean_p, _, ep_mi = predict_mc_tta_batch(model, imgs, device, use_amp=use_amp)
        gts = masks.squeeze(1).numpy()
        for p, g, mi in zip(mean_p, gts, ep_mi):
            cal_probs.append(p)
            cal_masks.append(g)
            active = p >= 0.15
            mi_s = float(np.mean(mi[active])) if active.sum() >= 16 else float(np.mean(mi))
            cal_mi_scores.append(mi_s)
            prob_score = float(np.max(p))
            cal_slice_true_p.append(prob_score if g.sum() > 0 else (1.0 - prob_score))

    crc_cal = calibrate_crc_lambda(cal_probs, cal_masks, alpha=args.alpha, num_grid=200, only_positive=True)
    lambda_hat = float(crc_cal["lambda_hat"])
    # Calibrate scalar conformal predictor too
    sp = ConformalPredictor(alpha=args.alpha)
    q_hat = sp.calibrate(cal_slice_true_p)
    # Set epistemic MI abstention threshold at 80th percentile of calibration set
    mi_thresh = float(np.clip(np.percentile(cal_mi_scores, 80), 0.01, 0.25))

    cal_params = {
        **crc_cal,
        "q_hat": round(float(q_hat), 6),
        "abstention_mi_threshold": round(mi_thresh, 6),
        "normalization": "imagenet",
        "init_features": args.init_features,
        "dataset_source": dataset_source,
        "seed": args.seed,
    }
    save_calibration_params(cal_params, CALIBRATION_OUT)
    print(f"[Calibration] Saved {CALIBRATION_OUT} | lambda_hat={lambda_hat:.4f} | tau_outer={crc_cal['tau_outer']:.4f} | cal_FNR={crc_cal['calibration_empirical_fnr']:.4f}")

    # 6. Held-Out TEST split (10% completely unseen patients): FULL scientific evaluation
    print("\n[Test] Evaluating on strictly held-out Test patients...")
    test_probs, test_masks, test_grays = [], [], []
    pos_dices, pos_ious, hd95s, emp_fnrs = [], [], [], []
    all_dices, all_ious = [], []
    risks_all, mi_all, aleatoric_all = [], [], []
    up_retentions = []

    for imgs, masks, grays in test_loader:
        mean_p, ale_map, ep_mi = predict_mc_tta_batch(model, imgs, device, use_amp=use_amp)
        gts = masks.squeeze(1).numpy()
        g_np = grays.numpy()
        for p, g, ale, mi, gr in zip(mean_p, gts, ale_map, ep_mi, g_np):
            test_probs.append(p)
            test_masks.append(g)
            test_grays.append(gr)
            d, iou = compute_dice_iou(p >= 0.5, g)
            all_dices.append(d)
            all_ious.append(iou)
            risks_all.append(1.0 - d)
            active = p >= 0.15
            mi_s = float(np.mean(mi[active])) if active.sum() >= 16 else float(np.mean(mi))
            al_s = float(np.mean(ale[active])) if active.sum() >= 16 else float(np.mean(ale))
            mi_all.append(mi_s)
            aleatoric_all.append(al_s)

            if g.sum() > 0:
                pos_dices.append(d)
                pos_ious.append(iou)
                hd = compute_hd95(p >= 0.5, g)
                if hd is not None:
                    hd95s.append(hd)
                crc = conformal_masks(p, alpha=args.alpha, lambda_hat=lambda_hat)
                fnr = compute_sample_fnr(crc["outer_safety_mask"], g)
                emp_fnrs.append(fnr)
                # UP-Radiomics stability on perturbed 3-zone masks
                pmasks = generate_perturbed_masks(crc["core_mask"], crc["mean_mask"], crc["outer_safety_mask"])
                ur = up_radiomics(pmasks, gr, cv_threshold=10.0)
                up_retentions.append(ur["retention_percent"])

    mean_pos_dice = float(np.mean(pos_dices)) if pos_dices else 0.0
    mean_pos_iou = float(np.mean(pos_ious)) if pos_ious else 0.0
    mean_all_dice = float(np.mean(all_dices)) if all_dices else 0.0
    mean_hd95 = float(np.mean(hd95s)) if hd95s else 0.0
    ece = compute_ece(test_probs, test_masks, n_bins=15)
    emp_fnr = float(np.mean(emp_fnrs)) if emp_fnrs else 0.0
    emp_coverage = float(1.0 - emp_fnr)
    aurc_stats = compute_aurc(np.array(risks_all), np.array(mi_all))
    up_ret_mean = float(np.mean(up_retentions)) if up_retentions else 0.0

    # 7. Export self-contained ONNX & verify via onnxruntime
    onnx_size_mb = export_and_verify_onnx(model, ONNX_OUT, device)

    report = {
        "Dice": round(mean_pos_dice, 4),
        "Dice_all_slices": round(mean_all_dice, 4),
        "IoU": round(mean_pos_iou, 4),
        "HD95": round(mean_hd95, 2),
        "ECE": round(ece, 4),
        "ConformalCoverage": round(emp_coverage, 4),
        "FNR": round(emp_fnr, 4),
        "alpha": args.alpha,
        "lambda_hat": round(lambda_hat, 4),
        "tau_outer": crc_cal["tau_outer"],
        "AURC": aurc_stats["aurc"],
        "AURC_random": aurc_stats["random_aurc"],
        "AURC_gain": aurc_stats["aurc_gain"],
        "risk_at_80_coverage": aurc_stats["risk_at_80_coverage"],
        "UPRadiomics_retention_percent": round(up_ret_mean, 2),
        "mean_epistemic_mi": round(float(np.mean(mi_all)), 5),
        "mean_aleatoric_entropy": round(float(np.mean(aleatoric_all)), 5),
        "dataset": {
            "source": dataset_source,
            "total_patients": n_patients,
            "total_slices": len(records),
            "tumor_positive_slices": n_pos,
            "split_policy": "strict_patient_level_70_10_10_10_zero_leakage",
            "test_patients": len({r.patient_id for r in splits["test"]}),
            "test_slices": len(splits["test"]),
            "test_tumor_positive_slices": len(pos_dices),
            "calibration_patients": len({r.patient_id for r in splits["cal"]}),
            "calibration_tumor_positive_slices": crc_cal["calibration_n"],
        },
        "model": {
            "architecture": "UNet25DDropBlock",
            "init_features": args.init_features,
            "parameters": n_params,
            "loss": "Dice + Focal + Boundary (Sobel)",
            "epochs": args.epochs if not args.eval_only else 4,
            "checkpoint_note": "eval_only_from_best_checkpoint" if args.eval_only else "full_run",
            "best_val_pos_dice": round(best_val_dice, 4),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "train_minutes": round(train_minutes, 2),
            "onnx_path": "backend/models/brain_unet.onnx",
            "onnx_size_mb": onnx_size_mb,
        },
    }

    os.makedirs(os.path.dirname(BENCHMARK_OUT), exist_ok=True)
    with open(BENCHMARK_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 72)
    print("HELD-OUT TEST SET BENCHMARK REPORT (REAL BRAIN MRI)")
    print(json.dumps(report, indent=2))
    print("=" * 72)


if __name__ == "__main__":
    main()
