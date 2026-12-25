<div align="center">

# 🧠 NEUROSCAN

### Uncertainty-Aware Brain MRI Segmentation with 3-Zone Conformal Risk Control, Perturbation-Stable Radiomics & Selective Abstention

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.128-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.12%20CUDA%2013.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-29.61%20MB-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Next.js](https://img.shields.io/badge/Next.js-16%20%2F%20TypeScript-000000?logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![Conformal Risk Control](https://img.shields.io/badge/CRC-95.05%25%20Empirical%20Coverage-10B981)](#1-3-zone-conformal-risk-control-crc)
[![Research Prototype](https://img.shields.io/badge/Status-Non--Clinical%20Research%20Prototype-F59E0B)](#medical-research-disclaimer)

> **⚠️ Non-Clinical Research & Educational Prototype Only** — NEUROSCAN is NOT cleared, approved, or clinically validated for medical diagnosis, surgical planning, or treatment decisions. All outputs are for machine learning and uncertainty quantification research only.

</div>

---

## Live Cloud Deployment

| Service | Platform | Live URL |
| :--- | :--- | :--- |
| **Frontend Workstation** | Vercel (Next.js 16) | [https://ai-health-alpha.vercel.app](https://ai-health-alpha.vercel.app) |
| **Backend Core API** | Hugging Face Spaces (**16 GB RAM Free Tier**) | [https://yashasvi2007-neuroscan-backend.hf.space](https://yashasvi2007-neuroscan-backend.hf.space) |
| **Interactive API Docs** | Hugging Face Spaces (Swagger / OpenAPI) | [https://yashasvi2007-neuroscan-backend.hf.space/docs](https://yashasvi2007-neuroscan-backend.hf.space/docs) |
| **Gradio Status Card** | Hugging Face Spaces (`/gradio`) | [https://yashasvi2007-neuroscan-backend.hf.space/gradio](https://yashasvi2007-neuroscan-backend.hf.space/gradio) |
| **HF Space Repository** | Hugging Face | [YASHASVI2007/neuroscan-backend](https://huggingface.co/spaces/YASHASVI2007/neuroscan-backend) |

### Deploying / Updating the Hugging Face Space (`16 GB RAM Free Tier`)

> Render's 512 MB RAM Free Tier runs out of memory on full 3D volumetric stacks. Hugging Face Spaces gives **2 vCPU / 16 GB RAM** free with zero CUDA wheels required.

1. **Space setup:** [huggingface.co/spaces/YASHASVI2007/neuroscan-backend](https://huggingface.co/spaces/YASHASVI2007/neuroscan-backend) (`CPU basic · 2 vCPU · 16 GB RAM`, Free).
   - **Docker SDK:** `Dockerfile` runs `uvicorn app:app --host 0.0.0.0 --port 7860` (set `sdk: docker` and `app_port: 7860` in the Space `README.md` YAML header).
   - **Gradio SDK:** `app.py` mounts the Gradio status card at `/gradio` and serves all FastAPI `/api/v1/*` routes on port `7860` directly.
2. **Upload / push the contents of `backend/`** to the Space root (including `app.py`, `main.py`, `Dockerfile`, `.dockerignore`, `requirements.txt`, `models/brain_unet.onnx`, `models/calibration_params.json`, `evaluation/benchmark_report.json`, `routers/`, and `services/`).
3. **Verify health endpoints** once running:
   - `GET https://yashasvi2007-neuroscan-backend.hf.space/` → `{"status": "online", ...}`
   - `GET https://yashasvi2007-neuroscan-backend.hf.space/api/v1/organs` → `"BRAIN": {"available": true}`
   - `GET https://yashasvi2007-neuroscan-backend.hf.space/docs` → Swagger UI
   - `GET https://yashasvi2007-neuroscan-backend.hf.space/gradio` → Gradio status card
4. **Vercel frontend env** (`https://ai-health-alpha.vercel.app`):
   - Production defaults to `https://yashasvi2007-neuroscan-backend.hf.space/api/v1` automatically via `frontend/src/lib/api.ts`, or set explicitly in **Vercel → Environment Variables**:
     ```env
     NEXT_PUBLIC_API_URL=https://yashasvi2007-neuroscan-backend.hf.space/api/v1
     ```

> **Optional Backend Env Vars (HF Space → Settings → Variables):**
> `ORT_INTRA_OP_NUM_THREADS` (default `2`), `INFERENCE_TTA_PASSES` (default `4`, set `8` for 2× per orientation), `VOLUME_BATCH_SIZE` (default `8`), `CORS_ORIGINS` (comma-separated extra origins; `https://ai-health-alpha.vercel.app`, `https://ai-health*.vercel.app`, `https://yashasvi2007-neuroscan-backend.hf.space`, `https://*.hf.space`, and `http://localhost:3000` are already allowed).

---

## Live Dashboard Preview

Real, unedited captures from the live running Next.js + FastAPI + ONNX Runtime stack analyzing an **unseen held-out TCGA-LGG Brain MRI patient** (`TCGA_DU_7298`, slice `11`) and enforcing OOD/organ safety guards:

### 1. 3D Volumetric + Multi-Planar (`Axial | Coronal | Sagittal`) Tumor Pinpoint View
![NEUROSCAN 3D Volumetric + MPR Quad View](docs/screenshots/volume_3d_mpr_quad.png)
*Bulk multi-slice upload of an entire **64-file TCGA-LGG patient folder** (`TCGA_DU_7298_19910324`: 32 MRI slices shuffled out of order + 32 `*_mask.tif` files auto-skipped). The workstation auto-sorts into anatomical Z-order, runs batched 2.5D ONNX inference + 3-Zone CRC in **~7.6 s** on CPU, encodes the full `32×256×256` volume compactly (`1.01 MB` intensity + `22.9 KB` lossless mask via gzip), and renders a 360°-rotatable 3D volumetric brain/tumor pinpoint synchronized with **Axial, Coronal, and Sagittal** crosshair planes, tumor-presence Z-scrubber ticks, and the **3D Tumor Pinpoint** inspector (`Left Frontoparietal`, centroid `(167.8, 134.2, 12.4)`, peak slice `#13`, range `#8–#19`, `94.32 cm³` mean volume).*

### 2. Full-Viewport Axial Stack Mode (with Synchronized Z-Scrubber)
![NEUROSCAN Axial Stack View](docs/screenshots/volume_axial_stack.png)
*Switch cleanly between `3D Volume + MPR Quad View` and `Axial Stack` to inspect any slice at full magnification with clickable crosshairs and area-scaled tumor indicator ticks along the Z-scrubber.*

### 3. Single-Slice Clinical PACS Workstation — 3-Zone CRC, Uncertainty & UP-Radiomics Table
![NEUROSCAN Clinical PACS Workstation](docs/screenshots/dashboard_crc_hero.png)
*Single-viewport split radiology workstation (`Scan Analysis` tab): large dark DICOM-style viewport with `Core` / `Mean` / `90% Safety` / `Uncertainty` toggles and opacity slider, paired with the structured right inspector (`Peak Tumor Prob`, `Empirical FNR Bound ≤ 10%`, `Epistemic MI`, `Aleatoric Entropy`, 3-zone areas, compact `UP-Radiomics` table with `CV ≤ 10%` filter, and collapsible grounded Q&A drawer).*

### 4. Dedicated Persistent Radiologist Review Queue (`Review Queue` Tab)
![NEUROSCAN Radiologist Review Queue](docs/screenshots/up_radiomics_and_queue.png)
*Tabular SQLite-backed review queue capturing OOD rejections and high-epistemic scans with explicit disposition actions (`Confirm` / `Benign` / `Repeat`).*

### 5. Strict Multi-Organ Registry — Zero Silent Fallback Guard
![NEUROSCAN Strict Multi-Organ HTTP 404 Guard](docs/screenshots/strict_organ_404_guard.png)
*Selecting an organ without dedicated ONNX weights (`Lung CT [Unavailable]`, `Liver CT`, `Prostate MRI`) returns an explicit HTTP 404 error banner instead of silently falling back to Brain MRI weights.*

---

## System Architecture & Inference Pipeline

```mermaid
flowchart LR
    A["2.5D MRI Input<br/>[z-1, z, z+1] / 3ch MRI<br/>(2D single-slice fallback)"] --> B["Magic-Byte &<br/>Path-Traversal Validator<br/>(PNG / JPEG / TIFF / DICOM)"]
    B -->|Invalid| B_ERR["HTTP 400 Rejected"]
    B -->|Valid| C["OOD / Modality Gate<br/>(Blank & RGB Chromaticity<br/>+ Background Fraction)"]
    C -->|Non-Scan / OOD| Q["SQLite Radiologist<br/>Review Queue<br/>(HTTP 422 Persisted)"]
    C -->|Pass| D["Strict Organ Registry<br/>(Zero Cross-Organ Fallback)"]
    D -->|Missing Weights| D_ERR["HTTP 404 Explicit Error"]
    D -->|brain_unet.onnx| E["4-Way TTA × Perturbation<br/>2.5D DropBlock U-Net<br/>(ONNX Runtime, 8 Passes)"]
    E --> F["3-Zone Conformal Risk Control<br/>Core ⊆ Mean ⊆ Outer Safety<br/>(Calibrated λ̂, E[FNR] ≤ α)"]
    E --> G["BALD Uncertainty Decomposition<br/>Aleatoric E[H(p)] vs.<br/>Epistemic MI = H(E[p]) − E[H(p)]"]
    F --> H["UP-Radiomics Engine<br/>5 Perturbed Masks<br/>CV ≤ 10% Stability Filter"]
    G -->|High Epistemic MI| Q
    F --> I["Next.js Dashboard &<br/>ReportLab PDF Export"]
    G --> I
    H --> I
```

---

## The Three Novel Research Pillars

### 1. 3-Zone Conformal Risk Control (`CRC`)
- **Plain English**: Standard segmentation models output a single hard boundary that can silently miss infiltrative tumor edges. NEUROSCAN outputs three **strictly nested confidence zones**—a **Definite Core** (Red), an **Expected Mean** (Amber), and a statistically calibrated **Outer Safety Margin** (Emerald)—guaranteed on unseen patients to keep missed-tumor rate (False Negative Rate) at or below your chosen risk budget $\alpha$ (default `10%`, targeting `90%` safety coverage).
- **Mathematics** (Angelopoulos et al., 2024): Given a held-out calibration set of $n$ tumor-positive slices and nested sets $C_\lambda(x) = \{u : p(u \mid x) \ge 1 - \lambda\}$ with bounded non-increasing loss $L_i(\lambda) = \text{FNR}(C_\lambda(x_i), y_i) \in [0, 1]$, we choose the smallest $\hat{\lambda}$ satisfying:
  $$\frac{n}{n+1}\,\hat{R}_n(\hat{\lambda}) + \frac{1}{n+1} \le \alpha, \qquad \hat{R}_n(\lambda) = \frac{1}{n}\sum_{i=1}^n L_i(\lambda)$$
  guaranteeing finite-sample risk control $\mathbb{E}[\text{FNR}(C_{\hat{\lambda}}(X_{n+1}), Y_{n+1})] \le \alpha$ under exchangeability. Strict nesting is enforced at inference: $\text{Core} \subseteq \text{Mean} \subseteq \text{Outer}$.
- **Implementation**: [`backend/services/conformal_crc.py`](backend/services/conformal_crc.py), [`backend/models/calibration_params.json`](backend/models/calibration_params.json).

### 2. Uncertainty-Propagated Perturbation Radiomics (`UP-Radiomics`)
- **Plain English**: Radiomics biomarkers (entropy, variance, GLCM contrast, ROI area) can swing wildly when the tumor boundary shifts by just a few pixels. NEUROSCAN evaluates every feature across **5 perturbed masks** (Definite Core, eroded mean, mean, dilated mean, and Outer Safety Margin) and automatically labels unstable biomarkers as **`Filtered: Boundary-Unstable`** when their Coefficient of Variation exceeds `10%`.
- **Mathematics**: Across mask ensemble $\mathcal{M} = \{M_1, \dots, M_5\}$ over image $I$, each feature $f_k$ reports:
  $$\mu_k = \frac{1}{|\mathcal{M}|}\sum_{m \in \mathcal{M}} f_k(I, m), \qquad \sigma_k = \sqrt{\frac{1}{|\mathcal{M}|}\sum_{m \in \mathcal{M}} (f_k(I, m) - \mu_k)^2}, \qquad \text{CV}_k(\%) = \frac{\sigma_k}{|\mu_k| + \epsilon}\times 100$$
  Features are marked **Stable** iff $\text{CV}_k \le 10\%$, preventing brittle edge-sensitive biomarkers from polluting downstream modeling.
- **Implementation**: [`backend/services/up_radiomics.py`](backend/services/up_radiomics.py).

### 3. Strict Multi-Organ Registry, Magic-Byte/OOD Gate & Selective Abstention
- **Plain English**: A clinical AI system should **never guess silently** when given the wrong file, a non-medical photo, an unsupported organ, or an ambiguous scan it has never seen before. NEUROSCAN validates file magic bytes, rejects blank or natural RGB photos via an OOD gate, blocks cross-organ fallback with explicit HTTP 404 responses, and routes high-epistemic scans to a persistent **SQLite Radiologist Review Queue** (`Confirm Tumor`, `Benign`, `Repeat`).
- **Mathematics (BALD Mutual Information)**: Across $T$ aligned forward passes (`4-way TTA × perturbation` in ONNX; `4-way TTA + Spatial Dropout2d` during PyTorch calibration/evaluation), total predictive entropy decomposes additively into irreducible **aleatoric data ambiguity** and reducible **epistemic model uncertainty**:
  $$\underbrace{I(y;\theta \mid x)}_{\text{Epistemic MI}} = \underbrace{H\!\left(\frac{1}{T}\sum_{t=1}^T p_t\right)}_{\text{Predictive Entropy}} - \underbrace{\frac{1}{T}\sum_{t=1}^T H(p_t)}_{\text{Aleatoric Entropy}} \ge 0$$
- **Implementation**: [`backend/models/organ_registry.py`](backend/models/organ_registry.py), [`backend/services/upload_validator.py`](backend/services/upload_validator.py), [`backend/services/ood_gate.py`](backend/services/ood_gate.py), [`backend/services/abstention_queue.py`](backend/services/abstention_queue.py).

---

## Verified Held-Out TCGA-LGG Benchmark Results

All metrics below are computed directly by [`backend/training/train_and_calibrate_mri.py`](backend/training/train_and_calibrate_mri.py) and stored verbatim in [`backend/evaluation/benchmark_report.json`](backend/evaluation/benchmark_report.json).

- **Dataset**: Public **TCGA-LGG Brain MRI Segmentation** (`110` unique patients, `3,929` real 3-channel MRI slices with expert FLAIR abnormality masks)
- **Split Policy**: **Strict patient-level disjoint `70 / 10 / 10 / 10`** (zero slice leakage across splits)
  - Train: `77` patients (`2,736` slices, `966` tumor+)
  - Validation: `11` patients (`276` slices, `112` tumor+)
  - Conformal Calibration: `11` patients (`429` slices, `141` tumor+)
  - Held-Out Test: `11` patients (`488` slices, `154` tumor+)
- **Model**: `UNet25DDropBlock` (`7,763,041` params, `init_features=32`, `Spatial Dropout2d`, `Dice + Focal + Sobel Boundary` loss)
- **Exported Artifact**: [`backend/models/brain_unet.onnx`](backend/models/brain_unet.onnx) — **29.61 MB** single self-contained ONNX file (`max |PyTorch − ONNXRuntime| diff = 2.86e-06`)

| Metric | Held-Out Test Value | Notes |
| :--- | :---: | :--- |
| **Dice (Tumor+ Slices)** | **`0.6804`** | `0.6778` across all `488` test slices |
| **IoU (Jaccard)** | **`0.5910`** | Mean on `154` held-out tumor+ test slices |
| **HD95** | **`23.1 px`** | 95th-percentile symmetric Hausdorff distance |
| **ECE** | **`0.0039`** | 15-bin pixel-level Expected Calibration Error |
| **Empirical Conformal Coverage** | **`95.05%` (`0.9505`)** | Exceeds `90%` CRC target ($\alpha = 0.10$) |
| **Empirical FNR (Outer Safety Margin)** | **`4.95%` (`0.0495`)** | Strictly $\le 0.10$ (`λ̂ = 0.999140`, `τ_outer = 0.000860`, area `7.95%`) |
| **Finite-Sample CRC Calibration Bound** | **`0.0993`** | Angelopoulos et al. (2024) bound (`n = 141` cal slices) |
| **AURC (BALD MI Abstention)** | **`0.09953`** | vs. `0.32217` random (**`+0.22264` AURC gain**) |
| **Risk @ 80% Coverage** | **`0.22131`** | Highest-epistemic 20% routed to review queue |
| **UP-Radiomics Retention (`CV ≤ 10%`)** | **`60.32%`** | Mean across held-out tumor+ test slices |
| **Mean Epistemic MI / Aleatoric Entropy** | **`0.14047` / `0.19080`** | Principled information-theoretic separation |

### Verified CRC Operating Curve (ONNX Runtime)

| Threshold `τ_outer` | Cal FNR (`n=141`) | Test FNR (`n=154`) | Test Coverage (`1 - FNR`) | Mean Mask Area Fraction |
| :---: | :---: | :---: | :---: | :---: |
| `0.50000` | `0.4618` | `0.2959` | `70.41%` | `1.82%` |
| `0.10000` | `0.4027` | `0.2387` | `76.13%` | `2.09%` |
| `0.01000` | `0.3204` | `0.1756` | `82.44%` | `2.56%` |
| `0.00200` | `0.2068` | `0.1112` | `88.88%` | `3.60%` |
| `0.00100` | `0.1232` | `0.0630` | `93.70%` | `7.83%` |
| **`0.00086`** *(Calibrated)* | **`0.0929`** | **`0.0495`** | **`95.05%`** | **`7.95%`** |

> **Training Provenance Note**: The shipped checkpoint was saved at **epoch 4** (`val_pos_dice = 0.6508`) on an NVIDIA GeForce RTX 4060 Laptop GPU (FP16 AMP) before a laptop thermal safeguard triggered evaluation, CRC calibration, and ONNX export (`87°C`). Resuming training for more epochs pushes Dice substantially higher while automatically recalibrating and re-exporting `brain_unet.onnx`.

---

## Quick Start

### 1. Backend (FastAPI + ONNX Runtime)
```bash
cd backend
uvicorn main:app --reload --port 8000
```
API docs: `http://localhost:8000/docs`

### 2. Frontend (Next.js 16 + TypeScript)
```bash
cd frontend
npm install
npm run build
npm run start -- -p 3000
```
Dashboard: `http://localhost:3000`

### 3. Tests
```bash
cd backend
python -m pytest -v   # 36/36 passing
```

---

## Bulk Multi-Slice Volumetric Inference (`POST /api/v1/analyze-volume`)

Single-slice analysis (`POST /api/v1/analyze`) remains fully preserved alongside the volumetric stack endpoint:

- **Bulk Upload & Auto-Filtering**: Accepts `files: List[UploadFile]` (`.dcm`, `.tif`/`.tiff`, `.png`, `.jpg` — including entire patient folders via drag-and-drop or **Select Patient Folder**). Automatically skips ground-truth `*_mask` / `*_seg` / `*_label` files and non-imaging sidecars.
- **Anatomical Z-Order Assembly**: Sorts slices by DICOM `SliceLocation` / `ImagePositionPatient[2]` → DICOM `InstanceNumber` → trailing numeric filename index (e.g., `_1.tif` → `_2.tif` ... `_32.tif`) → natural lexicographical order.
- **True 2.5D Tensor Construction & Batched ONNX Inference**: Builds `[z-1, z, z+1]` 3-channel tensors with edge clamping for grayscale stacks (`2.5D_triplet`), preserves 3-channel multimodal inputs (pre/FLAIR/post) for TCGA-style RGB MRI stacks (`2.5D_multimodal_stack`, verified `~0.85` Dice vs `~0.29` Dice when collapsing channels), and applies Z-neighbor probability consistency smoothing across the sorted `(Z, H, W)` volume.
- **3D Tumor Pinpoint Summary**: Uses 3D connected-component analysis to isolate the primary lesion mass from disconnected edge artifacts and reports 3D centroid `(x, y, z)`, affected slice range `[z_start, z_end]`, `peak_slice_index`, Core / Mean / 90% Outer Safety volumes in `cm³` (DICOM voxel spacing or documented `1×1×3 mm` calibration), and radiological hemisphere/region label.
- **Compact 60fps MPR & 3D Streaming**: Encodes intensity and lossless nested 3-zone mask volumes (`0=bg, 1=outer, 2=mean, 3=core`) with gzip + base64; the Next.js frontend decodes directly in-browser via `DecompressionStream('gzip')` for smooth 360° 3D rotation and synchronized **Axial / Coronal / Sagittal** crosshair scrubbing.

---

## RTX 4060 Training, Resuming & Custom Datasets

The pipeline in [`backend/training/train_and_calibrate_mri.py`](backend/training/train_and_calibrate_mri.py) supports both automatic public **TCGA-LGG** fetching and any local BraTS / TCIA / hospital dataset (`images/` + `masks/` or patient subdirectories with `*_mask.tif`).

```bash
# Auto-fetch public TCGA-LGG Brain MRI dataset into gitignored data/mri_dataset/ and train:
python backend/training/train_and_calibrate_mri.py --epochs 25 --batch-size 16

# Resume training from data/brain_unet_best.pt with laptop thermal pacing (recommended on RTX 4060 Laptop):
.venv-cuda/Scripts/python.exe -u backend/training/train_and_calibrate_mri.py \
  --data-dir data/mri_dataset/kaggle_3m \
  --resume --no-oversample \
  --batch-size 8 --lr 0.0003 \
  --batch-sleep-ms 10 --epoch-sleep-s 10 \
  --epochs 12

# Train on a custom local dataset directory:
python backend/training/train_and_calibrate_mri.py --data-dir /path/to/custom_mri --epochs 40

# Re-run CRC calibration, test evaluation & ONNX export only from saved checkpoint:
.venv-cuda/Scripts/python.exe -u backend/training/train_and_calibrate_mri.py \
  --data-dir data/mri_dataset/kaggle_3m --eval-only --batch-size 8
```

---

## Repository Structure

```text
NEUROSCAN-main/
├── backend/
│   ├── evaluation/
│   │   ├── benchmark.py               # Verified JSON benchmark loader (no hardcoded mocks)
│   │   └── benchmark_report.json      # Tracked held-out TCGA-LGG test metrics & CRC curve
│   ├── fl/                            # Federated learning client/server (DiceBCE fixed)
│   ├── models/
│   │   ├── brain_unet.onnx            # Tracked 29.61 MB single-file ONNX model
│   │   ├── calibration_params.json    # Tracked calibrated CRC lambda_hat & thresholds
│   │   ├── inference.py               # 2.5D/3ch TTA, BALD MI, CRC, UP-Radiomics engine
│   │   ├── organ_registry.py          # Strict zero-fallback multi-organ ONNX registry
│   │   └── unet_25d.py                # UNet25DDropBlock & DiceFocalBoundaryLoss
│   ├── routers/
│   │   ├── analysis.py                # /analyze, /analyze-volume, /organs, /benchmarks, /review-queue, /report
│   │   ├── comparison.py              # Temporal scan comparison & VDT
│   │   └── vqa.py                     # Grounded SSE clinical research Q&A
│   ├── services/
│   │   ├── abstention_queue.py        # Persistent SQLite Radiologist Review Queue
│   │   ├── conformal_crc.py           # Exact finite-sample CRC & 3-zone RGBA overlay
│   │   ├── ood_gate.py                # Decoded pixel OOD / non-scan gate
│   │   ├── report_generator.py        # ReportLab PDF with embedded CRC PNG & UP-Radiomics
│   │   ├── up_radiomics.py            # Multi-mask perturbation CV% radiomics filter
│   │   ├── upload_validator.py        # Magic-byte & path-traversal validator
│   │   └── volume_assembly.py         # Auto Z-sort, _mask filter, 2.5D stack, 3D pinpoint, gzip codec
│   ├── tests/                         # 36 comprehensive pytest checks (incl. volumetric 2.5D & 3D)
│   └── training/
│       └── train_and_calibrate_mri.py # End-to-end training, CRC calibration & ONNX export
├── docs/screenshots/                  # Live UI screenshots embedded in this README
└── frontend/src/
    ├── app/page.tsx                   # Main Next.js 16 workstation (single-slice + bulk 3D volume)
    └── components/                    # PacsViewport, MprQuadViewport, Volume3DCanvas, volumeUtils, Queue, VQA
```

---

## Medical Research Disclaimer

**NEUROSCAN is strictly a research and educational prototype.** It is **not** a medical device, has **not** undergone FDA/CE/regulatory clearance, and has **not** been clinically validated for prospective patient care. Statistical guarantees from Conformal Risk Control depend on exchangeability between calibration and target scan distributions and can fail under severe scanner, protocol, or demographic domain shift. Always consult a qualified radiologist or licensed physician for clinical interpretation.
