# NEUROSCAN Backend — Hugging Face Spaces (Docker SDK, 16 GB RAM Free Tier)
# Build context: backend/
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    ORT_INTRA_OP_NUM_THREADS=2 \
    ORT_INTER_OP_NUM_THREADS=1 \
    INFERENCE_TTA_PASSES=4 \
    VOLUME_BATCH_SIZE=8

# Minimal runtime shared libs for OpenCV / SimpleITK / ONNX Runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as UID 1000
RUN useradd -m -u 1000 user

WORKDIR /app

# Install CPU-only Python dependencies (no CUDA / PyTorch wheels)
COPY --chown=user:user requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

# Copy backend source and exported release artifacts
# (includes models/brain_unet.onnx, models/calibration_params.json, evaluation/benchmark_report.json)
COPY --chown=user:user . /app

# Fail fast at build time if required model/calibration artifacts are missing
RUN test -f /app/models/brain_unet.onnx \
    && test -f /app/models/calibration_params.json

USER user

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
