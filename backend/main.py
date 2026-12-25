import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import analysis, vqa, comparison

app = FastAPI(
    title="NeuroScan — Uncertainty-Aware AI Tumor Detection API",
    description=(
        "Production API: MC Dropout ensemble inference, conformal prediction, "
        "multi-organ routing, radiomics, VQA, temporal comparison, federated learning."
    ),
    version="2.0.0",
)

# Configure CORS: explicit production Vercel origin + localhost dev, merged with
# any comma-separated CORS_ORIGINS env var. Wildcard Vercel preview and Hugging
# Face Spaces origins are matched via allow_origin_regex (Starlette does not
# expand '*' inside allow_origins entries).
DEFAULT_CORS_ORIGINS = [
    "https://ai-health-alpha.vercel.app",
    "https://yashasvi2007-neuroscan-backend.hf.space",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
extra_origins = [
    origin.strip().rstrip("/")
    for origin in os.environ.get("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
allowed_origins = list(dict.fromkeys(DEFAULT_CORS_ORIGINS + extra_origins))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"^https://(ai-health.*\.vercel\.app|.*\.hf\.space)$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(analysis.router, prefix="/api/v1")
app.include_router(vqa.router, prefix="/api/v1")
app.include_router(comparison.router, prefix="/api/v1")


@app.get("/")
def read_root() -> dict:
    return {"status": "online", "message": "NeuroScan Core API v2.0 Running"}
