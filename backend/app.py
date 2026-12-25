"""
Hugging Face Spaces entrypoint for NEUROSCAN Backend API.

Mounts a lightweight Gradio status card at `/gradio` on top of the main FastAPI
application so all `/api/v1/*`, `/`, and `/docs` endpoints remain served directly at:
    https://yashasvi2007-neuroscan-backend.hf.space
"""
from __future__ import annotations

import os

import gradio as gr
import uvicorn

from main import app as fastapi_app
from models.organ_registry import organ_router

FRONTEND_URL = "https://ai-health-alpha.vercel.app"
SPACE_API_URL = "https://yashasvi2007-neuroscan-backend.hf.space"


def _status_markdown() -> str:
    organs = organ_router.get_registry_status()
    rows = "\n".join(
        f"| `{o['organ']}` | {o['display_name']} | "
        f"{'Available (`' + o['model_file'] + '`)' if o['available'] else 'Unavailable (HTTP 404 guard)'} |"
        for o in organs
    )
    return (
        "# NEUROSCAN Core API v2.0\n\n"
        "Status: **Online** (FastAPI + ONNX Runtime CPU + 3-Zone Conformal Risk Control)\n\n"
        f"- **Frontend Workstation (Vercel):** [{FRONTEND_URL}]({FRONTEND_URL})\n"
        f"- **API Base URL:** `{SPACE_API_URL}/api/v1`\n"
        f"- **Swagger / OpenAPI Docs:** [{SPACE_API_URL}/docs]({SPACE_API_URL}/docs)\n"
        f"- **Organ Registry:** [`GET /api/v1/organs`]({SPACE_API_URL}/api/v1/organs)\n"
        f"- **Held-Out Benchmarks:** [`GET /api/v1/benchmarks`]({SPACE_API_URL}/api/v1/benchmarks)\n\n"
        "### Strict Multi-Organ Registry\n\n"
        "| Organ | Task | Status |\n"
        "| :--- | :--- | :--- |\n"
        f"{rows}\n\n"
        "> *Research & educational prototype only — not clinically validated for diagnosis.*"
    )


with gr.Blocks(title="NEUROSCAN Backend API Status") as demo:
    status_box = gr.Markdown(value=_status_markdown())
    refresh_btn = gr.Button("Refresh Registry Status")
    refresh_btn.click(fn=_status_markdown, outputs=status_box)

app = gr.mount_gradio_app(fastapi_app, demo, path="/gradio")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 7860)))
