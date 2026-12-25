import os
import uvicorn
import gradio as gr
from main import app as fastapi_app

try:
    import spaces

    @spaces.GPU
    def gpu_warmup():
        return "ready"
except Exception:
    pass

with gr.Blocks(title="NeuroScan Inference API") as demo:
    gr.Markdown("## NeuroScan FastAPI + ONNX Inference Backend\nAPI active at `/api/v1/*` and Swagger docs at `/docs`.")

app = gr.mount_gradio_app(fastapi_app, demo, path="/gradio")

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
    )
