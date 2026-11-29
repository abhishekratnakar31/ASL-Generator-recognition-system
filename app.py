"""Hugging Face Spaces (Gradio SDK) entrypoint wrapping SignPulse FastAPI + Web UI."""

import os

import gradio as gr
import uvicorn

from backend.app.main import app as fastapi_app

# Remove FastAPI's root "/" route so Gradio owns "/" for HF Spaces health checks,
# while "/app", "/health", "/docs", "/frontend/*", and "/api/v1/*" remain active.
fastapi_app.router.routes = [
    r for r in fastapi_app.router.routes if getattr(r, "path", None) != "/"
]

with gr.Blocks(title="SignPulse • ASL Recognition & Generation") as demo:
    gr.HTML(
        """
        <div style="width:100%; height:94vh; margin:0; padding:0; overflow:hidden;">
            <iframe
                src="/app"
                allow="camera; microphone; autoplay; clipboard-write"
                style="width:100%; height:100%; border:none; border-radius:8px;"
            ></iframe>
        </div>
        """
    )

app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
