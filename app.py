"""Hugging Face Spaces (Gradio + ZeroGPU) entrypoint serving the original SignPulse UI."""

import time
from typing import Any

import gradio as gr

try:
    import spaces
except ImportError:

    class _DummySpaces:
        @staticmethod
        def GPU(fn: Any = None, **kwargs: Any) -> Any:
            return fn if fn is not None else (lambda f: f)

    spaces = _DummySpaces()

from backend.app.main import app as fastapi_app

CUSTOM_CSS = """
.gradio-container {
    padding: 0 !important;
    margin: 0 !important;
    max-width: 100% !important;
}
footer { display: none !important; }
"""


@spaces.GPU
def _zero_gpu_warmup() -> str:
    """Register a @spaces.GPU function required by Hugging Face ZeroGPU startup checks."""
    return "ready"


with gr.Blocks(
    title="SignPulse • ASL Recognition & Generation", css=CUSTOM_CSS
) as demo:
    gr.HTML("""
        <iframe
            src="/app"
            allow="camera; microphone; autoplay; clipboard-write"
            style="width:100%; height:95vh; min-height:850px; border:none; display:block;"
        ></iframe>
        """)
    _hidden_btn = gr.Button(visible=False)
    _hidden_out = gr.Textbox(visible=False)
    _hidden_btn.click(fn=_zero_gpu_warmup, outputs=_hidden_out)


def _attach_signpulse_routes() -> None:
    """Attach SignPulse FastAPI routes (/app, /frontend, /api/v1/*, /health) to Gradio's server."""
    server = getattr(demo, "server", None)
    config = getattr(server, "config", None)
    target_app = (
        getattr(demo, "app", None)
        or getattr(server, "app", None)
        or getattr(config, "app", None)
    )
    if target_app is None:
        print("WARNING: Could not find Gradio FastAPI app to attach SignPulse routes.")
        return

    signpulse_routes = [
        r for r in fastapi_app.router.routes if getattr(r, "path", None) != "/"
    ]
    target_app.router.routes[:0] = signpulse_routes
    print(f"✓ Attached {len(signpulse_routes)} SignPulse routes to Gradio server!")


if __name__ == "__main__":
    demo.launch(prevent_thread_lock=True)
    _attach_signpulse_routes()
    if hasattr(demo, "block_thread"):
        demo.block_thread()
    else:
        while True:
            time.sleep(3600)
