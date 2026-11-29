"""Hugging Face Spaces (Gradio 6 + ZeroGPU) entrypoint serving the original SignPulse UI."""

import os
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

from backend.app.main import app as fastapi_app  # noqa: E402

# Run SignPulse FastAPI inference on CPU (~21ms latency) so ZeroGPU's
# CUDA-outside-@spaces.GPU guard never blocks FastAPI REST endpoints.
os.environ.setdefault("ASL_DEVICE", "cpu")

CUSTOM_CSS = """
footer { display: none !important; }
"""


@spaces.GPU
def _zero_gpu_warmup() -> str:
    """Register a @spaces.GPU function required by Hugging Face ZeroGPU startup checks."""
    return "ready"


with gr.Blocks(title="SignPulse • ASL Recognition & Generation") as demo:
    gr.Markdown("""
        # 🤟 SignPulse — ASL Recognition & Generation
        Loading your SignPulse Studio... If you are not redirected automatically,
        **[click here to open SignPulse](/app)**.
        """)
    _hidden_btn = gr.Button(visible=False)
    _hidden_out = gr.Textbox(visible=False)
    _hidden_btn.click(fn=_zero_gpu_warmup, outputs=_hidden_out)
    demo.load(fn=None, js="() => { window.location.replace('/app'); }")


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
    demo.launch(prevent_thread_lock=True, ssr_mode=False, css=CUSTOM_CSS)
    _attach_signpulse_routes()
    if hasattr(demo, "block_thread"):
        demo.block_thread()
    else:
        while True:
            time.sleep(3600)
