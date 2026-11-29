"""Hugging Face Spaces (Gradio + ZeroGPU) entrypoint for SignPulse ASL Recognition."""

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

from backend.app.services.inference import get_inference_service


@spaces.GPU
def predict_asl_video(video_path: str | None) -> tuple[dict[str, float], str]:
    """Run whole-dataset 100-sign ASL recognition on an uploaded or recorded video."""
    if not video_path:
        return {}, "Please upload or record a sign video first."

    service = get_inference_service()
    result = service.predict_video(video_path, top_k=5)

    top_k = result.get("top_k", [])
    confidences = {
        f"{item['gloss'].upper()} (#{item['class_id']})": float(item["confidence"])
        for item in top_k
    }
    summary = (
        f"Predicted Sign: {result['predicted_gloss'].upper()} "
        f"({result['confidence'] * 100:.1f}%) | "
        f"Model: {result.get('model_type', 'boosted_pose_transformer_expanded')} | "
        f"Latency: {result.get('latency_ms', 0.0):.1f} ms"
    )
    return confidences, summary


with gr.Blocks(title="SignPulse • ASL Recognition (100 Signs)") as demo:
    gr.Markdown("""
        # 🤟 SignPulse — ASL Recognition (WLASL-100 Whole Dataset)
        **Model:** `boosted_pose_transformer_expanded` • **53-Joint Whole-Body Kinematics (349-D)** • **100 ASL Signs**
        Upload a sign video (e.g. `624.mp4` for `ACCIDENT`) or record via webcam to run whole-dataset recognition.
        """)
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(
                label="Sign Video (Upload or Webcam)",
                sources=["upload", "webcam"],
            )
            run_btn = gr.Button("Run ASL Recognition", variant="primary")
        with gr.Column():
            label_output = gr.Label(num_top_classes=5, label="Top-5 Predicted Glosses")
            telemetry_output = gr.Textbox(label="Telemetry", interactive=False)

    run_btn.click(
        fn=predict_asl_video,
        inputs=[video_input],
        outputs=[label_output, telemetry_output],
    )

if __name__ == "__main__":
    demo.launch()
