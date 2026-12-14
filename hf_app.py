import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr
import spaces

import app as backend

logger = logging.getLogger(__name__)

if os.environ.get("SPACE_ID"):
    backend.detector = backend.pipeline(
        "image-classification",
        model="umm-maybe/AI-image-detector",
        device=0,
    )


@spaces.GPU(duration=120)
def analyze_uploaded_media(file_path):
    if not file_path:
        return "Choose an image or video to scan.", None, [], None, None, {}, None

    media_path = Path(file_path)
    extension = media_path.suffix.lower().lstrip(".")

    try:
        if extension in backend.IMAGE_EXTENSIONS:
            prediction, confidence, frame_breakdown = backend.analyze_image(media_path)
            media_type = "image"
        elif extension in backend.VIDEO_EXTENSIONS:
            prediction, confidence, frame_breakdown = backend.analyze_video(media_path)
            media_type = "video"
        else:
            return "Unsupported file format.", None, [], None, None, {}, None
    except ValueError as exc:
        return str(exc), None, [], None, None, {}, None
    except Exception:
        logger.exception("Media analysis failed")
        return "Media analysis failed. Please try another file.", None, [], None, None, {}, None

    is_fake = "AI-Generated" in prediction or "Deepfake" in prediction
    report = {
        "platform": "Trufy AI",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "media_type": media_type,
        "prediction": prediction,
        "confidence_percent": confidence,
        "risk_level": "HIGH RISK" if is_fake else "LOW RISK",
        "frame_breakdown": frame_breakdown,
    }

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".json",
        prefix="trufy-ai-report-",
        delete=False,
    ) as report_file:
        json.dump(report, report_file, indent=2)
        report_path = report_file.name

    frame_rows = [
        [item["frame"], item["time_sec"], item["verdict"], item["confidence"]]
        for item in frame_breakdown
    ]
    image_preview = str(media_path) if media_type == "image" else None
    video_preview = str(media_path) if media_type == "video" else None
    return prediction, confidence, frame_rows, image_preview, video_preview, report, report_path


CSS = """
.gradio-container { max-width: 1120px !important; background: #070b14; }
body { background: #070b14; }
.hero { padding: 1.5rem 1.75rem; border: 1px solid #26334a; border-radius: 20px; background: #101a2d; }
.hero h1 { margin-bottom: .35rem; }
.panel { padding: 1.25rem; border: 1px solid #26334a; border-radius: 18px; background: #101a2d; }
.scan-button { min-height: 48px; }
"""

with gr.Blocks(title="Trufy AI | Media Authenticity Scanner") as demo:
    gr.Markdown(
        "# Trufy AI\n"
        "### Media authenticity and deepfake forensics",
        elem_classes=["hero"],
    )
    gr.Markdown(
        "Upload an image or video to inspect visual authenticity indicators. "
        "Results are automated estimates, not definitive proof."
    )

    with gr.Row():
        with gr.Column(scale=1, elem_classes=["panel"]):
            gr.Markdown("## 1. Upload media")
            media_input = gr.File(
                label="Select an image or video",
                file_count="single",
                file_types=["image", "video"],
                type="filepath",
            )
            analyze_button = gr.Button("Run Trufy Scan", variant="primary", elem_classes=["scan-button"])
            gr.Markdown("Supported: JPG, JPEG, PNG, WEBP, MP4, AVI, MOV, MKV.")

        with gr.Column(scale=1, elem_classes=["panel"]):
            gr.Markdown("## 2. Forensic report")
            prediction_output = gr.Markdown("Upload media to see the scan result.")
            confidence_output = gr.Number(label="Confidence (%)", precision=2, interactive=False)
            frame_output = gr.Dataframe(
                headers=["Frame", "Time (s)", "Verdict", "Confidence (%)"],
                label="Sampled video frames",
                interactive=False,
            )
            with gr.Row():
                image_output = gr.Image(label="Analyzed image", visible=True)
                video_output = gr.Video(label="Analyzed video", visible=True)
            report_output = gr.JSON(label="Report data")
            report_download = gr.File(label="Download JSON report")

    analyze_button.click(
        fn=analyze_uploaded_media,
        inputs=media_input,
        outputs=[
            prediction_output,
            confidence_output,
            frame_output,
            image_output,
            video_output,
            report_output,
            report_download,
        ],
    )

if __name__ == "__main__":
    demo.launch(max_file_size="25mb", css=CSS)
