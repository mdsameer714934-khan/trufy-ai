import hashlib
import os
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
from flask import Flask, Response, render_template, request, url_for
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024
PUBLIC_SITE_URL = os.environ.get("PUBLIC_SITE_URL", "https://trufyai.com").rstrip("/")

UPLOAD_FOLDER = Path(app.config["UPLOAD_FOLDER"])
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
FRAME_SAMPLE_COUNT = 6

classifier: Any = None
MODEL_ERROR: str | None = None

try:
    import torch
    from transformers import pipeline

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError as exc:
        app.logger.warning(
            "Unable to change Torch inter-op threads after startup; using the current setting: %s",
            exc,
        )
    classifier = pipeline(
        "image-classification", model="umm-maybe/AI-image-detector"
    )
except Exception as exc:
    MODEL_ERROR = str(exc)
    app.logger.exception("Unable to load the image classification model.")


def classify_pil_image(pil_img: Image.Image) -> tuple[bool, str, float]:
    """Classify a PIL image and return its verdict, top label, and confidence."""
    if classifier is None:
        raise RuntimeError("The AI detection model is unavailable.") from None

    results = classifier(pil_img.convert("RGB"))
    if isinstance(results, dict):
        top_result = results
    elif results:
        top_result = results[0]
    else:
        raise ValueError("The classifier returned no results.")

    label = str(top_result.get("label", "unknown"))
    score = float(top_result.get("score", 0.0))
    confidence_percent = round(max(0.0, min(1.0, score)) * 100, 2)
    normalized_label = label.casefold()
    is_fake = "artificial" in normalized_label or "fake" in normalized_label
    return is_fake, label, confidence_percent


def verdict_for(is_fake: bool) -> str:
    return "AI-Generated / Deepfake" if is_fake else "Real / Authentic"


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.casefold() in ALLOWED_EXTENSIONS


def classify_video(video_path: Path) -> tuple[bool, float, list[dict[str, Any]]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError("This video could not be opened. Try another supported video.")

    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if frame_count <= 0 or fps <= 0:
            raise ValueError("The video has no readable frames or duration.")

        sample_indexes = [
            int(round(index * (frame_count - 1) / (FRAME_SAMPLE_COUNT - 1)))
            for index in range(FRAME_SAMPLE_COUNT)
        ]
        breakdown: list[dict[str, Any]] = []

        for frame_number, frame_index in enumerate(sample_indexes, start=1):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()
            if not success:
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb_frame)
            is_fake, label, confidence = classify_pil_image(image)
            breakdown.append(
                {
                    "frame_number": frame_number,
                    "timestamp_seconds": round(frame_index / fps, 2),
                    "prediction": verdict_for(is_fake),
                    "confidence": confidence,
                    "label": label,
                }
            )

        if not breakdown:
            raise ValueError("No readable frames were found in this video.")

        fake_results = [
            item for item in breakdown if item["prediction"] == verdict_for(True)
        ]
        real_results = [
            item for item in breakdown if item["prediction"] == verdict_for(False)
        ]
        is_fake = len(fake_results) > len(real_results)
        matching_results = fake_results if is_fake else real_results
        aggregate_confidence = round(
            sum(item["confidence"] for item in matching_results)
            / len(matching_results),
            2,
        )
        return is_fake, aggregate_confidence, breakdown
    finally:
        capture.release()


def render_page(
    *,
    prediction: str | None = None,
    confidence: float | None = None,
    file_type: str | None = None,
    file_url: str | None = None,
    frame_breakdown: list[dict[str, Any]] | None = None,
    error: str | None = None,
    report_json: dict[str, Any] | None = None,
) -> str:
    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        file_type=file_type,
        file_url=file_url,
        frame_breakdown=frame_breakdown or [],
        error=error,
        report_json=report_json,
        engine_ready=classifier is not None,
    )


@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(_error: RequestEntityTooLarge) -> tuple[str, int]:
    return render_page(error="That file is over the 50 MB upload limit."), 413


@app.context_processor
def inject_site_url() -> dict[str, str]:
    return {"site_url": PUBLIC_SITE_URL}


@app.route("/robots.txt")
def robots_txt() -> Response:
    content = f"User-agent: *\nAllow: /\nSitemap: {PUBLIC_SITE_URL}/sitemap.xml\n"
    return Response(content, mimetype="text/plain")


@app.route("/sitemap.xml")
def sitemap_xml() -> Response:
    content = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        f"<url><loc>{PUBLIC_SITE_URL}/</loc></url>"
        "</urlset>"
    )
    return Response(content, mimetype="application/xml")


@app.route("/", methods=["GET", "POST"])
def home() -> str | tuple[str, int]:
    if request.method == "GET":
        return render_page()

    uploaded_file = request.files.get("media")
    if uploaded_file is None or not uploaded_file.filename:
        return render_page(error="Choose an image or video file to scan."), 400

    safe_name = secure_filename(uploaded_file.filename)
    suffix = Path(safe_name).suffix.casefold()
    if not safe_name or suffix not in ALLOWED_EXTENSIONS:
        return render_page(
            error="Unsupported file type. Upload JPG, PNG, WEBP, MP4, AVI, MOV, or MKV."
        ), 400

    stored_name = f"{uuid.uuid4().hex}_{safe_name}"
    saved_path = UPLOAD_FOLDER / stored_name

    try:
        uploaded_file.save(saved_path)
        frame_breakdown: list[dict[str, Any]] = []
        if suffix in IMAGE_EXTENSIONS:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(saved_path) as image:
                    is_fake, _label, confidence = classify_pil_image(image)
            file_type = "Image"
        elif suffix in VIDEO_EXTENSIONS:
            is_fake, confidence, frame_breakdown = classify_video(saved_path)
            file_type = "Video"
        else:
            raise ValueError("Unsupported media type.")

        prediction = verdict_for(is_fake)
        file_url = url_for("static", filename=f"uploads/{stored_name}")
        digest = hashlib.sha256()
        with saved_path.open("rb") as media_file:
            for chunk in iter(lambda: media_file.read(1024 * 1024), b""):
                digest.update(chunk)
        report_json = {
            "platform": "Trufy AI",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "scan_id": f"{digest.hexdigest()}:{prediction}",
            "media_type": file_type,
            "prediction": prediction,
            "confidence_percent": confidence,
            "risk_level": "HIGH RISK" if is_fake else "LOW RISK",
            "frame_breakdown": frame_breakdown,
        }
        return render_page(
            prediction=prediction,
            confidence=confidence,
            file_type=file_type,
            file_url=file_url,
            frame_breakdown=frame_breakdown,
            report_json=report_json,
        )
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        OSError,
        cv2.error,
        ValueError,
        RuntimeError,
    ) as exc:
        app.logger.warning("Media scan failed for %s: %s", safe_name, exc)
        try:
            saved_path.unlink(missing_ok=True)
        except OSError:
            app.logger.exception("Unable to remove the failed upload %s.", stored_name)
        if classifier is None:
            message = "The AI detection model is unavailable. Please try again later."
        else:
            message = str(exc) or "The file could not be analyzed."
        return render_page(error=message), 422
    except Exception:
        app.logger.exception("Unexpected media scan failure for %s.", safe_name)
        try:
            saved_path.unlink(missing_ok=True)
        except OSError:
            app.logger.exception("Unable to remove the failed upload %s.", stored_name)
        return render_page(error="An unexpected error occurred during the scan."), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
