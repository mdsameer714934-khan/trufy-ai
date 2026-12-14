import os
import uuid
from pathlib import Path

import cv2
from PIL import Image, UnidentifiedImageError
from flask import Flask, render_template, request
from transformers import pipeline
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

detector = None

IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS


@app.after_request
def add_no_cache_headers(response):
    if request.path == "/" or request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


def get_detector():
    global detector
    if detector is None:
        print("Loading AI Detection Model...")
        detector = pipeline("image-classification", model="umm-maybe/AI-image-detector")
    return detector


def classify_pil_image(pil_img):
    results = get_detector()(pil_img.convert("RGB"))
    if isinstance(results, dict):
        results = [results]
    if not results:
        raise RuntimeError("The AI detector returned no result")
    top = results[0] if isinstance(results[0], dict) else {}
    label = str(top.get("label", ""))
    score = float(top.get("score", 0.0))
    is_fake = "artificial" in label.lower() or "fake" in label.lower()
    label = "AI-Generated / Deepfake" if is_fake else "Real / Authentic"
    score = round(score * 100, 2)
    return is_fake, label, score


def analyze_image(image_path):
    try:
        with Image.open(image_path) as img:
            _is_fake, label, score = classify_pil_image(img)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded image could not be read") from exc
    return label, score, []


def analyze_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise ValueError("The uploaded video could not be read")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        sample_count = min(6, total_frames) if total_frames > 0 else 6
        if sample_count < 1:
            raise ValueError("The uploaded video contains no readable frames")
        step = max(1, total_frames // sample_count) if total_frames > 0 else 1

        fake_scores = []
        real_scores = []
        frame_breakdown = []

        frame_idx = 0
        sampled_num = 0
        while sampled_num < sample_count:
            if total_frames > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)
            is_fake, _, score = classify_pil_image(pil_img)
            timestamp_sec = round(frame_idx / fps, 1) if fps > 0 else sampled_num

            if is_fake:
                fake_scores.append(score)
            else:
                real_scores.append(score)

            frame_breakdown.append({
                "frame": sampled_num + 1,
                "time_sec": timestamp_sec,
                "verdict": "AI / Deepfake" if is_fake else "Real",
                "confidence": score
            })

            sampled_num += 1
            frame_idx += step
    finally:
        cap.release()

    if len(fake_scores) > len(real_scores):
        avg_score = round(sum(fake_scores) / len(fake_scores), 2)
        return "AI-Generated / Deepfake (Video)", avg_score, frame_breakdown
    elif len(real_scores) > len(fake_scores):
        avg_score = round(sum(real_scores) / len(real_scores), 2)
        return "Real / Authentic (Video)", avg_score, frame_breakdown
    else:
        return "Unable to Process Video", 0.0, []


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    file_url = None
    file_type = None
    frame_breakdown = []

    if request.method == 'POST':
        if 'media_file' not in request.files:
            return render_template('index.html', error="No file selected")

        file = request.files['media_file']
        if file.filename == '':
            return render_template('index.html', error="No file selected")

        original_filename = secure_filename(file.filename)
        if not original_filename:
            return render_template('index.html', error="Invalid file name")

        ext = original_filename.rsplit('.', 1)[1].lower() if '.' in original_filename else ''
        if ext not in ALLOWED_EXTENSIONS:
            return render_template('index.html', error="Unsupported file format!")

        upload_folder = Path(app.config["UPLOAD_FOLDER"])
        upload_folder.mkdir(parents=True, exist_ok=True)
        filename = f"{uuid.uuid4().hex}_{original_filename}"
        filepath = upload_folder / filename
        try:
            file.save(str(filepath))
            file_url = f"/static/uploads/{filename}"

            if ext in IMAGE_EXTENSIONS:
                file_type = 'image'
                prediction, confidence, frame_breakdown = analyze_image(filepath)
            elif ext in VIDEO_EXTENSIONS:
                file_type = 'video'
                prediction, confidence, frame_breakdown = analyze_video(filepath)
        except ValueError as exc:
            return render_template('index.html', error=str(exc))
        except Exception:
            app.logger.exception("Media analysis failed")
            return render_template('index.html', error="Media analysis failed")

    return render_template(
        'index.html',
        prediction=prediction,
        confidence=confidence,
        file_url=file_url,
        file_type=file_type,
        frame_breakdown=frame_breakdown
    )


@app.route("/health")
def health():
    return {"status": "ok"}, 200


@app.errorhandler(413)
def request_too_large(_error):
    return render_template(
        "index.html",
        error="File is too large. The maximum size is 25 MB.",
    ), 413


if __name__ == '__main__':
    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    app.run(
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG", "0") == "1",
    )