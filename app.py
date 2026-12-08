from http import server
import os
import cv2
from PIL import Image
from flask import Flask, render_template, request
from transformers import pipeline

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

print("Loading AI Detection Model...")
detector = pipeline("image-classification", model="umm-maybe/AI-image-detector")


def classify_pil_image(pil_img):
    results = detector(pil_img.convert("RGB"))
    top = results[0]
    is_fake = "artificial" in top['label'].lower() or "fake" in top['label'].lower()
    label = "AI-Generated / Deepfake" if is_fake else "Real / Authentic"
    score = round(top['score'] * 100, 2)
    return is_fake, label, score


def analyze_image(image_path):
    img = Image.open(image_path).convert("RGB")
    is_fake, label, score = classify_pil_image(img)
    return label, score, []


def analyze_video(video_path):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    sample_count = 6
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

    cap.release()

    if len(fake_scores) > len(real_scores):
        avg_score = round(sum(fake_scores) / len(fake_scores), 2)
        return "AI-Generated / Deepfake (Video)", avg_score, frame_breakdown
    elif real_scores:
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

        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            file_url = filepath.replace("\\", "/")

            ext = file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else ''
            if ext in ['jpg', 'jpeg', 'png', 'webp']:
                file_type = 'image'
                prediction, confidence, frame_breakdown = analyze_image(filepath)
            elif ext in ['mp4', 'avi', 'mov', 'mkv']:
                file_type = 'video'
                prediction, confidence, frame_breakdown = analyze_video(filepath)
            else:
                return render_template('index.html', error="Unsupported file format!")

    return render_template(
        'index.html',
        prediction=prediction,
        confidence=confidence,
        file_url=file_url,
        file_type=file_type,
        frame_breakdown=frame_breakdown
    )


if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(debug=False)
    app.run(debug=True) 
    app.run(host= True, port=5000)
    app.run(host= server, port=5000)