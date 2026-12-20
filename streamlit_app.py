import io
import json
import logging
import os
import tempfile
import warnings
from datetime import datetime, timezone
from html import escape
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import streamlit as st
from PIL import Image, UnidentifiedImageError

st.set_page_config(
    page_title="Trufy AI — Media Forensics Studio",
    page_icon="🔎",
    layout="wide",
)

import app as backend

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
ALLOWED_TYPES = ["jpg", "jpeg", "png", "webp", "mp4", "avi", "mov", "mkv"]

st.markdown(
    """
    <style>
    :root {
      color-scheme: light;
      --ink: #0f172a;
      --body: #475569;
      --line: #e2e8f0;
      --blue: #2563eb;
      --indigo: #4f46e5;
      --green: #059669;
      --rose: #e11d48;
    }
    .stApp {
      background:
        radial-gradient(ellipse at 2% 2%, rgba(186,230,253,.48), transparent 34rem),
        radial-gradient(ellipse at 96% 12%, rgba(221,214,254,.42), transparent 30rem),
        radial-gradient(ellipse at 50% 100%, rgba(167,243,208,.23), transparent 38rem),
        #f8fafc;
      color: var(--ink);
    }
    [data-testid="stHeader"] { background: rgba(248,250,252,.72); }
    [data-testid="stMain"] { color: var(--ink); }
    .block-container { max-width: 1180px; padding-top: 2rem; }
    .hero {
      padding: 1.5rem 1.75rem;
      border: 1px solid var(--line);
      border-radius: 24px;
      background: rgba(255,255,255,.88);
      box-shadow: 0 22px 60px rgba(15,23,42,.07), 0 2px 8px rgba(15,23,42,.035);
      margin-bottom: 1.25rem;
    }
    .eyebrow {
      color: var(--indigo);
      font-size: .75rem;
      font-weight: 800;
      letter-spacing: .12em;
      text-transform: uppercase;
    }
    .hero h1 { color: var(--ink); margin: .4rem 0; letter-spacing: -.045em; }
    .hero p, .subtle { color: var(--body); }
    [data-testid="stVerticalBlockBorderWrapper"] > div {
      border-color: var(--line);
      border-radius: 22px;
      background: rgba(255,255,255,.9);
      box-shadow: 0 16px 42px rgba(15,23,42,.055);
    }
    .verdict {
      display: inline-block;
      padding: .45rem .8rem;
      border-radius: 999px;
      font-size: .83rem;
      font-weight: 750;
      margin-bottom: .7rem;
    }
    .verdict.real { color: #047857; background: #d1fae5; }
    .verdict.fake { color: #be123c; background: #ffe4e6; }
    div.stButton > button[kind="primary"] {
      border: 0;
      color: white;
      background: linear-gradient(110deg, var(--blue), var(--indigo));
      border-radius: 13px;
      min-height: 2.9rem;
      font-weight: 700;
    }
    div.stButton > button[kind="secondary"],
    div.stDownloadButton > button {
      border-radius: 13px;
      border-color: var(--line);
      color: var(--ink);
      background: white;
    }
    [data-testid="stMetric"] {
      border: 1px solid var(--line);
      border-radius: 16px;
      background: white;
      padding: .9rem 1rem;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] { color: var(--ink); }
    [data-testid="stFileUploader"] {
      border: 1px dashed #93c5fd;
      border-radius: 16px;
      background: #f8fbff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def analyze_media(uploaded_file) -> dict:
    suffix = Path(uploaded_file.name).suffix.casefold()
    if suffix not in backend.ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file type. Choose a supported image or video.")
    if uploaded_file.size > MAX_UPLOAD_BYTES:
        raise ValueError("The maximum upload size is 50 MB.")
    if backend.classifier is None:
        raise RuntimeError("The AI detection model is unavailable. Please try again later.")

    frame_breakdown = []
    if suffix in backend.IMAGE_EXTENSIONS:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(uploaded_file.getvalue())) as image:
                    is_fake, label, confidence = backend.classify_pil_image(image)
        except (
            UnidentifiedImageError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ) as exc:
            raise ValueError("This image is corrupt or too large to analyze.") from exc
        media_type = "Image"
    else:
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                suffix=suffix, prefix="trufy-ai-", delete=False
            ) as video_file:
                video_file.write(uploaded_file.getvalue())
                temp_path = Path(video_file.name)
            is_fake, confidence, frame_breakdown = backend.classify_video(temp_path)
            label = "Video frame analysis"
            media_type = "Video"
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    prediction = backend.verdict_for(is_fake)
    return {
        "platform": "Trufy AI",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "media_type": media_type,
        "prediction": prediction,
        "confidence_percent": confidence,
        "risk_level": "HIGH RISK" if is_fake else "LOW RISK",
        "frame_breakdown": frame_breakdown,
        "label": label,
    }


def reset_scan() -> None:
    upload_version = st.session_state.get("upload_version", 0)
    st.session_state.pop(f"scan_upload_{upload_version}", None)
    st.session_state["upload_version"] = upload_version + 1
    for key in ("latest_report", "latest_filename", "latest_file_size"):
        st.session_state.pop(key, None)


st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Next-Gen Media Forensics</div>
      <h1>Trufy AI</h1>
      <p>Examine images and video for visual authenticity indicators with a clear, downloadable report.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if backend.classifier is None:
    st.error("The detection engine could not start. Please try again later.")
    logger.error("Streamlit loaded without a classifier: %s", backend.MODEL_ERROR)
    st.stop()

upload_col, report_col = st.columns([1.02, 0.98], gap="large")
with upload_col:
    with st.container(border=True):
        st.subheader("1. Smart upload studio")
        st.caption("Images: JPG, PNG, WEBP · Video: MP4, AVI, MOV, MKV · Up to 50 MB")
        upload_version = st.session_state.setdefault("upload_version", 0)
        uploaded_file = st.file_uploader(
            "Choose an image or video",
            type=ALLOWED_TYPES,
            accept_multiple_files=False,
            help="Your media is analyzed for this session and is not added to a public gallery.",
            key=f"scan_upload_{upload_version}",
        )
        current_upload = (
            (uploaded_file.name, uploaded_file.size) if uploaded_file is not None else None
        )
        scanned_upload = (
            (st.session_state.get("latest_filename"), st.session_state.get("latest_file_size"))
            if st.session_state.get("latest_filename") is not None
            else None
        )
        if current_upload != scanned_upload:
            st.session_state.pop("latest_report", None)
            st.session_state.pop("latest_filename", None)
            st.session_state.pop("latest_file_size", None)
        if uploaded_file is not None:
            st.caption(
                f"{uploaded_file.name} · {uploaded_file.size / (1024 * 1024):.2f} MB"
            )
            suffix = Path(uploaded_file.name).suffix.casefold()
            if suffix in backend.IMAGE_EXTENSIONS:
                st.image(uploaded_file.getvalue(), width="stretch")
            elif suffix in backend.VIDEO_EXTENSIONS:
                st.video(uploaded_file.getvalue())
        scan_col, reset_col = st.columns(2)
        run_scan = scan_col.button(
            "Run Trufy Scan",
            type="primary",
            width="stretch",
            disabled=uploaded_file is None,
        )
        reset_col.button("Reset", width="stretch", on_click=reset_scan)

with report_col:
    with st.container(border=True):
        st.subheader("2. Forensic report")
        if run_scan and uploaded_file is not None:
            try:
                with st.spinner("Analyzing media with the Trufy engine..."):
                    report = analyze_media(uploaded_file)
                st.session_state["latest_report"] = report
                st.session_state["latest_filename"] = uploaded_file.name
                st.session_state["latest_file_size"] = uploaded_file.size
                history = st.session_state.setdefault("scan_history", [])
                history.insert(
                    0,
                    {
                        "filename": uploaded_file.name,
                        "prediction": report["prediction"],
                        "media_type": report["media_type"],
                        "confidence_percent": report["confidence_percent"],
                        "generated_at": report["generated_at"],
                    },
                )
                st.session_state["scan_history"] = history[:20]
            except (ValueError, OSError, RuntimeError) as exc:
                st.error(str(exc))
            except Exception:
                logger.exception("Unexpected Streamlit media scan failure.")
                st.error("An unexpected error occurred during the scan. Please try again.")

        report = st.session_state.get("latest_report")
        if report:
            is_fake = report["risk_level"] == "HIGH RISK"
            verdict_class = "fake" if is_fake else "real"
            st.markdown(
                f'<span class="verdict {verdict_class}">{escape(report["prediction"])}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f"### {escape(report['prediction'])}")
            st.caption(
                f"Top model output: {escape(report['label'])}. "
                "Automated estimates are not definitive proof of authenticity."
            )
            st.progress(
                min(100, max(0, int(report["confidence_percent"]))) / 100,
                text=f"Confidence · {report['confidence_percent']:.2f}%",
            )
            metric_cols = st.columns(2)
            metric_cols[0].metric("Risk level", report["risk_level"])
            metric_cols[1].metric("Media type", report["media_type"])

            if report["frame_breakdown"]:
                st.subheader("Video frame breakdown")
                st.dataframe(
                    [
                        {
                            "Frame": frame["frame_number"],
                            "Time (s)": frame["timestamp_seconds"],
                            "Verdict": frame["prediction"],
                            "Confidence (%)": frame["confidence"],
                        }
                        for frame in report["frame_breakdown"]
                    ],
                    width="stretch",
                    hide_index=True,
                )
            json_report = {
                key: value
                for key, value in report.items()
                if key != "label"
            }
            st.download_button(
                "Download JSON report",
                data=json.dumps(json_report, indent=2),
                file_name="trufy-ai-report.json",
                mime="application/json",
                width="stretch",
            )
        else:
            st.info("Upload a supported file and run a scan to see the forensic report.")

st.subheader("Session history")
history = st.session_state.get("scan_history", [])
if history:
    st.dataframe(
        [
            {
                "File": item["filename"],
                "Verdict": item["prediction"],
                "Media type": item["media_type"],
                "Confidence (%)": item["confidence_percent"],
                "Scanned at": item["generated_at"],
            }
            for item in history
        ],
        width="stretch",
        hide_index=True,
    )
    if st.button("Clear session history"):
        st.session_state["scan_history"] = []
        st.rerun()
else:
    st.caption("Your scans will appear here for the current browser session.")
