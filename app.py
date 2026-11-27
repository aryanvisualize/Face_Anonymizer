"""Minimal Streamlit interface for the local face-blurring script."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import cv2
import streamlit as st

from blur_faces import blur_video


MAX_VIDEO_SECONDS = 180
MAX_UPLOAD_MB = 200
ALLOWED_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4"}
MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Face Blur", layout="centered")
st.html(
    """
    <style>
    .block-container {
        width: min(42rem, calc(100vw - 2rem)) !important;
        max-width: min(42rem, calc(100vw - 2rem)) !important;
        padding: 3rem 0 2rem !important;
        margin-inline: auto;
        box-sizing: border-box;
    }
    .stMarkdown p {
        overflow-wrap: anywhere;
    }
    </style>
    """
)

st.title("Face Blur")
st.write("Blur faces in a video. Download the result.")

uploaded_video = st.file_uploader(
    "Choose a video",
    type=[extension.lstrip(".") for extension in sorted(ALLOWED_EXTENSIONS)],
    max_upload_size=MAX_UPLOAD_MB,
    help="MP4, MOV, MKV, or AVI. Maximum duration: 3 minutes.",
)

st.caption("Limit: 3 minutes · 200 MB.")
st.caption("Uploads are processed on the host. Avoid sensitive video.")
st.caption("Temporary files are removed after processing.")

if uploaded_video is None:
    st.session_state.pop("face_blur_result", None)
else:
    source_id = getattr(
        uploaded_video, "file_id", f"{uploaded_video.name}:{uploaded_video.size}"
    )
    if st.session_state.get("face_blur_source_id") != source_id:
        st.session_state["face_blur_source_id"] = source_id
        st.session_state.pop("face_blur_result", None)

    suffix = Path(uploaded_video.name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        st.error("Choose an AVI, MKV, MOV, or MP4 video.")
    elif uploaded_video.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"This file is larger than the {MAX_UPLOAD_MB} MB upload limit.")
    else:
        size_mb = uploaded_video.size / (1024 * 1024)
        st.caption(f"Selected: {uploaded_video.name} · {size_mb:.1f} MB")

        if st.button("Blur faces", type="primary", use_container_width=True):
            st.session_state.pop("face_blur_result", None)
            if not MODEL_PATH.is_file():
                st.error("The face detection model is missing from the app deployment.")
            else:
                with tempfile.TemporaryDirectory(prefix="face_blur_") as temp_folder:
                    temp_dir = Path(temp_folder)
                    input_path = temp_dir / f"input{suffix}"
                    output_path = temp_dir / "blurred.mp4"
                    input_path.write_bytes(uploaded_video.getbuffer())

                    capture = cv2.VideoCapture(str(input_path))
                    fps = capture.get(cv2.CAP_PROP_FPS)
                    frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
                    capture.release()

                    if fps <= 0 or frames <= 0:
                        st.error("This video could not be read. Try an H.264 MP4 file.")
                    else:
                        duration = frames / fps
                        if duration > MAX_VIDEO_SECONDS:
                            st.error(
                                f"This video is {duration / 60:.1f} minutes long. "
                                "Choose a video that is 3 minutes or shorter."
                            )
                        else:
                            progress = st.progress(0, text="Preparing video…")

                            def update_progress(done: int, total: int) -> None:
                                fraction = min(done / total, 0.95) if total > 0 else 0.0
                                progress.progress(
                                    fraction,
                                    text=f"Blurring faces · {done:,} frames processed",
                                )

                            try:
                                blur_video(
                                    input_path=input_path,
                                    output_path=output_path,
                                    model_path=MODEL_PATH,
                                    score_threshold=0.35,
                                    padding=0.25,
                                    blur_kernel=51,
                                    progress_callback=update_progress,
                                )
                            except Exception:
                                logger.exception("Video processing failed")
                                st.error(
                                    "This video could not be processed. Try an H.264 MP4 "
                                    "under 3 minutes and 200 MB."
                                )
                            else:
                                output_name = f"{Path(uploaded_video.name).stem}_blurred.mp4"
                                st.session_state["face_blur_result"] = {
                                    "source_id": source_id,
                                    "name": output_name,
                                    "video": output_path.read_bytes(),
                                }
                                progress.progress(1.0, text="Video ready to download")

result = st.session_state.get("face_blur_result")
if result is not None and uploaded_video is not None:
    if result["source_id"] == st.session_state.get("face_blur_source_id"):
        st.download_button(
            "Download blurred video",
            data=result["video"],
            file_name=result["name"],
            mime="video/mp4",
            type="primary",
            use_container_width=True,
        )
