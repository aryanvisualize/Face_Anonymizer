"""Blur faces in a video using OpenCV YuNet and keep the original audio."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import cv2
import imageio_ffmpeg


def blur_video(
    input_path: Path,
    output_path: Path,
    model_path: Path,
    score_threshold: float,
    padding: float,
    blur_kernel: int,
    progress_callback: Callable[[int, int], None] | None = None,
) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video not found: {input_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"YuNet model not found: {model_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("The output file must be different from the input file.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    video = cv2.VideoCapture(str(input_path))
    if not video.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video.get(cv2.CAP_PROP_FPS)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        video.release()
        raise RuntimeError("Could not read the video's dimensions.")
    if fps <= 0:
        fps = 30.0

    # Smaller inference frames are much faster on ordinary laptops. The blur
    # itself is still applied to the original full-resolution frame.
    detection_scale = min(1.0, 1280 / width)
    detection_width = int(width * detection_scale)
    detection_height = int(height * detection_scale)
    detector = cv2.FaceDetectorYN.create(
        str(model_path), "", (detection_width, detection_height), score_threshold, 0.3, 5000
    )
    temp_file = tempfile.NamedTemporaryFile(
        suffix=".silent.mp4", dir=output_path.parent, delete=False
    )
    silent_path = Path(temp_file.name)
    temp_file.close()

    writer = cv2.VideoWriter(
        str(silent_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        video.release()
        silent_path.unlink(missing_ok=True)
        raise RuntimeError("Could not create the temporary output video.")

    frame_count = 0
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break

            if detection_scale < 1.0:
                detection_frame = cv2.resize(
                    frame, (detection_width, detection_height), interpolation=cv2.INTER_AREA
                )
            else:
                detection_frame = frame
            _, faces = detector.detect(detection_frame)
            if faces is not None:
                for face in faces:
                    x, y, box_width, box_height = face[:4] / detection_scale
                    extra_x = int(box_width * padding)
                    extra_y = int(box_height * padding)
                    left = max(0, int(x) - extra_x)
                    top = max(0, int(y) - extra_y)
                    right = min(width, int(x + box_width) + extra_x)
                    bottom = min(height, int(y + box_height) + extra_y)

                    face_region = frame[top:bottom, left:right]
                    if face_region.size:
                        frame[top:bottom, left:right] = cv2.GaussianBlur(
                            face_region, (blur_kernel, blur_kernel), 0
                        )

            writer.write(frame)
            frame_count += 1
            if progress_callback is not None and frame_count % 30 == 0:
                progress_callback(frame_count, total_frames)
            if frame_count % 300 == 0:
                print(f"Processed {frame_count} frames...")
    finally:
        video.release()
        writer.release()

    if frame_count == 0:
        silent_path.unlink(missing_ok=True)
        raise RuntimeError("The video contained no readable frames.")

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(silent_path),
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"FFmpeg could not combine the video and audio:\n{error.stderr}") from error
    finally:
        silent_path.unlink(missing_ok=True)

    seconds = frame_count / fps
    if progress_callback is not None:
        progress_callback(frame_count, total_frames)
    print(f"Saved {output_path} ({frame_count} frames, about {seconds:.1f} seconds).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Blur detected faces in a video file.")
    parser.add_argument("input", type=Path, help="Input video, for example Jeans_factory.mp4")
    parser.add_argument("output", type=Path, help="Output video path")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/face_detection_yunet_2023mar.onnx"),
        help="Path to the YuNet ONNX model",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.35, help="Face detection score threshold"
    )
    parser.add_argument(
        "--padding", type=float, default=0.25, help="Extra blur margin around each face"
    )
    parser.add_argument(
        "--blur-kernel", type=int, default=51, help="Odd Gaussian blur size (pixels)"
    )
    args = parser.parse_args()

    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    if args.padding < 0:
        parser.error("--padding cannot be negative")
    if args.blur_kernel < 3 or args.blur_kernel % 2 == 0:
        parser.error("--blur-kernel must be an odd number of at least 3")

    blur_video(
        args.input,
        args.output,
        args.model,
        args.threshold,
        args.padding,
        args.blur_kernel,
    )


if __name__ == "__main__":
    main()
