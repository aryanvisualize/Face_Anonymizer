# Face Blur

A minimal face-blurring app with a local command-line option. It uses OpenCV YuNet to find faces, blurs each detected face, and creates an H.264 MP4. Face detection runs on frames scaled to at most 1280 pixels wide; the blur is applied at the video's original resolution.

## Run locally

Use Python 3.11. In PowerShell, from this folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start the upload app:

```powershell
python -m streamlit run app.py
```

Streamlit opens the app in your browser at `http://localhost:8501`. It accepts AVI, MKV, MOV, or MP4 files up to 180 seconds and 200 MB. Select a video, click **Blur faces**, then download the result.

To use the CLI instead:

```powershell
python blur_faces.py Jeans_factory.mp4 Jeans_factory_blurred.mp4
python blur_faces.py Tailors_in_Factory.mp4 Tailors_in_Factory_blurred.mp4
```

The YuNet model is included at `models/face_detection_yunet_2023mar.onnx` and comes from [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). FFmpeg is supplied by the `imageio-ffmpeg` package.

## Deploy for free with Streamlit Community Cloud

1. Create a GitHub repository that Streamlit can access and push the app files: `app.py`, `blur_faces.py`, `requirements.txt`, `README.md`, and the `models` folder. A public repository is the simplest setup. The `.gitignore` keeps the local virtual environment, videos, outputs, and assignment documents out of the repository.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and choose **Create app**.
3. Select the repository, its branch, and `app.py` as the entrypoint. In **Advanced settings**, select Python 3.11, then deploy.

The hosted app receives uploaded videos on its server for processing. Temporary disk files are removed after the run, while the download remains in the active app session. Do not upload sensitive footage. Free hosting has limited, variable CPU and memory, so longer clips can take several minutes to process.

## Where it fails

YuNet can miss faces that are small or far from the camera, turned sharply away, partly hidden, blurred by movement, or poorly lit; a lower detection threshold may catch more faces but can also blur non-faces. The app checks each frame independently, so it cannot recover a face that goes undetected in some frames. Review the output before sharing it because this demo cannot guarantee that every identity is anonymized.
