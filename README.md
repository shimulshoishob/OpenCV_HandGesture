# Ninapro CV Lab

Real-time, camera-based hand gesture recognition mapped to the Ninapro taxonomy, with guided data
collection, leak-aware training, replay, latency benchmarking and multimodal streaming.

## Setup

Python 3.10-3.12 (MediaPipe has no wheels for newer versions yet).

### macOS (Apple Silicon)

```bash
brew install python@3.12 uv libomp android-platform-tools   # last two optional: LightGBM, Android USB
cd ninapro_cv_lab
uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python -e ".[lightgbm,torch,lsl,dev]"
.venv/bin/python scripts/fetch_model.py
.venv/bin/ninapro-cv-lab
```

The first camera use asks for permission. If you denied it: System Settings > Privacy & Security > Camera,
and enable your terminal.

### Windows (PowerShell)

```powershell
cd ninapro_cv_lab
py -3.12 -m venv .venv
.venv\Scripts\pip install -e ".[lightgbm,torch,dev]"
.venv\Scripts\python scripts\fetch_model.py
.venv\Scripts\ninapro-cv-lab
```

Windows installs `onnxruntime-directml` for GPU inference. For CUDA, replace it with `onnxruntime-gpu`.
Windows support is written but has not been run yet.

No camera? `ninapro-cv-lab --demo-synthetic`.

## Cameras

| Source | How |
|---|---|
| Laptop / USB webcam | Pick it by name in **Camera**. |
| iPhone, wired or Continuity | Unlock, keep near the Mac, press **Refresh**. Camo / EpocCam virtual cameras appear in the same list. |
| Android, wired (virtual webcam) | DroidCam or scrcpy virtual camera, then **Refresh**. |
| Android, wired (adb) | Enable USB debugging, start IP Webcam on the phone, press **Android USB** (forwards port 8080). |
| Any phone, wireless, no app | **Phone (QR)**, scan, accept the certificate warning, tap *Start camera*. |
| Android over USB, no app | In the QR dialog press *Android over USB (adb reverse)* and open the shown link. |
| RTSP / MJPEG / HLS | **Stream URL**; presets for IP Webcam, DroidCam and Larix are included. |

Wireless troubleshooting: both devices on one network (guest and campus Wi-Fi often block device-to-device
traffic); allow incoming connections if the firewall asks. iOS may refuse the secure WebSocket with a
self-signed certificate; the page then falls back to HTTPS uploads automatically.
The QR link carries a random per-launch token. Frames stay on your LAN.

## Models

- **Demo baseline**: hand-written geometric rules, no training. Covers rest, open hand, fist, tip pinch,
  wrist up/down, thumb up, pointing and index+middle. Other classes always score zero. Hold the forearm
  roughly horizontal for wrist up/down. Use it to check the setup, not to report results.
- **Trained models**: MLP, LightGBM, 1D-CNN, TCN (landmarks) and MobileNetV3 / EfficientNet-B0 (hand crop).
  EfficientNet-B0 stands in for EfficientNet-Lite, which torchvision does not ship.

Workflow: **Collect** (several repetitions, ideally several subjects) → **Train & Eval** → pick the model
in the top bar.

## Ninapro numbering

Profiles live in `configs/ninapro_profiles.yaml`. Ninapro numbers movements differently per database:
DB2/DB3/DB7 profiles use B = 1-17 and C = 18-40. Those databases have no Exercise A, so A-based profiles
use DB1 numbering (A = 1-12, B = 13-29, C = 30-52). Check the IDs against your database release before
aligning with sEMG labels. Exercise D (force patterns) is not observable by camera and is omitted.

Camera-only limits: forearm pronation/supination and isometric grasps are hard to separate from
landmarks, and no object is modelled for Exercise C grasps.

## Features

94 static values: palm-frame landmarks, joint angles, fingertip distances, spread angles and palm
orientation; optionally 30 velocity/acceleration values. Scale and translation invariant; left hands are
mirrored onto right. Turning off *Keep palm orientation* adds rotation invariance but removes the
information that distinguishes wrist movements.

## Data layout

```
sessions/<subject>/<timestamp>/
  manifest.json       app version, git commit, model hash, provider, camera, profile, notes
  video.mp4           or video.avi (FFV1 lossless, Settings > Recording)
  frames.parquet      every captured frame: perf_counter_ns, label, repetition, phase
  landmarks.parquet   every processed frame: raw + normalised 21x3, probabilities, prediction
```

Frames skipped as stale by the live pipeline are still in the video and `frames.parquet`; they have no
`landmarks.parquet` row. Label `-1` marks transitions and unlabelled time and is excluded from training.
The video holds frames after mirror/rotation. CSV export: Replay tab or Settings > Recording.

## Splits

`repetition` (Ninapro style, test reps 2 and 5), `session`, `subject`, `loso`, and `random`. Random
splitting mixes neighbouring frames between train and test, so its scores are inflated.

## Streaming

Enable in **Settings**. UDP / WebSocket JSON: `gesture, ninapro_id, confidence, handedness, landmarks,
frame_id, t_capture_ns`. OSC: `/ninapro/gesture`, `/ninapro/landmarks`. LSL: stream `NinaproCV`, 65
float channels `[id, confidence, x0, y0, z0, ...]`, timestamped at capture. All bind to localhost by
default.

## Command line

```bash
.venv/bin/python scripts/benchmark_latency.py --image hand.jpg --runs 200
.venv/bin/python scripts/benchmark_latency.py --pipeline 10
.venv/bin/python scripts/export_onnx.py model.joblib --features 94
.venv/bin/python -m pytest
```
