# Facial Motion Capture: MediaPipe vs. OpenSeeFace

A real-time facial motion-capture pipeline that turns a webcam feed into 52 ARKit-style blendshape values and streams them over UDP to a 3D character in **Blender** (live preview, recording, FBX export) or **Unity**. Two interchangeable tracking back-ends are provided, **MediaPipe Face Landmarker** and **OpenSeeFace**, both with neutral-face calibration and exponential smoothing. A benchmark suite compares them on recorded clips for latency/FPS, temporal stability (jitter), smoothing lag and expression response.

## Requirements

| Tool | Version | Used for |
|---|---|---|
| Python | 3.13 (developed on); OpenSeeFace itself declares 3.9 | Capture and benchmark |
| Blender | 4.0 or newer | Receiving/recording animation (`Blender/`) |
| Unity | any recent version with the Newtonsoft JSON package (`com.unity.nuget.newtonsoft-json`) | Optional receiver (`Unity/`) |
| Webcam | 720p recommended | Live capture |

Python dependencies are in [`requirements.txt`](requirements.txt); the versions that matter are pinned:

| Package | Pinned | Notes |
|---|---|---|
| mediapipe | 1.2.2 | Face Landmarker (`Capture/mediapipe/face_landmarker.task`) |
| opencv-python | 5.0.0.93 | Capture, video decoding |
| numpy | 2.2.3 | |
| onnxruntime | 1.32.0 | OpenSeeFace models |
| pillow | 11.1.0 | OpenSeeFace |
| matplotlib, psutil | 3.10.0, 7.2.2 | Benchmark plots / CPU and RAM stats |

OpenSeeFace is vendored in `Capture/OpenSeeFace` (upstream: https://github.com/emilianavt/OpenSeeFace, BSD-2). Its own `pyproject.toml` pins older versions (Python 3.9, numpy 1.21.3, onnxruntime 1.9.0); the newer pins above were used here instead. If OpenSeeFace fails to import on your setup, create a separate Python 3.9 environment with the versions from that file.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Data

- **Models** are already in the repo: `Capture/mediapipe/face_landmarker.task` and `Capture/OpenSeeFace/models/*.onnx`. If the MediaPipe model is missing, download `face_landmarker.task` from the MediaPipe model page and place it at that path (path is set in `Capture/config.json`).
- **Benchmark clips** live in `bechmark/Recording/*.mp4` and are named `<expression>_<n>.mp4` (`blink`, `blinkrl`, `browraise`, `confused`, `jaw`, `lookaround`, `sad`, `smile`, `suprize`) plus the free-form `recoreded_face.mp4`. To add your own clip, drop an mp4 in that folder using the same naming scheme; the expression prefix selects which blendshape channels are checked.
- **Generated data** goes to `bechmark/logs/video/` (per-frame CSVs per clip/tracker/smoothing) and `bechmark/logs/analysis/` (summary CSVs and plots). Both are committed so results can be inspected without rerunning.
- **Blender assets**: `Blender/head.blend` and `Blender/face_mocap.blend` (the rigged head with ARKit shape keys). `Blender/assets/` is git-ignored for large local files.

## Run the application

1. Start Blender and open `Blender/face_mocap.blend`. In the Text Editor run `facial_control_panel.py` (control panel in *View3D > Sidebar > Face Mocap*) and `facial_receiver.py` (starts the UDP listener on port 9010). See [Blender/README.md](Blender/README.md).
2. In a terminal, start a capture back-end:

```powershell
cd Capture
python face_capture_mediapipe.py
python face_capture_openseeface.py
```

   Keep a neutral face for ~1 s while it calibrates. `C` recalibrates, `Q`/`Esc` quits.
3. Use the Blender panel to calibrate, record, play back, save and export FBX. For Unity, attach `Unity/FacialMocapReceiver.cs` to a GameObject (see [Unity/README.md](Unity/README.md)).

Camera, network, smoothing and calibration options are in `Capture/config.json`.

## Run the benchmark and reproduce the results

All commands run from `bechmark/`. Run them in this order; each step reads the previous step's output. Tunable options (video subset, repeats, channel set, thresholds) are constants at the top of each script and in `bench_config.json`.

```powershell
cd bechmark
python process_video.py          # raw + smoothed (alpha 0.2/0.45/0.7) CSVs per clip and tracker -> logs/video/
python measure_jitter.py         # jitter_*.csv, jitter_summary.png      -> logs/analysis/
python measure_latency_fps.py    # latency/FPS, smoothing lag, budget    -> logs/analysis/
python measure_recognition.py    # target_response.csv                   -> logs/analysis/
```

To reproduce the reported numbers use the clips in `bechmark/Recording/` unchanged, the default `bench_config.json` (30 fps, alpha 0.2/0.45/0.7, neutral window 2-7 s), and close other heavy programs before `measure_latency_fps.py`. Tracker outputs and the jitter/recognition statistics are deterministic for a given clip and library versions, but latency, FPS, CPU and RAM depend on your machine, so expect those to differ (the script repeats runs and reports spread). Full metric definitions are in the docstring of each script and in [bechmark/README.md](bechmark/README.md).

## Repository layout

```
Final_Project_3/
├── Capture/      Live capture back-ends, calibration, smoothing, UDP sender, config
│   ├── mediapipe/       Face Landmarker model
│   └── OpenSeeFace/     Vendored OpenSeeFace tracker, ONNX models, Unity examples
├── Blender/      Blender scenes, UDP receiver, rig, recorder and control panel
├── Unity/        Unity UDP receiver script
├── bechmark/     Benchmark scripts, recorded clips, logs and analysis (folder name kept as is)
└── requirements.txt
```
