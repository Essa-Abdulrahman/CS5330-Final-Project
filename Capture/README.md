# Capture

Webcam capture back-ends that produce 52 ARKit blendshape values and send them as JSON over UDP (default `127.0.0.1:9010`; control messages such as recalibrate on `9011`). Blender and Unity receive the same packet format from either back-end.

| File | Purpose |
|---|---|
| `face_capture_mediapipe.py` | Live capture with MediaPipe Face Landmarker (native 52 blendshapes) |
| `face_capture_openseeface.py` | Live capture with OpenSeeFace (14 coarse features mapped onto ARKit names, so fewer and coarser expressions); accepts `--port` |
| `mocap_common.py` | Shared config loader, channel list, UDP link, processing pipeline |
| `calibration.py` | Neutral-face calibration (average of N frames, subtracted from output) |
| `smoothing.py` | Exponential smoother (`alpha`, higher = faster response) |
| `config.json` | Camera, MediaPipe, network, tracking, OpenSeeFace and display settings |
| `controls.json` | Latest packet written by the capture script (`output.save_json`) |
| `mediapipe/face_landmarker.task` | MediaPipe model |
| `OpenSeeFace/` | Vendored [OpenSeeFace](https://github.com/emilianavt/OpenSeeFace) (own README and licenses inside) |

## Run

Install dependencies from the repository's `requirements.txt` first, then:

```powershell
python face_capture_mediapipe.py
python face_capture_openseeface.py --port 9010
```

Hold a neutral face while calibrating (`tracking.calibration_frames`, default 30). Keys: `C` recalibrate, `Q` or `Esc` quit.

Key settings in `config.json`: `camera.index/width/height/backend` (`DSHOW` is Windows; change on other OSes), `network.ip/port/send_hz`, `tracking.smoothing_alpha` (0.45), `openseeface.path` and `model_type`.
