# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Live facial-expression motion capture. A webcam (intended to be head-mounted, so **head rotation/translation is deliberately not tracked or sent**) is processed by one of three interchangeable tracker back-ends, which stream blendshape values over UDP to Blender (primary consumer) or Unity. There is no build system, test suite, or linter; everything is plain Python scripts plus a Unity C# script. Windows is the target platform (DirectShow camera backend, PowerShell/Git Bash).

## Architecture

```
Capture/ (standalone Python)                 UDP 127.0.0.1:9010           Blender/ or Unity/
  face_capture.py            (MediaPipe)  ──┐   JSON packets   ──►   facial_receiver.py → facial_rig.py → shape keys
  face_capture_openseeface.py             ──┼──────────────────►     Unity/FacialMocapReceiver.cs → SkinnedMeshRenderer
  face_capture_openface.py                ──┘
                    ◄── UDP 127.0.0.1:9011  {"command":"calibrate"} (Blender panel button / Unity context menu)
```

- **Three back-ends, one wire format.** All emit the same packet: `sessionId`, `sequence`, `timestamp`, `faceDetected`, `calibrated`, `expressions` (8 key channels), `blendshapes` (all 52 ARKit names), `neutralBlendshapes`. The alternative back-ends add `source`. Consumers ignore extra keys, so changing the packet means updating Blender *and* Unity receivers together.
- **MediaPipe** (`face_capture.py`) is self-contained and produces real ARKit blendshapes. It does *not* use `mocap_common.py`; it has its own copy of calibration/smoothing/UDP/control-socket logic.
- **OpenSeeFace / OpenFace** share `Capture/mocap_common.py` (`MocapProcessor` = neutral calibration + smoothing, `MocapLink` = UDP send + calibrate-command polling, `CHANNELS` = the 52 names). Their trackers do *not* output ARKit blendshapes, so each script has an approximate mapping (OpenSeeFace: 14 coarse features → ARKit names via `features_to_blendshapes` and `openseeface.gain`; OpenFace: 17 Action Unit intensities 0–5 → ARKit names via `AU_MAP`, scaled by `openface.au_scale`). Unmapped channels are sent as 0. These mappings were inferred from docs/source and are unverified against real output.
- **OpenSeeFace** is imported in-process from `Capture/OpenSeeFace/` (a vendored clone of upstream; path set by `openseeface.path`). Don't edit it.
- **OpenFace** is a C++ exe (`FeatureExtraction.exe`, path in `openface.exe`) launched as a subprocess; the script tails its CSV (`Capture/openface_out/live_session.csv`). Whether OpenFace flushes the CSV per frame is undocumented.
- **Calibration/smoothing pipeline** (both capture paths): average the first `calibration_frames` of blendshapes as the neutral face → `FaceCalibration.apply()` remaps `(v - neutral)/(1 - neutral)` clipped to 0..1 (toggle with `tracking.apply_neutral`) → `ExponentialSmoother` (`tracking.expression_alpha`; 1 = none). Smoothing is applied at **three** layers (capture, Blender `face_alpha`, Unity `smoothing`); stacking them flattens fast motion like a quick mouth open/close, so keep downstream ones at 1.0 / light.
- **Blender side** is not a normal add-on package: scripts are run from the Text Editor. `facial_receiver.py` must be run first (it loads `facial_rig.py`, `animation_recorder.py`, `facial_mapping.json` from the **same folder as the saved .blend**, registers a 10 ms `bpy.app.timers` UDP poller, and publishes callbacks in `bpy.app.driver_namespace["facial_mocap"]`). `facial_control_panel.py` (the N-panel "Face Mocap" tab) reads that namespace, so it depends on the receiver having run. Re-running the receiver cleans up the previous timer/socket via `driver_namespace["facial_mocap_internal"]` — keep that, since Blender gives each run a fresh `globals()`.
- `Blender/facial_mapping.json` maps packet channel names → shape-key names on the object named in `objects.face` (default `Face`). Scene custom properties `mocap_<name>` / `mocap_enabled_<name>` hold live values and per-channel enable flags.
- Packet handling in Blender: only the newest packet per timer tick is applied, stale `sequence` numbers are dropped, and a new `sessionId` resets state. A 0.5 s silence triggers `handle_connection_loss()` (rig reset).

## Running

Order matters: start the consumer first, then the capture script. Run capture scripts from `Capture/` (they import siblings and read `config.json` relative to their own file).

```bash
pip install mediapipe opencv-python numpy            # MediaPipe back-end (needs Capture/face_landmarker.task)
pip install onnxruntime opencv-python numpy pillow   # OpenSeeFace back-end (README says Python 3.6–3.9; uses private onnxruntime APIs)
python test.py                                       # sanity-checks onnxruntime/numpy/Pillow imports

cd Capture
python face_capture.py                       # MediaPipe
python face_capture_openseeface.py [--port N]
python face_capture_openface.py [--port N]   # needs OpenFace 2.2 Windows binaries + models; Ctrl+C to stop
```

Evaluate/compare trackers: `python compare_log.py record <tracker>_<condition> --protocol --rounds 3` (listens on 9010 in place of Blender/Unity, guided cues), then `python compare_log.py report logs/*.csv --md results.md`. Method and report mapping in `EVALUATION.md`. CPU needs `pip install psutil`.

Offline video comparison: `python process_video.py clip.mp4 --trackers mediapipe openseeface [openface]` then `python compare_video.py logs/video/clip_*.csv --out logs/video/clip_compare` (see `EVALUATION.md`). `process_video.py` reuses the OpenSeeFace/OpenFace mapping functions from the live scripts, so mapping changes apply to both.

Capture keys: `C` recalibrate, `Q`/Esc quit (OpenFace script has no window; Ctrl+C).

Only one capture script can run at a time: they all bind control port 9011 and send to 9010.

Blender: save the .blend inside `Blender/`, then in the Scripting workspace run `facial_receiver.py`, then `facial_control_panel.py`. Unity: install `com.unity.nuget.newtonsoft-json`, add `Unity/FacialMocapReceiver.cs` to a GameObject, assign the face `SkinnedMeshRenderer`.

## Config

`Capture/config.json` drives all three capture scripts (`camera`, `network`, `tracking`, `display`, `output`, plus per-back-end `mediapipe` / `openseeface` / `openface` sections). `openseeface.path` and `openface.exe` are currently absolute paths into this directory. `output.save_json` makes `face_capture.py` periodically overwrite `Capture/controls.json` (diagnostic snapshot; safe to ignore).

## Gotchas

- Model needs ARKit-named shape keys (e.g. `jawOpen`, `eyeBlinkLeft`) on the mesh named `Face`; Unity matching also accepts a `prefix.name` form.
- Blender/Unity can't be run or tested from this environment — verify changes there manually; Python files can at least be checked with `python -m py_compile`.
- `Blender/facial_control_panel.py` and the receiver reference `bpy`, so they can't be imported outside Blender.
