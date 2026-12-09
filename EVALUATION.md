# Evaluation protocol

Compares MediaPipe, OpenSeeFace and OpenFace on the same pipeline with `Capture/compare_log.py`.

## Procedure (identical for every run)
1. Close Blender/Unity (the logger takes UDP 9010). `pip install psutil` once for CPU numbers.
2. Same person, same headring position, same camera settings, nothing else heavy running.
3. From `Capture/`:
   ```
   python compare_log.py record <tracker>_<condition> --protocol --rounds 3
   ```
   then start the capture script. Follow the cues (beep at each expression, hold for the stated
   seconds, relax at "relax"). Session is about 3 minutes. Keep the face still during `prep`/`neutral`
   so calibration is clean.
4. Repeat for `mediapipe`, `openseeface`, `openface` x conditions, e.g. `_bright`, `_dim`, `_backlit`,
   `_sidelight`, `_mixed`. Measure each condition's illuminance (phone lux app) and note it.
5. `python compare_log.py report logs/*.csv --md results.md`

Only one capture script can run at a time (shared ports). Run tracker comparisons back to back.

## Mapping to the five report sections

| Section | Rows in the report table | How to read it |
|---|---|---|
| 1 Tracking stability | `rest std (mean/worst ch)`, `rest \|dv\| per frame`, `rest offset` | Face is still during neutral/rest, so std and per-frame change = jitter/unwanted movement. Offset = how far a resting face sits from 0 after calibration. |
| 2 Expression recognition | `recognition accuracy %`, `worst-class recall`, `target response`, `off-target leak`, confusion matrix | Nearest-centroid classifier on all 52 channels, trained on other rounds (needs `--rounds` >= 2). High target response with low leak = clean, separable expressions. Channel coverage (how many channels move) also appears as the confusion structure. |
| 3 Temporal responsiveness | `cue->50% median/p90 ms`, `rise 10-90% ms`, `transport lat ms` | Includes human reaction time (same for all trackers): use for comparison only. For absolute latency, film screen + face at 120 fps (phone slow-mo) with an on-screen counter and count frames. |
| 4 Processing performance | `FPS (packet rate)`, `interval p50/p99`, `max gap`, `CPU %`, `RAM MB` | FPS is capped by camera rate and `network.send_hz`. CPU is share of the whole machine used by the capture process (+ `FeatureExtraction.exe`). Note the CPU model and whether the GPU is used. |
| 5 Robustness | same table, one column per condition | Compare `face lost %`, `dropout events`, stability, and recognition accuracy across `_bright` vs `_dim` etc. per tracker. |

## Offline comparison on a recorded video (same frames for every tracker)

Better than live runs for per-channel comparison: no performer variation, no timing noise.

```
cd Capture
python process_video.py clip.mp4 --trackers mediapipe openseeface openface   # -> logs/video/clip_<tracker>.csv
python compare_video.py logs/video/clip_*.csv --out logs/video/clip_compare   # table + .csv + .png
python compare_video.py logs/video/clip_*.csv --channels eyeBlinkRight eyeLookDownLeft jawOpen
```

- Phone clips are often stored sideways with no rotation metadata: add `--rotate 90` (clockwise; 180/270 also work)
  and check `logs/video/<name>_frame0.jpg` shows an upright face. OpenSeeFace found 0 faces on a sideways clip.
- Raw tracker output (no calibration/smoothing) mapped to ARKit names as in the live scripts.
- Per channel: status (`unmapped`/`flat`/`active`), range, jitter-based snr, pairwise correlation and
  lag between trackers, left/right swap flag, and a heuristic verdict. The PNG overlays all trackers
  (min-max scaled) against video time so you can scrub the video to see who is right.
- No ground truth: correlation = agreement, not accuracy. For accuracy, note by hand the times of
  blinks/smiles/jaw opens in the video and check each trace against them.
- Record the clip with the headring camera, with deliberate isolated expressions (blinks, winks, gaze
  up/down/left/right with head still, brows, smile, jaw open, pucker, cheek puff) held ~1 s, plus a
  neutral stretch. Re-record in different lighting for the robustness section.
- Preliminary run on OpenFace's bundled `default.wmv` (not headring footage): OpenSeeFace outputs
  nothing for eyeLook*, brows, cheekPuff (unmapped) and its mouth channels saturate; MediaPipe
  tracks every blink while OpenSeeFace catches only some. Treat as a smoke test, not a result.

## Caveats to state in the report
- Single performer, scripted expressions; no ground-truth blendshapes, so "accuracy" is separability of
  expressions, not agreement with a true value.
- OpenSeeFace and OpenFace outputs are approximate mappings to ARKit names (unverified), so absolute
  channel values are not comparable to MediaPipe; compare stability, separability, timing.
- Smoothing (`expression_alpha`) and `apply_neutral` change jitter/latency: keep config identical across runs and report it.
- Packet timestamp is taken after inference, so camera-to-packet delay is not in `transport lat`.
