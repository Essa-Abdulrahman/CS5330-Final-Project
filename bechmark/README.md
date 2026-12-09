# Benchmark (MediaPipe vs. OpenSeeFace)

Offline comparison of the two tracking back-ends on recorded clips. The folder name `bechmark` is kept as in the repository.

| Path | Purpose |
|---|---|
| `Recording/` | Input clips `<expression>_<n>.mp4` plus free-form `recoreded_face.mp4` |
| `bench_config.json` | Frame rate, smoothing alphas (0.2, 0.45, 0.7), thresholds, neutral window |
| `bench_common.py` | Shared paths, constants, CSV and table helpers |
| `process_video.py` | Runs both trackers on every clip; writes raw and smoothed per-frame CSVs |
| `measure_jitter.py` | Temporal stability: high-frequency noise, noise floor, spikes, peak retention |
| `measure_latency_fps.py` | Per-frame processing time, FPS, CPU/RAM, smoothing lag, tracker lag, latency budget |
| `measure_recognition.py` | Whether each tracker drives the channels each expression should (range, selectivity, correlation) |
| `logs/video/` | Per-frame CSVs (`<clip>_<tracker>_raw.csv`, `..._alpha0.45_smoothed.csv`) and first-frame images |
| `logs/analysis/` | Summary CSVs and `jitter_summary.png` |

## Reproduce

Install `../requirements.txt`, then run in order from this folder:

```powershell
python process_video.py
python measure_jitter.py
python measure_latency_fps.py
python measure_recognition.py
```

Scripts take no required arguments; options (`VIDEOS`, `CHANNELS`, `REPEATS`, `WARMUP`, `MAX_FRAMES`, `RUN_BENCH/RUN_LAG/RUN_BUDGET`) are constants at the top of each script. Latency, FPS, CPU and RAM depend on the machine; close other heavy programs and use the repeats to judge spread. Metric definitions are in each script's docstring.
