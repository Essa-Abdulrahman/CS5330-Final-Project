"""
--- bench -------------------------------------------------------------------------------
Frames are decoded into memory first (up to --max-frames per video) so only the tracker work is
timed. For every frame, with a fresh tracker per video and --warmup frames discarded:
    pre_ms    colour conversion / image wrapper (MediaPipe) - nothing for OpenSeeFace
    infer_ms  the tracker call (detect_for_video / Tracker.predict)
    post_ms   blendshape extraction/mapping + exponential smoothing (alpha 0.45)
    total_ms  sum = software processing latency of one frame (frame in -> blendshapes out)
Reported per tracker: mean/p50/p95/p99/max total_ms, FPS = 1000/mean (what it could sustain, no
camera limit), % of frames slower than the frame period (frames a 30 fps live feed would drop or
queue), process CPU (cores busy while processing; also as % of the machine), peak RAM.
Close other heavy programs while benchmarking; repeats (--repeats, default 3) show run-to-run spread.
Writes logs/analysis/latency_fps_frames.csv and latency_fps_summary.csv.

--- lag ---------------------------------------------------------------------------------
Uses the CSVs from process_video.py. Both are delays in *when the output reacts to a change*:
  smoothing lag    delay added by the exponential smoother: time at which the smoothed trace reaches
                   50% of an upward expression edge minus when the raw trace does (median over all
                   edges, channels with raw range >= 0.25). Theory for an EMA: (1-alpha)/alpha frames.
  tracker lag      OpenSeeFace raw edge time minus MediaPipe raw edge time for the same expression
                   (matched within +-0.5 s). Positive = OpenSeeFace reacts later. Both saw the same
                   frames, so this is the real relative response delay of the two models.

--- budget ------------------------------------------------------------------------------
Software latency per tracker and smoothing setting = processing p50 + smoothing lag. NOT included:
camera exposure/USB transfer, UDP/Blender/Unity, display (not measurable offline; measure with a
high-speed phone video of a screen/LED if the report needs end-to-end numbers).
"""

import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import (ALPHA, LOG_DIR, OUT_DIR, TRACKERS, config_label, find_runs,  # noqa: E402
                          load_csv, table, write_csv)
from mocap_common import BASE_DIR, load_config  # noqa: E402

BENCH_DIR = os.path.join(os.path.dirname(BASE_DIR), "bechmark")
SUMMARY = os.path.join(OUT_DIR, "latency_fps_summary.csv")
SMOOTH_ALPHA = 0.45          # smoothing included in post_ms (the project's default)

# Which operations to run
RUN_BENCH = True
RUN_LAG = True
RUN_BUDGET = True

# Video selection
VIDEOS = None
# None = all videos

# Benchmark settings
REPEATS = 3
WARMUP = 15
MAX_FRAMES = 150

# Lag analysis
MIN_RANGE = 0.25

# ------------------------------------------------------------------ bench
def decode(path, max_frames):
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fr = []
    while len(fr) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    cap.release()
    return fps, fr


def bench_mediapipe(frames, fps, warmup, cfg):
    import cv2
    import mediapipe as mp
    from smoothing import ExponentialSmoother
    mpc = cfg["mediapipe"]
    vis = mp.tasks.vision
    opts = vis.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=os.path.join(BASE_DIR, mpc["model_path"])),
        running_mode=vis.RunningMode.VIDEO, num_faces=1,
        min_face_detection_confidence=mpc["detection_confidence"],
        min_face_presence_confidence=mpc["presence_confidence"],
        min_tracking_confidence=mpc["tracking_confidence"], output_face_blendshapes=True)
    sm = ExponentialSmoother(SMOOTH_ALPHA)
    out, last = [], -1
    with vis.FaceLandmarker.create_from_options(opts) as lm:
        for i, f in enumerate(frames):
            ts = max(int(i * 1000.0 / fps), last + 1)
            last = ts
            t0 = time.perf_counter()
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            t1 = time.perf_counter()
            res = lm.detect_for_video(img, ts)
            t2 = time.perf_counter()
            if res.face_blendshapes and res.face_landmarks:
                sm.update_dict({c.category_name: min(1.0, max(0.0, float(c.score)))
                                for c in res.face_blendshapes[0]})
            else:
                sm.reset()
            t3 = time.perf_counter()
            if i >= warmup:
                out.append((i, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3))
    return out


def bench_openseeface(frames, fps, warmup, cfg):
    import face_capture_openseeface as osf
    from smoothing import ExponentialSmoother
    Tracker = osf.import_tracker()
    c = osf.OSF
    h, w = frames[0].shape[:2]
    tr = Tracker(w, h, model_type=c.get("model_type", 3), max_threads=c.get("max_threads", 4),
                 threshold=c.get("threshold"), max_feature_updates=c.get("max_feature_updates", 900),
                 silent=True)
    gain = osf.get_gain()
    sm = ExponentialSmoother(SMOOTH_ALPHA)
    out = []
    for i, f in enumerate(frames):
        t1 = time.perf_counter()
        faces = tr.predict(f)
        t2 = time.perf_counter()
        face = next((x for x in faces if x.success), None)
        if face is not None:
            sm.update_dict(osf.features_to_blendshapes(face.current_features or {}, gain))
        else:
            sm.reset()
        t3 = time.perf_counter()
        if i >= warmup:
            out.append((i, 0.0, (t2 - t1) * 1e3, (t3 - t2) * 1e3))
    return out


def run_bench():
    import psutil
    vids = sorted(glob.glob(os.path.join(BENCH_DIR, "Recording", "*.mp4")))
    cfg = load_config()
    if VIDEOS is not None:
        vids = [
            v for v in vids
            if os.path.splitext(os.path.basename(v))[0] in VIDEOS
        ]
    if not vids:
        raise RuntimeError("No videos found in " + BENCH_DIR)
    proc = psutil.Process()
    ncpu = psutil.cpu_count() or 1
    frame_rows, agg = [], {t: {"ms": [], "cpu": 0.0, "wall": 0.0, "rss": 0.0, "budget": []} for t in TRACKERS}
    for v in vids:
        name = os.path.splitext(os.path.basename(v))[0]
        fps, frames = decode(v, MAX_FRAMES)
        if len(frames) <= WARMUP + 5:
            print("skip %s (only %d frames)" % (name, len(frames)))
            continue
        for tr in TRACKERS:
            fn = bench_mediapipe if tr == "mediapipe" else bench_openseeface
            for rep in range(REPEATS):
                c0, w0 = proc.cpu_times(), time.perf_counter()
                res = fn(frames, fps, WARMUP, cfg)
                wall = time.perf_counter() - w0
                c1 = proc.cpu_times()
                cpu = (c1.user + c1.system) - (c0.user + c0.system)
                tot = np.array([p + i + q for _, p, i, q in res])
                g = agg[tr]
                g["ms"].extend(tot)
                g["cpu"] += cpu
                g["wall"] += wall
                g["rss"] = max(g["rss"], proc.memory_info().rss / 1e6)
                g["budget"].extend(tot > 1000.0 / fps)
                for (i, p, inf, q), t in zip(res, tot):
                    frame_rows.append([name, tr, rep, i, "%.2f" % p, "%.2f" % inf, "%.2f" % q, "%.2f" % t])
                print("%-14s %-12s rep%d  p50 %.1f ms  p95 %.1f ms" % (
                    name, tr, rep, np.median(tot), np.percentile(tot, 95)))
    write_csv(os.path.join(OUT_DIR, "latency_fps_frames.csv"),
              ["video", "tracker", "repeat", "frame", "pre_ms", "infer_ms", "post_ms", "total_ms"], frame_rows)
    rows = []
    for tr in TRACKERS:
        g = agg[tr]
        if not g["ms"]:
            continue
        m = np.array(g["ms"])
        cores = g["cpu"] / g["wall"]
        rows.append([tr, len(m), "%.1f" % m.mean(), "%.1f" % np.percentile(m, 50), "%.1f" % np.percentile(m, 95),
                     "%.1f" % np.percentile(m, 99), "%.1f" % m.max(), "%.0f" % (1000 / m.mean()),
                     "%.1f" % (100 * np.mean(g["budget"])), "%.2f" % cores, "%.1f" % (100 * cores / ncpu),
                     "%.0f" % g["rss"]])
    hdr = ["tracker", "frames", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms", "FPS(1000/mean)",
           "over_frame_period_%", "cpu_cores", "cpu_%_of_machine", "peak_RSS_MB"]
    print()
    table(rows, hdr)
    write_csv(SUMMARY, hdr, rows)
    print("(%d logical CPUs; RSS is the whole benchmark process incl. both trackers' libraries)" % ncpu)


# ------------------------------------------------------------------ lag
def rising_edges(x, t, det, lo, hi):
    """Interpolated times at which x crosses the 50% level upward, inside detected segments."""
    th = lo + 0.5 * (hi - lo)
    out = []
    for i in range(1, len(x)):
        if det[i] and det[i - 1] and np.isfinite(x[i]) and np.isfinite(x[i - 1]) and x[i - 1] < th <= x[i]:
            out.append(t[i - 1] + (th - x[i - 1]) / (x[i] - x[i - 1]) * (t[i] - t[i - 1]))
    return out


def channel_range(x, det):
    v = x[det & np.isfinite(x)]
    return (np.percentile(v, 5), np.percentile(v, 95)) if len(v) > 10 else (0, 0)


def run_lag():
    runs = find_runs(LOG_DIR)
    videos = sorted({k[0] for k in runs})
    if VIDEOS:
        videos = [v for v in videos if v in VIDEOS]
    smooth = {(tr, al): [] for tr in TRACKERS for al in ALPHA}
    tlag = []
    for v in videos:
        raw = {tr: load_csv(runs[(v, tr, None)]) for tr in TRACKERS if (v, tr, None) in runs}
        for tr, d in raw.items():
            for al in ALPHA:
                if (v, tr, al) not in runs:
                    continue
                s = load_csv(runs[(v, tr, al)])
                for c, x in d["x"].items():
                    lo, hi = channel_range(x, d["det"])
                    if hi - lo < MIN_RANGE:
                        continue
                    er = rising_edges(x, d["t"], d["det"], lo, hi)
                    es = rising_edges(s["x"][c], s["t"], s["det"], lo, hi)
                    for t0 in er:
                        later = [t for t in es if 0 <= t - t0 <= 1.0]
                        if later:
                            smooth[(tr, al)].append(1000 * (later[0] - t0))
        if len(raw) == 2:
            m, o = raw["mediapipe"], raw["openseeface"]
            for c in o["x"]:
                lo_o, hi_o = channel_range(o["x"][c], o["det"])
                lo_m, hi_m = channel_range(m["x"][c], m["det"])
                if hi_o - lo_o < MIN_RANGE or hi_m - lo_m < MIN_RANGE:
                    continue
                em = rising_edges(m["x"][c], m["t"], m["det"], lo_m, hi_m)
                eo = rising_edges(o["x"][c], o["t"], o["det"], lo_o, hi_o)
                for t0 in em:
                    near = [t - t0 for t in eo if abs(t - t0) <= 0.5]
                    if near:
                        tlag.append(1000 * min(near, key=abs))
    fp = 1000 / 30.0
    rows = []
    for tr in TRACKERS:
        for al in ALPHA:
            v = smooth[(tr, al)]
            theory = (1 - al) / al * fp
            rows.append([tr, config_label(al), len(v),
                         "%.0f" % np.median(v) if v else "-",
                         "%.0f-%.0f" % (np.percentile(v, 25), np.percentile(v, 75)) if v else "-",
                         "%.0f" % theory])
    print("Smoothing lag (ms) added to an upward edge, vs. raw output:")
    table(rows, ["tracker", "config", "edges", "median_ms", "IQR_ms", "theory_ms@30fps"])
    write_csv(os.path.join(OUT_DIR, "smoothing_lag.csv"),
              ["tracker", "config", "edges", "median_ms", "IQR_ms", "theory_ms"], rows)
    print()
    if tlag:
        t = np.array(tlag)
        print("Tracker lag, OpenSeeFace minus MediaPipe, same expression edges (+ = OpenSeeFace later):")
        print("  n=%d edges  median %+.0f ms  IQR %+.0f..%+.0f ms  (frame period %.0f ms, so differences "
              "under ~%.0f ms are below the video's resolution)" % (
                  len(t), np.median(t), np.percentile(t, 25), np.percentile(t, 75), fp, fp))
    else:
        print("Tracker lag: no matching edges found.")
    return {(tr, al): (np.median(v) if v else 0.0) for (tr, al), v in smooth.items()}


# ------------------------------------------------------------------ budget
def run_budget(sm_lag):
    if not os.path.exists(SUMMARY):
        print("\n(no bench summary yet: run `bench` to get the combined latency budget)")
        return
    import csv
    with open(SUMMARY, newline="") as f:
        proc = {r["tracker"]: float(r["p50_ms"]) for r in csv.DictReader(f)}
    rows = []
    for tr in TRACKERS:
        if tr not in proc:
            continue
        for al in [None] + list(ALPHA):
            lag = 0.0 if al is None else sm_lag.get((tr, al), 0.0)
            rows.append([tr, config_label(al), "%.0f" % proc[tr], "%.0f" % lag, "%.0f" % (proc[tr] + lag)])
    print("\nSoftware latency budget (ms) = processing p50 + smoothing lag; excludes camera, network, display:")
    table(rows, ["tracker", "config", "processing", "smoothing", "total"])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 60)
    print("LATENCY AND FPS BENCHMARK")
    print("=" * 60)

    if VIDEOS is None:
        print("Videos: all")
    else:
        print("Videos:", ", ".join(VIDEOS))

    print("Benchmark repeats:", REPEATS)
    print("Warmup frames:", WARMUP)
    print("Maximum frames:", MAX_FRAMES)
    print("Minimum channel range:", MIN_RANGE)
    print("Smoothing alpha:", SMOOTH_ALPHA)

    if RUN_BENCH:
        print("\n--- Processing benchmark ---")
        run_bench()

    lags = {}

    if RUN_LAG:
        print("\n--- Smoothing lag analysis ---")
        lags = run_lag()

    if RUN_BUDGET:
        print("\n--- Combined latency budget ---")
        run_budget(lags)

    print("\nAll requested analyses completed.")

if __name__ == "__main__":
    main()
