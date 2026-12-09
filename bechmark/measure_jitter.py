"""Temporal stability (jitter) of the benchmark outputs.

Reads <video>_<tracker>_{raw,alphaX_smoothed}.csv from process_video.py and writes
logs/analysis/jitter_per_video.csv, jitter_summary.csv and jitter_summary.png.

Per channel (only frames where the face was detected, in contiguous segments so gaps never
create fake jumps), then averaged over the chosen channels:
  hf_noise     RMS of the 2nd difference / sqrt(6). For white noise this equals its std; smooth
               real motion contributes almost nothing, so it separates jitter from expression.
               Units = blendshape value (0..1).
  noise_floor  hf_noise measured only in the quietest 20% of 9-frame windows (resting jitter).
  rel_noise %  hf_noise / channel range (p95-p5 of the RAW trace of the same tracker+video), so
               trackers with different output scales are comparable. Channels whose raw range is
               below --min-range (nothing happened) are excluded from this and the averages.
  mean |dv|    mean absolute frame-to-frame change (includes real motion).
  spikes/100f  one-frame glitches per 100 frames: |x - median of 5 neighbours| > 0.15.
  peak_keep %  smoothed peak / raw peak (p99), i.e. what smoothing costs in amplitude on fast
               events like blinks. Only for smoothed configs.
Lower noise is better; for smoothed configs read noise reduction together with peak_keep.

Channel sets (--channels):
  mapped (default) channels that OpenSeeFace ever outputs non-constantly in these logs, so both
                   trackers are judged on the same channels.
  all              every channel with enough motion in that tracker's own raw output.
"""

import os
import sys

import numpy as np
from bench_common import (
    ALPHA,
    LOG_DIR,
    OUT_DIR,
    TRACKERS,
    SPIKE_THR,
    Q_WIN,
    MIN_RANGE,
    NEUTRAL_START,
    NEUTRAL_END,
    FPS,
    config_label,
    find_runs,
    load_csv,
    segments,
    table,
    write_csv,
    validate_directories,
    ensure_output_dirs,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import (ALPHA, LOG_DIR, OUT_DIR, TRACKERS, config_label,  # noqa: E402
                          find_runs, load_csv, segments, table, write_csv)

SPIKE_THR = 0.15
Q_WIN = 9
MIN_RANGE = 0.01
NEUTRAL_START = 2.0
NEUTRAL_END = 7.0
FPS = 30

def seg_apply(x, det, fn):
    """Run fn(segment_values) over each contiguous detected segment; concatenate the results."""
    outs = []
    for s, e in segments(det, 5):
        v = x[s:e]
        if np.isfinite(v).all():
            outs.append(fn(v))
    return np.concatenate(outs) if outs else np.array([])


def second_diff(v):
    return v[2:] - 2 * v[1:-1] + v[:-2]


def rolling_median5(v):
    pad = np.pad(v, 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)


def hf_noise(x, det):
    d = seg_apply(x, det, second_diff)
    return float(np.sqrt(np.mean(d ** 2) / 6.0)) if len(d) else np.nan


def noise_floor(x, det):
    """hf_noise in the quietest 20% of Q_WIN-frame windows."""
    vals = []
    for s, e in segments(det, Q_WIN):
        v = x[s:e]
        if not np.isfinite(v).all():
            continue
        w = np.lib.stride_tricks.sliding_window_view(v, Q_WIN)
        vals.append(np.sqrt(np.mean(np.diff(w, 2, axis=1) ** 2, axis=1) / 6.0))
    if not vals:
        return np.nan
    a = np.concatenate(vals)
    return float(np.mean(np.sort(a)[:max(1, len(a) // 5)]))


def mean_abs_dv(x, det):
    d = seg_apply(x, det, np.diff)
    return float(np.mean(np.abs(d))) if len(d) else np.nan


def spikes_per_100(x, det):
    r = seg_apply(x, det, lambda v: np.abs(v - rolling_median5(v)))
    n = int(np.sum(det))
    return 100.0 * float(np.sum(r > SPIKE_THR)) / n if n else np.nan


def rng(x, det):
    v = x[det & np.isfinite(x)]
    return float(np.percentile(v, 95) - np.percentile(v, 5)) if len(v) > 10 else 0.0


def peak(x, det):
    v = x[det & np.isfinite(x)]
    return float(np.percentile(v, 99)) if len(v) > 10 else np.nan


def mapped_channels(runs, videos):
    """Channels the OpenSeeFace mapping ever drives in these logs."""
    ch = set()
    for (v, tr, a), p in runs.items():
        if tr == "openseeface" and a is None and v in videos:
            d = load_csv(p)
            for c, x in d["x"].items():
                u = x[d["det"] & np.isfinite(x)]
                if len(u) > 5 and u.max() - u.min() > 1e-4:
                    ch.add(c)
    return sorted(ch)

def neutral_values(x, det, start, end, fps):
    s = int(start * fps)
    e = int(end * fps)

    v = x[s:e]
    d = det[s:e]

    return v[d & np.isfinite(v)]


def neutral_std(x, det, start, end, fps):
    v = neutral_values(x, det, start, end, fps)
    return float(np.std(v)) if len(v) > 1 else np.nan


def neutral_range(x, det, start, end, fps):
    v = neutral_values(x, det, start, end, fps)
    return float(np.percentile(v, 95) -
                 np.percentile(v, 5)) if len(v) > 10 else np.nan


def neutral_rms_dv(x, det, start, end, fps):
    s = int(start * fps)
    e = int(end * fps)

    d = seg_apply(x[s:e], det[s:e], np.diff)
    return float(np.sqrt(np.mean(d ** 2))) if len(d) else np.nan

# Configuration
# =========================

VIDEOS = None          # None = all videos
CHANNELS = "all"    # "mapped" or "all"

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    runs = find_runs(LOG_DIR)
    videos = sorted({k[0] for k in runs})
    if VIDEOS:
        videos = [v for v in videos if v in VIDEOS]

    if not videos:
        raise RuntimeError("No matching logs in " + LOG_DIR)
    
    chset = (mapped_channels(runs, set(videos)) if CHANNELS == "mapped" else None)
    print(
        "%d videos; channel set: %s%s" % (
            len(videos),
            CHANNELS,
            " (%d channels)" % len(chset) if chset else ""
        )
    )
    
    print("%d videos; channel set: %s%s" % (len(videos), CHANNELS,
          " (%d channels)" % len(chset) if chset else ""))

    configs = [None] + list(ALPHA)
    per = []
    for v in videos:
        for tr in TRACKERS:
            if (v, tr, None) not in runs:
                continue
            raw = load_csv(runs[(v, tr, None)])
            chans = chset if chset is not None else list(raw["x"])
            raw_rng = {c: rng(raw["x"][c], raw["det"]) for c in chans}
            raw_peak = {c: peak(raw["x"][c], raw["det"]) for c in chans}
            use = [c for c in chans if raw_rng[c] >= MIN_RANGE]
            for al in configs:
                key = (v, tr, al)
                if key not in runs:
                    continue
                d = raw if al is None else load_csv(runs[key])
                det = d["det"]
                m = {k: [] for k in (
                        "hf", "floor", "rel", "dv", "spk", "keep",
                        "neutral_std", "neutral_range", "neutral_rms_dv"
                    )}
                
                for c in use:
                    x = d["x"][c]
                    h = hf_noise(x, det)
                    m["hf"].append(h)
                    m["floor"].append(noise_floor(x, det))
                    m["rel"].append(100 * h / raw_rng[c])
                    m["dv"].append(mean_abs_dv(x, det))
                    m["spk"].append(spikes_per_100(x, det))
                    m["neutral_std"].append(neutral_std(x, det, NEUTRAL_START, NEUTRAL_END, FPS))
                    m["neutral_range"].append(neutral_range(x, det, NEUTRAL_START, NEUTRAL_END, FPS))
                    m["neutral_rms_dv"].append(neutral_rms_dv(x, det, NEUTRAL_START, NEUTRAL_END, FPS))
                    if al is not None and raw_peak[c] > 0.05:
                        m["keep"].append(100 * peak(x, det) / raw_peak[c])

                def mean(k):
                    return float(np.nanmean(m[k])) if m[k] else np.nan
                per.append([
                    v, tr, config_label(al), len(use),
                    "%.1f" % (100 * det.mean()),
                    "%.5f" % mean("hf"),
                    "%.5f" % mean("floor"),
                    "%.2f" % mean("rel"),
                    "%.5f" % mean("dv"),
                    "%.2f" % mean("spk"),
                    "%.1f" % mean("keep") if m["keep"] else "",
                    "%.5f" % mean("neutral_std"),
                    "%.5f" % mean("neutral_range"),
                    "%.5f" % mean("neutral_rms_dv")
                ])

    hdr = [
        "video", "tracker", "config", "n_channels", "detected_%",
        "hf_noise", "noise_floor", "rel_noise_%",
        "mean_abs_dv", "spikes_per_100f", "peak_keep_%",
        "neutral_std", "neutral_range", "neutral_rms_dv"
    ]
    
    write_csv(os.path.join(OUT_DIR, "jitter_per_video.csv"), hdr, per)

    def f(r, i):
        try:
            return float(r[i])
        except ValueError:
            return np.nan
    summ = []
    for tr in TRACKERS:
        for al in configs:
            lab = config_label(al)
            rs = [r for r in per if r[1] == tr and r[2] == lab and r[3] > 0]
            if not rs:
                continue

            def col(i):
                return float(np.nanmean([f(r, i) for r in rs]))
            summ.append([
                tr, lab, len(rs),
                "%.4f" % col(5),
                "%.4f" % col(6),
                "%.1f" % col(7),
                "%.4f" % col(8),
                "%.2f" % col(9),
                "%.0f" % col(10) if lab != "raw" else "-",
                "%.5f" % col(11),
                "%.5f" % col(12),
                "%.5f" % col(13)
            ])
            
    shdr = [
        "tracker", "config", "videos",
        "hf_noise", "noise_floor", "rel_noise_%",
        "mean_abs_dv", "spikes/100f", "peak_keep_%",
        "neutral_std", "neutral_range", "neutral_rms_dv"
    ]
    print()
    table(summ, shdr)
    write_csv(os.path.join(OUT_DIR , "jitter_summary.csv"), shdr, summ)

    def cat_of(v):
        return v.rsplit("_", 1)[0] if v.rsplit("_", 1)[-1].isdigit() else v
    print("\nrel_noise_% on RAW output by clip type (lower = steadier):")
    rows = []
    for cat in sorted({cat_of(v) for v in videos}):
        row = [cat]
        for tr in TRACKERS:
            rs = [f(r, 7) for r in per if r[1] == tr and r[2] == "raw" and r[3] > 0 and cat_of(r[0]) == cat]
            row.append("%.1f" % np.nanmean(rs) if rs else "-")
        rows.append(row)
    table(rows, ["clip type"] + TRACKERS)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labs = [config_label(al) for al in configs]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for ax, (idx, title) in zip(axes, [(9, "hf_noise (lower = steadier)"),
                                           (11, "noise relative to channel range, %")]):
            w = 0.38
            for k, tr in enumerate(TRACKERS):
                vals = []
                for lab in labs:
                    r = [s for s in summ if s[0] == tr and s[1] == lab]
                    vals.append(float(r[0][idx]) if r else np.nan)
                ax.bar(np.arange(len(labs)) + (k - 0.5) * w, vals, w, label=tr)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs)
            ax.set_title(title, fontsize=10)
            ax.legend(fontsize=8)
        fig.tight_layout()
        p = os.path.join(OUT_DIR, "jitter_summary.png")
        fig.savefig(p, dpi=110)
        print("wrote", p)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
