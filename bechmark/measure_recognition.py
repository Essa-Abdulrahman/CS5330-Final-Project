"""Expression response per clip type: does each tracker move the channels that clip is about?

    python measure_recognition.py

Uses the RAW CSVs from process_video.py. Each clip type has the ARKit channels an expression of
that kind should drive (TARGETS below; chosen from the ARKit definitions, not from the data).
Per clip and tracker:
  target_range  mean over the target channels of (p95 - p5) of the raw trace = how strongly the
                tracker expresses the intended movement (0..1).
  off_range     mean range of the 3 strongest NON-target channels = leakage into other channels.
  selectivity   target_range / off_range (>1: the intended channels dominate).
  responds      target_range >= RESPONSE_THRESHOLD.
  corr          Pearson correlation between the two trackers on the target channels (channels
                where both have range >= MIN_RANGE; mean over channels).
Clips of type 'recoreded_face' (free-form, head turned) have no single target and are skipped.
Writes logs/analysis/target_response.csv and prints a per-type summary.
"""
import os
import sys

import numpy as np

from bench_common import (
    LOG_DIR,
    OUT_DIR,
    TRACKERS,
    RESPONSE_THRESHOLD,
    MIN_RANGE,
    find_runs,
    load_csv,
    table,
    write_csv,
)

TARGETS = {
    "blink": ["eyeBlinkLeft", "eyeBlinkRight"],
    "blinkrl": ["eyeBlinkLeft", "eyeBlinkRight"],
    "smile": ["mouthSmileLeft", "mouthSmileRight"],
    "jaw": ["jawOpen"],
    "browraise": ["browInnerUp", "browOuterUpLeft", "browOuterUpRight"],
    "lookaround": ["eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
                   "eyeLookUpLeft", "eyeLookUpRight", "eyeLookDownLeft", "eyeLookDownRight"],
    "suprize": ["eyeWideLeft", "eyeWideRight", "browInnerUp", "jawOpen"],
    "sad": ["mouthFrownLeft", "mouthFrownRight", "browInnerUp"],
    "confused": ["browDownLeft", "browDownRight"],
}


def clip_type(name):
    """Extract the clip type from a video filename.

    Args:
        name: Video filename without its extension.

    Returns:
        Clip type, with a trailing numeric recording identifier removed.

    This allows multiple recordings of the same expression to be
    grouped together during the summary analysis.
    """
    base = name.rsplit("_", 1)[0] if name.rsplit("_", 1)[-1].isdigit() else name
    return base


def rng(x, det):
    """Calculate the robust signal range for detected frames.

    Args:
        x: NumPy array containing channel values.
        det: Boolean array indicating successful detections.

    Returns:
        Difference between the 95th and 5th percentiles.

    The percentile range reduces sensitivity to isolated extreme
    values compared with using the absolute maximum and minimum.
    At least 11 valid samples are required for a meaningful range.
    """
    v = x[det & np.isfinite(x)]
    return float(np.percentile(v, 95) - np.percentile(v, 5)) if len(v) > 10 else 0.0


def main():
    """Calculate recognition response and tracker agreement.

    Loads raw benchmark CSV files, groups videos by clip type,
    calculates target and non-target channel ranges, and evaluates
    correlation between trackers.

    Results are written to target_response.csv and summarized
    by clip type.
    """
    
    runs = find_runs(LOG_DIR)
    videos = sorted({k[0] for k in runs})
    rows = []
    for v in videos:
        ct = clip_type(v)
        if ct not in TARGETS:
            continue
        tg = TARGETS[ct]
        d = {tr: load_csv(runs[(v, tr, None)]) for tr in TRACKERS if (v, tr, None) in runs}
        if len(d) < 2:
            continue
        cors = []
        for c in tg:
            a, b = d["mediapipe"], d["openseeface"]
            ra, rb = rng(a["x"][c], a["det"]), rng(b["x"][c], b["det"])
            ok = a["det"] & b["det"] & np.isfinite(a["x"][c]) & np.isfinite(b["x"][c])
            if ra >= MIN_RANGE and rb >= MIN_RANGE and ok.sum() > 10:
                cors.append(np.corrcoef(a["x"][c][ok], b["x"][c][ok])[0, 1])
        corr = float(np.mean(cors)) if cors else np.nan
        for tr in TRACKERS:
            r = {c: rng(x, d[tr]["det"]) for c, x in d[tr]["x"].items()}
            t = float(np.mean([r[c] for c in tg]))
            off = float(np.mean(sorted([r[c] for c in r if c not in tg])[-3:]))
            rows.append([v, ct, tr, "%.3f" % t, "%.3f" % off, "%.2f" % (t / max(off, 1e-3)),
                         int(t >= RESPONSE_THRESHOLD), "%.2f" % corr if corr == corr else ""])
    hdr = ["video", "type", "tracker", "target_range", "off_range", "selectivity", "responds", "corr_mp_osf"]
    write_csv(os.path.join(OUT_DIR, "target_response.csv"), hdr, rows)

    print("\nPer clip type (mean over clips):")
    out = []
    for ct in TARGETS:
        row = [ct]
        for tr in TRACKERS:
            rs = [r for r in rows if r[1] == ct and r[2] == tr]
            if not rs:
                break
            row += ["%.2f" % np.mean([float(r[3]) for r in rs]), "%.2f" % np.mean([float(r[5]) for r in rs]),
                    "%d/%d" % (sum(r[6] for r in rs), len(rs))]
        else:
            cs = [float(r[7]) for r in rows if r[1] == ct and r[2] == "mediapipe" and r[7] != ""]
            row.append("%.2f" % np.mean(cs) if cs else "-")
            out.append(row)
    table(out, ["type", "mp_range", "mp_select", "mp_resp", "osf_range", "osf_select", "osf_resp", "corr"])


if __name__ == "__main__":
    main()
