#!/usr/bin/env python
"""fig_knee_prospective_masks.py -- the two per-contrast masks of the knee T1 + T2 data when the mask that comes with
the prospective acquisition is used for the undersampling (CPU, read only, small files only).

User, 2026-12-08 (session Ablation): "Alternatively, you could provide two masks used in the early reconstruction for
this knee data." and then "What I mean is to use the mask that comes with the prospective data for undersampling, which
not only retains the forward-looking data points, but also increases the sampling speed."

Reading: every contrast was acquired by the scanner with its own mask on the phase-encode plane (T1: elliptical
shutter; T2: elliptical shutter + partial-Fourier band) = data/support_<c>.npy (prep_knee.py; equal to the non-zero
k-space lines, checked in fig_knee_masks_used.py). The undersampling mask of a contrast is that prospective mask AND
the AF12 pattern data/mask_af12_pe.npy: only points the scanner acquired are kept, and the acceleration, counted on
the full matrix (matrix points / sampled points, calibration block included), is higher than the pattern's 12.

Panels, rows T1 and T2, on k_y x k_z (rows k_y, columns k_z, as the sagittal mask panels of
fig_knee_reference_image_kspace_mask.py): prospective mask | AF12 pattern (points outside the prospective mask in red)
| the combined mask. The two combined masks are also written as .npy (bool, (Y, Z)).

  gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/fig_knee_prospective_masks.py 15

Nothing in the topic folders is written. Nature style, 600-dpi PNG + PDF + record JSON + SHA256SUMS in
<output root>/gen/figures_kspace on amax (refuses to overwrite), copies to MCGS_ARTIFACT_DIR. No clock value is read.
"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

args = sys.argv[1:]
SUFFIX = "_v1"
if "--suffix" in args:
    i = args.index("--suffix")
    SUFFIX = args[i + 1]
    del args[i:i + 2]
SI = int(args[0]) if args else 15
SUBJECTS = (6, 7, 14, 15)                                   # S06 = development subject; S07, S14, S15 = held out
OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
FIGDIR = OUT / "gen/figures_kspace"
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
NAME = f"knee_s{SI:02d}_t1t2_prospective_x_af12_masks{SUFFIX}"
MM = 1 / 25.4
log = lambda *a: print(*a, flush=True)  # noqa: E731


def topic(si):
    return Path(f"/data0/congcong/code/GS/Results_20260908/KNEE_UIH_T1T2_AF12_S{si:02d}")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load(si):
    T = topic(si)
    m = np.load(T / "data/mask_af12_pe.npy") > 0
    sup = {c: np.load(T / f"data/support_{c}.npy") > 0 for c in ("T1", "T2")}
    assert all(s.shape == m.shape for s in sup.values())
    return m, sup


def numbers(m, sup):
    N = int(m.size)
    row = {"plane_shape_yz": list(m.shape), "matrix_points": N, "pattern_points": int(m.sum()), "pattern_acceleration": N / int(m.sum())}
    for c, s in sup.items():
        e = m & s
        row[c] = dict(prospective_points=int(s.sum()), prospective_acceleration=N / int(s.sum()),
                      combined_points=int(e.sum()), pattern_points_dropped=int((m & ~s).sum()),
                      combined_acceleration=N / int(e.sum()), acceleration_within_prospective_mask=int(s.sum()) / int(e.sum()))
    e1, e2 = m & sup["T1"], m & sup["T2"]
    row["T1_vs_T2"] = dict(both=int((e1 & e2).sum()), T1_only=int((e1 & ~e2).sum()), T2_only=int((e2 & ~e1).sum()))
    return row


rep = {"subject": f"S{SI:02d}",
       "user_request": ["Alternatively, you could provide two masks used in the early reconstruction for this knee data.",
                        "What I mean is to use the mask that comes with the prospective data for undersampling, which not only "
                        "retains the forward-looking data points, but also increases the sampling speed."],
       "definition": "combined mask of a contrast = prospective acquisition mask (support_<c>.npy) AND AF12 pattern (mask_af12_pe.npy); "
                     "acceleration = matrix points on the phase-encode plane / sampled points, calibration block included",
       "plane": "rows k_y (head-foot), columns k_z (anterior-posterior); readout k_x fully sampled", "subjects": {}}
for si in SUBJECTS:
    m_, sup_ = load(si)
    rep["subjects"][f"S{si:02d}"] = numbers(m_, sup_)
    r_ = rep["subjects"][f"S{si:02d}"]
    log(f"ACC S{si:02d} plane {r_['plane_shape_yz']} pattern {r_['pattern_points']} ({r_['pattern_acceleration']:.3f}x) | " + " | ".join(
        f"{c}: prospective {r_[c]['prospective_points']} ({r_[c]['prospective_acceleration']:.3f}x), combined {r_[c]['combined_points']} "
        f"({r_[c]['combined_acceleration']:.3f}x), dropped {r_[c]['pattern_points_dropped']}" for c in ("T1", "T2")) + f" | {r_['T1_vs_T2']}")

m, SUP = load(SI)
ny, nz = m.shape
R = rep["subjects"][f"S{SI:02d}"]
rep["input_sha256"] = {fn: sha(topic(SI) / "data" / fn) for fn in ("mask_af12_pe.npy", "support_T1.npy", "support_T2.npy")}
COMB = {c: m & SUP[c] for c in SUP}
for c in COMB:                                                   # the calibration block is fully inside both combined masks
    yy, zz = np.nonzero(COMB[c])
    blk = COMB[c][ny // 2 - 12:ny // 2 + 12, nz // 2 - 12:nz // 2 + 12]
    R[c]["calibration_block_24x24_complete"] = bool(blk.all())
    assert blk.all(), f"{c}: calibration block not complete in the combined mask"

# ---- figure ------------------------------------------------------------------------------------------------------
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "mathtext.default": "regular"})
BLACK, WHITE, RED, BLUE = "#000000", "#FFFFFF", "#E64B35", "#4DBBD5"
CMAP = ListedColormap([BLACK, WHITE, RED])
FW = 183 * MM
pw, G, TOPROW, ROWGAP, BOT, RGT = 1.60, 0.46, 0.42, 0.24, 0.84, 0.10
ph = pw * ny / nz
L = 0.80 + (FW - 0.80 - RGT - 2 * G - 3 * pw) / 2
FH = 2 * (TOPROW + ph) + ROWGAP + BOT
xs = [L + j * (pw + G) for j in range(3)]
ys = [BOT + ph + ROWGAP + TOPROW, BOT]                           # bottom edge of the T1 row, of the T2 row
fig = plt.figure(figsize=(FW, FH))
N = R["matrix_points"]
letters = iter("abcdef")
for ri, c in enumerate(("T1", "T2")):
    r, sup = R[c], SUP[c]
    cols = (("Prospective acquisition mask", sup.astype(int),
             f"{r['prospective_points']:,} of {N:,} lines acquired · {r['prospective_acceleration']:.2f}×"),
            ("AF12 undersampling pattern", np.where(m & sup, 1, np.where(m, 2, 0)),
             f"{R['pattern_points']:,} points · {R['pattern_acceleration']:.2f}× ({r['pattern_points_dropped']:,} outside, red)"),
            ("Combined mask", COMB[c].astype(int),
             f"{r['combined_points']:,} points · {r['combined_acceleration']:.2f}×"))
    for j, (head, code, note) in enumerate(cols):
        ax = fig.add_axes([xs[j] / FW, ys[ri] / FH, pw / FW, ph / FH])
        ax.imshow(code, cmap=CMAP, vmin=0, vmax=2, interpolation="nearest", origin="upper", aspect="auto")
        if j == 2:
            ax.contour(sup.astype(float), levels=[0.5], colors=BLUE, linewidths=0.5)
        ax.set_xticks([0, nz // 2, nz - 1])
        ax.set_yticks([0, ny // 2, ny - 1])
        ax.tick_params(labelsize=6, pad=1.5)
        if ri == 1:
            ax.set_xlabel(r"$k_z$ (anterior–posterior)", fontsize=6.5, labelpad=1.5)
        if j == 0:
            ax.set_ylabel(r"$k_y$ (head–foot)", fontsize=6.5, labelpad=1.5)
        ytop = ys[ri] + ph
        fig.text(xs[j] / FW, (ytop + 0.20) / FH, next(letters), fontsize=8, fontweight="bold", va="bottom", ha="left")
        fig.text((xs[j] + 0.16) / FW, (ytop + 0.205) / FH, head, fontsize=7, va="bottom", ha="left")
        fig.text(xs[j] / FW, (ytop + 0.05) / FH, note, fontsize=5.8, va="bottom", ha="left")
    fig.text((xs[0] - 0.62) / FW, (ys[ri] + ph / 2) / FH, c, fontsize=8, fontweight="bold", rotation=90, va="center", ha="center")
yl = 0.36
fig.patches.append(Rectangle((xs[0] / FW, (yl - 0.035) / FH), 0.075 / FW, 0.075 / FH, transform=fig.transFigure,
                             facecolor=RED, edgecolor="black", linewidth=0.4))
fig.text((xs[0] + 0.12) / FW, yl / FH, "pattern point outside the prospective mask: no data, not in the combined mask", fontsize=5.8, va="center")
fig.lines.append(Line2D([xs[0] / FW, (xs[0] + 0.075) / FW], [(yl - 0.14) / FH] * 2, transform=fig.transFigure, color=BLUE, linewidth=1.0))
fig.text((xs[0] + 0.12) / FW, (yl - 0.14) / FH, "edge of the prospective acquisition mask", fontsize=5.8, va="center")
fig.text((xs[2] + pw) / FW, (yl - 0.07) / FH, f"× : {ny} × {nz} matrix points / sampled points,\ncalibration block included",
         fontsize=5.8, va="center", ha="right", linespacing=1.25)

FIGDIR.mkdir(parents=True, exist_ok=True)
npy = {c: FIGDIR / f"{NAME}_combined_mask_{c}.npy" for c in COMB}
files = [FIGDIR / f"{NAME}.png", FIGDIR / f"{NAME}.pdf", *npy.values(), FIGDIR / f"{NAME}_record.json", FIGDIR / f"{NAME}_SHA256SUMS"]
assert not any(f.exists() for f in files), "refusing to overwrite an existing figure"
fig.savefig(files[0], dpi=600)
fig.savefig(files[1])
for c, f in npy.items():
    np.save(f, COMB[c])
rep["figure"] = dict(name=NAME, width_mm=183, height_mm=round(FH / MM, 1), dpi=600,
                     panels={"a": "T1 prospective mask", "b": "AF12 pattern on T1", "c": "T1 combined mask",
                             "d": "T2 prospective mask", "e": "AF12 pattern on T2", "f": "T2 combined mask"})
files[-2].write_text(json.dumps(rep, indent=1))
files[-1].write_text("".join(f"{sha(f)}  {f.name}\n" for f in files[:-1]))
for f in files:
    shutil.copy2(f, ART / f.name)
log("PNG_SHA256", sha(files[0]))
log(f"FIG_KNEE_PROSPECTIVE_MASKS_DONE S{SI:02d} {NAME}")
