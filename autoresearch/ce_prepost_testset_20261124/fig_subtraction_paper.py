#!/usr/bin/env python3
"""fig_subtraction_paper.py -- (CPU) paper-format figure of the subtraction image (enhanced - plain) of ONE test subject.

Made for the subject with the enhancing mass (9003136585). Nothing is reconstructed or rescored: the volumes, the
lesion region and the numbers are those of lesion_subtraction.py (its lesion_<subject>.json must exist). Gate: the two
quantities drawn as bars are recomputed here from the volumes and must equal the json values.

Layout (183 mm, Nature style: sans 5-7 pt, bold a/b/c/d, no title inside, inferno error maps, 600 dpi PNG + PDF):
  a  reference, whole transverse plane through the lesion: plain scan, enhanced, subtraction; the magnified box outlined
  b  the magnified box, reference + eleven methods; rows: plain scan, enhanced, subtraction, |subtraction error|.
     Numbers on the plain / enhanced panels: PSNR (dB) and SSIM of the lesion region. Arrows (weighted-image panels
     only, never on the whole plane or the error maps): the same place in every panel, head on the lesion rim.
     Bottom-left cell: the reference subtraction with the lesion (solid) and the lesion region (dashed) outlined.
  c  RMSE of the subtraction in the lesion region, per method (bars under the method's column)
  d  bias of the mean enhancement of the lesion against the reference, per method
Unit of the subtraction: percent of the reference tissue level (75th percentile of the reference in the inner region
of the head; one factor per scan, the same for the reference and for every method).
  gpu.py run --cpu -- @python autoresearch/ce_prepost_testset_20261124/fig_subtraction_paper.py --subject 9003136585 --shift_y -6
Writes sub_paper_<subject>.png / .pdf / _legend.txt / _record.json to <OUT>/lesion_analysis/paper/ and the artifact
dir, and the drawn planes (_data.npz) to the server folder. No clock value is read or written.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from scipy import ndimage as ndi

OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_ce_prepost_testset_20261124")
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
SCANS = ("pre", "post")
ORDER = ["ZF", "CG-SENSE", "CS-SENSE", "Joint SENSE", "L1-SPIRiT", "ZS-SSDU", "3D-DIP", "3D-INR", "MC-INR", "GS-single", "MC-GS"]
AMBER, CYAN, RED, NAVY, GREY, BAND = "#FFC23D", "#00E5FF", "#FF3B30", "#3C5488", "#B4BAC6", "#EDEDED"
MINUS = "−"
ap = argparse.ArgumentParser()
ap.add_argument("--subject", required=True)
ap.add_argument("--box", type=int, default=64)
ap.add_argument("--shift_y", type=int, default=0, help="move the box along A-P by this many voxels (negative = anterior = up in the panel), "
                "so that the numbers in the panel corner stay clear of the lesion")
ap.add_argument("--ring", type=int, default=8)
ap.add_argument("--plain_top", type=float, default=2.2, help="window top of the plain scan and of the whole planes (reference tissue level = 1)")
ap.add_argument("--etop", type=float, default=0.3)
ap.add_argument("--arrow_deg", type=float, default=40.0, help="direction from the lesion centre to the arrow, degrees in the displayed panel")
ap.add_argument("--arrow_len", type=float, default=11.0, help="arrow length in voxels")
ap.add_argument("--no_arrow", action="store_true")
a = ap.parse_args()
log = lambda *x: print(*x, flush=True)
subj = a.subject


def ball(r):
    g = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
    return (g ** 2).sum(0) <= r * r


def show(x):
    return np.rot90(x.T, 1)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def mag(p):
    return np.abs(np.load(p)).astype(np.float32)


J = json.load(open(OUT / "lesion_analysis" / f"lesion_{subj}.json"))
assert not J["development_case"], "test subjects only (the record subject has its own figure)"
geo, rows = J["geometry"], J["rows"]
T = OUT / "subjects" / subj / "topic_af12"
sys.path.insert(0, str(T / "scripts"))
from diag_artefact.headonly import head_mask
with np.load(T / "sim/gt.npz") as g:
    gt = {c: (np.abs(np.asarray(g[c])) / float(g[f"scale_{c}"])).astype(np.float32) for c in SCANS}
f = {c: float(geo["ref_factor"][c]) for c in SCANS}
H = head_mask(gt["pre"]).astype(bool) & head_mask(gt["post"]).astype(bool)
with np.load(OUT / "subjects" / subj / "lesion/lesion_roi.npz", allow_pickle=False) as zf:
    les = zf["lesion"].astype(bool)
ring = ndi.binary_dilation(les, structure=ball(a.ring)) & ~les
LR, L = (les | ring) & H, les & H
assert int(L.sum()) == geo["lesion_voxels"] and int(LR.sum()) == geo["lesion_region_voxels"], "lesion region differs from the analysis"
Dt = gt["post"] * f["post"] - gt["pre"] * f["pre"]
dt_les = float(Dt[L].mean())
z, cy, cx = geo["centre"]
src = {"gt": dict(path=str(T / "sim/gt.npz"), sha256=sha(T / "sim/gt.npz"))}
keep, rmse, dmean = {}, {}, {}
for lab in ORDER:
    p = {c: J["volumes"][c][lab] for c in SCANS}
    v = {c: mag(p[c]) for c in SCANS}
    Dm = v["post"] * f["post"] - v["pre"] * f["pre"]
    rmse[lab] = float(np.sqrt(np.mean((Dm - Dt).astype(np.float64)[LR] ** 2)))
    dmean[lab] = float(Dm[L].mean())
    assert abs(rmse[lab] - rows[lab]["d_rmse_lr"]) < 1e-6 and abs(dmean[lab] - rows[lab]["d_mean_lesion"]) < 1e-6, f"GATE {lab}"
    keep[lab] = dict(pre=(v["pre"][z] * f["pre"]).copy(), post=(v["post"][z] * f["post"]).copy(), D=Dm[z].copy())
    src[lab] = {c: dict(path=p[c], sha256=sha(p[c])) for c in SCANS}
    log(f"{lab:12s} RMSE of the subtraction in LR {100 * rmse[lab]:.2f} %, mean enhancement of the lesion {100 * dmean[lab]:.2f} % (gate ok)")
tr = dict(pre=gt["pre"][z] * f["pre"], post=gt["post"][z] * f["post"], D=Dt[z])
keep["Reference"] = tr

# ---------- geometry of the plane, windows ----------
ny, nx = tr["pre"].shape
bx = min(a.box, ny, nx)
y0, x0 = int(np.clip(cy - bx // 2 + a.shift_y, 0, ny - bx)), int(np.clip(cx - bx // 2, 0, nx - bx))
cr = (slice(y0, y0 + bx), slice(x0, x0 + bx))
ptop = a.plain_top
qtop = float(np.clip(np.percentile(tr["post"][cr], 99.7), 1.0, 5.0))
dtop = float(np.clip(np.percentile(tr["D"][cr], 99.7), 0.6, 5.0))
log(f"plane z={z}, box y0={y0} x0={x0} size {bx}; windows plain [0, {ptop:.2f}], enhanced box [0, {qtop:.2f}], subtraction [-0.3, {dtop:.2f}]; "
    f"reference plain scan in the head of this plane: P50 {np.percentile(tr['pre'][H[z]], 50):.2f} P98 {np.percentile(tr['pre'][H[z]], 98):.2f} "
    f"P99.7 {np.percentile(tr['pre'][H[z]], 99.7):.2f}")
bmask = np.zeros((ny, nx), bool)
bmask[cr] = True
rr, cc = np.nonzero(show(bmask))
box_xy = (cc.min() - 0.5, rr.min() - 0.5)
# arrow: the same place in every panel, head on the lesion rim (displayed box coordinates, origin lower)
Lz, LRz = show(les[z][cr]), show(LR[z][cr])
arrow = None
if not a.no_arrow and Lz.any():
    py, px = np.nonzero(Lz)
    c0 = np.array([px.mean(), py.mean()])
    u = np.array([np.cos(np.deg2rad(a.arrow_deg)), np.sin(np.deg2rad(a.arrow_deg))])
    d = np.stack([px - c0[0], py - c0[1]], 1)
    t, perp = d @ u, np.abs(d[:, 0] * u[1] - d[:, 1] * u[0])
    rim = c0 + u * float(t[perp < 1.0].max())
    ln = a.arrow_len
    while ln > 4 and not all(3 <= (rim + u * (1.5 + ln))[k] <= bx - 4 for k in (0, 1)):
        ln -= 1
    arrow = dict(head=[float(v) for v in rim + u * 1.5], tail=[float(v) for v in rim + u * (1.5 + ln)])
    log(f"arrow: lesion centre {c0.round(1).tolist()}, rim {rim.round(1).tolist()}, {arrow}")

# ---------- figure ----------
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 5.5,
                     "pdf.fonttype": 42, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
Wm, tm, bm = 183.0, 3.4, 0.6
xa, ws, gs = 3.4, 21.0, 0.5
nyd, nxd = show(tr["pre"]).shape
hs = ws * nyd / nxd
Hm = tm + 3 * hs + 2 * gs + bm
xg, rm, gap, ncol = xa + ws + 6.4, 8.6, 0.35, len(ORDER) + 1
pw = (Wm - xg - rm - (ncol - 1) * gap) / ncol
fig = plt.figure(figsize=(Wm / 25.4, Hm / 25.4))
stroke = [pe.withStroke(linewidth=0.9, foreground="black")]


def axmm(x, ytop, w, h, frame=False):
    ax = fig.add_axes([x / Wm, 1 - (ytop + h) / Hm, w / Wm, h / Hm])
    if not frame:
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    return ax


def textmm(x, ytop, s, **k):
    return fig.text(x / Wm, 1 - ytop / Hm, s, **k)


def img(ax, x, lo, hi, cmap="gray"):
    return ax.imshow(x, cmap=cmap, vmin=lo, vmax=hi, origin="lower", interpolation="nearest")


# a: the whole plane of the reference
for i, (k, name, lo, hi) in enumerate((("pre", "Plain scan", 0, ptop), ("post", "Enhanced", 0, ptop), ("D", "Subtraction", -0.3, dtop))):
    ax = axmm(xa, tm + i * (hs + gs), ws, hs)
    img(ax, show(tr[k]), lo, hi)
    ax.add_patch(Rectangle(box_xy, bx, bx, fill=False, ec=AMBER, lw=0.6))
    ax.text(0.035, 0.975, name, transform=ax.transAxes, ha="left", va="top", fontsize=5.5, color="w", path_effects=stroke)
textmm(xa + ws / 2, tm - 0.7, "Reference", ha="center", va="bottom", fontsize=5.5)

# b: the magnified box
rown = ["Plain scan", "Enhanced", "Subtraction", "Subtraction\nerror"]
labs = ["Reference"] + ORDER
best = {k: (max if hi else min)(ORDER, key=lambda m: rows[m][k]) for k, hi in (("lr_psnr_pre", 1), ("lr_ssim_pre", 1), ("lr_psnr_post", 1), ("lr_ssim_post", 1))}
for j, lab in enumerate(labs):
    x = xg + j * (pw + gap)
    s = keep[lab]
    textmm(x + pw / 2, tm - 0.7, lab, ha="center", va="bottom", fontsize=5.5)
    for r in range(4):
        ax = axmm(x, tm + r * (pw + gap), pw, pw)
        if r == 0:
            img(ax, show(s["pre"][cr]), 0, ptop)
        elif r == 1:
            img(ax, show(s["post"][cr]), 0, qtop)
        elif r == 2 or lab == "Reference":
            img(ax, show(s["D"][cr]), -0.3, dtop)
        else:
            img(ax, show(np.abs(s["D"] - tr["D"])[cr]), 0, a.etop, "inferno")
        if r == 3 and lab == "Reference":                  # where the scores are taken
            ax.contour(Lz.astype(float), levels=[0.5], colors=CYAN, linewidths=0.5)
            ax.contour(LRz.astype(float), levels=[0.5], colors=CYAN, linewidths=0.4, linestyles=[(0, (2.2, 1.6))])
            ax.text(0.05, 0.955, "ROI", transform=ax.transAxes, ha="left", va="top", fontsize=4.8, color=CYAN, path_effects=stroke)
        if r < 3 and arrow is not None:
            ax.annotate("", xy=arrow["head"], xytext=arrow["tail"], annotation_clip=False,
                        arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.24", color=RED, lw=0.7, mutation_scale=5, shrinkA=0, shrinkB=0))
        if r < 2 and lab != "Reference":
            c = SCANS[r]
            b1, b2 = best[f"lr_psnr_{c}"] == lab, best[f"lr_ssim_{c}"] == lab
            ax.text(0.05, 0.955, f"{rows[lab][f'lr_psnr_{c}']:.2f} dB", transform=ax.transAxes, ha="left", va="top", fontsize=4.8, color=AMBER,
                    fontweight="bold" if b1 else "normal", path_effects=stroke)
            ax.text(0.05, 0.955 - 0.155, f"{rows[lab][f'lr_ssim_{c}']:.4f}", transform=ax.transAxes, ha="left", va="top", fontsize=4.8, color=AMBER,
                    fontweight="bold" if b2 else "normal", path_effects=stroke)
        if j == 0:
            textmm(xg - 0.9, tm + r * (pw + gap) + pw / 2, rown[r], rotation=90, ha="right", va="center", multialignment="center", fontsize=5.5)
for r, (cmap, lo, hi, ticks, name) in ((2, ("gray", -0.3, dtop, [t for t in (0, 2, 4) if t <= dtop], "Enhancement (%)")), (3, ("inferno", 0, a.etop, [0, a.etop], "Error (%)"))):
    cax = axmm(Wm - rm + 1.0, tm + r * (pw + gap) + 0.1 * pw, 1.3, 0.8 * pw, frame=True)
    cb = fig.colorbar(ScalarMappable(Normalize(lo, hi), cmap), cax=cax)
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{100 * t:.0f}" for t in ticks])
    cb.ax.tick_params(labelsize=5, length=1.5, width=0.4, pad=1)
    cb.set_label(name, fontsize=4.8, labelpad=1.2)
    cb.outline.set_linewidth(0.4)

# c, d: one bar under each method's column
vc = {m: 100 * rmse[m] for m in ORDER}
vd = {m: 100 * (dmean[m] - dt_les) / dt_les for m in ORDER} if dt_les >= 0.5 else {m: 100 * (dmean[m] - dt_les) for m in ORDER}
d_name = "Enhancement\nbias (%)" if dt_les >= 0.5 else "Enhancement\nbias (pp)"
lb, gb = 3.3, 3.2
yb0 = tm + 4 * pw + 3 * gap + 3.0
hb = (Hm - bm - lb - yb0 - gb) / 2
xb0, wb = xg + pw + gap, (ncol - 1) * pw + (ncol - 2) * gap
xc = [j * (pw + gap) + pw / 2 for j in range(len(ORDER))]
bw = 0.40 * pw
panels = {}
for row, (vals, ylab, signed) in enumerate(((vc, "Subtraction\nRMSE (%)", False), (vd, d_name, True))):
    ax = axmm(xb0, yb0 + row * (hb + gb), wb, hb, frame=True)
    v = np.array([vals[m] for m in ORDER])
    w = np.sort(np.abs(v))[::-1]                                   # a bar far beyond every other one is drawn broken
    cut = float(1.12 * w[1]) if w[0] > 1.8 * w[1] else float(w[0])
    hi_, lo_ = float(min(max(v.max(), 0.0), cut)), float(max(min(v.min(), 0.0), -cut))
    span = hi_ - lo_
    ax.set_xlim(0, wb)
    ax.set_ylim(lo_ - (0.30 * span if signed else 0.0), hi_ + 0.30 * span)
    ax.axvspan(xc[-1] - pw / 2, wb, color=BAND, lw=0, zorder=0)
    bestm = None if signed else min(ORDER, key=lambda m: vals[m])
    for xj, m in zip(xc, ORDER):
        val = vals[m]
        end = float(np.clip(val, lo_, hi_))
        ax.bar(xj, end, bw, color=NAVY if m == "MC-GS" else GREY, lw=0, zorder=2)
        if end != val:                                             # break mark + the true value
            yb = 0.82 * end
            dy = 0.035 * span
            ax.plot([xj - 0.75 * bw, xj + 0.75 * bw], [yb - dy, yb + dy], color="w", lw=1.3, solid_capstyle="butt", zorder=3)
        txt = (f"{val:+.1f}" if signed else f"{val:.1f}").replace("-", MINUS)
        up = end >= 0
        ax.text(xj, end + (0.035 if up else -0.035) * span, txt, ha="center", va="bottom" if up else "top", fontsize=4.8,
                fontweight="bold" if m == bestm else "normal", zorder=4)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if signed:
        ax.spines["bottom"].set_visible(False)
        ax.axhline(0, color="k", lw=0.5, zorder=3)
    ax.set_ylabel(ylab, fontsize=5.5, labelpad=1.5)
    ax.tick_params(axis="y", labelsize=5, length=1.5, pad=1)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t:g}".replace("-", MINUS)))
    if row == 1:
        ax.set_xticks(xc)
        ax.set_xticklabels(ORDER, fontsize=5.5)
        ax.tick_params(axis="x", length=0, pad=1.5)
    else:
        ax.set_xticks([])
    panels["cd"[row]] = dict(values={m: float(vals[m]) for m in ORDER}, drawn_range=[lo_, hi_], best=bestm)
    textmm(xa + ws + 1.2, yb0 + row * (hb + gb) - 1.0, "cd"[row], fontsize=8, fontweight="bold", ha="left", va="top")
textmm(0.2, 0.1, "a", fontsize=8, fontweight="bold", ha="left", va="top")
textmm(xa + ws + 1.2, 0.1, "b", fontsize=8, fontweight="bold", ha="left", va="top")

# ---------- outputs ----------
stem = f"sub_paper_{subj}"
SRV = OUT / "lesion_analysis" / "paper"
SRV.mkdir(parents=True, exist_ok=True)
np.savez_compressed(SRV / f"{stem}_data.npz", lesion=les[z], lesion_region=LR[z], **{f"{lab.replace(' ', '_').replace('-', '_')}_{k}": v for lab, s in keep.items() for k, v in s.items()})
legend = f"""{stem}: subtraction image (enhanced - plain scan) at 12-fold acceleration, test subject {subj} (enhancing mass).

a, Reference (CS-SENSE reconstruction of all acquired data), transverse plane {z} through the lesion: plain scan,
enhanced scan and their subtraction. The box ({bx} x {bx} voxels) is magnified in b.
b, The box for the reference and the eleven reconstructions. Rows: plain scan, enhanced scan, subtraction, absolute
error of the subtraction against the reference subtraction. Numbers: PSNR (dB) and SSIM of the lesion region in the
plain and in the enhanced scan; bold, best of the eleven methods. Red arrows mark the rim of the enhancing lesion, at
the same position in every panel. Bottom-left panel: reference subtraction with the lesion (solid line) and the lesion
region used for all scores (dashed line: the lesion and {a.ring} voxels around it; {geo['lesion_region_voxels']} voxels in 3D).
c, Root-mean-square error of the subtraction in the lesion region, per method.
d, Bias of the mean enhancement of the lesion against the reference ({100 * dt_les:.1f} % in the reference), per method{', in percent of the reference value' if dt_les >= 0.5 else ', in percentage points'}.
In c and d a bar with a white slash is cut off; its value is printed. Bold value in c: best of the eleven. MC-GS is the dark bar.
Unit of the subtraction, of its error and of c: percent of the reference tissue level (75th percentile of the
reference inside the head, taken per scan; the same factor for the reference and for every method).
Display windows: plain scan and whole planes of a [0, {ptop:.2f}], enhanced scan in b [0, {qtop:.2f}], subtraction
[-0.30, {dtop:.2f}] (x reference tissue level); error map [0, {a.etop:.2f}], inferno. One random seed (42); one subject.
"""
rec = dict(subject=subj, plane=dict(axis="transverse", index=int(z)), box=dict(y0=y0, x0=x0, size=bx, shift_y=a.shift_y),
           window=dict(plain=[0, ptop], whole_planes=[0, ptop], enhanced_box=[0, qtop], subtraction=[-0.3, dtop], error=[0, a.etop]),
           arrow=arrow, arrow_rule="same place in every weighted-image panel of b, head on the lesion rim; none on the whole planes or error maps",
           unit="reference tissue level = 75th percentile of the reference in the inner region of the head (per scan)",
           reference_mean_enhancement_of_lesion=dt_les, panel_c_rmse_percent=panels["c"], panel_d_enhancement_bias=panels["d"],
           lesion_region_scores={m: {k: rows[m][k] for k in ("lr_psnr_pre", "lr_ssim_pre", "lr_psnr_post", "lr_ssim_post")} for m in ORDER},
           size_mm=[Wm, round(Hm, 2)], sources=src, data_npz_sha256=sha(SRV / f"{stem}_data.npz"),
           gate="bars recomputed from the volumes equal lesion_<subject>.json within 1e-6")
for d in (SRV, ART):
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{stem}.png", dpi=600)
    fig.savefig(d / f"{stem}.pdf", dpi=600)
    (d / f"{stem}_legend.txt").write_text(legend)
    json.dump(rec, open(d / f"{stem}_record.json", "w"), indent=1)
plt.close(fig)
log(legend)
log(f"figure {Wm:.0f} x {Hm:.1f} mm -> {SRV / (stem + '.png')}  sha256 {sha(SRV / (stem + '.png'))}")
