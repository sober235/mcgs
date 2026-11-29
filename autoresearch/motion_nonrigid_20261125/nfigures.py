#!/usr/bin/env python3
"""Figures of the third version (amax, CPU; reads only). No clock value appears on any figure.

    nfigures.py --all                 every figure, from <root>/eval/summary.json and the runs' files
    nfigures.py --only recovered trains field images

The charts are in the Nature style of the second version's mfigures.py (183 mm wide, Arial 5-7 pt, bold panel
letters, no title inside the figure, the legend in <stem>_legend.txt, PNG at 600 dpi and a PDF). The image figures
are the second version's record figure with this study's columns: ZF, MC-GS unchanged (B0), echo-train weights (B2),
rigid state poses (B123), the truth arm (On) and, last, this study's method (N4).
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

from ncommon import DATA3, ROOT3, THRESH3

import neval  # noqa: E402
import nrun  # noqa: E402
import mfigures as mf  # noqa: E402  (second version, on this study's root)
import mevaluate as ev  # noqa: E402
import geom  # noqa: E402
import nadapter  # noqa: E402
import simulate  # noqa: E402
import warp  # noqa: E402
from mcommon import exp_name  # noqa: E402

plt = mf.plt
OUT = ROOT3 / "figures"
ORDER = "il"
GREEN = mf.AQUA
ARM_LABEL = {"B2": "B2  echo-train weights (second version)", "Ow": "Ow  truth weights (upper bound of weighting)",
             "B123": "B123  weights + rigid state poses (second version)",
             "N4": "N4  weights + states with a deformation field (this study)",
             "On": "On  truth states, weights and field (upper bound of the field model)"}
# (arm, colour, filled): a truth upper bound is the outline of its method's colour
REC_ARMS = (("B2", mf.BLUE, True), ("Ow", mf.BLUE, False), ("B123", GREEN, True), ("N4", mf.ORANGE, True),
            ("On", mf.ORANGE, False))
COND_LABEL = {"Na": "Na\nbrief deformation", "Nc": "Nc\nlasting deformation", "Ncs": "Ncs\nlasting, half amplitude",
              "NcL": "NcL\nlasting, with lesions"}
COND_TEXT = {"Na": "Na (one brief deformation)", "Nc": "Nc (a lasting deformation)"}


def recovered_figure(summary, out_png, dpi=600):
    rec = summary["recovered"]
    conds = [c for c in ("Na", "Nc", "Ncs", "NcL") if c in rec]
    with plt.rc_context(mf.NATURE_RC):
        fig, a = plt.subplots(1, 1, figsize=(183 * mf.MM, 70 * mf.MM))
        mf._style(a)
        width = 0.15
        lows = []
        for i, cond in enumerate(conds):
            loss = next(iter(rec[cond].values()))["loss"]
            a.text(i, 1.0, f"loss of B0: {loss:.2f} dB", ha="center", va="bottom", fontsize=5, color=mf.MUTED,
                   transform=a.get_xaxis_transform())
            for j, (arm, col, filled) in enumerate(REC_ARMS):
                r = rec[cond].get(arm)
                if r is None or r["value"] is None:
                    continue
                x, v = i + (j - 2) * (width + 0.02), r["value"]
                lows.append(v)
                a.bar(x, v, width=width, color=col if filled else "white", edgecolor=col, linewidth=0.75)
                a.text(x, v + (0.015 if v >= 0 else -0.015), mf._minus(f"{v:.2f}"), ha="center",
                       va="bottom" if v >= 0 else "top", fontsize=5, color=mf.INK)
        a.axhline(0.0, color=mf.INK, lw=0.5)
        a.axhline(THRESH3["n2_recover"], color=mf.INK, lw=0.5, ls=(0, (3, 2)))
        a.set_xticks(range(len(conds)))
        a.set_xticklabels([COND_LABEL[c] for c in conds])
        a.tick_params(axis="x", length=0)
        a.set_xlim(-0.6, len(conds) - 0.4)
        a.set_ylim(bottom=min([-0.1] + [v - 0.12 for v in lows]), top=max([0.8] + [v + 0.1 for v in lows]))
        a.set_ylabel("Share of the T2 loss recovered\n(0 = unchanged MC-GS, 1 = level without motion)")
        handles = [plt.Rectangle((0, 0), 1, 1, facecolor=col if filled else "white", edgecolor=col, linewidth=0.75)
                   for _, col, filled in REC_ARMS]
        handles.append(plt.Line2D([0], [0], color=mf.INK, lw=0.5, ls=(0, (3, 2))))
        fig.legend(handles, [ARM_LABEL[x] for x, _, _ in REC_ARMS] + [f"N2 threshold for N4 on Na and Nc ({THRESH3['n2_recover']})"],
                   loc="lower center", ncol=2, frameon=False, handlelength=1.6, columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))
        fig.subplots_adjust(left=0.085, right=0.995, top=0.93, bottom=0.36)
        mf._legend_txt(out_png, f"""Non-rigid motion inside the T2W scan (T1W + T2W, acceleration factor 12, seed 42, interleaved
echo-train order, simulated deformation): share of the T2 head PSNR loss that each arm recovers. Loss = PSNR of unchanged
MC-GS without motion ({summary['no_motion']['T2']:.3f} dB) minus PSNR of unchanged MC-GS (B0) on the condition; share =
(arm - B0) / loss, so 0 = unchanged MC-GS and 1 = the level without motion. Filled bars: methods (B2 = echo-train
weights, blue; B123 = weights and rigid state poses, green; N4 = weights and states with a deformation field, red);
outlined bars: truth upper bounds (Ow = true weights; On = true states, weights and the true field fitted to the
control grid). Ncs and NcL were run with B0 and N4 only. The dashed line is criterion N2 for N4 on Na and Nc (at least
{THRESH3['n2_recover']}). T2 PSNR is the evaluation PSNR (for arms with weights or states only the kept lines of the
reference state are inserted).""")
        return mf._save(fig, out_png, dpi)


def trains_figures():
    done = []
    for cond in ("Na", "Nc"):
        mm = ev._load_mm(exp_name("af12", ORDER, cond, "N4"))
        if mm is None:
            continue
        truth = nrun.derived_truth(json.loads((DATA3 / ORDER / cond / "motion_truth.json").read_text()))
        done.append(mf.trains_figure(truth, mm, f"condition {COND_TEXT[cond]}, arm N4, interleaved order",
                                     OUT / f"fig_trains_{cond}.png"))
    return done


def _fields(cond, arm):
    """Brain mask and, for state 1 of the run, the displacement vectors (mm, whole volume) of the truth, of the
    estimate (rigid state pose and field) and of the rigid pose alone, all relative to the reference state."""
    exp = exp_name("af12", ORDER, cond, arm)
    cdir = DATA3 / ORDER / cond
    mm = ev._load_mm(exp)
    final = json.loads((ev.RES2 / f"{exp}_motion.json").read_text())["final"]
    truth = json.loads((cdir / "motion_truth.json").read_text())
    brain = np.load(cdir / "brain.npy").astype(bool)
    f = truth["field"]
    u_true = warp.rbf_field(f["seed"], f["peak_mm"], brain, f["brain_max_mm"], shape=brain.shape,
                            sigma_mm=simulate.FULL["sigma_mm"])
    shape = brain.shape
    r = geom.grid_mm(shape).reshape(-1, 3)
    st = np.asarray(mm["m3"]["state_of_train"])
    amp = np.asarray(truth.get("soft_amp") or [0.0] * st.size)
    a = float(np.median(amp[st == 1]) - np.median(amp[st == 0]))
    inter = neval.rigid(final) if final.get("theta_deg") is not None else geom.Rigid.identity()
    pose = neval.rigid(final["segments"][1])
    ctrl = (final.get("field") or {}).get("ctrl_mm")
    u = nadapter.dense_field(ctrl[1], shape).reshape(-1, 3) if ctrl is not None else np.zeros_like(r)
    ref = inter.apply(r)
    want = inter.apply(r + a * np.asarray(u_true).reshape(-1, 3)) - ref
    got = pose.apply(inter.apply(r + u)) - ref
    rig = pose.apply(ref) - ref
    vol = lambda x: np.linalg.norm(x, axis=-1).reshape(shape)
    return dict(brain=brain, truth=vol(want), est=vol(got), err=vol(got - want), err_rigid=vol(rig - want))


def field_figure(out_png, cond="Nc", arms=("B123", "N4", "On"), dpi=600):
    """Rows: the arms; columns: size of the true displacement of state 1, size of the estimated displacement, size
    of their difference, on the transverse slice where the true displacement in the brain is largest."""
    from scipy.ndimage import binary_erosion
    data = {}
    for arm in arms:
        if (ev.RES2 / f"{exp_name('af12', ORDER, cond, arm)}_motion.json").exists():
            data[arm] = _fields(cond, arm)
    if not data:
        return None
    first = next(iter(data.values()))
    brain = first["brain"]
    k = int(np.where(brain, first["truth"], 0.0).max(axis=(1, 2)).argmax())
    with np.load(ev.RES2 / f"{exp_name('af12', ORDER, cond, 'B0')}_volumes.npz") as v:
        gt = v["gtFL"][k].astype(np.float64)
    head = mf.head_region(gt > 0.05 * float(np.quantile(gt, 0.999)))
    edge = brain[k] & ~binary_erosion(brain[k])
    yy, xx = np.nonzero(head)
    sl = (slice(max(yy.min() - 6, 0), yy.max() + 7), slice(max(xx.min() - 6, 0), xx.max() + 7))
    vmax = float(np.ceil(max(d["truth"][k][head].max() for d in data.values()) * 2) / 2)
    emax = 1.0
    names = {"B123": "B123: rigid state pose", "N4": "N4: pose + field (this study)", "On": "On: truth arm"}
    with plt.rc_context(mf.NATURE_RC):
        n = len(data)
        fig, axes = plt.subplots(n, 3, figsize=(120 * mf.MM, (8 + 36 * n) * mf.MM), squeeze=False)
        for i, (arm, d) in enumerate(data.items()):
            for j, (key, cm, top) in enumerate((("truth", "viridis", vmax), ("est", "viridis", vmax), ("err", "inferno", emax))):
                a = axes[i, j]
                img = np.where(head, d[key][k], np.nan)[sl]
                im = a.imshow(img, cmap=cm, vmin=0.0, vmax=top, interpolation="nearest")
                a.contour(edge[sl].astype(float), levels=[0.5], colors="white", linewidths=0.4)
                a.set_xticks([])
                a.set_yticks([])
                for sp in a.spines.values():
                    sp.set_visible(False)
                if j == 0:
                    a.set_ylabel(names.get(arm, arm), fontsize=6)
                if i == 0:
                    a.set_title(("True displacement", "Estimated displacement", "Difference")[j], fontsize=6, pad=2)
                if j == 2:
                    b = d["brain"]
                    a.text(0.5, -0.02, f"brain: mean {d['err'][b].mean():.3f} mm, max {d['err'][b].max():.2f} mm",
                           transform=a.transAxes, ha="center", va="top", fontsize=5, color=mf.INK)
                if i == n - 1:
                    cb = fig.colorbar(im, ax=axes[:, j].tolist(), orientation="horizontal", fraction=0.035, pad=0.05,
                                      extend="max" if key == "err" else "neither")
                    cb.set_label("mm", fontsize=6, labelpad=1)
                    cb.ax.tick_params(labelsize=5, length=1.5, width=0.4)
                    cb.outline.set_linewidth(0.4)
        mf._legend_txt(out_png, f"""Displacement of the second motion state of condition {cond} (the lasting deformation; T2W,
acceleration factor 12, seed 42), relative to the reference state, on transverse slice {k} (the slice with the largest
true displacement inside the brain), inside the head. Columns: size of the true displacement (mm), size of the
displacement the run estimated (rigid state pose and, for N4 and On, the control-grid field), size of the vector
difference between the two (colour bar ends at {emax:g} mm). Rows: the arms. White line: outline of the brain mask of
criterion N3. The numbers in the last column are the mean and the largest difference over the whole brain mask (all
slices), the quantity of criterion N3.""")
        return mf._save(fig, out_png, dpi)


def image_figures():
    mf.REC_COLS = ("ZF", "MC-GS", "B2 weights", "B123 rigid", "True motion", "MC-GS + M4")
    mf.REC_TRUTH = ("True motion",)
    mf.REC_ARMS_OF = {"MC-GS": ("B0",), "B2 weights": ("B2",), "B123 rigid": ("B123",),
                      "True motion": ("On",), "MC-GS + M4": ("N4",)}
    mf.REC_TAG = {"On": "true states, weights, field (arm On)"}
    mf.COND_NAME = {**mf.COND_NAME, "Na": "Brief deformation (Na)", "Nc": "Lasting deformation (Nc)",
                    "Ncs": "Lasting, half size (Ncs)", "NcL": "Nc with lesions (NcL)"}
    title = ("Non-rigid motion inside the T2W scan: T1W + T2W, acceleration factor 12, interleaved echo-train order"
             "   --   Transverse {k}")
    done = []
    for name, conds in (("fig_images_record", ("Na", "Nc")), ("fig_images_lesion", ("NcL",))):
        p = mf.record_from_runs(ORDER, conds, OUT / f"{name}.png", title=title)
        if p is not None:
            done.append(p)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", nargs="*", default=[], choices=["recovered", "trains", "field", "images"])
    args = ap.parse_args()
    what = ["recovered", "trains", "field", "images"] if args.all else args.only
    if not what:
        ap.error("nothing to do")
    OUT.mkdir(parents=True, exist_ok=True)
    mf.PDF_DPI = 600
    done = []
    if "recovered" in what:
        done.append(recovered_figure(json.loads((ROOT3 / "eval" / "summary.json").read_text()), OUT / "fig_recovered.png"))
    if "trains" in what:
        done += trains_figures()
    if "field" in what:
        done.append(field_figure(OUT / "fig_field_Nc.png"))
    if "images" in what:
        done += image_figures()
    art = os.environ.get("MCGS_ARTIFACT_DIR")
    for p in [d for d in done if d is not None]:
        print(f"wrote {p.name}", flush=True)
        if art:
            for q in (p, p.with_name(p.stem + "_legend.txt"), p.with_suffix(".json")):
                if q.exists() and q.stat().st_size < 45 * 2 ** 20:
                    shutil.copy(q, Path(art) / q.name)


if __name__ == "__main__":
    main()
