#!/usr/bin/env python3
"""Figure of part 3 of the real-order study (PLAN_C.md; amax, CPU; reads only). Through gpu.py --cpu:

    @python autoresearch/motion_real_order_20261204/rfigure_c.py [--cond DTc]
    @python autoresearch/motion_real_order_20261204/rfigure_c.py --test-report rehearsal      (dry run of the drawing)

Input: <root4>/eval/rjudge_c.json (rjudge_c.py) and the saved volumes of the rows. Rows not yet run are drawn as
"not run". Written to <root4>/figures/fig_real_order_holdreg.png / .pdf / .json / _legend.txt and the artifact folder.
--test-report TAG draws panels b and c from the registration report of that tag (hold_reg.py --rehearse writes the
tag "rehearsal": numbers of a 30-iteration smoke model, no result) and writes fig_real_order_holdreg_test_<TAG>.*;
it only shows that the drawing code runs and enters no result.

Panels: a share of the T2W loss taken back in the lasting-shift condition (pose learned in training, moved trains
left out, pose by hold-out registration, true time and pose), with the limits written in PLAN_C.md; b the six pose
numbers of the moved state, truth against the registration (N = trains next to the fitted data that were used);
c error of the pose (mean displacement inside the brain) without a pose, learned in training, by registration, and
the registration's unmoved control; d one transverse T2W slice (where the unchanged model has its largest error
inside the brain): evaluated image and error |recon - GT| / max GT of every row.
Nature style: 183 mm wide, 5-7 pt sans serif, bold lower-case panel letters, no title inside the figure, NPG colours,
inferno error maps, 600 dpi. Every position is set in millimetres; the height follows from the image panels.
No clock value is read or written.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2c  # noqa: E402,F401  (first: r2common, the part-2 arms, then Hs and Hr)
import r2common  # noqa: E402

import mevaluate as ev  # noqa: E402
import mfigures as mf  # noqa: E402  (second version: head region, worst slice, view box)
import rjudge_c  # noqa: E402  (the registration block of the judge file)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ev.weighted = lambda arm: ev.ARMS2[arm]["m2"] in ("adaptive", "truth", "hold")      # as in rjudge_c.py
NPG = dict(red="#E64B35", cyan="#4DBBD5", green="#00A087", blue="#3C5488", salmon="#F39B7F", grey="#8491B4")
COL = dict(B0="0.75", Bj=NPG["blue"], Hs=NPG["grey"], Hr=NPG["red"], Op=NPG["green"])
LAB = dict(B0="MC-GS unchanged", Bj="pose learned\nin training", Hs="moved trains\nleft out (scout)",
           Hr="pose by hold-out\nregistration", Op="true time\nand pose")
SHORT = dict(B0="MC-GS unchanged", Bj="Pose learned in training", Hs="Moved trains left out",
             Hr="Hold-out registration", Op="True time and pose")
MM = 1 / 25.4
W_MM = 183.0
TOP_MM = 57.0                      # height of the block of panels a-c (letters, axes, labels)
AX_TOP, AX_H = 6.5, 38.0           # their axes: distance from the figure top, height
PANELS = dict(a=(24.0, 31.0), b=(71.0, 40.0), c=(136.0, 44.0))      # left edge, width of the axes
LETTER_X = dict(a=2.0, b=60.5, c=115.5, d=2.0)
IMG_LEFT, IMG_WIDTH, IMG_GAP, IMG_CB, IMG_MAX = 3.0, 177.0, 0.8, 9.0, 30.0
IMG_HEAD, IMG_FOOT = 10.0, 1.5     # letter d + column titles above the images; margin below
DASH = (0, (3, 2))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6, "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
                     "legend.fontsize": 5.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42,
                     "ps.fonttype": 42})
BOX = dict(fc="white", ec="none", pad=0.5)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def not_run(ax, text="not run yet"):
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color="0.5")
    ax.set_xticks([])
    ax.set_yticks([])
    clean(ax)


def panel_rec(ax, rows, lim):
    """Horizontal bars (the row names do not fit under vertical ones)."""
    arms = ("Bj", "Hs", "Hr", "Op")
    vals = [((rows.get(a) or {}).get("recovered") or {}).get("value") for a in arms]
    lo = min([0.0] + [v for v in vals if v is not None])
    hi = max([0.8] + [v + 0.14 for v in vals if v is not None])
    span = hi - min(lo, 0.0)
    for i, (a, v) in enumerate(zip(arms, vals)):
        if v is None:
            ax.text(0.015 * span, i, "not run", ha="left", va="center", fontsize=5, color="0.5")
            continue
        ax.barh(i, v, 0.62, color=COL[a], lw=0)
        # a negative bar's number goes right of the zero line (left of the bar it would cover the row's name)
        ax.text(max(v, 0.0) + 0.015 * span, i, f"{round(v, 3) + 0.0:.3f}",
                ha="left", va="center", fontsize=5.5, bbox=BOX, zorder=5)
    for x, t in ((lim["c1_pass"], f"passed\n≥ {lim['c1_pass']:g}"), (lim["c1_fail"], f"failed\n< {lim['c1_fail']:g}")):
        ax.axvline(x, ymax=0.84, ls=DASH, lw=0.6, color="0.3", zorder=1)
        ax.text(x, -0.52, t, ha="center", va="bottom", fontsize=5, color="0.3", linespacing=1.0)
    ax.axvline(0, lw=0.5, color="k")
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([LAB[a] for a in arms])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(arms) - 0.45, -1.25)
    ax.set_xlim(min(-0.03 * span, lo - 0.16 * span), hi)
    ax.set_xlabel("share of the T2W loss taken back")
    clean(ax)
    ax.spines["left"].set_visible(False)


def panel_pose(ax, reg):
    if not reg or not reg.get("states"):
        return not_run(ax)
    s = next(iter(reg["states"].values()))
    used = int(reg["near"])
    x = np.arange(6)
    ax.axvline(2.5, ymax=0.76, lw=0.4, color="0.7")
    ax.axhline(0, lw=0.4, color="0.6")
    ax.plot(x, s["truth_x"], ls="none", marker="o", ms=4.2, mfc="none", mec="k", mew=0.7, label="truth", zorder=3)
    for key, e in sorted(s["estimates"].items()):
        n, data = key[1:].split(":")
        if data != "moved":
            continue
        main = int(n) == used
        ax.plot(x + (0.0 if main else (-0.2 if int(n) < used else 0.2)), e["x"], ls="none",
                marker="o" if main else ("v" if int(n) < used else "^"), ms=2.6 if main else 2.2,
                color=NPG["red"] if main else NPG["grey"], mew=0, zorder=4 if main else 2,
                label=f"registration, N = {n}" + (" (used)" if main else ""))
    ax.set_xticks(x)
    ax.set_xticklabels(["x", "y", "z", "x", "y", "z"])
    ax.set_xlim(-0.6, 5.6)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.42 * (hi - lo))
    tr = ax.get_xaxis_transform()
    ax.text(1.0, -0.14, "rotation (degrees)", transform=tr, ha="center", va="top", fontsize=5.5)
    ax.text(4.0, -0.14, "translation (mm)", transform=tr, ha="center", va="top", fontsize=5.5)
    ax.set_ylabel("pose of the moved state")
    ax.legend(frameon=False, loc="upper left", ncol=2, handlelength=0.8, columnspacing=0.8, borderaxespad=0.1,
              handletextpad=0.3, labelspacing=0.25)
    clean(ax)


def panel_err(ax, rows, reg):
    """Horizontal bars; the short dashed mark at the control bar is the control's own limit."""
    if not reg or not reg.get("states"):
        return not_run(ax)
    s = next(iter(reg["states"].values()))
    used = int(reg["near"])
    limits = reg.get("limits") or dict(usable_mm=0.3, control_mm=0.2)
    items = [("no pose", s["uncorrected"]["mean_mm"], "0.75", None)]
    bj = ((rows.get("Bj") or {}).get("states") or {}).get("tre_mean_mm_max")
    if bj is not None:
        items.append(("pose learned\nin training", bj, COL["Bj"], None))
    for key, e in sorted(s["estimates"].items()):
        n, data = key[1:].split(":")
        if data == "moved":
            items.append((f"registration,\nN = {n}" + (" (used)" if int(n) == used else ""), e["err"]["mean_mm"],
                          NPG["red"] if int(n) == used else NPG["salmon"], None))
    ctrl = s["estimates"].get(f"N{used}:unmoved")
    if ctrl is not None:
        items.append((f"unmoved control,\nN = {used}", ctrl["est_brain_disp_mm"], NPG["cyan"], limits["control_mm"]))
    xmax = 1.2 * max([i[1] for i in items] + [limits["usable_mm"]])
    for i, (lab, v, c, mark) in enumerate(items):
        ax.barh(i, v, 0.62, color=c, lw=0)
        if mark is not None:
            ax.plot([mark, mark], [i - 0.42, i + 0.42], ls=DASH, lw=0.6, color="0.3", zorder=4)
            ax.text(mark + 0.02 * xmax, i - 0.5, f"limit {mark:g} mm", ha="left", va="center", fontsize=5, color="0.3",
                    zorder=6)
        at = v if (mark is None or v > mark) else mark
        ax.text(at + 0.015 * xmax, i, f"{v:.2f}", ha="left", va="center", fontsize=5.5, bbox=BOX, zorder=5)
    first = next(i for i, it in enumerate(items) if it[0].startswith("registration"))
    last = max(i for i, it in enumerate(items) if it[0].startswith("registration"))
    ax.plot([limits["usable_mm"]] * 2, [first - 0.42, last + 0.42], ls=DASH, lw=0.6, color="0.3", zorder=4)
    ax.text(limits["usable_mm"] + 0.02 * xmax, first - 0.5, f"limit {limits['usable_mm']:g} mm", ha="left",
            va="center", fontsize=5, color="0.3", zorder=6)        # in the gap between two bars
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([i[0] for i in items])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(items) - 0.45, -0.55)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("pose error (mean displacement\ninside the brain, mm)")
    clean(ax)


def image_data(rows, order, cond, brightness=1.25):
    """The slice, the view box and the images of panel d (None when the unchanged model has no saved volumes)."""
    arms = [a for a in ("B0", "Bj", "Hs", "Hr", "Op") if a in rows]
    vols = {}
    for a in arms:
        v = ev._vols2(rows[a]["exp"], a)
        if v is not None:
            vols[a] = v["T2"]
    if "B0" not in vols:
        return None
    gt = np.asarray(vols["B0"][1], dtype=np.float64)
    for a, (_, g) in vols.items():
        assert np.allclose(g, gt, atol=1e-5 * float(gt.max())), f"{a}: a different GT"
    brain = np.load(ev._cdir(order, cond) / "brain.npy").astype(bool)
    k, _ = mf.worst_slice([(gt, vols["B0"][0])], brain)
    head = gt[k] > 0.05 * float(np.quantile(gt, 0.999))
    emask = mf.head_region(head)
    return dict(k=int(k), g2=gt[k], gmax=float(gt.max()), emask=emask, box=tuple(int(v) for v in mf.view_box([emask], 6)),
                vmax=float(np.quantile(gt[k], 0.999)) / brightness, brightness=brightness,
                cols=["GT", *[a for a in arms if a in vols]],
                imgs={a: np.asarray(vols[a][0][k], dtype=np.float64) for a in vols})


def image_size(d):
    """Width and height (mm) of one image of panel d."""
    y0, y1, x0, x1 = d["box"]
    n = len(d["cols"])
    pw = min(IMG_MAX, (IMG_WIDTH - IMG_CB - (n - 1) * IMG_GAP) / n)
    return pw, pw * (y1 - y0) / (x1 - x0)


def image_panels(fig, h_mm, d, rows, err_vmax=0.1):
    """Panel d below the block of panels a-c. Returns the record of what was drawn."""
    y0, y1, x0, x1 = d["box"]
    view = lambda img: img[y0:y1, x0:x1]
    pw, ph = image_size(d)
    box = lambda left, top, w, h: [left / W_MM, 1 - (top + h) / h_mm, w / W_MM, h / h_mm]      # mm from the top
    top = TOP_MM + IMG_HEAD
    rec = dict(slice=d["k"], view=[y0, y1, x0, x1], window=f"slice P99.9 / {d['brightness']:g}", panel_mm=[pw, ph],
               error=dict(cmap="inferno", vmax=err_vmax, unit="|recon - GT| / max GT, inside the head"), columns={})
    im_e = None
    for i, c in enumerate(d["cols"]):
        left = IMG_LEFT + i * (pw + IMG_GAP)
        a1 = fig.add_axes(box(left, top, pw, ph))
        img = d["g2"] if c == "GT" else d["imgs"][c]
        a1.imshow(view(img), cmap="gray", vmin=0, vmax=d["vmax"], interpolation="nearest", aspect="auto")
        a1.set_axis_off()
        name = "Fully sampled, no motion" if c == "GT" else SHORT[c]
        num = "" if c == "GT" else f"{rows[c]['T2_eval']:.2f} dB"
        fig.text((left + pw / 2) / W_MM, 1 - (top - 0.7) / h_mm, name + (f"\n{num}" if num else "\n "), ha="center",
                 va="bottom", fontsize=5.5, linespacing=1.15)
        a2 = fig.add_axes(box(left, top + ph + IMG_GAP, pw, ph))
        a2.set_axis_off()
        if c == "GT":
            a2.text(0.5, 0.5, "error maps:\n|recon − GT| / max GT", transform=a2.transAxes, ha="center",
                    va="center", fontsize=5.5, color="0.3")
        else:
            err = np.abs(img - d["g2"]) / d["gmax"] * d["emask"]
            im_e = a2.imshow(view(err), cmap="inferno", vmin=0.0, vmax=err_vmax, interpolation="nearest", aspect="auto")
            rec["columns"][c] = dict(exp=rows[c]["exp"], T2_eval=rows[c]["T2_eval"],
                                     slice_err_mean=float(err[d["emask"]].mean()), slice_err_max=float(err.max()))
    if im_e is not None:
        n = len(d["cols"])
        cax = fig.add_axes(box(IMG_LEFT + n * pw + (n - 1) * IMG_GAP + 1.5, top + ph + IMG_GAP, 1.6, ph))
        cb = fig.colorbar(im_e, cax=cax, ticks=[0, err_vmax / 2, err_vmax])
        cb.ax.tick_params(labelsize=5, length=1.5, width=0.4)
        cb.outline.set_linewidth(0.4)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", default="rl")
    ap.add_argument("--cond", default="DTc")
    ap.add_argument("--test-report", metavar="TAG",
                    help="dry run of the drawing: panels b and c from the registration report of this tag; written "
                         "as fig_real_order_holdreg_test_<TAG>, enters no result")
    args = ap.parse_args()
    src = r2common.ROOT4 / "eval" / ("rjudge_c.json" if (args.order, args.cond) == ("rl", "DTc")
                                     else f"rjudge_c_{args.order}_{args.cond}.json")
    j = json.loads(src.read_text())
    rows = {d["arm"]: d for d in j["rows"]}
    reg = j.get("registration")
    name = "fig_real_order_holdreg"
    rep = r2common.ROOT4 / "eval" / f"hold_reg_{ev.exp_name('af12', args.order, args.cond, 'Hr')}.json"
    if args.test_report:
        rep = rep.with_name(f"hold_reg_{ev.exp_name('af12', args.order, args.cond, 'Hr', tag=args.test_report)}.json")
        reg = rjudge_c.registration_block(json.loads(rep.read_text()))
        name += f"_test_{args.test_report}"
    if reg is not None:
        reg = dict(reg, limits=json.loads(rep.read_text()).get("limits"))
    d = image_data(rows, args.order, args.cond)
    h_mm = TOP_MM if d is None else TOP_MM + IMG_HEAD + 2 * image_size(d)[1] + IMG_GAP + IMG_FOOT
    fig = plt.figure(figsize=(W_MM * MM, h_mm * MM))
    axes = {l: fig.add_axes([left / W_MM, 1 - (AX_TOP + AX_H) / h_mm, w / W_MM, AX_H / h_mm])
            for l, (left, w) in PANELS.items()}
    panel_rec(axes["a"], rows, j["limits"])
    panel_pose(axes["b"], reg)
    panel_err(axes["c"], rows, reg)
    for l in "abc":
        fig.text(LETTER_X[l] / W_MM, 1 - 4.2 / h_mm, l, fontsize=8, fontweight="bold", va="baseline")
    rec = None
    if d is not None:
        rec = image_panels(fig, h_mm, d, rows)
        fig.text(LETTER_X["d"] / W_MM, 1 - (TOP_MM + 3.3) / h_mm, "d", fontsize=8, fontweight="bold", va="baseline")
    out = r2common.ROOT4 / "figures" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    info = dict(source=src.name, test_report=args.test_report, size_mm=[W_MM, round(h_mm, 2)],
                rows={a: dict(exp=r["exp"], T2_eval=r["T2_eval"], recovered=(r.get("recovered") or {}).get("value"))
                      for a, r in rows.items()}, missing=j.get("missing"), verdicts=j.get("verdicts"), images=rec)
    out.with_suffix(".json").write_text(json.dumps(info, indent=1) + "\n")
    legend = (
        "Hold out, predict, register: first end-to-end check on the lasting-shift condition under the real echo-train "
        "order (T1W + T2W, acceleration factor 12, one subject, one seed; simulated motion: echo trains 0-49 of the "
        "T2W scan acquired 1.11 mm away from the rest). a, Share of the T2W loss (head PSNR without motion minus head "
        "PSNR of the unchanged model) taken back by each row; dashed lines, the limits written before the runs. "
        "b, The six pose numbers of the moved state: truth (open circles) and the registration against the model "
        "that never fitted the moved trains, from the N held-out trains next to the fitted data. c, Error of the "
        "pose as the mean displacement inside the brain; the unmoved control is the same registration on the "
        "original scan's lines (it should give zero); dashed lines, the limits written before the runs (registration "
        "0.3 mm, control 0.2 mm). d, Transverse slice with the largest error of the unchanged model inside the brain: "
        "evaluated T2W image (window: slice P99.9 / 1.25) with its head PSNR, and the error |recon - GT| / max GT "
        "inside the head (inferno, 0 to 0.1).")
    out.with_name(out.name + "_legend.txt").write_text(legend + "\n")
    art = os.environ.get("MCGS_ARTIFACT_DIR")
    if art:
        for suf in (".png", ".pdf", ".json"):
            shutil.copy(out.with_suffix(suf), Path(art) / (out.name + suf))
        shutil.copy(out.with_name(out.name + "_legend.txt"), Path(art) / (out.name + "_legend.txt"))
    print(f"wrote {out.name}.png / .pdf / .json ({W_MM:g} x {h_mm:.1f} mm); slice {None if rec is None else rec['slice']}; "
          f"missing rows {j.get('missing')}", flush=True)


if __name__ == "__main__":
    main()
