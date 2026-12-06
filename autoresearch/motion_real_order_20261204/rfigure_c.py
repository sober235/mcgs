#!/usr/bin/env python3
"""Figure of part 3 of the real-order study (PLAN_C.md; amax, CPU; reads only). Through gpu.py --cpu:

    @python autoresearch/motion_real_order_20261204/rfigure_c.py [--cond DTc]

Input: <root4>/eval/rjudge_c.json (rjudge_c.py) and the saved volumes of the rows. Rows not yet run are drawn as
"not run". Written to <root4>/figures/fig_real_order_holdreg.png / .pdf / .json / _legend.txt and the artifact folder.

Panels: a share of the T2W loss taken back in the lasting-shift condition (pose learned in training, moved trains
left out, pose by hold-out registration, true time and pose), with the limits written in PLAN_C.md; b the six pose
numbers of the moved state, truth against the registration (N = trains next to the fitted data that were used);
c error of the pose (mean displacement inside the brain) without a pose, learned in training, by registration, and
the registration's unmoved control; d one transverse T2W slice (where the unchanged model has its largest error
inside the brain): evaluated image and error |recon - GT| / max GT of every row.
Nature style: 183 mm wide, 5-7 pt sans serif, bold lower-case panel letters, no title inside the figure, NPG colours,
inferno error maps, 600 dpi. No clock value is read or written.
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
DASH = (0, (3, 2))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6, "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
                     "legend.fontsize": 5.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42,
                     "ps.fonttype": 42})


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def not_run(ax, text="not run yet"):
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color="0.5")
    ax.set_xticks([])
    ax.set_yticks([])
    clean(ax)


def panel_rec(ax, rows, lim):
    arms = ("Bj", "Hs", "Hr", "Op")
    for i, a in enumerate(arms):
        v = ((rows.get(a) or {}).get("recovered") or {}).get("value")
        if v is None:
            ax.text(i, 0.02, "not run", rotation=90, ha="center", va="bottom", fontsize=5, color="0.5")
            continue
        ax.bar(i, v, 0.62, color=COL[a], lw=0)
        ax.text(i, v + (0.015 if v >= 0 else -0.015), f"{round(v, 3) + 0.0:.3f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=5.5)
    for y, t in ((lim["c1_pass"], f"passed: ≥ {lim['c1_pass']:g}"), (lim["c1_fail"], f"failed: < {lim['c1_fail']:g}")):
        ax.axhline(y, ls=DASH, lw=0.6, color="0.3")
        ax.text(-0.45, y + 0.012, t, ha="left", va="bottom", fontsize=5, color="0.3")
    ax.axhline(0, lw=0.5, color="k")
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([LAB[a] for a in arms])
    ax.set_xlim(-0.55, len(arms) - 0.45)
    vals = [((rows.get(a) or {}).get("recovered") or {}).get("value") for a in arms]
    lo = min([0.0] + [v for v in vals if v is not None])
    ax.set_ylim(min(-0.05, lo - 0.08), 0.8)
    ax.set_ylabel("share of the T2W loss taken back")
    clean(ax)


def panel_pose(ax, reg):
    if not reg or not reg.get("states"):
        return not_run(ax)
    s = next(iter(reg["states"].values()))
    used = int(reg["near"])
    x = np.arange(6)
    ax.axvline(2.5, lw=0.4, color="0.7")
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
    pad = 0.16 * (hi - lo)
    ax.set_ylim(lo - pad, hi + 0.25 * (hi - lo))
    ax.text(1.0, lo - 0.7 * pad, "rotation (degrees)", ha="center", va="center", fontsize=5.5)
    ax.text(4.0, lo - 0.7 * pad, "translation (mm)", ha="center", va="center", fontsize=5.5)
    ax.set_ylabel("pose of the moved state")
    ax.legend(frameon=False, loc="upper left", ncol=2, handlelength=0.8, columnspacing=0.8, borderaxespad=0.1,
              handletextpad=0.3)
    clean(ax)


def panel_err(ax, rows, reg):
    if not reg or not reg.get("states"):
        return not_run(ax)
    s = next(iter(reg["states"].values()))
    used = int(reg["near"])
    items = [("no pose", s["uncorrected"]["mean_mm"], "0.75")]
    bj = ((rows.get("Bj") or {}).get("states") or {}).get("tre_mean_mm_max")
    if bj is not None:
        items.append(("learned in\ntraining", bj, COL["Bj"]))
    for key, e in sorted(s["estimates"].items()):
        n, data = key[1:].split(":")
        if data == "moved":
            items.append((f"N = {n}" + ("\n(used)" if int(n) == used else ""), e["err"]["mean_mm"],
                          NPG["red"] if int(n) == used else NPG["salmon"]))
    ctrl = s["estimates"].get(f"N{used}:unmoved")
    if ctrl is not None:
        items.append((f"unmoved\ncontrol", ctrl["est_brain_disp_mm"], NPG["cyan"]))
    for i, (lab, v, c) in enumerate(items):
        ax.bar(i, v, 0.62, color=c, lw=0)
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.5)
    limits = reg.get("limits") or dict(usable_mm=0.3, control_mm=0.2)
    ax.axhline(limits["usable_mm"], ls=DASH, lw=0.6, color="0.3")
    ax.text(len(items) - 0.45, limits["usable_mm"] + 0.012, f"usable: ≤ {limits['usable_mm']:g} mm", ha="right",
            va="bottom", fontsize=5, color="0.3")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([i[0] for i in items])
    ax.set_xlim(-0.55, len(items) - 0.45)
    ax.set_ylim(0, 1.25 * max(i[1] for i in items))
    ax.set_ylabel("pose error (mean displacement\ninside the brain, mm)")
    clean(ax)


def image_panels(fig, box, rows, order, cond, err_vmax=0.1, brightness=1.25):
    """box = (left, bottom, width, height) in figure fractions. Returns the record of what was drawn (or None)."""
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
    gmax = float(gt.max())
    head = gt[k] > 0.05 * float(np.quantile(gt, 0.999))
    emask = mf.head_region(head)
    y0, y1, x0, x1 = mf.view_box([emask], 6)
    view = lambda img: img[y0:y1, x0:x1]
    g2 = gt[k]
    vmax = float(np.quantile(g2, 0.999)) / brightness
    cols = ["GT", *[a for a in arms if a in vols]]
    L, B, W, H = box
    fw, fh = fig.get_size_inches()
    gap = 0.8 * MM / fw
    cbw = 9.0 * MM / fw
    pw = (W - cbw - (len(cols) - 1) * gap) / len(cols)
    ph = pw * fw / fh * (y1 - y0) / (x1 - x0)
    vgap = 0.8 * MM / fh
    top = B + H
    rec = dict(slice=int(k), view=[int(y0), int(y1), int(x0), int(x1)], window=f"slice P99.9 / {brightness:g}",
               error=dict(cmap="inferno", vmax=err_vmax, unit="|recon - GT| / max GT, inside the head"), columns={})
    im_e = None
    for i, c in enumerate(cols):
        xa = L + i * (pw + gap)
        a1 = fig.add_axes([xa, top - ph, pw, ph])
        img = g2 if c == "GT" else np.asarray(vols[c][0][k], dtype=np.float64)
        a1.imshow(view(img), cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
        a1.set_axis_off()
        name = "Fully sampled, no motion" if c == "GT" else SHORT[c]
        num = "" if c == "GT" else f"{rows[c]['T2_eval']:.2f} dB"
        fig.text(xa + pw / 2, top + 0.6 * MM / fh, name + (f"\n{num}" if num else "\n "), ha="center", va="bottom",
                 fontsize=5.5, linespacing=1.15)
        a2 = fig.add_axes([xa, top - 2 * ph - vgap, pw, ph])
        if c == "GT":
            a2.set_axis_off()
            a2.text(0.5, 0.5, "error maps:\n|recon − GT| / max GT", transform=a2.transAxes, ha="center",
                    va="center", fontsize=5.5, color="0.3")
        else:
            err = np.abs(img - g2) / gmax * emask
            im_e = a2.imshow(view(err), cmap="inferno", vmin=0.0, vmax=err_vmax, interpolation="nearest")
            a2.set_axis_off()
            rec["columns"][c] = dict(exp=rows[c]["exp"], T2_eval=rows[c]["T2_eval"],
                                     slice_err_mean=float(err[emask].mean()), slice_err_max=float(err.max()))
    if im_e is not None:
        cax = fig.add_axes([L + W - cbw + 2.2 * MM / fw, top - 2 * ph - vgap, 1.6 * MM / fw, ph])
        cb = fig.colorbar(im_e, cax=cax, ticks=[0, err_vmax / 2, err_vmax])
        cb.ax.tick_params(labelsize=5, length=1.5, width=0.4)
        cb.outline.set_linewidth(0.4)
    rec["bottom"] = top - 2 * ph - vgap
    rec["top"] = top
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", default="rl")
    ap.add_argument("--cond", default="DTc")
    args = ap.parse_args()
    src = r2common.ROOT4 / "eval" / ("rjudge_c.json" if (args.order, args.cond) == ("rl", "DTc")
                                     else f"rjudge_c_{args.order}_{args.cond}.json")
    j = json.loads(src.read_text())
    rows = {d["arm"]: d for d in j["rows"]}
    reg = j.get("registration")
    if reg is not None:
        rep = r2common.ROOT4 / "eval" / f"hold_reg_{ev.exp_name('af12', args.order, args.cond, 'Hr')}.json"
        reg = dict(reg, limits=json.loads(rep.read_text()).get("limits"))
    h_mm = 132
    fig = plt.figure(figsize=(183 * MM, h_mm * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.15], wspace=0.42, left=0.065, right=0.99, top=0.955,
                          bottom=0.635)
    axa, axb, axc = (fig.add_subplot(gs[i]) for i in range(3))
    panel_rec(axa, rows, j["limits"])
    panel_pose(axb, reg)
    panel_err(axc, rows, reg)
    rec = image_panels(fig, (0.03, 0.01, 0.96, 0.49), rows, args.order, args.cond)
    dy = 2.0 / h_mm
    for ax, l in zip((axa, axb, axc), "abc"):
        fig.text(ax.get_position().x0 - 0.052, ax.get_position().y1 + dy, l, fontsize=8, fontweight="bold",
                 va="bottom")
    if rec is not None:
        fig.text(0.013, rec["top"] + 5.2 / h_mm, "d", fontsize=8, fontweight="bold", va="bottom")
    out = r2common.ROOT4 / "figures" / "fig_real_order_holdreg"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    info = dict(source=src.name, rows={a: dict(exp=d["exp"], T2_eval=d["T2_eval"], recovered=(d.get("recovered") or {}).get("value"))
                                       for a, d in rows.items()}, missing=j.get("missing"), verdicts=j.get("verdicts"),
                images=rec)
    out.with_suffix(".json").write_text(json.dumps(info, indent=1) + "\n")
    legend = (
        "Hold out, predict, register: first end-to-end check on the lasting-shift condition under the real echo-train "
        "order (T1W + T2W, acceleration factor 12, one subject, one seed; simulated motion: echo trains 0-49 of the "
        "T2W scan acquired 1.11 mm away from the rest). a, Share of the T2W loss (head PSNR without motion minus head "
        "PSNR of the unchanged model) taken back by each row; dashed lines, the limits written before the runs. "
        "b, The six pose numbers of the moved state: truth (open circles) and the registration against the model "
        "that never fitted the moved trains, from the N held-out trains next to the fitted data. c, Error of the "
        "pose as the mean displacement inside the brain; the unmoved control is the same registration on the "
        "original scan's lines (it should give zero). d, Transverse slice with the largest error of the unchanged "
        "model inside the brain: evaluated T2W image (window: slice P99.9 / 1.25) with its head PSNR, and the error "
        "|recon - GT| / max GT inside the head (inferno, 0 to 0.1).")
    out.with_name(out.name + "_legend.txt").write_text(legend + "\n")
    art = os.environ.get("MCGS_ARTIFACT_DIR")
    if art:
        for suf in (".png", ".pdf", ".json"):
            shutil.copy(out.with_suffix(suf), Path(art) / (out.name + suf))
        shutil.copy(out.with_name(out.name + "_legend.txt"), Path(art) / (out.name + "_legend.txt"))
    print(f"wrote {out.name}.png / .pdf / .json; slice {None if rec is None else rec['slice']}; "
          f"missing rows {j.get('missing')}", flush=True)


if __name__ == "__main__":
    main()
