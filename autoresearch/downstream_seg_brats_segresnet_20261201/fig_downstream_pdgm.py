#!/usr/bin/env python3
"""fig_downstream_pdgm.py -- summary figure of the two downstream analyses on the PDGM AF16 line.

Reads ONLY the two result logs in logs/ (no volume, no model); every number drawn is a number of README.md.
  a  automatic tumour-core segmentation (MONAI BraTS SegResNet): Dice against the expert label, per case and mean;
     dashed line = the fully sampled reference; band = MC-GS mean +- 0.005 (the tie band fixed before scoring)
  b  model-free: NRMSE of the enhancement map (enhanced - plain) inside the expert tumour core, per case and mean;
     dashed lines = the reference degraded by a known amount (blur sigma 1 / 2 voxels, complex noise sigma 0.1)
  c  model-free: change of the plain-scan signal in the expert enhancing region, in % of the reference enhancement
     (enhancement showing up in the plain scan would be positive). Case 0031 is not drawn: its expert enhancing
     region does not enhance in the reference (mean enhancement -0.046 white-matter units), so the ratio is undefined.
Rows of a and b are sorted by the panel's own mean (best on top); c keeps the fixed method order.

  @python fig_downstream_pdgm.py        -> $MCGS_ARTIFACT_DIR (or ./figures) / pdgm_af16_downstream_lesion.{png,pdf}, _legend.txt
  @python fig_downstream_pdgm.py --tag round2
      round 2 of README.md (logs/*_round2.json, 13 rows): MC-GS and GS-single = the re-run with the paper's current
      method (gs_joint_v2, gs_single_v2); the September runs of the two GS arms stay in the figure as "(early)".
      Output stem pdgm_af16_downstream_lesion_round2.
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
STEM = "pdgm_af16_downstream_lesion"
ORDER = ["zf", "cgsense", "cssense", "jsense", "spirit", "zsssdu", "dip", "inr", "mcinr", "gs_single", "gs_joint"]
JOINT = {"jsense", "mcinr", "gs_joint"}
SKIP_C = "UCSF-PDGM-0031"
ROUND2 = ["gs_single_v2", "gs_joint_v2"]
COL = {"gs_joint": "#E64B35", "gs_single": "#3C5488"}
COL2 = {"gs_joint_v2": "#E64B35", "gs_single_v2": "#3C5488", "gs_joint": "#EFA196", "gs_single": "#97A3C0"}
LABEL2 = {"gs_joint_v2": "MC-GS", "gs_single_v2": "GS-single", "gs_joint": "MC-GS (early)",
          "gs_single": "GS-single (early)"}
MAIN = ["gs_joint"]            # the arm drawn bold, set in main()
GREY = "#5A5A5A"
REF = "#00A087"
MARK = ["o", "s", "^", "D"]
TIE = 0.005
MM = 1 / 25.4
BOX = dict(fc="white", ec="none", pad=0.8)


def panel(ax, arms, vals, label, fmt, xlab):
    """vals[arm] = [(case index, value), ...]; one row per arm, hollow marker per case, thick tick = mean"""
    means = {}
    for i, arm in enumerate(arms):
        c = COL.get(arm, GREY)
        v = [x for _, x in vals[arm]]
        ax.axhline(i, color="#EDEDED", lw=0.3, zorder=0)
        ax.plot([min(v), max(v)], [i, i], color=c, lw=0.5, alpha=0.55, zorder=2)
        for k, x in vals[arm]:
            ax.plot(x, i, MARK[k], ms=2.5, mfc="white", mec=c, mew=0.5, zorder=3)
        m = means[arm] = float(np.mean(v))
        ax.plot([m, m], [i - 0.34, i + 0.34], color=c, lw=1.4, solid_capstyle="butt", zorder=4)
        ax.text(1.035, i, fmt.format(m), transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=5.2,
                color=c, fontweight="bold" if arm == MAIN[0] else "normal")
    ax.text(1.035, -0.95, "mean", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=5,
            color="#444444")
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([label[a] + ("†" if a in JOINT else "") for a in arms], fontsize=5.6)
    for t, a in zip(ax.get_yticklabels(), arms):
        t.set_color(COL.get(a, "black"))
        t.set_fontweight("bold" if a == MAIN[0] else "normal")
    ax.set_ylim(len(arms) - 0.45, -1.45)
    ax.set_xlabel(xlab, fontsize=6, labelpad=1.5)
    ax.tick_params(axis="x", labelsize=5.5, width=0.5, length=2, pad=1.5)
    ax.tick_params(axis="y", width=0, length=0, pad=2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.5)
    return means


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="read logs/*_<tag>.json (round 2: --tag round2)")
    ap.add_argument("--logs", default=str(HERE / "logs"))
    ap.add_argument("--layout_test", action="store_true",
                    help="layout check only: the two round-2 rows are COPIES of the early GS rows (placeholders, "
                         "watermarked, own file name); never a result")
    a = ap.parse_args()
    sfx = f"_{a.tag}" if a.tag else ""
    STEM = globals()["STEM"] + sfx + ("_LAYOUTTEST_placeholder" if a.layout_test else "")
    art = Path(os.environ.get("MCGS_ARTIFACT_DIR", HERE / "figures"))
    art.mkdir(parents=True, exist_ok=True)
    seg = json.load(open(Path(a.logs) / f"brats_segresnet_score_tc{sfx}.json"))
    quant = json.load(open(Path(a.logs) / f"lesion_quant_pdgm{sfx}.json"))
    if a.layout_test:
        assert not a.tag, "--layout_test reads the first-round logs only"
        for d in (seg, quant):
            d["rows"] += [dict(r, arm=r["arm"] + "_v2") for r in d["rows"] if r["arm"] in ("gs_single", "gs_joint")]
    cases = seg["cases"]
    assert cases == quant["cases"] and len(cases) == len(MARK)
    ci = {c: i for i, c in enumerate(cases)}
    label = {r["arm"]: r["label"] for r in quant["rows"]}
    ORDER = list(globals()["ORDER"])
    r2 = all(x in label for x in ROUND2)
    if r2:                                   # round 2: the re-run GS arms are "MC-GS" / "GS-single"
        ORDER += ROUND2
        COL.clear(), COL.update(COL2), label.update(LABEL2), JOINT.add("gs_joint_v2")
        MAIN[0] = "gs_joint_v2"
    main_arm = MAIN[0]

    dice = {a: [(ci[r["case"]], r["dice_expert"]) for r in seg["rows"] if r["arm"] == a and r["primary"]]
            for a in ORDER + ["truth"]}
    nrmse = {a: [(ci[r["case"]], r["nrmse_E_tc"]) for r in quant["rows"] if r["arm"] == a] for a in ORDER}
    leak = {a: [(ci[r["case"]], r["leak_pre_et"]) for r in quant["rows"] if r["arm"] == a and r["case"] != SKIP_C]
            for a in ORDER}
    for d in (dice, nrmse):
        assert all(len(v) == len(cases) for v in d.values())
    assert all(len(v) == len(cases) - 1 for v in leak.values())
    ref = {s["arm"]: s["nrmse_E_tc"] for s in quant["summary"] if s["arm"] in ("blur1", "blur2", "noise0.1")}
    truth = float(np.mean([x for _, x in dice["truth"]]))

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.5})
    Wmm, Hmm = 183.0, 71.0 + (4.3 * len(ROUND2) if r2 else 0.0)
    fig = plt.figure(figsize=(Wmm * MM, Hmm * MM))
    lab_w, val_w, gap, left, bot, top = (21.5 if r2 else 17.5), 8.0, 2.0, 0.5, 20.5, 3.0
    pw = (Wmm - left - 3 * (lab_w + val_w) - 2 * gap) / 3
    axes = []
    for k in range(3):
        x0 = left + k * (lab_w + pw + val_w + gap) + lab_w
        axes.append(fig.add_axes([x0 / Wmm, bot / Hmm, pw / Wmm, (Hmm - bot - top) / Hmm]))
        fig.text((x0 - lab_w + 0.6) / Wmm, 1 - 0.8 / Hmm, "abc"[k], fontsize=8, fontweight="bold", ha="left", va="top")

    # a: Dice against the expert label, best (highest) on top
    arms_a = sorted(ORDER, key=lambda a: -np.mean([x for _, x in dice[a]]))
    ax = axes[0]
    ma = panel(ax, arms_a, dice, label, "{:.3f}", "Tumour-core Dice against expert label\n(higher is better)")
    ax.axvspan(ma[main_arm] - TIE, ma[main_arm] + TIE, color=COL[main_arm], alpha=0.13, lw=0, zorder=1)
    ax.axvline(truth, color=REF, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(truth, -0.95, f"fully sampled {truth:.3f}", ha="center", va="center", fontsize=5, color=REF, bbox=BOX,
            zorder=6)

    # b: enhancement-map error, best (lowest) on top
    arms_b = sorted(ORDER, key=lambda a: np.mean([x for _, x in nrmse[a]]))
    ax = axes[1]
    mb = panel(ax, arms_b, nrmse, label, "{:.1f}", "Enhancement-map error in tumour core, NRMSE (%)\n(lower is better)")
    for k in ("blur1", "noise0.1", "blur2"):
        ax.axvline(ref[k], color=REF, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text((ref["blur1"] + ref["noise0.1"]) / 2, -0.95, "blur σ 1 / noise", ha="center", va="center", fontsize=5,
            color=REF, bbox=BOX, zorder=6)
    ax.text(ref["blur2"], -0.95, "blur σ 2", ha="center", va="center", fontsize=5, color=REF, bbox=BOX,
            zorder=6)

    # c: plain-scan change in the enhancing region, fixed method order
    ax = axes[2]
    mc = panel(ax, ORDER, leak, label, "{:+.2f}",
               "Plain-scan signal change in enhancing region\n(% of reference enhancement)")
    lim = 1.15 * max(abs(x) for v in leak.values() for _, x in v)
    ax.set_xlim(-lim, lim)
    ax.axvline(0, color="#222222", lw=0.5, zorder=1)

    hs = [Line2D([], [], marker=MARK[i], ls="", ms=2.8, mfc="white", mec="#222222", mew=0.5, label=f"case {c[-4:]}")
          for c, i in ci.items()]
    hs.append(Line2D([], [], marker="|", ls="", ms=6, mew=1.4, color="#222222", label="mean of cases"))
    h2 = [Patch(fc=COL[main_arm], alpha=0.13, lw=0, label=f"MC-GS mean \u00b1 {TIE} (tie band set before scoring)"),
          Line2D([], [], color=REF, lw=0.6, ls=(0, (3, 2)),
                 label="fully sampled reference (a); reference degraded by a known amount (b)"),
          Line2D([], [], ls="", label="\u2020 joint reconstruction of both scans")]
    kw = dict(loc="lower center", fontsize=5.2, frameon=False, handletextpad=0.4, columnspacing=1.4, borderaxespad=0,
              handlelength=1.6)
    fig.legend(handles=hs, bbox_to_anchor=(0.5, 4.6 / Hmm), ncol=len(hs), **kw)
    fig.legend(handles=h2, bbox_to_anchor=(0.5, 1.0 / Hmm), ncol=len(h2), **kw)
    if a.layout_test:
        fig.text(0.5, 0.55, "LAYOUT TEST: MC-GS / GS-single rows are placeholders, not results", ha="center",
                 va="center", fontsize=11, color="#CC0000", alpha=0.45, rotation=12, zorder=20)
        fig.savefig(art / f"{STEM}.png", dpi=300)
        print(f"layout test written: {STEM}.png")
        return
    fig.savefig(art / f"{STEM}.png", dpi=600)
    fig.savefig(art / f"{STEM}.pdf", dpi=600)

    rank = lambda arms, a: arms.index(a) + 1
    tied = [label[a] for a in arms_a if a != main_arm and abs(ma[a] - ma[main_arm]) < TIE]
    per = lambda d, x: {k: v for k, v in d[x]}
    wins_b = {x: sum(per(nrmse, main_arm)[k] < per(nrmse, x)[k] for k in per(nrmse, x)) for x in ORDER if x != main_arm}
    wins_a = {x: sum(per(dice, main_arm)[k] > per(dice, x)[k] for k in per(dice, x)) for x in ORDER if x != main_arm}
    txt = [
        "Downstream lesion analyses, UCSF-PDGM, 16-fold retrospective undersampling, four cases with expert labels.",
        "a, Automatic tumour-core segmentation (BraTS-trained SegResNet; plain and enhanced T1 = image under test, "
        "T2 and FLAIR = original): Dice against the expert label. Hollow markers, cases; thick tick, mean of the four "
        f"cases. Dashed line, the fully sampled reference ({truth:.3f}). Band, MC-GS mean +- {TIE}, the tie band fixed "
        "before scoring. Rows sorted by mean.",
        "b, Error of the enhancement map (enhanced minus plain, white-matter units) inside the expert tumour core, "
        "relative to the fully sampled reference. Dashed lines, the reference blurred (Gaussian sigma 1 or 2 voxels) or "
        f"with complex noise (sigma 0.1): {ref['blur1']:.2f}, {ref['blur2']:.2f}, {ref['noise0.1']:.2f} %. Rows sorted by mean.",
        "c, Change of the plain-scan signal in the expert enhancing region, as a percentage of the reference "
        "enhancement; three cases (in case 0031 the expert enhancing region does not enhance in the reference, so the "
        "ratio is undefined; found after the results were read). Dagger, methods that reconstruct both scans jointly.",
        "",
        f"MC-GS: a {ma[main_arm]:.4f} (rank {rank(arms_a, main_arm)} of {len(ORDER)}; inside the tie band: "
        f"{', '.join(tied) or 'none'}); b {mb[main_arm]:.2f} % (rank {rank(arms_b, main_arm)} of {len(ORDER)}); "
        f"c {mc[main_arm]:+.2f} %.",
        "order a: " + ", ".join(f"{label[a]} {ma[a]:.3f}" for a in arms_a),
        "order b: " + ", ".join(f"{label[a]} {mb[a]:.2f}" for a in arms_b),
        "c: " + ", ".join(f"{label[a]} {mc[a]:+.2f}" for a in ORDER),
        "cases (of 4) in which MC-GS has the lower error in b: " + ", ".join(f"{label[x]} {n}" for x, n in wins_b.items()),
        "cases (of 4) in which MC-GS has the higher Dice in a: " + ", ".join(f"{label[x]} {n}" for x, n in wins_a.items()),
        "Note: the segmentation gate failed on the noise clause; a is scored under a user-approved, labelled deviation "
        "(README.md).",
    ]
    if r2:
        txt.insert(4, "MC-GS and GS-single, the two Gaussian arms re-run with the paper's current method (3.6 million "
                      "Gaussians, wavelet and phase priors, data-consistent output); '(early)', the September runs of "
                      "the same two arms (0.6 million Gaussians, edge-weighted TV only, raw render). The other nine "
                      "methods are unchanged. Limitation: in the re-run the intensity scale came from the zero-filled "
                      "image, not from a fully sampled image as in the paper's retrospective runs (README.md).")
    (art / f"{STEM}_legend.txt").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))
    print(f"wrote {art / (STEM + '.png')}")


if __name__ == "__main__":
    main()
