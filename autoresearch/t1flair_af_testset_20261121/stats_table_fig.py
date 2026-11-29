#!/usr/bin/env python3
"""Table figure of the five-scan result: head PSNR, SSIM and NMSE as mean +/- s.d. at AF12 / 16 / 20 / 24.

Layout (user, 2026-11-28: a trend panel at the right; then "too small and not very sophisticated"; then "can the drawing
style here be consistent with the original style of plain scan and enhanced drawing"): the table (a) has one block per metric
with T1 and FLAIR side by side, and each block has its plots (b) beside it, drawn like the statistics figure of the plain-scan
/ enhanced test-set study (ce_prepost_testset_20261124/stats_fig.py: bar = mean, alpha 0.75, black s.d. bar with caps, every
case a white dot, NPG cyan and red, Arial 6 pt, 183 mm, 600 dpi). Upper plots: MC-GS, GS-single and the best of the nine
other methods at each AF; lower plots: the paired gain of MC-GS over GS-single (difference within each scan), because the
two cannot be told apart on the scale of the means.

Requested by the user on 2026-11-28 ("a figure about the statistical table of different acceleration ratios:
PSNR+std, SSIM+std, NMSE+std"). Adds no new computation of scores: it reads the per-scan source data that stats_subset.py
wrote (subset_five/subset_five_source_volume.csv; one row per scan x AF x contrast x method) and prints, per method and AF,
the mean and the sample standard deviation (n - 1 in the denominator) over the scans.

The s.d. is descriptive (spread between the 5 scans; vol2 and vol6 are one person). It is not an interval and no test is
attached; the intervals of the paired differences, with the person as the unit, are in subset_five_fig3_gains.

Output (MCGS_ARTIFACT_DIR, and --save_dir on the server with checksums): <stem>.png (600 dpi), <stem>.pdf, <stem>.csv,
<stem>_legend.txt.

    @python autoresearch/t1flair_af_testset_20261121/stats_table_fig.py [--save_dir <server folder>]
"""
import argparse
import csv
import hashlib
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                  # noqa: E402
import numpy as np                               # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = HERE / "subset_five" / "subset_five_source_volume.csv"
METHODS = ["ZF", "CG-SENSE", "CS-SENSE", "Joint SENSE", "L1-SPIRiT", "ZS-SSDU", "3D-DIP", "3D-INR", "MC-INR", "GS-single", "MC-GS"]
AFS = [12, 16, 20, 24]
CONTRASTS = ["T1", "FLAIR"]
# key, heading, factor, number format, higher is better
METRICS = [("head_psnr", "PSNR (dB)", 1.0, "{:.2f}", True),
           ("head_ssim", "SSIM", 1.0, "{:.3f}", True),
           ("head_nmse", "NMSE (%)", 100.0, "{:.2f}", False)]
INK, RED, CYAN, GREY = "#222222", "#E64B35", "#4DBBD5", "#b3b3b3"   # red / cyan as in the plain-scan / enhanced figure
OTHER9 = [m for m in METHODS if m not in ("MC-GS", "GS-single")]
MM = 1 / 25.4
STEM = "subset_five_fig6_table_mean_sd"


def load():
    d = {}
    with open(SRC) as f:
        for r in csv.DictReader(f):
            for k, *_ in METRICS:
                d.setdefault((r["contrast"], int(r["af"]), r["method"], k), {})[r["scan"]] = float(r[k])
    scans = sorted({s for v in d.values() for s in v})
    for key, v in d.items():
        assert sorted(v) == scans, (key, sorted(v))
    return d, scans


def summarise(d):
    out = {}
    for (c, af, m, k), v in d.items():
        f = next(x[2] for x in METRICS if x[0] == k)
        a = np.array(list(v.values())) * f
        out[(c, af, m, k)] = (float(a.mean()), float(a.std(ddof=1)), a.size)
    return out


def gains(d):
    """paired gain of MC-GS over GS-single per scan (improvement positive): mean, sample s.d., and the per-scan values"""
    out = {}
    for c in CONTRASTS:
        for af in AFS:
            for k, _, fac, _, high in METRICS:
                a, b = d[(c, af, "MC-GS", k)], d[(c, af, "GS-single", k)]
                g = np.array([(a[s] - b[s]) if high else (b[s] - a[s]) for s in sorted(a)]) * fac
                out[(c, af, k)] = (float(g.mean()), float(g.std(ddof=1)), g)
    return out


def best_other(T):
    """per contrast, AF and metric: the method with the best mean among the nine methods that are not Gaussian splatting"""
    return {(c, af, k): (max if high else min)(OTHER9, key=lambda m: T[(c, af, m, k)][0])
            for c in CONTRASTS for af in AFS for k, _, _, _, high in METRICS}


def draw(d, T, G, BO, n, art):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 5.5,
                         "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.edgecolor": INK, "figure.facecolor": "white", "savefig.facecolor": "white"})
    n_rows, pitch = len(METHODS), 14.2
    y_lo, y_hi = -1.7, 2 * pitch + 15.7            # head room for the panel letters, foot room for the key of b
    fig = plt.figure(figsize=(183 * MM, 142 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(y_hi, y_lo)
    ax.axis("off")
    fy = lambda r: 1 - (r - y_lo) / (y_hi - y_lo)              # table row -> figure y
    x_name, x0, x1 = 0.012, 0.082, 0.604
    colw = (x1 - x0) / 8
    gap = 0.004
    ax.text(0.0, -1.05, "a", fontsize=8, fontweight="bold", ha="left", va="center")
    ax.text(0.622, -1.05, "b", fontsize=8, fontweight="bold", ha="left", va="center")
    first = 0
    pa = [0.680, 0.848]                                          # left edges of the two plot columns
    pw = 0.146
    for b, (k, head, _, fmt, high) in enumerate(METRICS):
        r0 = b * pitch
        ax.plot([x_name, x1], [r0 - 0.5, r0 - 0.5], color=INK, lw=0.7, solid_capstyle="butt")
        ax.text(x_name, r0 + 0.5, head, ha="left", va="center", fontsize=6.5, fontweight="bold")
        for j, c in enumerate(CONTRASTS):
            xa, xb = x0 + j * 4 * colw + gap, x0 + (j + 1) * 4 * colw - gap
            ax.text(0.5 * (xa + xb), r0, c, ha="center", va="center", fontsize=6, fontweight="bold")
            ax.plot([xa, xb], [r0 + 0.5, r0 + 0.5], color=INK, lw=0.4, solid_capstyle="butt")
            for i, af in enumerate(AFS):
                xc = x0 + (j * 4 + i + 0.5) * colw
                ax.text(xc, r0 + 1.0, f"AF{af}", ha="center", va="center", fontsize=5.5)
                means = np.array([T[(c, af, m, k)][0] for m in METHODS])
                best = int(np.argmax(means) if high else np.argmin(means))
                first += int(METHODS[best] == "MC-GS")
                for r, m in enumerate(METHODS):
                    mu, sd, _ = T[(c, af, m, k)]
                    fw = "bold" if r == best else "normal"
                    yr, xm, dd = r0 + 2.0 + r, xc + 0.0025, 0.0043            # mean | ± | s.d. set as three pieces
                    ax.text(xm - dd, yr, fmt.format(mu), ha="right", va="center", fontsize=5, fontweight=fw)
                    ax.text(xm, yr, "±", ha="center", va="center", fontsize=5, fontweight=fw)
                    ax.text(xm + dd, yr, fmt.format(sd), ha="left", va="center", fontsize=5, fontweight=fw)
        ax.plot([x_name, x1], [r0 + 1.5, r0 + 1.5], color=INK, lw=0.4, solid_capstyle="butt")
        for r, m in enumerate(METHODS):
            y = r0 + 2.0 + r
            if m == "MC-GS":
                ax.fill_between([x_name, x1], y - 0.5, y + 0.5, color=RED, alpha=0.10, linewidth=0)
            elif r % 2 == 1:
                ax.fill_between([x_name, x1], y - 0.5, y + 0.5, color="#f3f3f3", linewidth=0)
            ax.text(x_name + 0.002, y, m, ha="left", va="center", fontsize=5.5, fontweight="bold" if m == "MC-GS" else "normal",
                    color=RED if m == "MC-GS" else INK)
        ax.plot([x_name, x1], [r0 + n_rows + 1.5, r0 + n_rows + 1.5], color=INK, lw=0.7, solid_capstyle="butt")
        # ---- b: drawn in the style of the plain-scan / enhanced statistics figure (ce_prepost_testset_20261124/stats_fig.py):
        #      bar = mean, black bar = s.d., white dot = one scan. Upper: best other method, GS-single, MC-GS; lower: paired gain.
        fac = next(x[2] for x in METRICS if x[0] == k)
        scans = sorted(d[(CONTRASTS[0], AFS[0], "MC-GS", k)])
        xs = np.arange(len(AFS))
        w = 0.27
        tops, bots, lim_t, lim_b = [], [], [np.inf, -np.inf], [0.0, 0.0]
        for j, c in enumerate(CONTRASTS):
            pt = fig.add_axes([pa[j], fy(r0 + 7.3), pw, fy(r0 - 0.1) - fy(r0 + 7.3)])
            pb = fig.add_axes([pa[j], fy(r0 + 11.5), pw, fy(r0 + 8.3) - fy(r0 + 11.5)])
            tops.append(pt)
            bots.append(pb)
            for i, af in enumerate(AFS):
                for q, (m, col) in enumerate(((BO[(c, af, k)], GREY), ("GS-single", CYAN), ("MC-GS", RED))):
                    xq = i + (q - 1) * w
                    v = np.array([d[(c, af, m, k)][sc] for sc in scans]) * fac
                    mu, sd = v.mean(), v.std(ddof=1)
                    pt.bar(xq, mu, w * 0.92, color=col, alpha=0.75, linewidth=0, zorder=2)
                    pt.errorbar(xq, mu, yerr=sd, fmt="none", ecolor="k", elinewidth=0.5, capsize=1.0, capthick=0.5, zorder=3)
                    pt.scatter(xq + np.linspace(-0.30, 0.30, n) * w, v, s=2.2, facecolor="white", edgecolor="k", linewidth=0.3,
                               zorder=4)
                    lim_t = [min(lim_t[0], v.min(), mu - sd), max(lim_t[1], v.max(), mu + sd)]
                mu, sd, g = G[(c, af, k)]
                pb.bar(i, mu, 0.55, color=RED, alpha=0.75, linewidth=0, zorder=2)
                pb.errorbar(i, mu, yerr=sd, fmt="none", ecolor="k", elinewidth=0.5, capsize=1.2, capthick=0.5, zorder=3)
                pb.scatter(i + np.linspace(-0.17, 0.17, n), g, s=2.2, facecolor="white", edgecolor="k", linewidth=0.3, zorder=4)
                lim_b = [min(lim_b[0], g.min(), mu - sd), max(lim_b[1], g.max(), mu + sd)]
            pb.axhline(0, color="k", lw=0.5, zorder=1)
            for a2 in (pt, pb):
                a2.set_xlim(-0.55, len(AFS) - 0.45)
                a2.set_xticks(xs)
                a2.tick_params(axis="both", labelsize=5, width=0.5, length=2, pad=1.5)
                for sp in ("top", "right"):
                    a2.spines[sp].set_visible(False)
                for sp in ("left", "bottom"):
                    a2.spines[sp].set_linewidth(0.5)
            pt.set_xticklabels([])
            pb.set_xticklabels([f"AF{a}" for a in AFS], fontsize=5)
            if b == 0:
                pt.set_title(c, fontsize=6, fontweight="bold", pad=2.5)
        pad = 0.08 * (lim_t[1] - lim_t[0])                          # one vertical scale per row of plots, as in that figure
        for a2 in tops:
            a2.set_ylim(0.0 if k == "head_nmse" else max(0.0, lim_t[0] - pad), lim_t[1] + pad)
        pad = 0.10 * (lim_b[1] - lim_b[0])
        for a2 in bots:
            a2.set_ylim(lim_b[0] - (pad if lim_b[0] < 0 else 0.0), lim_b[1] + pad)
        for grp in (tops, bots):
            grp[1].set_yticklabels([])
        tops[0].set_ylabel(head, fontsize=5.5, labelpad=1.5)
        bots[0].set_ylabel({"head_psnr": "Gain over\nGS-single (dB)", "head_ssim": "Gain over\nGS-single",
                            "head_nmse": "Reduction vs\nGS-single (% points)"}[k], fontsize=5.5, labelpad=1.5)
        fig.align_ylabels([tops[0], bots[0]])
    from matplotlib.patches import Patch
    h = [Patch(facecolor=GREY, alpha=0.75, linewidth=0, label="Best of the nine other methods"),
         Patch(facecolor=CYAN, alpha=0.75, linewidth=0, label="GS-single"),
         Patch(facecolor=RED, alpha=0.75, linewidth=0, label="MC-GS"),
         plt.Line2D([], [], color="none", marker="o", ms=2.2, mfc="white", mec="k", mew=0.35, label="One scan")]
    fig.legend(handles=h, loc="center", bbox_to_anchor=(0.5 * (pa[0] + pa[1] + pw), fy(2 * pitch + 14.1)), ncol=2,
               fontsize=5.5, frameon=False, handlelength=1.4, handleheight=0.7, columnspacing=1.4, handletextpad=0.5,
               labelspacing=0.3, borderpad=0)
    fig.savefig(art / f"{STEM}.png", dpi=600)
    fig.savefig(art / f"{STEM}.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    return first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save_dir", default="", help="server folder for a checksum-verified copy of everything written")
    args = ap.parse_args()
    art = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
    art.mkdir(parents=True, exist_ok=True)
    d, scans = load()
    T = summarise(d)
    n = len(scans)
    G = gains(d)
    BO = best_other(T)
    first = draw(d, T, G, BO, n, art)
    with open(art / f"{STEM}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["contrast", "af", "method", "metric", "unit_factor", "mean", "sd_sample", "n_scans"])
        for c in CONTRASTS:
            for k, head, fac, *_ in METRICS:
                for af in AFS:
                    for m in METHODS:
                        mu, sd, nn = T[(c, af, m, k)]
                        w.writerow([c, af, m, head, fac, f"{mu:.6g}", f"{sd:.6g}", nn])
    short = ", ".join(s.split("_")[0] for s in scans)
    names = {c: {k: sorted({BO[(c, af, k)] for af in AFS}) for k, *_ in METRICS} for c in CONTRASTS}
    bo_txt = "; ".join(f"{c} {head.split(' ')[0]}: {' / '.join(names[c][k])}" for c in CONTRASTS for k, head, *_ in METRICS)
    (art / f"{STEM}_legend.txt").write_text(
        f"{STEM}: a, Head PSNR, SSIM and NMSE (per cent) of the 11 methods at AF12 / 16 / 20 / 24 for T1 and FLAIR: mean ± s.d. "
        f"over the {n} scans ({short}; sample standard deviation). Bold: best mean of the column; MC-GS has the best mean in "
        f"{first} of 24 columns. b, Upper plots: the same quantities for MC-GS, GS-single and, at every AF, the method with "
        f"the best mean among the nine other methods ({bo_txt}). Lower plots: paired gain of MC-GS over GS-single (difference "
        f"within each scan, positive = MC-GS better; for NMSE the reduction in percentage points). Bar, mean; black bar, s.d. "
        f"over the {n} scans; white dot, one scan. One vertical scale per row of plots; the PSNR and SSIM axes of the upper "
        f"plots do not start at zero. The s.d. describes the spread between scans (two of the scans are of one person); it is "
        f"not an interval and no test is attached; intervals with the person as the unit are in subset_five_fig3_gains. One "
        f"seed. 5 of the 6 test scans; vol7 left out by the user's decision (2026-11-27); in the six-scan result MC-GS is "
        f"second in 13 of 24 columns of that scan, 12 behind GS-single and 1 behind ZS-SSDU (STATUS.md, RESULTS.md).\n")
    with open(art / f"{STEM}_gain_vs_gs_single.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["contrast", "af", "metric", "gain_mean", "gain_sd_sample", "n_scans", "gain_per_scan (" + " ".join(scans) + ")",
                    "best_of_nine_other_methods"])
        for (c, af, k), (mu, sd, g) in sorted(G.items()):
            w.writerow([c, af, k, f"{mu:.6g}", f"{sd:.6g}", n, " ".join(f"{x:.6g}" for x in g), BO[(c, af, k)]])
    print("best other:", bo_txt)
    print(f"scans {n}; MC-GS best mean in {first} / 24 columns")
    for c in CONTRASTS:
        for af in (12, 24):
            print(c, af, "MC-GS", " | ".join(f"{T[(c, af, 'MC-GS', k)][0]:.4f} ± {T[(c, af, 'MC-GS', k)][1]:.4f}" for k, *_ in METRICS))
    if args.save_dir:
        dst = Path(args.save_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for p in sorted(art.glob(f"{STEM}*")):
            t = dst / p.name
            assert not t.exists(), f"{t} exists; nothing is overwritten"
            shutil.copy(p, t)
            assert hashlib.sha256(t.read_bytes()).hexdigest() == hashlib.sha256(p.read_bytes()).hexdigest(), p.name
        print(f"copied to {dst} (checksums verified)")
    print("TABLE_FIG_DONE")


if __name__ == "__main__":
    main()
