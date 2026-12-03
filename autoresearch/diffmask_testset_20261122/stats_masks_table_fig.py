#!/usr/bin/env python3
"""Table figure of the three sampling patterns at AF 16 (vd-Poisson / uniform density / pseudo-radial), drawn exactly like the
user-designated statistics record of the different acceleration factors
(../t1flair_af_testset_20261121/stats_table_fig.py -> subset_five_fig6_table_mean_sd), so that the two GENERALIZATION
TESTS of the paper (user, 2026-12-02: acceleration factors and sampling masks) are shown in one form.

  a  per metric one block, T1 and FLAIR side by side, the three patterns as columns: mean +/- s.d. over the scans of the
     11 methods (sample s.d., n - 1); bold = best mean of the column.
  b  beside each block: upper plots MC-GS, GS-single and the best of the nine other methods per pattern; lower plots the
     paired gain of MC-GS over GS-single (difference within each scan). Bar = mean, alpha 0.75, black s.d. bar with caps,
     white dot = one scan, NPG cyan and red, Arial, 183 mm, 600 dpi.

No new scoring: reads stats_masks/masks_all_source_volume.csv (written by stats_masks.py; one row per scan x pattern x
contrast x method; seed 42) and checks its sha256 against stats_masks/masks_all_sha256.txt; every mean and s.d. is also
checked against stats_masks/masks_all_source_table.csv (the table figure masks_all_fig6_table). All 6 test scans
(4 persons; vol2 / vol6 and vol4 / vol7 are one person each), the basis of this study (vol7 was left out only in the
acceleration-factor record, by the user's decision for that study).

Output (MCGS_ARTIFACT_DIR, and --save_dir on the server with checksums): <stem>.png (600 dpi), <stem>.pdf, <stem>.csv,
<stem>_gain_vs_gs_single.csv, <stem>_legend.txt.

    gpu.py run --cpu -- @python autoresearch/diffmask_testset_20261122/stats_masks_table_fig.py [--save_dir <server folder>]

Time rule: no clock is read or printed; no creation date in the PDF.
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
SRC = HERE / "stats_masks" / "masks_all_source_volume.csv"
SUMS = HERE / "stats_masks" / "masks_all_sha256.txt"
TABLE = HERE / "stats_masks" / "masks_all_source_table.csv"
METHODS = ["ZF", "CG-SENSE", "CS-SENSE", "Joint SENSE", "L1-SPIRiT", "ZS-SSDU", "3D-DIP", "3D-INR", "MC-INR", "GS-single", "MC-GS"]
PATTERNS = ["vdpoisson", "uniform", "radial"]
PLABEL = {"vdpoisson": "VD-Poisson", "uniform": "Uniform", "radial": "Pseudo-radial"}
PTICK = {"vdpoisson": "VD-\nPoisson", "uniform": "Uniform", "radial": "Pseudo-\nradial"}
CONTRASTS = ["T1", "FLAIR"]
# key, heading, factor, number format, higher is better
METRICS = [("head_psnr", "PSNR (dB)", 1.0, "{:.2f}", True),
           ("head_ssim", "SSIM", 1.0, "{:.3f}", True),
           ("head_nmse", "NMSE (%)", 100.0, "{:.2f}", False)]
INK, RED, CYAN, GREY = "#222222", "#E64B35", "#4DBBD5", "#b3b3b3"   # as in the acceleration-factor record
OTHER9 = [m for m in METHODS if m not in ("MC-GS", "GS-single")]
MM = 1 / 25.4
STEM = "masks_all_fig10_table_mean_sd"
NP = len(PATTERNS)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load():
    want = {ln.split()[1]: ln.split()[0] for ln in SUMS.read_text().splitlines() if ln.strip()}
    assert sha(SRC) == want[SRC.name], "source table differs from the checksum list of stats_masks"
    assert sha(TABLE) == want[TABLE.name], "table source differs from the checksum list of stats_masks"
    d = {}
    with open(SRC) as f:
        for r in csv.DictReader(f):
            for k, *_ in METRICS:
                d.setdefault((r["contrast"], r["pattern"], r["method"], k), {})[r["scan"]] = float(r[k])
    scans = sorted({s for v in d.values() for s in v})
    assert len(d) == len(CONTRASTS) * NP * len(METHODS) * len(METRICS), len(d)
    for key, v in d.items():
        assert sorted(v) == scans, (key, sorted(v))
    return d, scans


def summarise(d):
    out = {}
    for (c, p, m, k), v in d.items():
        f = next(x[2] for x in METRICS if x[0] == k)
        a = np.array(list(v.values())) * f
        out[(c, p, m, k)] = (float(a.mean()), float(a.std(ddof=1)), a.size)
    return out


def cross_check(T):
    """every mean and s.d. must equal the one behind masks_all_fig6_table (NMSE there in units of 1e-2 = per cent)"""
    worst, n = 0.0, 0
    with open(TABLE) as f:
        for r in csv.DictReader(f):
            for k, col in (("head_psnr", "psnr"), ("head_ssim", "ssim"), ("head_nmse", "nmse")):
                mu, sd, nn = T[(r["contrast"], r["pattern"], r["method"], k)]
                assert int(r["n_scans"]) == nn
                for a, b in ((mu, float(r[col + "_mean"])), (sd, float(r[col + "_sd"]))):
                    worst = max(worst, abs(a - b) / max(1.0, abs(b)))
                    n += 1
    assert n == len(CONTRASTS) * NP * len(METHODS) * 6 and worst < 1e-6, (n, worst)
    return n, worst


def gains(d):
    """paired gain of MC-GS over GS-single per scan (improvement positive): mean, sample s.d., and the per-scan values"""
    out = {}
    for c in CONTRASTS:
        for p in PATTERNS:
            for k, _, fac, _, high in METRICS:
                a, b = d[(c, p, "MC-GS", k)], d[(c, p, "GS-single", k)]
                g = np.array([(a[s] - b[s]) if high else (b[s] - a[s]) for s in sorted(a)]) * fac
                out[(c, p, k)] = (float(g.mean()), float(g.std(ddof=1)), g)
    return out


def best_other(T):
    """per contrast, pattern and metric: the method with the best mean among the nine methods that are not Gaussian splatting"""
    return {(c, p, k): (max if high else min)(OTHER9, key=lambda m: T[(c, p, m, k)][0])
            for c in CONTRASTS for p in PATTERNS for k, _, _, _, high in METRICS}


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
    colw = (x1 - x0) / (2 * NP)
    gap = 0.004
    ax.text(0.0, -1.05, "a", fontsize=8, fontweight="bold", ha="left", va="center")
    ax.text(0.622, -1.05, "b", fontsize=8, fontweight="bold", ha="left", va="center")
    first, firsts = 0, []
    pa = [0.680, 0.848]                                          # left edges of the two plot columns
    pw = 0.146
    for b, (k, head, _, fmt, high) in enumerate(METRICS):
        r0 = b * pitch
        ax.plot([x_name, x1], [r0 - 0.5, r0 - 0.5], color=INK, lw=0.7, solid_capstyle="butt")
        ax.text(x_name, r0 + 0.5, head, ha="left", va="center", fontsize=6.5, fontweight="bold")
        for j, c in enumerate(CONTRASTS):
            xa, xb = x0 + j * NP * colw + gap, x0 + (j + 1) * NP * colw - gap
            ax.text(0.5 * (xa + xb), r0, c, ha="center", va="center", fontsize=6, fontweight="bold")
            ax.plot([xa, xb], [r0 + 0.5, r0 + 0.5], color=INK, lw=0.4, solid_capstyle="butt")
            for i, p in enumerate(PATTERNS):
                xc = x0 + (j * NP + i + 0.5) * colw
                ax.text(xc, r0 + 1.0, PLABEL[p], ha="center", va="center", fontsize=5.5)
                means = np.array([T[(c, p, m, k)][0] for m in METHODS])
                best = int(np.argmax(means) if high else np.argmin(means))
                first += int(METHODS[best] == "MC-GS")
                if METHODS[best] != "MC-GS":
                    firsts.append(f"{c} {PLABEL[p]} {head.split(' ')[0]}: {METHODS[best]}")
                for r, m in enumerate(METHODS):
                    mu, sd, _ = T[(c, p, m, k)]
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
        # ---- b: as in the acceleration-factor record. Upper: best other method, GS-single, MC-GS; lower: paired gain.
        fac = next(x[2] for x in METRICS if x[0] == k)
        scans = sorted(d[(CONTRASTS[0], PATTERNS[0], "MC-GS", k)])
        xs = np.arange(NP)
        w = 0.27
        tops, bots, lim_t, lim_b = [], [], [np.inf, -np.inf], [0.0, 0.0]
        for j, c in enumerate(CONTRASTS):
            pt = fig.add_axes([pa[j], fy(r0 + 7.3), pw, fy(r0 - 0.1) - fy(r0 + 7.3)])
            pb = fig.add_axes([pa[j], fy(r0 + 11.5), pw, fy(r0 + 8.3) - fy(r0 + 11.5)])
            tops.append(pt)
            bots.append(pb)
            for i, p in enumerate(PATTERNS):
                for q, (m, col) in enumerate(((BO[(c, p, k)], GREY), ("GS-single", CYAN), ("MC-GS", RED))):
                    xq = i + (q - 1) * w
                    v = np.array([d[(c, p, m, k)][sc] for sc in scans]) * fac
                    mu, sd = v.mean(), v.std(ddof=1)
                    pt.bar(xq, mu, w * 0.92, color=col, alpha=0.75, linewidth=0, zorder=2)
                    pt.errorbar(xq, mu, yerr=sd, fmt="none", ecolor="k", elinewidth=0.5, capsize=1.0, capthick=0.5, zorder=3)
                    pt.scatter(xq + np.linspace(-0.30, 0.30, n) * w, v, s=2.2, facecolor="white", edgecolor="k", linewidth=0.3,
                               zorder=4)
                    lim_t = [min(lim_t[0], v.min(), mu - sd), max(lim_t[1], v.max(), mu + sd)]
                mu, sd, g = G[(c, p, k)]
                pb.bar(i, mu, 0.55, color=RED, alpha=0.75, linewidth=0, zorder=2)
                pb.errorbar(i, mu, yerr=sd, fmt="none", ecolor="k", elinewidth=0.5, capsize=1.2, capthick=0.5, zorder=3)
                pb.scatter(i + np.linspace(-0.17, 0.17, n), g, s=2.2, facecolor="white", edgecolor="k", linewidth=0.3, zorder=4)
                lim_b = [min(lim_b[0], g.min(), mu - sd), max(lim_b[1], g.max(), mu + sd)]
            pb.axhline(0, color="k", lw=0.5, zorder=1)
            for a2 in (pt, pb):
                a2.set_xlim(-0.55, NP - 0.45)
                a2.set_xticks(xs)
                a2.tick_params(axis="both", labelsize=5, width=0.5, length=2, pad=1.5)
                for sp in ("top", "right"):
                    a2.spines[sp].set_visible(False)
                for sp in ("left", "bottom"):
                    a2.spines[sp].set_linewidth(0.5)
            pt.set_xticklabels([])
            pb.set_xticklabels([PTICK[p] for p in PATTERNS], fontsize=5, linespacing=0.95)
            if b == 0:
                pt.set_title(c, fontsize=6, fontweight="bold", pad=2.5)
        pad = 0.08 * (lim_t[1] - lim_t[0])                          # one vertical scale per row of plots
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
    return first, firsts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save_dir", default="", help="server folder for a checksum-verified copy of everything written")
    args = ap.parse_args()
    art = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
    art.mkdir(parents=True, exist_ok=True)
    d, scans = load()
    T = summarise(d)
    nchk, worst = cross_check(T)
    n = len(scans)
    G = gains(d)
    BO = best_other(T)
    first, firsts = draw(d, T, G, BO, n, art)
    ncol = len(CONTRASTS) * NP * len(METRICS)
    with open(art / f"{STEM}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["contrast", "pattern", "method", "metric", "unit_factor", "mean", "sd_sample", "n_scans"])
        for c in CONTRASTS:
            for k, head, fac, *_ in METRICS:
                for p in PATTERNS:
                    for m in METHODS:
                        mu, sd, nn = T[(c, p, m, k)]
                        w.writerow([c, p, m, head, fac, f"{mu:.6g}", f"{sd:.6g}", nn])
    short = ", ".join(s.split("_")[0] for s in scans)
    names = {c: {k: sorted({BO[(c, p, k)] for p in PATTERNS}) for k, *_ in METRICS} for c in CONTRASTS}
    bo_txt = "; ".join(f"{c} {head.split(' ')[0]}: {' / '.join(names[c][k])}" for c in CONTRASTS for k, head, *_ in METRICS)
    neg = [f"{c} {PLABEL[p]} {k.split('_')[1].upper()} {s.split('_')[0]} ({x:+.3f})"
           for (c, p, k), (_, _, g) in sorted(G.items()) for s, x in zip(scans, g) if x < 0]
    (art / f"{STEM}_legend.txt").write_text(
        f"{STEM}: a, Head PSNR, SSIM and NMSE (per cent) of the 11 methods under three k-space sampling patterns at AF 16 "
        f"(variable-density Poisson, uniform density, pseudo-radial) for T1 and FLAIR: mean ± s.d. over the {n} test scans "
        f"({short}; 4 persons; sample standard deviation). Bold: best mean of the column; MC-GS has the best mean in {first} of "
        f"{ncol} columns (the others: {'; '.join(firsts) if firsts else 'none'}). b, Upper plots: the same quantities for MC-GS, "
        f"GS-single and, for every pattern, the method with the best mean among the nine other methods ({bo_txt}). Lower plots: "
        f"paired gain of MC-GS over GS-single (difference within each scan, positive = MC-GS better; for NMSE the reduction in "
        f"percentage points). Bar, mean; black bar, s.d. over the {n} scans; white dot, one scan. One vertical scale per row of "
        f"plots; the PSNR and SSIM axes of the upper plots do not start at zero. The s.d. describes the spread between scans "
        f"(two persons were scanned twice); it is not an interval and no test is attached; intervals with the person as the unit "
        f"are in masks_all_fig8_joint_gain. Scans with a negative gain: {'; '.join(neg) if neg else 'none'}. Seed 42; a second "
        f"seed (7) of MC-GS and GS-single changes a scan's head PSNR by at most 0.008 dB and leaves the sign of every gain "
        f"unchanged (stats_seed/seed7_all.md).\n")
    with open(art / f"{STEM}_gain_vs_gs_single.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["contrast", "pattern", "metric", "gain_mean", "gain_sd_sample", "n_scans", "gain_per_scan (" + " ".join(scans) + ")",
                    "best_of_nine_other_methods"])
        for (c, p, k), (mu, sd, g) in sorted(G.items()):
            w.writerow([c, p, k, f"{mu:.6g}", f"{sd:.6g}", n, " ".join(f"{x:.6g}" for x in g), BO[(c, p, k)]])
    print(f"source sha256 ok; cross-check with masks_all_source_table.csv: {nchk} numbers, largest relative difference {worst:.2e}")
    print("best other:", bo_txt)
    print(f"scans {n}; MC-GS best mean in {first} / {ncol} columns; not first: {firsts}")
    print("negative gains:", neg)
    for c in CONTRASTS:
        for p in PATTERNS:
            print(c, PLABEL[p], "gain", " | ".join(f"{k}: {G[(c, p, k)][0]:+.4f} ± {G[(c, p, k)][1]:.4f}" for k, *_ in METRICS))
    if args.save_dir:
        dst = Path(args.save_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for p in sorted(art.glob(f"{STEM}*")):
            t = dst / p.name
            assert not t.exists(), f"{t} exists; nothing is overwritten"
            shutil.copy(p, t)
            assert sha(t) == sha(p), p.name
        print(f"copied to {dst} (checksums verified)")
    print("TABLE_FIG_DONE")


if __name__ == "__main__":
    main()
