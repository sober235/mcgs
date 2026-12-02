#!/usr/bin/env python3
"""stats_table_fig.py -- (CPU) table figure of the plain-scan / enhanced test set at AF12: head PSNR, SSIM and NMSE as
mean +- s.d. over the test subjects, with bar plots beside each block.

Layout taken from the designated statistics figure of the different acceleration factors (user, 2026-12-02: "refer to
that"; ../t1flair_af_testset_20261121/stats_table_fig.py, subset_five_fig6_table_mean_sd): a = one table block per metric,
11 methods x (plain scan | enhanced), best mean of each column in bold, MC-GS row tinted; b = beside each block, upper plot:
MC-GS, GS-single and the best of the nine other methods (bar = mean, black bar = s.d., white dot = one subject), lower plot:
the paired gain of MC-GS over GS-single (difference within each subject). NPG grey / cyan / red, Arial, 183 mm, 600 dpi.

Source: <OUT>/subjects/<s>/tables/table_<s>.json (written by subject_table.py); nothing is rescored. Gate: every mean
and s.d. equals <OUT>/stats/stats_methods.json (stats_fig.py) within 1e-9. MC-GS = the tuned final config (row gs_joint).

    gpu.py run --cpu -- @python autoresearch/ce_prepost_testset_20261124/stats_table_fig.py \
        --subjects 9003136585,9002944080,9000103445 [--save]

Writes <stem>.png (600 dpi) / .pdf (no creation date) / .csv / _gain_vs_gs_single.csv / _legend.txt to the artifact
dir; with --save also to <OUT>/stats/ (never overwrites; checksums verified). No clock value is read or written.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                  # noqa: E402
import numpy as np                               # noqa: E402
from matplotlib.patches import Patch             # noqa: E402

OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_ce_prepost_testset_20261124")
ORDER = ["zf", "cgsense", "cssense_o200", "jcssense", "spirit", "zsssdu", "dip", "inr", "mcinr", "gs_single", "gs_joint"]
LABEL = {"zf": "ZF", "cgsense": "CG-SENSE", "cssense_o200": "CS-SENSE", "jcssense": "Joint SENSE", "spirit": "L1-SPIRiT",
         "zsssdu": "ZS-SSDU", "dip": "3D-DIP", "inr": "3D-INR", "mcinr": "MC-INR", "gs_single": "GS-single", "gs_joint": "MC-GS"}
SCANS = [("pre", "Plain scan"), ("post", "Enhanced")]
# key, heading, factor, number format, higher is better
METRICS = [("head_psnr", "PSNR (dB)", 1.0, "{:.2f}", True),
           ("head_ssim", "SSIM", 1.0, "{:.3f}", True),
           ("head_nmse", "NMSE (%)", 100.0, "{:.2f}", False)]
INK, RED, CYAN, GREY = "#222222", "#E64B35", "#4DBBD5", "#b3b3b3"   # as in the acceleration-factor figure
OTHER9 = [m for m in ORDER if m not in ("gs_joint", "gs_single")]
MM = 1 / 25.4
STEM = "stats_table_mean_sd"


def load(subjects):
    d = {}
    for s in subjects:
        rows = json.load(open(OUT / "subjects" / s / "tables" / f"table_{s}.json"))["rows"]
        got = {(r["method"], r["contrast"]): r for r in rows}
        for m in ORDER:
            for c, _ in SCANS:
                assert (m, c) in got, f"{s}: no row {m}/{c}"
                for k, *_ in METRICS:
                    d.setdefault((c, m, k), {})[s] = float(got[m, c][k])
    return d


def summarise(d):
    T = {}
    for (c, m, k), v in d.items():
        fac = next(x[2] for x in METRICS if x[0] == k)
        a = np.array([v[s] for s in sorted(v)]) * fac
        T[(c, m, k)] = (float(a.mean()), float(a.std(ddof=1)), a.size)
    return T


def gains(d, subjects):
    G = {}
    for c, _ in SCANS:
        for k, _, fac, _, high in METRICS:
            a, b = d[(c, "gs_joint", k)], d[(c, "gs_single", k)]
            g = np.array([(a[s] - b[s]) if high else (b[s] - a[s]) for s in subjects]) * fac
            G[(c, k)] = (float(g.mean()), float(g.std(ddof=1)), g)
    return G


def gate(d, subjects):
    """the means and s.d. of the two-scan statistics figure must be reproduced exactly (same source, no rescoring)"""
    ref = json.load(open(OUT / "stats" / "stats_methods.json"))
    assert sorted(ref["subjects"]) == sorted(subjects), (ref["subjects"], subjects)
    worst = 0.0
    for m in ORDER:
        for c, _ in SCANS:
            for k, *_ in METRICS:
                v = np.array([d[(c, m, k)][s] for s in ref["subjects"]])
                r = ref["stat"][m][c][k]
                worst = max(worst, abs(v.mean() - r["mean"]), abs(v.std(ddof=1) - r["sd"]))
    assert worst < 1e-9, f"differs from stats_methods.json by {worst}"
    return worst


def draw(d, T, G, BO, subjects, art):
    n = len(subjects)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 5.5,
                         "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.edgecolor": INK, "figure.facecolor": "white", "savefig.facecolor": "white"})
    n_rows, pitch = len(ORDER), 14.2
    y_lo, y_hi = -1.7, 2 * pitch + 15.7            # head room for the panel letters, foot room for the key of b
    fig = plt.figure(figsize=(183 * MM, 142 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(y_hi, y_lo)
    ax.axis("off")
    fy = lambda r: 1 - (r - y_lo) / (y_hi - y_lo)              # table row -> figure y
    x_name, x0, colw = 0.012, 0.115, 0.205
    x1 = x0 + 2 * colw
    gap = 0.006
    ax.text(0.0, -1.05, "a", fontsize=8, fontweight="bold", ha="left", va="center")
    ax.text(0.560, -1.05, "b", fontsize=8, fontweight="bold", ha="left", va="center")
    pa, pw = 0.635, 0.345
    first = 0
    for b, (k, head, fac, fmt, high) in enumerate(METRICS):
        r0 = b * pitch
        ax.plot([x_name, x1], [r0 - 0.5, r0 - 0.5], color=INK, lw=0.7, solid_capstyle="butt")
        ax.text(x_name, r0 + 0.5, head, ha="left", va="center", fontsize=6.5, fontweight="bold")
        xa, xb = x0 + gap, x1 - gap
        ax.text(0.5 * (xa + xb), r0, f"AF12, mean ± s.d. over {n} test subjects", ha="center", va="center", fontsize=6,
                fontweight="bold")
        ax.plot([xa, xb], [r0 + 0.5, r0 + 0.5], color=INK, lw=0.4, solid_capstyle="butt")
        for j, (c, cname) in enumerate(SCANS):
            xc = x0 + (j + 0.5) * colw
            ax.text(xc, r0 + 1.0, cname, ha="center", va="center", fontsize=6)
            means = np.array([T[(c, m, k)][0] for m in ORDER])
            best = int(np.argmax(means) if high else np.argmin(means))
            first += int(ORDER[best] == "gs_joint")
            for r, m in enumerate(ORDER):
                mu, sd, _ = T[(c, m, k)]
                fw = "bold" if r == best else "normal"
                yr, xm, dd = r0 + 2.0 + r, xc + 0.0025, 0.0055             # mean | ± | s.d. set as three pieces
                ax.text(xm - dd, yr, fmt.format(mu), ha="right", va="center", fontsize=6, fontweight=fw)
                ax.text(xm, yr, "±", ha="center", va="center", fontsize=6, fontweight=fw)
                ax.text(xm + dd, yr, fmt.format(sd), ha="left", va="center", fontsize=6, fontweight=fw)
        ax.plot([x_name, x1], [r0 + 1.5, r0 + 1.5], color=INK, lw=0.4, solid_capstyle="butt")
        for r, m in enumerate(ORDER):
            y = r0 + 2.0 + r
            if m == "gs_joint":
                ax.fill_between([x_name, x1], y - 0.5, y + 0.5, color=RED, alpha=0.10, linewidth=0)
            elif r % 2 == 1:
                ax.fill_between([x_name, x1], y - 0.5, y + 0.5, color="#f3f3f3", linewidth=0)
            ax.text(x_name + 0.002, y, LABEL[m], ha="left", va="center", fontsize=6,
                    fontweight="bold" if m == "gs_joint" else "normal", color=RED if m == "gs_joint" else INK)
        ax.plot([x_name, x1], [r0 + n_rows + 1.5, r0 + n_rows + 1.5], color=INK, lw=0.7, solid_capstyle="butt")
        # ---- b: upper = best other method, GS-single, MC-GS per scan; lower = paired gain of MC-GS over GS-single
        pt = fig.add_axes([pa, fy(r0 + 7.3), pw, fy(r0 - 0.1) - fy(r0 + 7.3)])
        pb = fig.add_axes([pa, fy(r0 + 11.5), pw, fy(r0 + 8.3) - fy(r0 + 11.5)])
        w = 0.25
        lim_t, lim_b = [np.inf, -np.inf], [0.0, 0.0]
        for i, (c, _) in enumerate(SCANS):
            for q, (m, col) in enumerate(((BO[(c, k)], GREY), ("gs_single", CYAN), ("gs_joint", RED))):
                xq = i + (q - 1) * w
                v = np.array([d[(c, m, k)][s] for s in subjects]) * fac
                mu, sd = v.mean(), v.std(ddof=1)
                pt.bar(xq, mu, w * 0.92, color=col, alpha=0.75, linewidth=0, zorder=2)
                pt.errorbar(xq, mu, yerr=sd, fmt="none", ecolor="k", elinewidth=0.5, capsize=1.2, capthick=0.5, zorder=3)
                pt.scatter(xq + np.linspace(-0.25, 0.25, n) * w, v, s=2.6, facecolor="white", edgecolor="k", linewidth=0.3,
                           zorder=4)
                lim_t = [min(lim_t[0], v.min(), mu - sd), max(lim_t[1], v.max(), mu + sd)]
            mu, sd, g = G[(c, k)]
            pb.bar(i, mu, 0.40, color=RED, alpha=0.75, linewidth=0, zorder=2)
            pb.errorbar(i, mu, yerr=sd, fmt="none", ecolor="k", elinewidth=0.5, capsize=1.4, capthick=0.5, zorder=3)
            pb.scatter(i + np.linspace(-0.10, 0.10, n), g, s=2.6, facecolor="white", edgecolor="k", linewidth=0.3, zorder=4)
            lim_b = [min(lim_b[0], g.min(), mu - sd), max(lim_b[1], g.max(), mu + sd)]
        pb.axhline(0, color="k", lw=0.5, zorder=1)
        for a2 in (pt, pb):
            a2.set_xlim(-0.6, len(SCANS) - 0.4)
            a2.set_xticks(range(len(SCANS)))
            a2.tick_params(axis="both", labelsize=5, width=0.5, length=2, pad=1.5)
            for sp in ("top", "right"):
                a2.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                a2.spines[sp].set_linewidth(0.5)
        pt.set_xticklabels([])
        pb.set_xticklabels([s for _, s in SCANS], fontsize=5.5)
        pad = 0.08 * (lim_t[1] - lim_t[0])
        pt.set_ylim(0.0 if k == "head_nmse" else max(0.0, lim_t[0] - pad), lim_t[1] + pad)
        pad = 0.10 * (lim_b[1] - lim_b[0])
        pb.set_ylim(lim_b[0] - (pad if lim_b[0] < 0 else 0.0), lim_b[1] + pad)
        pt.set_ylabel(head, fontsize=5.5, labelpad=1.5)
        pb.set_ylabel({"head_psnr": "Gain over\nGS-single (dB)", "head_ssim": "Gain over\nGS-single",
                       "head_nmse": "Reduction vs\nGS-single (% points)"}[k], fontsize=5.5, labelpad=1.5)
        fig.align_ylabels([pt, pb])
    h = [Patch(facecolor=GREY, alpha=0.75, linewidth=0, label="Best of the nine other methods"),
         Patch(facecolor=CYAN, alpha=0.75, linewidth=0, label="GS-single"),
         Patch(facecolor=RED, alpha=0.75, linewidth=0, label="MC-GS"),
         plt.Line2D([], [], color="none", marker="o", ms=2.4, mfc="white", mec="k", mew=0.35, label="One subject")]
    fig.legend(handles=h, loc="center", bbox_to_anchor=(pa + 0.5 * pw, fy(2 * pitch + 14.1)), ncol=2, fontsize=5.5,
               frameon=False, handlelength=1.4, handleheight=0.7, columnspacing=1.4, handletextpad=0.5, labelspacing=0.3,
               borderpad=0)
    fig.savefig(art / f"{STEM}.png", dpi=600)
    fig.savefig(art / f"{STEM}.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    return first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", required=True)
    ap.add_argument("--save", action="store_true", help="also copy everything to <OUT>/stats/ (never overwrites)")
    args = ap.parse_args()
    subjects = args.subjects.split(",")
    art = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
    art.mkdir(parents=True, exist_ok=True)
    d = load(subjects)
    worst = gate(d, subjects)
    print(f"gate: all means and s.d. equal stats_methods.json (largest difference {worst:.1e})")
    T = summarise(d)
    G = gains(d, subjects)
    BO = {(c, k): (max if high else min)(OTHER9, key=lambda m: T[(c, m, k)][0])
          for c, _ in SCANS for k, _, _, _, high in METRICS}
    first = draw(d, T, G, BO, subjects, art)
    n = len(subjects)
    with open(art / f"{STEM}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scan", "method", "metric", "unit_factor", "mean", "sd_sample", "n_subjects"])
        for c, cname in SCANS:
            for k, head, fac, *_ in METRICS:
                for m in ORDER:
                    mu, sd, nn = T[(c, m, k)]
                    w.writerow([cname, LABEL[m], head, fac, f"{mu:.6g}", f"{sd:.6g}", nn])
    with open(art / f"{STEM}_gain_vs_gs_single.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scan", "metric", "gain_mean", "gain_sd_sample", "n_subjects",
                    "gain_per_subject (" + " ".join(subjects) + ")", "best_of_nine_other_methods"])
        for c, cname in SCANS:
            for k, head, *_ in METRICS:
                mu, sd, g = G[(c, k)]
                w.writerow([cname, head, f"{mu:.6g}", f"{sd:.6g}", n, " ".join(f"{x:.6g}" for x in g), LABEL[BO[(c, k)]]])
    bo_txt = "; ".join(f"{cname} {head.split(' ')[0]}: {LABEL[BO[(c, k)]]}" for c, cname in SCANS for k, head, *_ in METRICS)
    (art / f"{STEM}_legend.txt").write_text(
        f"{STEM}: a, Head PSNR, SSIM and NMSE (per cent) of the 11 methods on the plain-scan / enhanced test set at nominal "
        f"AF12: mean ± s.d. over the {n} test subjects ({', '.join(subjects)}; sample standard deviation). Bold: best mean of "
        f"the column; MC-GS has the best mean in {first} of 6 columns. b, Upper plots: the same quantities for MC-GS, "
        f"GS-single and the method with the best mean among the nine other methods ({bo_txt}). Lower plots: paired gain of "
        f"MC-GS over GS-single (difference within each subject, positive = MC-GS better; for NMSE the reduction in percentage "
        f"points). Bar, mean; black bar, s.d. over the {n} subjects; white dot, one subject. The PSNR and SSIM axes of the "
        f"upper plots do not start at zero. The s.d. describes the spread between subjects; it is not an interval and no "
        f"test is attached (n = {n}, one seed, 42). MC-GS = the tuned final configuration; the record subject on which it "
        f"was tuned is not part of the test set.\n")
    print("best other:", bo_txt)
    print(f"subjects {n}; MC-GS best mean in {first} / 6 columns")
    for c, cname in SCANS:
        print(cname, " | ".join(f"gain {head.split(' ')[0]} {G[(c, k)][0]:.4f} ± {G[(c, k)][1]:.4f}" for k, head, *_ in METRICS))
    if args.save:
        dst = OUT / "stats"
        for p in sorted(art.glob(f"{STEM}*")):
            t = dst / p.name
            assert not t.exists(), f"{t} exists; nothing is overwritten"
            shutil.copy(p, t)
            assert hashlib.sha256(t.read_bytes()).hexdigest() == hashlib.sha256(p.read_bytes()).hexdigest(), p.name
            print("saved", t.name, hashlib.sha256(t.read_bytes()).hexdigest()[:16])
    print("TABLE_FIG_DONE")


if __name__ == "__main__":
    main()
