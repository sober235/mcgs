#!/usr/bin/env python3
"""stats_fig.py -- (CPU) statistics over the test subjects at AF12: mean +- SD of head PSNR / SSIM / NMSE per method.

Source: <subject>/tables/table_<subject>.json written by subject_table.py (nothing is rescored). A subject enters only
when all eleven methods have a result in both scans. SD = sample standard deviation over subjects (ddof 1); every
subject is also drawn as a dot. MC-GS = the tuned final config (the MC-GS row of the tables).
  gpu.py run --cpu -- @python autoresearch/ce_prepost_testset_20261124/stats_fig.py --subjects A,B,C
Writes stats_methods.png / .pdf (600 dpi, 183 mm), stats_methods.md and stats_methods.json to <OUT>/stats/ and to the
artifact dir. With --split it writes only one figure per scan instead (stats_methods_plain / stats_methods_enhanced,
same numbers and y-axes). No clock value is read or written.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_ce_prepost_testset_20261124")
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
ORDER = ["zf", "cgsense", "cssense_o200", "jcssense", "spirit", "zsssdu", "dip", "inr", "mcinr", "gs_single", "gs_joint"]
LABEL = {"zf": "ZF", "cgsense": "CG-SENSE", "cssense_o200": "CS-SENSE", "jcssense": "Joint SENSE", "spirit": "L1-SPIRiT",
         "zsssdu": "ZS-SSDU", "dip": "3D-DIP", "inr": "3D-INR", "mcinr": "MC-INR", "gs_single": "GS-single", "gs_joint": "MC-GS"}
SCANS = (("pre", "Plain scan", "#4DBBD5"), ("post", "Enhanced", "#E64B35"))
METRICS = (("head_psnr", "PSNR (dB)", ".2f"), ("head_ssim", "SSIM", ".4f"), ("head_nmse", "NMSE", ".5f"))

ap = argparse.ArgumentParser()
ap.add_argument("--subjects", required=True)
ap.add_argument("--split", action="store_true",
                help="only draw one figure per scan: stats_methods_plain.png / stats_methods_enhanced.png (+ pdf)")
a = ap.parse_args()

val, used, skipped = {}, [], {}
for s in a.subjects.split(","):
    p = OUT / "subjects" / s / "tables" / f"table_{s}.json"
    if not p.exists():
        skipped[s] = "no table"
        continue
    rows = json.load(open(p))["rows"]
    got = {(r["method"], r["contrast"]): r for r in rows}
    miss = [f"{m}/{c}" for m in ORDER for c, _, _ in SCANS if (m, c) not in got]
    if miss:
        skipped[s] = "missing " + ", ".join(miss)
        continue
    used.append(s)
    for (m, c), r in got.items():
        if m in ORDER:
            for k, _, _ in METRICS:
                val.setdefault((m, c, k), []).append(float(r[k]))
n = len(used)
assert n >= 2, f"need at least two complete subjects, have {used}; skipped {skipped}"

stat = {m: {c: {k: dict(mean=float(np.mean(val[m, c, k])), sd=float(np.std(val[m, c, k], ddof=1)), values=val[m, c, k])
                for k, _, _ in METRICS} for c, _, _ in SCANS} for m in ORDER}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "pdf.fonttype": 42})


def limits():
    """y-range of each metric over BOTH scans (dots and mean +- SD), so that the one-scan figures share the axes."""
    out = {}
    for k, _, _ in METRICS:
        lo, hi = np.inf, -np.inf
        for c, _, _ in SCANS:
            for m in ORDER:
                v, mu, sd = np.array(stat[m][c][k]["values"]), stat[m][c][k]["mean"], stat[m][c][k]["sd"]
                lo, hi = min(lo, v.min(), mu - sd), max(hi, v.max(), mu + sd)
        pad = 0.08 * (hi - lo)
        out[k] = (max(0.0, lo - pad) if k != "head_nmse" else 0.0, hi + pad)
    return out


def draw(scans, lims):
    one = len(scans) == 1
    fig, axs = plt.subplots(3, 1, figsize=(183 / 25.4, (130 if one else 150) / 25.4), sharex=True)
    x = np.arange(len(ORDER))
    w, jit = (0.6, 0.14) if one else (0.38, 0.09)
    for ax, (k, yl, _), tag in zip(axs, METRICS, "abc"):
        for j, (c, name, col) in enumerate(scans):
            mu = np.array([stat[m][c][k]["mean"] for m in ORDER])
            sd = np.array([stat[m][c][k]["sd"] for m in ORDER])
            xs = x + (j - (len(scans) - 1) / 2) * w
            lab = f"{name} (mean ± s.d., n = {n} subjects)" if one else name
            ax.bar(xs, mu, w * 0.92, color=col, alpha=0.75, label=lab, linewidth=0)
            ax.errorbar(xs, mu, yerr=sd, fmt="none", ecolor="k", elinewidth=0.6, capsize=1.6, capthick=0.6)
            for i, m in enumerate(ORDER):
                v = np.array(stat[m][c][k]["values"])
                ax.scatter(xs[i] + np.linspace(-jit, jit, n), v, s=3.5, facecolor="white", edgecolor="k", linewidth=0.35,
                           zorder=3)
        ax.set_ylim(*lims[k])
        ax.set_ylabel(yl)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.text(-0.075, 1.02, tag, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
        ax.axvspan(len(ORDER) - 1.5, len(ORDER) - 0.5, color="0.92", zorder=0, linewidth=0)
    axs[0].legend(frameon=False, ncol=2, loc="upper left", fontsize=6)
    axs[-1].set_xticks(x)
    axs[-1].set_xticklabels([LABEL[m] for m in ORDER], rotation=30, ha="right")
    axs[-1].set_xlim(-0.6, len(ORDER) - 0.4)
    fig.tight_layout(h_pad=0.6)
    return fig


if a.split:
    # one figure per scan, same numbers, same y-axes as the two-scan figure; the two-scan figure, table and json are
    # left untouched; the PDF gets no creation date
    lims = limits()
    for c, name, col in SCANS:
        f = draw([(c, name, col)], lims)
        stem = f"stats_methods_{name.split()[0].lower()}"
        for d in (OUT / "stats", ART):
            d.mkdir(parents=True, exist_ok=True)
            f.savefig(d / f"{stem}.png", dpi=600)
            f.savefig(d / f"{stem}.pdf", metadata={"CreationDate": None})
        print("wrote", stem)
    raise SystemExit(0)
fig = draw(SCANS, limits())

md = [f"## AF12 test subjects, head region: mean ± SD over n = {n} subjects ({', '.join(used)})", ""]
for c, name, _ in SCANS:
    md += [f"### {name}", "", "| method | PSNR (dB) | SSIM | NMSE |", "|---|---|---|---|"]
    best = {k: (min if k == "head_nmse" else max)(ORDER, key=lambda m: stat[m][c][k]["mean"]) for k, _, _ in METRICS}
    for m in ORDER:
        cells = []
        for k, _, f in METRICS:
            t = f"{stat[m][c][k]['mean']:{f}} ± {stat[m][c][k]['sd']:{f}}"
            cells.append(f"**{t}**" if best[k] == m else t)
        md.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
    md.append("")
md.append(f"SD = sample standard deviation over subjects (ddof 1). Subjects left out: {skipped or 'none'}.")
text = "\n".join(md) + "\n"
for d in (OUT / "stats", ART):
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / "stats_methods.png", dpi=600)
    fig.savefig(d / "stats_methods.pdf")
    (d / "stats_methods.md").write_text(text)
    json.dump(dict(subjects=used, skipped=skipped, n=n, stat=stat), open(d / "stats_methods.json", "w"), indent=1)
print(text)
