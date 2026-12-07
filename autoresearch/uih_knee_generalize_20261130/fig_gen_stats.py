#!/usr/bin/env python3
"""fig_gen_stats.py -- (CPU) UIH knee generalisation study, AF12: mean +- s.d. of head PSNR / SSIM / NMSE per method
over the held-out subjects, drawn like the statistics figure of the plain-scan / enhanced test-set study
(ce_prepost_testset_20261124/stats_fig.py: bar = mean, black bar = sample s.d., every subject a white dot, the MC-GS
column shaded, 183 mm, 600 dpi). Two bars per method: T1 (cyan) and T2 (red).

Source: <OUT>/gen/collect/gen_source.csv written by collect_gen.py (nothing is rescored here). A subject enters only
when all eleven methods have a score in both contrasts. S06, the subject on which the knee recipe was tuned, is not
part of the mean; its values are drawn as grey diamonds beside the bars.

  --edition knee    MC-GS and GS-single with the recipe frozen on S06 (default)
  --edition brain   MC-GS and GS-single with the brain recipe unchanged (nothing tuned on the knee)

Writes knee_gen_stats_<edition>.png / .pdf / .md / .json / _legend.txt to the artifact dir and, with checksums, to
<OUT>/gen/figures. No clock value is read or written.

  gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/fig_gen_stats.py --edition knee
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt     # noqa: E402

OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
# zero-filled (shown, not counted as a comparison method) and the non-GS comparison methods, grouped by family;
# the three of recon_extra.py are drawn only when collect_gen.py scored them (extra_selected.json present)
ALL_OTHERS = ["Zero-filled", "CG-SENSE", "CS-SENSE", "L1-wavelet SENSE", "Joint CS-SENSE", "Multi-contrast LLR", "SPIRiT",
              "PnP-BM4D", "ZS-SSDU", "3D-DIP", "3D-INR", "MC-INR"]
LABEL = {"Zero-filled": "ZF", "Joint CS-SENSE": "Joint SENSE", "SPIRiT": "L1-SPIRiT",   # names of the other figures
         "L1-wavelet SENSE": "L1-Wavelet", "Multi-contrast LLR": "MC-LLR"}
CONTRASTS = (("T1", "T1", "#4DBBD5"), ("T2", "T2", "#E64B35"))
METRICS = (("head_psnr", "PSNR (dB)", ".2f"), ("head_ssim", "SSIM", ".4f"), ("head_nmse", "NMSE", ".5f"))
DEV, HELD = "S06", ("S07", "S14", "S15")

ap = argparse.ArgumentParser()
ap.add_argument("--edition", choices=("knee", "brain"), default="knee")
ap.add_argument("--src", default=str(OUT / "gen/collect/gen_source.csv"))
a = ap.parse_args()
got = {}
with open(a.src) as f:
    for r in csv.DictReader(f):
        got[(r["subject"], r["contrast"], r["method"])] = {k: float(r[k]) for k, _, _ in METRICS}
NINE = [m for m in ALL_OTHERS if any(k[2] == m for k in got)]
ORDER = NINE + [f"GS-single ({a.edition})", f"MC-GS ({a.edition})"]
NAME = {m: LABEL.get(m, m) for m in NINE}
NAME.update({ORDER[-2]: "GS-single", ORDER[-1]: "MC-GS"})
N_CMP = len([m for m in NINE if m != "Zero-filled"]) + 1          # comparison methods: ZF not counted, GS-single counted
STEM = f"knee_gen_stats_{a.edition}" + ("" if len(ORDER) == 11 else f"_{len(ORDER)}methods")
used, skipped = [], {}
for s in HELD:
    miss = [f"{m}/{c}" for m in ORDER for c, _, _ in CONTRASTS if (s, c, m) not in got]
    if miss:
        skipped[s] = "missing " + ", ".join(miss)
    else:
        used.append(s)
n = len(used)
assert n >= 2, f"need at least two complete held-out subjects, have {used}; skipped {skipped}"
dev_ok = all((DEV, c, m) in got for m in ORDER for c, _, _ in CONTRASTS)
stat = {m: {c: {k: dict(mean=float(np.mean([got[s, c, m][k] for s in used])),
                        sd=float(np.std([got[s, c, m][k] for s in used], ddof=1)),
                        values=[got[s, c, m][k] for s in used],
                        development_subject=got[DEV, c, m][k] if dev_ok else None)
                for k, _, _ in METRICS} for c, _, _ in CONTRASTS} for m in ORDER}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 6, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"})
fig, axs = plt.subplots(3, 1, figsize=(183 / 25.4, 150 / 25.4), sharex=True)
x = np.arange(len(ORDER))
w = 0.38
for ax, (k, yl, _), tag in zip(axs, METRICS, "abc"):
    lo, hi = np.inf, -np.inf
    for j, (c, name, col) in enumerate(CONTRASTS):
        mu = np.array([stat[m][c][k]["mean"] for m in ORDER])
        sd = np.array([stat[m][c][k]["sd"] for m in ORDER])
        xs = x + (j - 0.5) * w
        ax.bar(xs, mu, w * 0.92, color=col, alpha=0.75, label=name, linewidth=0)
        ax.errorbar(xs, mu, yerr=sd, fmt="none", ecolor="k", elinewidth=0.6, capsize=1.6, capthick=0.6)
        for i, m in enumerate(ORDER):
            v = np.array(stat[m][c][k]["values"])
            ax.scatter(xs[i] + np.linspace(-0.09, 0.09, n), v, s=3.5, facecolor="white", edgecolor="k", linewidth=0.35, zorder=3)
            lo, hi = min(lo, v.min(), mu[i] - sd[i]), max(hi, v.max(), mu[i] + sd[i])
            if dev_ok:
                d = stat[m][c][k]["development_subject"]
                ax.scatter(xs[i] + 0.15, d, s=4.5, marker="D", facecolor="0.6", edgecolor="k", linewidth=0.3, zorder=3,
                           label="S06 (tuning subject, not in the mean)" if (i == 0 and j == 1) else None)
                lo, hi = min(lo, d), max(hi, d)
    pad = 0.08 * (hi - lo)
    ax.set_ylim(max(0.0, lo - pad) if k != "head_nmse" else 0.0, hi + pad)
    ax.set_ylabel(yl)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.text(-0.075, 1.02, tag, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    ax.axvspan(len(ORDER) - 1.5, len(ORDER) - 0.5, color="0.92", zorder=0, linewidth=0)
axs[0].legend(frameon=False, ncol=3, loc="upper left", fontsize=6)
axs[-1].set_xticks(x)
axs[-1].set_xticklabels([NAME[m] for m in ORDER], rotation=30, ha="right")
axs[-1].set_xlim(-0.6, len(ORDER) - 0.4)
fig.tight_layout(h_pad=0.6)

recipe = {"knee": "the recipe that was tuned on S06 and then frozen (brain recipe with the total-variation weight at 0 "
                  "and the edge-coupling weight at 0.0005; GS-single: total-variation weight 0.00875 for T1 and 0 for T2)",
          "brain": "the brain T1 + T2 recipe unchanged (nothing was tuned on the knee)"}[a.edition]
md = [f"## UIH knee, T1 + T2, AF12, tissue mask: mean ± s.d. over n = {n} held-out subjects ({', '.join(used)})", ""]
first = 0
for c, name, _ in CONTRASTS:
    md += [f"### {name}", "", "| method | PSNR (dB) | SSIM | NMSE |", "|---|---|---|---|"]
    best = {k: (min if k == "head_nmse" else max)(ORDER, key=lambda m: stat[m][c][k]["mean"]) for k, _, _ in METRICS}
    first += sum(best[k] == ORDER[-1] for k, _, _ in METRICS)
    for m in ORDER:
        cells = []
        for k, _, f in METRICS:
            t = f"{stat[m][c][k]['mean']:{f}} ± {stat[m][c][k]['sd']:{f}}"
            cells.append(f"**{t}**" if best[k] == m else t)
        md.append(f"| {NAME[m]} | " + " | ".join(cells) + " |")
    md.append("")
gain = {c: {k: [(got[s, c, ORDER[-1]][k] - got[s, c, ORDER[-2]][k]) for s in used] for k, _, _ in METRICS} for c, _, _ in CONTRASTS}
md.append("MC-GS minus GS-single per held-out subject (" + ", ".join(used) + "): " + "; ".join(
    f"{c} PSNR " + " / ".join(f"{v:+.3f}" for v in gain[c]["head_psnr"]) + " dB, SSIM " + " / ".join(f"{v:+.4f}" for v in gain[c]["head_ssim"])
    for c, _, _ in CONTRASTS) + ".")
md.append(f"MC-GS has the best mean in {first} of 6 columns. s.d. = sample standard deviation over subjects (n − 1). "
          f"MC-GS and GS-single: {recipe}. Comparison methods: {N_CMP} (zero-filled shown, not counted; GS-single counted). "
          f"Subjects left out: {skipped or 'none'}.")
text = "\n".join(md) + "\n"
NEW = [m for m in ("L1-wavelet SENSE", "Multi-contrast LLR", "PnP-BM4D") if m in NINE]
legend = (
    f"UIH 3D knee, T1 + T2, retrospective 12-fold undersampling: PSNR (a), SSIM (b) and NMSE (c) inside the tissue mask "
    f"over the whole volume for MC-GS, {N_CMP} comparison methods and zero-filled (ZF, shown for reference). Bars: mean over "
    f"the {n} held-out subjects ({', '.join(used)}); black bars: sample standard deviation; white dots: one subject each. "
    f"Cyan: T1; red: T2. The MC-GS column is shaded. "
    + ("Grey diamonds: S06, the subject on which the knee recipe was tuned; it is not part of the mean. " if dev_ok else "")
    + f"MC-GS and GS-single use {recipe}. CG-SENSE, CS-SENSE (total variation), Joint SENSE, L1-SPIRiT, ZS-SSDU, 3D-DIP, "
    f"3D-INR and MC-INR use the settings frozen on the brain T1 + FLAIR tuning subject (T2 takes the FLAIR values)"
    + (f"; {', '.join(NAME[m] for m in NEW)} use the settings chosen on S06 and then frozen" if NEW else "")
    + ". The non-Gaussian methods were not told which k-space lines are unacquired. All methods are scored by one function "
    "against the same reference; the T2 reference is the partial-Fourier zero-filled image. One seed.\n")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


names = [STEM + s for s in (".png", ".pdf", ".md", ".json", "_legend.txt")]
for d in (ART, OUT / "gen/figures"):
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / names[0], dpi=600)
    fig.savefig(d / names[1])
    (d / names[2]).write_text(text)
    json.dump(dict(edition=a.edition, subjects=used, skipped=skipped, n=n, stat=stat, gain_over_gs_single=gain),
              open(d / names[3], "w"), indent=1)
    (d / names[4]).write_text(legend)
sums = {nm: sha256(ART / nm) for nm in names if not nm.endswith((".png", ".pdf"))}
(ART / f"SHA256SUMS_{STEM}").write_text("".join(f"{sha256(ART / nm)}  {nm}\n" for nm in names))
print(text)
print("server copy text files identical:", all(sha256(OUT / "gen/figures" / nm) == v for nm, v in sums.items()))
