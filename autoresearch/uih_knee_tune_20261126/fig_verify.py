#!/usr/bin/env python3
"""fig_verify.py -- UIH knee T1 + T2, AF12: MC-GS minus GS-single on the tuning subject and three other subjects (CPU).

Reads trainer score files only (the tuning and verification runs saved no volumes). MC-GS = brain recipe +
--lambda_geo 0 --lambda_edge 0.0005, frozen on S06. GS-single was run at lambda_geo 0 and 0.00875 on every subject.
Bars: GS-single at the setting that was best on S06 (T1 0.00875, T2 0), i.e. both models frozen on S06.
Open circles: the GS-single setting with the higher PSNR on that subject (picked with the reference, which favours
GS-single). PSNR / SSIM inside the tissue mask over the whole volume, seed 42, one run per cell.

    gpu.py run --cpu -- @python autoresearch/uih_knee_tune_20261126/fig_verify.py
"""
import hashlib
import json
import os
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
RES = OUT / "trainer/results_arc"
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
STEM = "knee_t1t2_af12_verify_joint_minus_single"
SUBJ = [(6, "r5_edge0005", "s1"), (7, "x1_keep", "x1s"), (14, "x1_keep", "x1s"), (15, "x1_keep", "x1s")]   # S06 = tuning subject
FROZEN = {"T1": "geo00875", "T2": "geo0"}                  # GS-single setting with the higher PSNR on S06
AHEAD, BEHIND = "#3C5488", "#E64B35"
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
                     "font.size": 6, "axes.linewidth": 0.4, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def score(exp, blk):
    s = json.load(open(RES / f"{exp}_score.json"))[blk]
    return {"psnr": float(s["head_psnr"]), "ssim": float(s["head_ssim"])}


def main():
    T = {}
    for si, jt, st in SUBJ:
        name = "S%02d" % si
        T[name] = {}
        for c, blk in (("T1", "plain"), ("T2", "contrast")):
            j = score(f"knee_s{si:02d}_{jt}_full", blk)
            s = {g: score(f"knee_s{si:02d}_{st}_{g}_single_{c}", "plain") for g in ("geo0", "geo00875")}
            best = max(s, key=lambda g: s[g]["psnr"])
            T[name][c] = dict(joint=j, single=s, best_single=best,
                              d_frozen={m: j[m] - s[FROZEN[c]][m] for m in ("psnr", "ssim")},
                              d_best={m: j[m] - s[best][m] for m in ("psnr", "ssim")})
    names = list(T)
    W, H = 120 / 25.4, 84 / 25.4
    fig, axs = plt.subplots(2, 2, figsize=(W, H), sharex=True)
    for ri, (m, lab, fmt) in enumerate((("psnr", "PSNR difference (dB)", "%+.3f"), ("ssim", "SSIM difference", "%+.4f"))):
        lim = 1.45 * max(abs(T[n][c][k][m]) for n in names for c in ("T1", "T2") for k in ("d_frozen", "d_best"))
        for ci, c in enumerate(("T1", "T2")):
            ax = axs[ri, ci]
            for xi, n in enumerate(names):
                d, b = T[n][c]["d_frozen"][m], T[n][c]["d_best"][m]
                ax.bar(xi, d, width=0.62, color=AHEAD if d >= 0 else BEHIND, lw=0.4, ec="black" if xi == 0 else "none",
                       hatch="////" if xi == 0 else None, alpha=0.55 if xi == 0 else 1.0)
                ax.plot(xi, b, "o", ms=3.2, mfc="white", mec="black", mew=0.5, zorder=3)
                ax.text(xi, d + (0.06 if d >= 0 else -0.06) * lim, fmt % d, ha="center", va="bottom" if d >= 0 else "top",
                        fontsize=5)
            ax.axhline(0, color="black", lw=0.4)
            ax.set_ylim(-lim, lim)
            ax.set_xlim(-0.6, len(names) - 0.4)
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels([n + ("\n(tuning)" if i == 0 else "") for i, n in enumerate(names)])
            ax.tick_params(width=0.4, length=1.8, pad=1.5)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if ci == 0:
                ax.set_ylabel(lab, labelpad=2)
            ax.text(0.98, 0.97, c, transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
            ax.text(-0.20 if ci == 0 else -0.12, 1.04, "abcd"[2 * ri + ci], transform=ax.transAxes, fontsize=8,
                    fontweight="bold", ha="left", va="bottom")
    fig.subplots_adjust(left=0.115, right=0.99, top=0.93, bottom=0.10, wspace=0.20, hspace=0.20)
    fig.savefig(ART / f"{STEM}.png", dpi=600)
    fig.savefig(ART / f"{STEM}.pdf")
    plt.close(fig)
    legend = (
        "UIH 3D knee, T1 + T2, retrospective 12-fold undersampling: MC-GS (joint model) minus GS-single (each contrast "
        "trained alone), PSNR (a, b) and SSIM (c, d) inside the tissue mask over the whole volume, for T1 (a, c) and T2 "
        "(b, d). Positive (blue) = MC-GS ahead, negative (red) = MC-GS behind. S06 (hatched) is the subject on which "
        "both recipes were tuned; S07, S14 and S15 were not used for tuning. Bars: GS-single at the setting that was "
        "best on S06 (TV weight 0.00875 for T1, 0 for T2). Open circles: GS-single at whichever of its two settings "
        "gave the higher PSNR on that subject. One run per cell, seed 42; on S06 the same setting changed by about "
        "0.01 dB between two seeds. T2 of S07, S14 and S15 was shifted by a fraction of a voxel (linear phase in "
        "k-space) before training; the T2 reference is the partial-Fourier zero-filled image.\n")
    (ART / f"{STEM}_legend.txt").write_text(legend)
    json.dump({"frozen_single_setting": FROZEN, "subjects": T}, open(ART / f"{STEM}_params.json", "w"), indent=1)
    files = [STEM + s for s in (".png", ".pdf", "_legend.txt", "_params.json")]
    sums = {n: sha256(ART / n) for n in files}
    (ART / "SHA256SUMS_verify").write_text("".join(f"{sums[n]}  {n}\n" for n in files))
    dest, i = OUT / "figures_verify", 2
    while dest.exists():
        dest = OUT / f"figures_verify_r{i}"
        i += 1
    dest.mkdir()
    for n in files + ["SHA256SUMS_verify"]:
        shutil.copy2(ART / n, dest / n)
    print("server copy:", dest, "verified" if all(sha256(dest / n) == sums[n] for n in files) else "CHECKSUM MISMATCH")
    for n in names:
        print(n, {c: {k: {m: round(v, 4) for m, v in T[n][c][k].items()} for k in ("d_frozen", "d_best")} | {"best": T[n][c]["best_single"]}
                  for c in ("T1", "T2")})


if __name__ == "__main__":
    main()
