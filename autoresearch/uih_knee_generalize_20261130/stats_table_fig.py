#!/usr/bin/env python3
"""stats_table_fig.py -- (CPU) UIH knee generalisation study, AF12: table figure of head PSNR, SSIM and NMSE as
mean +- s.d. over the held-out subjects, with bar plots beside each block.

Aligned with the acceleration-factor study (user, 2026-12-02: identify the comparison methods of the different
acceleration factors and align with them here; draw the figures of those nine comparison methods first):
  * methods and names = ../t1flair_af_testset_20261121/stats_table_fig.py: ZF, CG-SENSE, CS-SENSE, Joint SENSE,
    L1-SPIRiT, ZS-SSDU, 3D-DIP, 3D-INR, MC-INR, GS-single, MC-GS (ZF shown, not counted; nine comparison methods).
    The three further methods of recon_extra.py are left out here;
  * layout = that figure as adapted for two contrasts in ../ce_prepost_testset_20261124/stats_table_fig.py:
    a = one table block per metric, 11 methods x (T1 | T2), best mean of each column in bold, MC-GS row tinted;
    b = beside each block, upper plot: MC-GS, GS-single and the best of the nine other methods (bar = mean,
    black bar = s.d., white dot = one subject), lower plot: the paired gain of MC-GS over GS-single.
    NPG grey / cyan / red, Arial, 183 mm, 600 dpi.

Source: <OUT>/gen/collect/gen_source.csv (collect_gen.py); nothing is rescored. Gate: every mean and s.d. equals the
stage-nine statistics figure <OUT>/gen/figures/knee_gen_stats_<edition>.json within 1e-9. S06, the subject on which the
knee recipe and the three further methods were tuned, is not part of the mean (as the tuning subject jiangyizhou in
the acceleration-factor study).

    gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/stats_table_fig.py --edition knee

--edition knee2 (knee tuning loop 2, frozen 2026-12-04): MC-GS = knee recipe + T1-guided directional TV on T2 (weight
0.01, weight floor 0); GS-single as for the knee recipe. Its gate is the frozen check of that loop
(../uih_knee_tune2_20261202/frozen/frozen_check.json, scored in a separate job with the same function): every value of
MC-GS and of the nine other methods per subject must agree within 1e-9, and GS-single (knee2) must equal GS-single
(knee). The legend then also names every subject cell (subject x contrast x metric) in which MC-GS is not first.

--edition knee3 (loop 2, part 2, frozen 2026-12-04): knee2 + T2-guided directional TV on T1 (weight 0.01, floor 0), patched
trainer copy trainer_k2t1. Gate: ../uih_knee_tune2_20261202/frozen/frozen_check_k2t1fz_frozen.json, as for knee2.

--edition knee4 (loop 2, part 3, frozen 2026-12-05): knee3 with the weight floor of the T1-guided directional TV on T2 at
-0.8 (edge-promoting). Gate: ../uih_knee_tune2_20261202/frozen/frozen_check_k2s1fz_frozen.json, as for knee2.

Writes <stem>.png (600 dpi) / .pdf (no creation date) / .csv / _gain_vs_gs_single.csv / _legend.txt and SHA256SUMS_<stem>
to the artifact dir and to <OUT>/gen/figures (never overwrites; checksums verified). No clock value is read or written.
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

OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
FROZEN = Path(__file__).resolve().parent.parent / "uih_knee_tune2_20261202/frozen/frozen_check.json"
FROZEN3 = FROZEN.with_name("frozen_check_k2t1fz_frozen.json")      # knee3: frozen check 2 of loop 2 (part 2)
FROZEN4 = FROZEN.with_name("frozen_check_k2s1fz_frozen.json")      # knee4: frozen check 3 of loop 2 (part 3)
HELD = ["S07", "S14", "S15"]
OTHER9 = ["Zero-filled", "CG-SENSE", "CS-SENSE", "Joint CS-SENSE", "SPIRiT", "ZS-SSDU", "3D-DIP", "3D-INR", "MC-INR"]
LABEL = {"Zero-filled": "ZF", "Joint CS-SENSE": "Joint SENSE", "SPIRiT": "L1-SPIRiT"}   # names of the AF study
CONTRASTS = [("T1", "T1"), ("T2", "T2")]
# key, heading, factor, number format, higher is better
METRICS = [("head_psnr", "PSNR (dB)", 1.0, "{:.2f}", True),
           ("head_ssim", "SSIM", 1.0, "{:.3f}", True),
           ("head_nmse", "NMSE (%)", 100.0, "{:.2f}", False)]
INK, RED, CYAN, GREY = "#222222", "#E64B35", "#4DBBD5", "#b3b3b3"   # as in the acceleration-factor figure
MM = 1 / 25.4


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(src, order):
    d = {}
    with open(src) as f:
        for r in csv.DictReader(f):
            if r["subject"] in HELD and r["method"] in order:
                for k, *_ in METRICS:
                    d.setdefault((r["contrast"], r["method"], k), {})[r["subject"]] = float(r[k])
    for m in order:
        for c, _ in CONTRASTS:
            for k, *_ in METRICS:
                miss = [s for s in HELD if s not in d.get((c, m, k), {})]
                assert not miss, f"no score {m}/{c}/{k} for {miss}"
    return d


def summarise(d):
    T = {}
    for (c, m, k), v in d.items():
        fac = next(x[2] for x in METRICS if x[0] == k)
        a = np.array([v[s] for s in HELD]) * fac
        T[(c, m, k)] = (float(a.mean()), float(a.std(ddof=1)), a.size)
    return T


def gains(d, gs, mc):
    G = {}
    for c, _ in CONTRASTS:
        for k, _, fac, _, high in METRICS:
            a, b = d[(c, mc, k)], d[(c, gs, k)]
            g = np.array([(a[s] - b[s]) if high else (b[s] - a[s]) for s in HELD]) * fac
            G[(c, k)] = (float(g.mean()), float(g.std(ddof=1)), g)
    return G


def gate(d, order, ref_json):
    """the means and s.d. of the stage-nine statistics figure must be reproduced exactly (same source, no rescoring)"""
    ref = json.load(open(ref_json))
    assert ref["subjects"] == HELD, (ref["subjects"], HELD)
    worst = 0.0
    for m in order:
        for c, _ in CONTRASTS:
            for k, *_ in METRICS:
                v = np.array([d[(c, m, k)][s] for s in HELD])
                r = ref["stat"][m][c][k]
                worst = max(worst, abs(v.mean() - r["mean"]), abs(v.std(ddof=1) - r["sd"]))
    assert worst < 1e-9, f"differs from {ref_json.name} by {worst}"
    return worst


def gate_frozen(d, order, src, fz_json):
    """knee2: per-subject values against the frozen check of tuning loop 2 (separate job, same scoring function)"""
    fz = json.load(open(fz_json))["held_out"]
    ref_gs = load(src, ["GS-single (knee)"])
    worst = 0.0
    for m in order:
        for c, _ in CONTRASTS:
            for k, *_ in METRICS:
                for s in HELD:
                    if m == order[-1]:
                        r = fz[s][c]["MC-GS (frozen)"][k]
                    elif m == order[-2]:
                        r = ref_gs[(c, "GS-single (knee)", k)][s]
                    else:
                        r = fz[s][c][m][k]
                    worst = max(worst, abs(d[(c, m, k)][s] - r))
    assert worst < 1e-9, f"differs from {fz_json.name} by {worst}"
    return worst


def lost_cells(d, order):
    """subject cells (subject x contrast x metric) in which MC-GS is not better than every comparison method"""
    mc, rivals = order[-1], [m for m in order[:-1] if m != "Zero-filled"]
    out, n = [], 0
    for s in HELD:
        for c, cname in CONTRASTS:
            for k, head, _, _, high in METRICS:
                n += 1
                v = d[(c, mc, k)][s]
                beat = [m for m in rivals if not ((v > d[(c, m, k)][s]) if high else (v < d[(c, m, k)][s]))]
                if beat:
                    out.append((s, cname, head.split(" ")[0], beat))
    return out, n


def draw(d, T, G, BO, order, name, stem, art):
    n, mc, gs = len(HELD), order[-1], order[-2]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 5.5,
                         "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.edgecolor": INK, "figure.facecolor": "white", "savefig.facecolor": "white"})
    n_rows, pitch = len(order), 14.2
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
        ax.text(0.5 * (xa + xb), r0, f"AF12, mean ± s.d. over {n} held-out subjects", ha="center", va="center",
                fontsize=6, fontweight="bold")
        ax.plot([xa, xb], [r0 + 0.5, r0 + 0.5], color=INK, lw=0.4, solid_capstyle="butt")
        for j, (c, cname) in enumerate(CONTRASTS):
            xc = x0 + (j + 0.5) * colw
            ax.text(xc, r0 + 1.0, cname, ha="center", va="center", fontsize=6)
            means = np.array([T[(c, m, k)][0] for m in order])
            best = int(np.argmax(means) if high else np.argmin(means))
            first += int(order[best] == mc)
            for r, m in enumerate(order):
                mu, sd, _ = T[(c, m, k)]
                fw = "bold" if r == best else "normal"
                yr, xm, dd = r0 + 2.0 + r, xc + 0.0025, 0.0055             # mean | ± | s.d. set as three pieces
                ax.text(xm - dd, yr, fmt.format(mu), ha="right", va="center", fontsize=6, fontweight=fw)
                ax.text(xm, yr, "±", ha="center", va="center", fontsize=6, fontweight=fw)
                ax.text(xm + dd, yr, fmt.format(sd), ha="left", va="center", fontsize=6, fontweight=fw)
        ax.plot([x_name, x1], [r0 + 1.5, r0 + 1.5], color=INK, lw=0.4, solid_capstyle="butt")
        for r, m in enumerate(order):
            y = r0 + 2.0 + r
            if m == mc:
                ax.fill_between([x_name, x1], y - 0.5, y + 0.5, color=RED, alpha=0.10, linewidth=0)
            elif r % 2 == 1:
                ax.fill_between([x_name, x1], y - 0.5, y + 0.5, color="#f3f3f3", linewidth=0)
            ax.text(x_name + 0.002, y, name[m], ha="left", va="center", fontsize=6,
                    fontweight="bold" if m == mc else "normal", color=RED if m == mc else INK)
        ax.plot([x_name, x1], [r0 + n_rows + 1.5, r0 + n_rows + 1.5], color=INK, lw=0.7, solid_capstyle="butt")
        # ---- b: upper = best other method, GS-single, MC-GS per contrast; lower = paired gain of MC-GS over GS-single
        pt = fig.add_axes([pa, fy(r0 + 7.3), pw, fy(r0 - 0.1) - fy(r0 + 7.3)])
        pb = fig.add_axes([pa, fy(r0 + 11.5), pw, fy(r0 + 8.3) - fy(r0 + 11.5)])
        w = 0.25
        lim_t, lim_b = [np.inf, -np.inf], [0.0, 0.0]
        for i, (c, _) in enumerate(CONTRASTS):
            for q, (m, col) in enumerate(((BO[(c, k)], GREY), (gs, CYAN), (mc, RED))):
                xq = i + (q - 1) * w
                v = np.array([d[(c, m, k)][s] for s in HELD]) * fac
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
            a2.set_xlim(-0.6, len(CONTRASTS) - 0.4)
            a2.set_xticks(range(len(CONTRASTS)))
            a2.tick_params(axis="both", labelsize=5, width=0.5, length=2, pad=1.5)
            for sp in ("top", "right"):
                a2.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                a2.spines[sp].set_linewidth(0.5)
        pt.set_xticklabels([])
        pb.set_xticklabels([s for _, s in CONTRASTS], fontsize=5.5)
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
    fig.savefig(art / f"{stem}.png", dpi=600)
    fig.savefig(art / f"{stem}.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    return first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edition", choices=("knee", "brain", "knee2", "knee3", "knee4"), default="knee")
    ap.add_argument("--src", default=str(OUT / "gen/collect/gen_source.csv"))
    args = ap.parse_args()
    ed = args.edition
    gs, mc = f"GS-single ({ed})", f"MC-GS ({ed})"
    order = OTHER9 + [gs, mc]
    name = {m: LABEL.get(m, m) for m in OTHER9}
    name.update({gs: "GS-single", mc: "MC-GS"})
    stem = f"knee_gen_stats_table_mean_sd_{ed}_afaligned"
    art = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
    art.mkdir(parents=True, exist_ok=True)
    d = load(args.src, order)
    if ed in ("knee2", "knee3", "knee4"):
        fz = {"knee2": FROZEN, "knee3": FROZEN3, "knee4": FROZEN4}[ed]
        worst = gate_frozen(d, order, args.src, fz)
        print(f"gate: every per-subject value equals {fz.name} / GS-single (knee) (largest difference {worst:.1e})")
    else:
        worst = gate(d, order, OUT / f"gen/figures/knee_gen_stats_{ed}.json")
        print(f"gate: all means and s.d. equal knee_gen_stats_{ed}.json (largest difference {worst:.1e})")
    T = summarise(d)
    G = gains(d, gs, mc)
    BO = {(c, k): (max if high else min)(OTHER9, key=lambda m: T[(c, m, k)][0])
          for c, _ in CONTRASTS for k, _, _, _, high in METRICS}
    first = draw(d, T, G, BO, order, name, stem, art)
    n = len(HELD)
    with open(art / f"{stem}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["contrast", "method", "metric", "unit_factor", "mean", "sd_sample", "n_subjects"])
        for c, cname in CONTRASTS:
            for k, head, fac, *_ in METRICS:
                for m in order:
                    mu, sd, nn = T[(c, m, k)]
                    w.writerow([cname, name[m], head, fac, f"{mu:.6g}", f"{sd:.6g}", nn])
    with open(art / f"{stem}_gain_vs_gs_single.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["contrast", "metric", "gain_mean", "gain_sd_sample", "n_subjects",
                    "gain_per_subject (" + " ".join(HELD) + ")", "best_of_nine_other_methods"])
        for c, cname in CONTRASTS:
            for k, head, *_ in METRICS:
                mu, sd, g = G[(c, k)]
                w.writerow([cname, head, f"{mu:.6g}", f"{sd:.6g}", n, " ".join(f"{x:.6g}" for x in g), name[BO[(c, k)]]])
    bo_txt = "; ".join(f"{cname} {head.split(' ')[0]}: {name[BO[(c, k)]]}" for c, cname in CONTRASTS
                       for k, head, *_ in METRICS)
    recipe = {"knee": "MC-GS and GS-single use the recipe that was tuned on subject S06 and then frozen",
              "brain": "MC-GS and GS-single use the brain T1 + T2 recipe unchanged; nothing was tuned on the knee",
              "knee2": "MC-GS uses the knee recipe tuned further on subject S06 and then frozen (total-variation weight 0, "
                       "edge-coupling weight 0.0005, T1-guided directional total variation on T2 with weight 0.01 and "
                       "weight floor 0); GS-single uses its best settings on S06 (total-variation weight 0.00875 for T1 "
                       "and 0 for T2)",
              "knee3": "MC-GS uses the knee recipe tuned further on subject S06 and then frozen (total-variation weight 0, "
                       "edge-coupling weight 0.0005, directional total variation in both directions, T1-guided on T2 and "
                       "T2-guided on T1, each with weight 0.01 and weight floor 0); GS-single uses its best settings on S06 "
                       "(total-variation weight 0.00875 for T1 and 0 for T2)",
              "knee4": "MC-GS uses the knee recipe tuned further on subject S06 and then frozen (total-variation weight 0, "
                       "edge-coupling weight 0.0005, directional total variation in both directions with weight 0.01 each: "
                       "T2-guided on T1 with weight floor 0, and T1-guided on T2 with weight floor -0.8, which rewards a T2 edge at "
                       "a strong T1 edge); GS-single uses its best settings on S06 (total-variation weight 0.00875 for T1 and 0 "
                       "for T2). The held-out subjects were scored once for each of three successive frozen recipes of this "
                       "tuning loop; every setting was chosen on S06"}[ed]
    lost, ncell = lost_cells(d, order)
    cells_txt = ""
    if ed in ("knee2", "knee3", "knee4"):
        cells_txt = (f" Per subject, MC-GS is better than all nine comparison methods in {ncell - len(lost)} of {ncell} "
                     f"cells (3 subjects x 2 contrasts x 3 metrics)"
                     + (f"; in the other {len(lost)} it is behind GS-single: "
                        + "; ".join(f"{s} {c} {k}" for s, c, k, _ in lost) if lost else "") + ".")
    (art / f"{stem}_legend.txt").write_text(
        f"{stem}: a, Head PSNR, SSIM and NMSE (per cent) of the 11 methods on the UIH 3D knee (T1 and T2) at AF12: "
        f"mean ± s.d. over the {n} held-out subjects ({', '.join(HELD)}; sample standard deviation). The methods and their "
        f"names are those of the acceleration-factor study: zero-filled (ZF, shown, not counted), nine comparison methods "
        f"(CG-SENSE, CS-SENSE, Joint SENSE, L1-SPIRiT, ZS-SSDU, 3D-DIP, 3D-INR, MC-INR, GS-single) and MC-GS. Bold: best "
        f"mean of the column; MC-GS has the best mean in {first} of 6 columns. b, Upper plots: the same quantities for "
        f"MC-GS, GS-single and the method with the best mean among the nine other methods ({bo_txt}). Lower plots: paired "
        f"gain of MC-GS over GS-single (difference within each subject, positive = MC-GS better; for NMSE the reduction in "
        f"percentage points). Bar, mean; black bar, s.d. over the {n} subjects; white dot, one subject. The PSNR and SSIM "
        f"axes of the upper plots do not start at zero. The s.d. describes the spread between subjects; it is not an "
        f"interval and no test is attached (n = {n}, one seed). {recipe}. S06, the subject on which the knee recipe was "
        f"tuned, is not part of the mean. The T2 reference is the partial-Fourier zero-filled image.{cells_txt}\n")
    print("best other:", bo_txt)
    print(f"subjects {n}; MC-GS best mean in {first} / 6 columns")
    print(f"subject cells MC-GS first: {ncell - len(lost)} / {ncell}; lost: " +
          "; ".join(f"{s} {c} {k} behind {', '.join(b)}" for s, c, k, b in lost))
    for c, cname in CONTRASTS:
        print(cname, " | ".join(f"gain {head.split(' ')[0]} {G[(c, k)][0]:.4f} ± {G[(c, k)][1]:.4f}"
                                for k, head, *_ in METRICS))
    names = sorted(p.name for p in art.glob(f"{stem}*"))
    sums = {nm: sha256(art / nm) for nm in names}
    (art / f"SHA256SUMS_{stem}").write_text("".join(f"{sums[nm]}  {nm}\n" for nm in names))
    dst = OUT / "gen/figures"
    for nm in names + [f"SHA256SUMS_{stem}"]:
        t = dst / nm
        assert not t.exists(), f"{t} exists; nothing is overwritten"
        shutil.copy(art / nm, t)
    ok = all(sha256(dst / nm) == sums[nm] for nm in names)
    print("server copy:", dst, "verified" if ok else "CHECKSUM MISMATCH")
    print("TABLE_FIG_DONE")


if __name__ == "__main__":
    main()
