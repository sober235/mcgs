#!/usr/bin/env python3
"""stats_subset_adv.py -- one supplementary figure, MC-GS against GS-single in detail, from the SAME numbers as
stats_subset.py.

History. First written 2026-11-28 after the user asked whether the charts could be "more advanced". Reviewed the same day
against three tests set by the user: (1) the chart must carry a message, (2) it must be an established chart form,
(3) it must not be drawn wrongly. Result of that review:
  removed  the 11 x 11 matrix of mean differences (repeats fig1 and fig3; no published example of this exact form found)
  removed  the raincloud of the 20 (scan, AF) cells (a density over 20 dependent cells on a log axis of a dB difference,
           without a zero line; repeats fig3)
  removed  the shaded "confidence density" beside every interval (published estimation plots draw a bootstrap
           distribution, not a t density; with four persons it adds nothing to the interval)
  changed  dots and intervals from scans (n = 5) to persons (n = 4): two scans are one person (amendment a of
           stats_subset.py)
  removed  the per-slice density of the difference. It was first drawn against the GS-single PSNR (an artefact-prone form:
           Bland & Altman, Lancet 1986), then as a mean-difference plot; but it pools four AFs, and a higher AF means both a
           lower slice PSNR and a larger gain, so the picture cannot show whether the gain depends on slice quality. It had
           no message of its own; the per-slice result per scan and AF is fig4.

It calls gather() and analyse() of stats_subset.py; it adds no test, no p value and no bootstrap.

  fig5  a, b  MC-GS minus GS-single (head PSNR) at every AF and for the mean over the AFs: one dot per person, mean and
              95 % t interval over the persons
        c     see the exploratory block below

EXPLORATORY ADDITION (added 2026-11-28, AFTER the results of the pre-fixed plan had been seen; it is not part of that plan)
  Does the gain of MC-GS change with the acceleration factor? Per scan: least-squares slope of the gain over the four AFs,
  expressed as the fitted change from the lowest to the highest AF; a person's scans are averaged. Across persons: mean and
  95 % t interval. Reported as a description; the sign for every person is given, no p value is attached to a claim.

No line graph: no dot is connected to another one. Figure style as in stats_subset.py.

  gpu.py run --cpu -- @python autoresearch/t1flair_af_testset_20261121/stats_subset_adv.py --tag five \
      --scans vol1_huangyuwei vol2_jiangdian vol4_tangbing vol5_sunxinyi vol6_jiangdian_790 [--save_dir <server folder>]

Time rule: no server clock is read or printed; no generation date inside the figure files.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib                                # noqa: E402
matplotlib.use("Agg")
import matplotlib.colorbar                       # noqa: E402
import matplotlib.pyplot as plt                  # noqa: E402
import matplotlib.ticker                         # noqa: E402
import numpy as np                               # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap   # noqa: E402
from matplotlib.lines import Line2D              # noqa: E402
from matplotlib.patches import Rectangle         # noqa: E402
from scipy.stats import gaussian_kde, rankdata   # noqa: E402
from scipy.stats import t as tdist               # noqa: E402

import stats_subset as S                         # noqa: E402

for _k, _v in dict(matplotlib=matplotlib, plt=plt, np=np, BoundaryNorm=BoundaryNorm, ListedColormap=ListedColormap,
                   LinearSegmentedColormap=LinearSegmentedColormap, Line2D=Line2D, Rectangle=Rectangle, rankdata=rankdata,
                   gaussian_kde=gaussian_kde, tdist=tdist).items():
    setattr(S, _k, _v)                           # stats_subset imports these only when run as a script

AFS, SCANS, CS = S.AFS, S.SCANS, S.CS
CONTRASTS, METRICS, MNAME = S.CONTRASTS, S.METRICS, S.MNAME
INK, INK2, RED, BLUE, SCAN_COL, MM, SHORT, log = S.INK, S.INK2, S.RED, S.BLUE, S.SCAN_COL, S.MM, S.SHORT, S.log
PM = "head_psnr"


# ===================================================================== exploratory (see the docstring)
def af_trend(G, st, scans):
    x = np.array(AFS, float)
    xc = x - x.mean()
    pnames = list(st["persons"])
    out = {}
    for (c, m, o), d in G.items():                                             # d: (scan, AF)
        change = (d * xc).sum(axis=1) / (xc ** 2).sum() * (x[-1] - x[0])        # fitted change, lowest -> highest AF
        per = [float(np.mean([change[scans.index(s)] for s in st["persons"][p]])) for p in pnames]
        out[f"{c}|{m}|{o}"] = dict(persons=S.summary(per, pnames), scans=S.summary(change, scans))
    return out


# ===================================================================== figure
def est_panel(ax, groups, xpos, colours):
    """groups: (one value per person, summary over the persons). Dot = person; diamond and bar = mean and 95 % t interval."""
    ys = [0.0]
    for x, (vals, e) in zip(xpos, groups):
        vals = np.asarray(vals, float)
        assert e["n"] == vals.size and abs(float(vals.mean()) - e["mean"]) < 1e-12
        lo, hi = e["ci95"]
        ax.plot([x + 0.16, x + 0.16], [lo, hi], color=RED, lw=1.1, solid_capstyle="butt", zorder=3)
        ax.scatter([x + 0.16], [e["mean"]], s=14, marker="D", color=RED, linewidths=0, zorder=5)
        ax.scatter(x - 0.22 + 0.075 * np.arange(vals.size), vals, s=10, c=colours[:vals.size], edgecolors="white", linewidths=0.3, zorder=4)
        ys += [lo, hi, float(vals.min()), float(vals.max())]
    ax.axhline(0, color=INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
    pad = 0.07 * (max(ys) - min(ys))
    ax.set_ylim(min(ys) - pad, max(ys) + 2.0 * pad)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))


def fig_gs_single(st, GP, trend, scans, art, stem):
    pnames = list(st["persons"])
    pcol = [SCAN_COL[scans.index(st["persons"][p][0])] for p in pnames]
    plab = [f"person {i + 1} ({', '.join(SHORT(s) for s in st['persons'][p])})" for i, p in enumerate(pnames)]
    fig = plt.figure(figsize=(183 * MM, 64 * MM))
    xpos = list(range(len(AFS))) + [len(AFS) + 0.35]
    for j, c in enumerate(CONTRASTS):
        ax = fig.add_axes([0.072 + j * 0.39, 0.16, 0.325, 0.68])
        e = st["gain"][f"{c}|{PM}|GS-single"]
        d = GP[(c, PM, "GS-single")]                                            # (person, AF)
        groups = [(d[:, a], e["per_af_persons"][str(af)]) for a, af in enumerate(AFS)] + [(d.mean(axis=1), e["af_mean_persons"])]
        est_panel(ax, groups, xpos, pcol)
        ax.set_xlim(-0.6, xpos[-1] + 0.6)
        ax.set_xticks(xpos)
        ax.set_xticklabels([f"AF{af}" for af in AFS] + ["Mean of\nthe AFs"])
        if j == 0:
            ax.set_ylabel("PSNR gain of MC-GS\nover GS-single (dB)")
        ax.text(0.012, 0.985, c, transform=ax.transAxes, fontsize=6.5, fontweight="bold", ha="left", va="top")
        p = ax.get_position()
        fig.text(p.x0 - (0.066 if j == 0 else 0.040), p.y1 + 0.02, "ab"[j], fontsize=8, fontweight="bold", ha="left", va="bottom")
    ax = fig.add_axes([0.868, 0.16, 0.122, 0.68])
    groups = [(np.array([trend[f"{c}|{PM}|GS-single"]["persons"]["values"][p] for p in pnames]), trend[f"{c}|{PM}|GS-single"]["persons"])
              for c in CONTRASTS]
    est_panel(ax, groups, [0, 1], pcol)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(CONTRASTS)
    ax.set_ylabel(f"Fitted change of the gain,\nAF{AFS[0]} to AF{AFS[-1]} (dB)")
    ax.text(0.04, 0.985, "exploratory", transform=ax.transAxes, fontsize=5.6, fontstyle="italic", color=INK2, ha="left", va="top")
    p = ax.get_position()
    fig.text(p.x0 - 0.068, p.y1 + 0.02, "c", fontsize=8, fontweight="bold", ha="left", va="bottom")
    h = [Line2D([], [], marker="o", ls="", ms=3.8, mfc=pcol[i], mec="white", mew=0.3, label=plab[i]) for i in range(len(pnames))]
    h += [Line2D([], [], marker="D", ls="-", lw=1.1, color=RED, ms=3.2, label=f"mean and 95% interval (n = {len(pnames)} persons)")]
    fig.legend(handles=h, loc="upper center", ncol=len(h), bbox_to_anchor=(0.53, 0.998), fontsize=6, handletextpad=0.3, columnspacing=1.3)

    S.save(fig, art, stem)
    return plab


# ===================================================================== documents
def write_docs(st, trend, plab, art, stem):
    dis = S.disclosure(st)
    n, npers = len(st["scans"]), len(st["persons"])
    tr = {c: trend[f"{c}|{PM}|GS-single"]["persons"] for c in CONTRASTS}
    leg = [
        f"{stem}_fig5_gs_single: a, b, Head PSNR gain of MC-GS over GS-single at every AF and for the mean over the AFs, T1 (a) "
        f"and FLAIR (b). Dot: one person (the scans of one person averaged: {'; '.join(plab)}); red diamond and bar: mean and "
        f"95% interval over the persons (t distribution, n = {npers}). The vertical scales of a and b differ. c, Exploratory, "
        f"added after the results were seen: change of that gain from AF{AFS[0]} to AF{AFS[-1]} from a least-squares fit per "
        f"scan, per person (T1: {tr['T1']['mean']:+.3f} dB, 95% interval {tr['T1']['ci95'][0]:+.3f} to {tr['T1']['ci95'][1]:+.3f}, "
        f"positive in {tr['T1']['n_positive']} of {npers} persons; FLAIR: {tr['FLAIR']['mean']:+.3f} dB, "
        f"{tr['FLAIR']['ci95'][0]:+.3f} to {tr['FLAIR']['ci95'][1]:+.3f}, positive in {tr['FLAIR']['n_positive']} of {npers} "
        f"persons). "
        f"Dashed line: no difference. The exact two-sided Wilcoxon signed-rank p cannot be below {2 / 2 ** npers:.4g} with "
        f"{npers} persons, so no p value is shown. One seed. {dis}",
    ]
    (art / f"{stem}_legends.txt").write_text("\n\n".join(leg) + "\n", encoding="utf-8")
    out = dict(scans=st["scans"], persons=st["persons"], afs=list(AFS),
               af_trend_exploratory=dict(note="added 2026-11-28 after the results of the pre-fixed plan were seen; fitted change of "
                                              "the gain of MC-GS from the lowest to the highest AF, least squares per scan, a "
                                              "person's scans averaged",
                                         values=trend),
               disclosure=dis)
    (art / f"{stem}_stats.json").write_text(json.dumps(out, indent=1))
    L = ["# 五次扫描统计的补充图：MC-GS 对 GS-single 的细看", "",
         "> 由 `autoresearch/t1flair_af_testset_20261121/stats_subset_adv.py` 生成；数字来自 `stats_subset.py` 的同一次计算，"
         "没有增加检验、p 值或自助法。2026-11-28 按三条标准审查过（有意义、是已有的规范图型、没有画错），去掉和改动的内容写在脚本开头。", "",
         f"**范围：** {dis}", "",
         "## 图", "",
         "`_fig5_gs_single`：a、b 为各加速倍数下 MC-GS 减 GS-single 的 PSNR 增益（每个人一个点，平均值和按人算的 95% 区间）；"
         "c 为探索性补充。逐层面的结果见 `_fig4_slices`。", "",
         "## 探索性补充（2026-11-28 加，看到结果之后才加，不属于事先定的方案）", "",
         f"MC-GS 的增益是否随加速倍数变化：每次扫描对四个加速倍数做最小二乘拟合，取 AF{AFS[0]} 到 AF{AFS[-1]} 的拟合变化量，同一个人的扫描取平均。", "",
         f"| 对比度 | 对照 | 指标 | 平均变化（按人） | 95% 区间（t，n = {npers} 人） | 为正的人 | 为正的扫描 |", "|---|---|---|---|---|---|---|"]
    unit = {"head_psnr": ("dB", 3), "head_ssim": ("", 4), "head_nmse": ("个百分点", 2)}
    for c in CONTRASTS:
        for m in METRICS:
            e = trend[f"{c}|{m}|GS-single"]
            u, nd = unit[m]
            L.append(f"| {c} | GS-single | {MNAME[m]} | {e['persons']['mean']:+.{nd}f} {u} | {e['persons']['ci95'][0]:+.{nd}f} 到 "
                     f"{e['persons']['ci95'][1]:+.{nd}f} | {e['persons']['n_positive']} / {e['persons']['n']} | "
                     f"{e['scans']['n_positive']} / {e['scans']['n']} |")
    L += ["", "这是描述，不作为结论的依据：只有 4 个人，而且这个问题是看到图之后才提出的。其余 9 个对照的同一数值在 "
          f"`{stem}_stats.json` 的 `af_trend_exploratory` 里。", ""]
    (art / f"{stem}.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scans", nargs="+", choices=list(SCANS), default=list(SCANS))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--save_dir", default="", help="server folder for a checksum-verified copy of everything written")
    args = ap.parse_args()
    scans = [s for s in SCANS if s in args.scans]
    tag = args.tag or ("all" if len(scans) == len(SCANS) else f"n{len(scans)}")
    stem = f"subset_{tag}_adv"
    art = Path(os.environ.get("MCGS_ARTIFACT_DIR", "subset_out")).resolve()
    art.mkdir(parents=True, exist_ok=True)
    cells, ref = S.gather()
    st, V, R, G, GP, viol = S.analyse(cells, scans)
    want = sum(ref[f"{s}|{af}|{c}"]["first"][m] for s in scans for af in AFS for c in CONTRASTS for m in METRICS)
    assert st["first_total"][0] == want, (st["first_total"], want)
    trend = af_trend(G, st, scans)
    S.style()
    plab = fig_gs_single(st, GP, trend, scans, art, f"{stem}_fig5_gs_single")
    write_docs(st, trend, plab, art, stem)
    for f in art.glob(f"{stem}*"):
        if f.suffix in (".pdf", ".png"):
            b = f.read_bytes()
            for pat in (b"CreationDate", b"ModDate", b"tIME", b"date:create", b"date:modify"):
                assert pat not in b, (f.name, pat)
    if args.save_dir:
        dst = Path(args.save_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(art.glob(f"{stem}*")):
            t = dst / f.name
            assert not t.exists(), f"{t} exists; choose another --save_dir (nothing is overwritten)"
            shutil.copyfile(f, t)
            assert S.sha256(f) == S.sha256(t), f.name
        (dst / f"{stem}_sha256.txt").write_text("".join(f"{S.sha256(f)}  {f.name}\n" for f in sorted(art.glob(f"{stem}*"))))
        log(f"copied to {dst} (checksums verified)")
    for c in CONTRASTS:
        e = trend[f"{c}|{PM}|GS-single"]["persons"]
        log(f"trend {c}: {e['mean']:+.4f} dB [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}], positive {e['n_positive']}/{e['n']} persons")
    log("SUBSET_ADV_DONE")


if __name__ == "__main__":
    main()
