#!/usr/bin/env python3
"""stats_masks.py -- statistics and figures of the sampling-mask study on the test scans (T1 + FLAIR, AF 16).

Three sampling patterns, six test scans of four persons, eleven methods:
  variable-density Poisson  = the AF 16 cells of the acceleration study (../t1flair_af_testset_20261121)
  uniform density, pseudo-radial = this study
Both studies score with the same code (collect_stats.py; gauge_check.py: 132 volumes, largest difference 0). The two studies
have modules of the same names, so each one is read in its own child process; this script only merges what they return.

ANALYSIS PLAN (taken over from stats_subset.py of the acceleration study, with the sampling pattern in the place of the
acceleration factor; fixed before any test statistic, interval or slice share of this study was computed. Already known
when it was fixed: the rank-1 counts of MC-GS and its mean PSNR difference to GS-single and to the strongest other method,
table_3patterns.md.)
  Units. The independent unit is the person. vol2 / vol6 are one person and vol4 / vol7 are one person: six scans, four
    persons. The three patterns of one scan and the slices of one volume are NOT independent and are never the n of a test.
  1. Volume level, description. Head PSNR / SSIM / NMSE of the 11 methods per (scan, pattern, contrast). Mean over the scans
     per (method, pattern). Rank of every method per (scan, pattern, contrast, metric); count of the columns with MC-GS first.
  2. Volume level, omnibus. Friedman test over the 11 methods, blocks = persons (a person's scans averaged first; scans as
     blocks are stored too), per pattern and on the mean over the three patterns, per contrast and metric. p by within-block
     permutation of the method labels (20 000 permutations, fixed seed). Kendall's W = chi2 / (N (k - 1)). The test says that
     the methods differ and rank consistently; it does NOT say that MC-GS beats a particular method.
  3. Volume level, MC-GS against each of the 10 other methods (all ten, fixed), PER PATTERN (the question of this study is
     whether the gain holds for every pattern, so the patterns are not averaged in the figure). Paired difference per person
     (PSNR in dB, SSIM absolute, NMSE as relative reduction in %): mean, SD, 95 % interval from the t distribution (n = 4
     persons), number of persons and of scans with a positive difference, exact two-sided Wilcoxon signed-rank p (stored).
     With four persons that p cannot be below 0.125, so no pairwise p value is shown and no claim of significance is made:
     the result rests on effect size and consistency. No one-sided test, no t-test p value.
  4. Slice level, within a scan only. Per-slice improvement of MC-GS on the slices whose head covers >= 5 % of the slice
     (three planes pooled, the cached slice metrics of collect_stats): median, interquartile range, share of slices where
     MC-GS is better. Drawn against GS-single and against the non-GS method with the best mean rank (chosen by that rule,
     not by hand). Slices are not pooled across scans into a test and no slice-level p value is shown.

Figures (183 mm wide, 5-7 pt sans-serif, lower-case bold panel letters, no in-figure title, 600 dpi PNG + vector PDF; plain
matplotlib; legends go to <stem>_legends.txt):
  fig1  mean over the scans, method x (metric, pattern) heat maps, T1 and FLAIR; best cell of each column outlined
  fig2  ranking heat map per contrast and metric: methods against rank, cell = number of (scan, pattern) cells
  fig3  gain of MC-GS over each of the 10 other methods per pattern (one dot per person, mean and 95 % interval over the
        persons), one file per metric; GS-single on its own axis
  fig4  per-slice PSNR gain over GS-single per scan and pattern (violins) and share of slices won
  fig5  value of ALL 11 methods per pattern (dot per person, mean and 95 % interval, Friedman test), one file per metric
  fig6  the table as a figure: mean +- s.d. over the scans of PSNR, SSIM and NMSE, method x (pattern, metric)
  fig7  consistency over the patterns: share of the cells within a given distance of the best method (performance
        profile), scans won per pattern and contrast, gain with the patterns pooled
  fig8  gain over GS-single (the same representation without joint modelling) per pattern and pooled
  fig9  high-frequency error norm (stats_hfen.py): gain over the 10 other methods and value of all 11 methods

ADDED LATER (2026-11-28, after the results of points 1-4 were known; all descriptive, no new test):
  5. Distance from the best method of the cell and scans won (fig7), gain with the three patterns pooled (a person's scans
     and patterns averaged first; fig7 d, fig8).
  6. HFEN as a fourth volume-level metric, treated like points 1-3 (no slice level). Its definition was fixed in
     stats_hfen.py before any HFEN value was computed; every HFEN result is reported, whatever it shows.

Reads: both studies' OUT/stats_cache (read only; asserted unchanged), the result files collect_stats reads, both table.json
(the re-scored numbers must equal them) and table_3patterns.json (the rank-1 counts must equal it); for HFEN the volume
files themselves. Writes to MCGS_ARTIFACT_DIR, with --save_dir to that server folder, and the HFEN values per volume to
this study's OUT/stats_cache_hfen (a new folder; the studies' stats_cache folders are only read).

  gpu.py run --cpu -- @python autoresearch/diffmask_testset_20261122/stats_masks.py [--scans ...] [--save_dir <server folder>]

Time rule: no server clock is read or printed; no generation date inside the figure files.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
AFDIR = HERE.parent / "t1flair_af_testset_20261121"
sys.path.insert(0, str(HERE))
import collect_stats as CS                      # noqa: E402
from ts_common import OUT, SCANS                # noqa: E402

LABELS, CONTRASTS, METRICS, MNAME, HIGHER = CS.LABELS, CS.CONTRASTS, CS.METRICS, CS.MNAME, CS.HIGHER
XMETRIC = "head_hfen"                           # one more volume-level metric, computed by stats_hfen.py (lower = better)
MNAME, HIGHER = dict(MNAME, head_hfen="HFEN"), dict(HIGHER, head_hfen=False)
OTHERS = [l for l in LABELS if l != "MC-GS"]
PATS = ("vdpoisson", "uniform", "radial")
PLAB = {"vdpoisson": "VD-Poisson", "uniform": "Uniform", "radial": "Pseudo-radial"}
PLONG = {"vdpoisson": "variable-density Poisson", "uniform": "uniform density", "radial": "pseudo-radial"}
PZH = {"vdpoisson": "变密度泊松", "uniform": "均匀密度", "radial": "伪径向"}
NPERM = 20000
log = lambda *a: print(*a, flush=True)
SHORT = lambda s: s.split("_")[0]
INK, INK2, RED, BLUE = "#1a1a1a", "#555555", "#E64B35", "#3C5488"
SCAN_COL = ["#3C5488", "#4DBBD5", "#00A087", "#F39B7F", "#8491B4", "#7E6148"]

# one study, in its own process: every cell re-read from the cache through collect_stats and checked against its table.json
CHILD = r"""
import json, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import multiprocessing as mp
from pathlib import Path
import collect_stats as CS
from ts_common import OUT


def main():
    cache = OUT / "stats_cache"
    assert cache.is_dir(), cache
    before = sorted(p.name for p in cache.iterdir())
    av = CS.availability()
    present = {k: v for k, v in av.items() if not isinstance(v, str)}
    assert len(present) == len(av), f"{len(av) - len(present)} results missing"
    tasks = {}
    for (scan, af, c, label), a in present.items():
        tasks.setdefault(scan, []).append((af, c, label, a["file"], a["member"], a["logged"]))
    jobs = [(s, t, str(cache)) for s, t in tasks.items()]
    results = []
    with mp.get_context("spawn").Pool(min(6, len(jobs))) as pool:
        for scan_res, (scan, _, _) in zip(pool.map(CS._worker, jobs, chunksize=1), jobs):
            for r in scan_res:
                r["scan"] = scan
            results += scan_res
    assert sorted(p.name for p in cache.iterdir()) == before, "stats_cache changed: a volume was re-scored"
    cells, chk = CS.assemble(av, results)
    assert not chk["unreadable"] and not chk["mcgs_mismatch"], chk
    ref = json.load(open(Path(sys.argv[1]) / "table.json"))["cells"]
    worst = 0.0
    for k, cell in cells.items():
        assert cell["complete"], k
        for l in CS.LABELS:
            for m in CS.METRICS:
                worst = max(worst, abs(cell["methods"][l][m] - ref[k]["methods"][l][m]))
    assert worst < 1e-9, f"re-scored numbers differ from table.json by {worst}"
    out = {k: dict(scan=c["scan"], af=c["af"], contrast=c["contrast"],
                   methods={l: dict({m: c["methods"][l][m] for m in CS.METRICS}, cache=str(c["methods"][l]["cache"]))
                            for l in CS.LABELS}) for k, c in cells.items()}
    json.dump(dict(labels=list(CS.LABELS), cells=out), open(sys.argv[2], "w"))
    print(f"CHILD_OK cells {len(out)}; largest difference from table.json {worst:.3g}", flush=True)


if __name__ == "__main__":
    main()
"""


# ===================================================================== data
def gather():
    """cells keyed scan|pattern|contrast from both studies"""
    tmp = Path(tempfile.mkdtemp(prefix="stats_masks_"))
    cells = {}
    for name, d, take in (("own", HERE, {"uniform": "uniform", "radial": "radial"}), ("af", AFDIR, {16: "vdpoisson"})):
        f = tmp / f"{name}.json"
        o = subprocess.run([sys.executable, "-c", CHILD, str(d), str(f)], cwd=str(d), capture_output=True, text=True)
        assert o.returncode == 0, (name, o.stderr[-3000:])
        log(name, [l for l in o.stdout.splitlines() if l.startswith("CHILD_OK")][0])
        got = json.load(open(f))
        assert got["labels"] == list(LABELS), "the two studies list different methods"
        for c in got["cells"].values():
            if c["af"] in take:
                cells[f"{c['scan']}|{take[c['af']]}|{c['contrast']}"] = c
    shutil.rmtree(tmp)
    assert len(cells) == len(SCANS) * len(PATS) * len(CONTRASTS), len(cells)
    return cells


def gather_hfen():
    """HFEN of every volume of the three patterns: {scan|pattern|contrast: {method: value}} (stats_hfen.py, one process per
    study; cached per volume file in this study's OUT/stats_cache_hfen)"""
    tmp = Path(tempfile.mkdtemp(prefix="stats_hfen_"))
    H = {}
    for name, d, key, take in (("own", HERE, "uniform", {"uniform": "uniform", "radial": "radial"}), ("af", AFDIR, 16, {16: "vdpoisson"})):
        f = tmp / f"{name}.json"
        o = subprocess.run([sys.executable, str(HERE / "stats_hfen.py"), str(d), str(f), json.dumps(key), json.dumps(list(take)),
                            str(OUT / "stats_cache_hfen")], cwd=str(d), capture_output=True, text=True)
        assert o.returncode == 0, (name, o.stderr[-3000:])
        log(name, [l for l in o.stdout.splitlines() if l.startswith("HFEN_OK")][0])
        for r in json.load(open(f)):
            H.setdefault(f"{r['scan']}|{take[r['af']]}|{r['contrast']}", {})[r["label"]] = r["hfen"]
    shutil.rmtree(tmp)
    assert len(H) == len(SCANS) * len(PATS) * len(CONTRASTS) and all(sorted(v) == sorted(LABELS) for v in H.values())
    return H


def improve(m, mc, ot):
    """positive = MC-GS better; HFEN, like NMSE, as relative reduction in %"""
    return CS.improvement("head_nmse" if m == XMETRIC else m, mc, ot)


def slice_arrays(cell, label, keep):
    z = np.load(cell["methods"][label]["cache"])
    return {m: np.concatenate([z[f"{m}{ax}"][keep[ax]] for ax in (0, 1, 2)]).astype(np.float64) for m in METRICS}


# ===================================================================== statistics
def summary(d, names=None):
    d = np.asarray(d, float)
    n = d.size
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    half = float(tdist.ppf(0.975, n - 1) * sd / math.sqrt(n)) if n > 1 else float("nan")
    out = dict(n=int(n), mean=mean, sd=sd, ci95=[mean - half, mean + half], min=float(d.min()), max=float(d.max()),
               n_positive=int((d > 0).sum()), wilcoxon_p_exact=float(CS.exact_wilcoxon_p(list(d))))
    if names is not None:
        out["values"] = {s: float(v) for s, v in zip(names, d)}
    return out


def to_ranks(x, higher):
    """x: (..., k) scores -> ranks along the last axis, 1 = best"""
    return np.apply_along_axis(rankdata, -1, -x if higher else x)


def friedman(block_vals, higher, rng):
    """block_vals (N blocks, k methods). chi2 (no ties expected), Kendall's W, permutation p, mean rank per method."""
    r = to_ranks(np.asarray(block_vals, float), higher)
    N, k = r.shape
    stat = lambda rr: 12.0 * N / (k * (k + 1)) * ((rr.mean(axis=-2) - (k + 1) / 2.0) ** 2).sum(axis=-1)
    chi2 = float(stat(r))
    perm = np.argsort(rng.random((NPERM, N, k)), axis=-1) + 1.0     # every block's labels permuted independently
    pc = stat(perm)
    p = float((1 + (pc >= chi2 - 1e-12).sum()) / (NPERM + 1))
    return dict(n_blocks=int(N), k=int(k), chi2=chi2, kendall_w=chi2 / (N * (k - 1)), p_perm=p, n_perm=NPERM,
                mean_rank={l: float(v) for l, v in zip(LABELS, r.mean(axis=0))})


def rank_order(R):
    """methods by their mean rank over every (scan, pattern) cell, contrast and metric; best first"""
    mr = np.mean([R[c][m].mean(axis=(0, 1)) for c in CONTRASTS for m in METRICS], axis=0)
    return [int(i) for i in np.argsort(mr, kind="stable")]


def analyse(cells, scans):
    rng = np.random.default_rng(20261128)
    persons = {}
    for s in scans:
        persons.setdefault(SCANS[s]["person"], []).append(s)
    pnames = sorted(persons)
    pidx = [[scans.index(s) for s in persons[p]] for p in pnames]
    by_person = lambda a: np.array([a[i].mean(axis=0) for i in pidx])       # (scan, ...) -> (person, ...)
    V, R = {}, {}                                   # V[c][m]: (scan, pattern, method)
    for c in CONTRASTS:
        V[c], R[c] = {}, {}
        for m in METRICS:
            V[c][m] = np.array([[[cells[f"{s}|{p}|{c}"]["methods"][l][m] for l in LABELS] for p in PATS] for s in scans])
            R[c][m] = to_ranks(V[c][m], HIGHER[m])
            assert all(len(set(row)) == len(row) for row in V[c][m].reshape(-1, len(LABELS))), "tied scores"
    mc = LABELS.index("MC-GS")
    st = dict(scans=list(scans), persons={p: persons[p] for p in pnames}, patterns=list(PATS), labels=list(LABELS),
              left_out=[s for s in SCANS if s not in scans])
    # 1. first counts
    fc = {f"{p}|{c}|{m}": [int((R[c][m][:, a, mc] == 1).sum()), len(scans)]
          for a, p in enumerate(PATS) for c in CONTRASTS for m in METRICS}
    st["first_counts"] = fc
    st["first_total"] = [sum(v[0] for v in fc.values()), sum(v[1] for v in fc.values())]
    st["mcgs_rank"] = {f"{p}|{c}|{m}": {s: int(R[c][m][i, a, mc]) for i, s in enumerate(scans)}
                       for a, p in enumerate(PATS) for c in CONTRASTS for m in METRICS}
    st["mean"] = {f"{c}|{m}": {l: [float(x) for x in V[c][m][:, :, i].mean(axis=0)] for i, l in enumerate(LABELS)}
                  for c in CONTRASTS for m in METRICS}
    st["sd"] = {f"{c}|{m}": {l: [float(x) for x in V[c][m][:, :, i].std(axis=0, ddof=1)] for i, l in enumerate(LABELS)}
                for c in CONTRASTS for m in METRICS}
    # 2. Friedman
    fr = {}
    for c in CONTRASTS:
        for m in METRICS:
            pm = V[c][m].mean(axis=1)                                              # (scan, method)
            ent = dict(pattern_mean=dict(scans=friedman(pm, HIGHER[m], rng), persons=friedman(by_person(pm), HIGHER[m], rng)),
                       per_pattern={})
            for a, p in enumerate(PATS):
                x = V[c][m][:, a, :]
                ent["per_pattern"][p] = dict(scans=friedman(x, HIGHER[m], rng), persons=friedman(by_person(x), HIGHER[m], rng))
            fr[f"{c}|{m}"] = ent
    st["friedman"] = fr
    # 3. MC-GS against each other method
    GP, gain = {}, {}                               # GP: (person, pattern), a person's scans averaged
    for c in CONTRASTS:
        for m in METRICS:
            for o in OTHERS:
                d = CS.improvement(m, V[c][m][:, :, mc], V[c][m][:, :, LABELS.index(o)])   # (scan, pattern)
                dp = by_person(d)
                GP[(c, m, o)] = dp
                gain[f"{c}|{m}|{o}"] = dict(
                    pattern_mean_scans=summary(d.mean(axis=1), scans), pattern_mean_persons=summary(dp.mean(axis=1), pnames),
                    per_pattern={p: dict(scans=summary(d[:, a], scans), persons=summary(dp[:, a], pnames))
                                 for a, p in enumerate(PATS)},
                    cells_won=[int((d > 0).sum()), int(d.size)])
    st["gain"] = gain
    # the non-GS method with the best mean rank: the second comparator of the slice figure
    rival = next(LABELS[i] for i in rank_order(R) if LABELS[i] not in ("MC-GS", "GS-single"))
    st["rival"] = rival
    # 4. slice level, within a scan
    sl, viol = {}, {}
    for s in scans:
        for p in PATS:
            for c in CONTRASTS:
                cell = cells[f"{s}|{p}|{c}"]
                z = np.load(cell["methods"]["MC-GS"]["cache"])
                keep = {ax: z[f"keep{ax}"] for ax in (0, 1, 2)}
                a_mc = slice_arrays(cell, "MC-GS", keep)
                for o in OTHERS:
                    a_o = slice_arrays(cell, o, keep)
                    ent = {}
                    for m in METRICS:
                        d = CS.improvement(m, a_mc[m], a_o[m])
                        q1, med, q3 = (float(x) for x in np.percentile(d, [25, 50, 75]))
                        ent[m] = dict(n=int(d.size), median=med, q1=q1, q3=q3, mean=float(d.mean()), win_share=float(np.mean(d > 0)))
                        if o == "GS-single" and m == "head_psnr":
                            viol[(s, p, c)] = d
                    sl[f"{s}|{p}|{c}|{o}"] = ent
    st["slice"] = sl
    return st, V, R, GP, viol


def analyse_extra(st, V, R, GP, H, scans, m=XMETRIC):
    """one more volume-level metric (no slice level): description, omnibus test and paired gains exactly as for METRICS in
    analyse(); it has its own random generator, so the results of METRICS do not change"""
    rng = np.random.default_rng(20261129)
    pnames = list(st["persons"])
    pidx = [[scans.index(s) for s in st["persons"][p]] for p in pnames]
    by_person = lambda a: np.array([a[i].mean(axis=0) for i in pidx])
    mc = LABELS.index("MC-GS")
    fc, rk, mean, sd = {}, {}, {}, {}
    for c in CONTRASTS:
        V[c][m] = np.array([[[H[f"{s}|{p}|{c}"][l] for l in LABELS] for p in PATS] for s in scans])
        R[c][m] = to_ranks(V[c][m], HIGHER[m])
        assert all(len(set(row)) == len(row) for row in V[c][m].reshape(-1, len(LABELS))), "tied scores"
        for a, p in enumerate(PATS):
            fc[f"{p}|{c}"] = [int((R[c][m][:, a, mc] == 1).sum()), len(scans)]
            rk[f"{p}|{c}"] = {s: int(R[c][m][i, a, mc]) for i, s in enumerate(scans)}
            mean[f"{p}|{c}"] = {l: float(v) for l, v in zip(LABELS, V[c][m][:, a, :].mean(axis=0))}
            sd[f"{p}|{c}"] = {l: float(v) for l, v in zip(LABELS, V[c][m][:, a, :].std(axis=0, ddof=1))}
        pm = V[c][m].mean(axis=1)
        ent = dict(pattern_mean=dict(scans=friedman(pm, HIGHER[m], rng), persons=friedman(by_person(pm), HIGHER[m], rng)),
                   per_pattern={})
        for a, p in enumerate(PATS):
            x = V[c][m][:, a, :]
            ent["per_pattern"][p] = dict(scans=friedman(x, HIGHER[m], rng), persons=friedman(by_person(x), HIGHER[m], rng))
        st["friedman"][f"{c}|{m}"] = ent
        for o in OTHERS:
            d = improve(m, V[c][m][:, :, mc], V[c][m][:, :, LABELS.index(o)])
            dp = by_person(d)
            GP[(c, m, o)] = dp
            st["gain"][f"{c}|{m}|{o}"] = dict(
                pattern_mean_scans=summary(d.mean(axis=1), scans), pattern_mean_persons=summary(dp.mean(axis=1), pnames),
                per_pattern={p: dict(scans=summary(d[:, a], scans), persons=summary(dp[:, a], pnames)) for a, p in enumerate(PATS)},
                cells_won=[int((d > 0).sum()), int(d.size)])
    st.setdefault("extra", {})[m] = dict(first_counts=fc, mcgs_rank=rk, mean=mean, sd=sd,
                                         first_total=[sum(v[0] for v in fc.values()), sum(v[1] for v in fc.values())])


# ===================================================================== figures
def style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 6, "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 6,
                         "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2, "ytick.major.size": 2, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.edgecolor": INK, "figure.facecolor": "white", "savefig.facecolor": "white"})


def save(fig, art, stem):
    fig.savefig(art / f"{stem}.png", dpi=600)
    fig.savefig(art / f"{stem}.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    log("figure", stem)


def method_label(t, l):
    if l == "MC-GS":
        t.set_color(RED)
        t.set_fontweight("bold")


MM = 1 / 25.4


def fig_means(V, art, stem):
    """a T1, b FLAIR: rows = methods, columns = PSNR | SSIM | NMSE x pattern; cell = mean over the scans"""
    blocks = [("head_psnr", "PSNR (dB)", "{:.2f}", 1.0, "#3C5488"), ("head_ssim", "SSIM", "{:.3f}", 1.0, "#00A087"),
              ("head_nmse", "NMSE (×10$^{-2}$)", "{:.2f}", 100.0, "#7E6148")]
    gap, nl, npat = 0.35, len(LABELS), len(PATS)
    width = 3 * npat + 2 * gap
    fig = plt.figure(figsize=(183 * MM, 116 * MM))
    for ci, c in enumerate(CONTRASTS):
        ax = fig.add_axes([0.105, 0.525 - ci * 0.495, 0.885, 0.445])
        for b, (m, name, fmt, scale, hue) in enumerate(blocks):
            M = V[c][m].mean(axis=0) * scale                      # (pattern, method)
            body = M[:, 1:]                                         # colour scale without ZF (clipped)
            lo, hi = float(body.min()), float(body.max())
            cmap = LinearSegmentedColormap.from_list("h", ["#ffffff", hue])
            x0 = b * (npat + gap)
            for a, p in enumerate(PATS):
                best = int(np.argmax(M[a]) if HIGHER[m] else np.argmin(M[a]))
                for i, l in enumerate(LABELS):
                    g = (M[a, i] - lo) / (hi - lo) if HIGHER[m] else (hi - M[a, i]) / (hi - lo)
                    g = float(np.clip(g, 0, 1))
                    ax.add_patch(Rectangle((x0 + a, i), 1, 1, facecolor=cmap(0.05 + 0.85 * g), edgecolor="white", lw=0.6))
                    ax.text(x0 + a + 0.5, i + 0.52, fmt.format(M[a, i]), ha="center", va="center", fontsize=5.8,
                            color="white" if g > 0.58 else INK, fontweight="bold" if i == best else "normal")
                ax.add_patch(Rectangle((x0 + a + 0.03, best + 0.05), 0.94, 0.9, fill=False, edgecolor=INK, lw=0.9, zorder=5))
                ax.text(x0 + a + 0.5, -0.38, PLAB[p], ha="center", va="center", fontsize=5.6, color=INK2)
            ax.text(x0 + npat / 2, -1.12, name, ha="center", va="center", fontsize=6.5, fontweight="bold")
        for i, l in enumerate(LABELS):
            method_label(ax.text(-0.08, i + 0.52, l, ha="right", va="center", fontsize=6), l)
        ax.text(-0.08, -1.12, c, ha="right", va="center", fontsize=7)
        ax.set_xlim(-0.02, width + 0.02)
        ax.set_ylim(nl + 0.05, -1.6)
        ax.axis("off")
        fig.text(0.008, 0.525 - ci * 0.495 + 0.445, "ab"[ci], fontsize=8, fontweight="bold", ha="left", va="top")
    save(fig, art, stem)


def fig_ranks(R, scans, art, stem):
    """ranking heat map (form of Wiesenfarth et al. 2021): x = method, y = rank, cell = number of (scan, pattern) cells"""
    nl, ncell = len(LABELS), len(scans) * len(PATS)
    idx = rank_order(R)
    names = [LABELS[i] for i in idx]
    cmap = LinearSegmentedColormap.from_list("rk", ["#eef0f6", BLUE])
    # a metric whose ranks equal those of an earlier metric in every cell would repeat that panel: it is not drawn
    shown = []
    for m in METRICS:
        if not any(all(np.array_equal(R[c][m], R[c][q]) for c in CONTRASTS) for q in shown):
            shown.append(m)
    panels = [(c, m) for c in CONTRASTS for m in shown]
    nrow, ncol = (len(CONTRASTS), len(shown)) if len(shown) == len(METRICS) else (1, len(panels))
    if nrow == 1:
        fig = plt.figure(figsize=(183 * MM, 66 * MM))
        gs = fig.add_gridspec(1, ncol, left=0.066, right=0.905, top=0.90, bottom=0.27, wspace=0.07)
    else:
        fig = plt.figure(figsize=(183 * MM, 133 * MM))
        gs = fig.add_gridspec(nrow, ncol, left=0.062, right=0.905, top=0.955, bottom=0.125, wspace=0.07, hspace=0.13)
    for k, (c, m) in enumerate(panels):
        i, j = divmod(k, ncol)
        ax = fig.add_subplot(gs[i, j])
        for x, mi in enumerate(idx):
            for r in range(1, nl + 1):
                cnt = int((R[c][m][:, :, mi] == r).sum())
                ax.add_patch(Rectangle((x, r - 1), 1, 1, facecolor=cmap(cnt / ncell) if cnt else "#fafafa", edgecolor="white", lw=0.5))
                if cnt:
                    ax.text(x + 0.5, r - 0.48, str(cnt), ha="center", va="center", fontsize=5.2 if nrow > 1 else 5.0,
                            color="white" if cnt > 0.5 * ncell else INK)
        ax.set_xlim(0, nl)
        ax.set_ylim(nl, 0)
        ax.set_aspect("equal")
        ax.set_xticks(np.arange(nl) + 0.5)
        ax.set_xticklabels(names if i == nrow - 1 else [], rotation=90)
        for t, l in zip(ax.get_xticklabels(), names):
            method_label(t, l)
        ax.set_yticks(np.arange(nl) + 0.5)
        ax.set_yticklabels([str(r) for r in range(1, nl + 1)] if j == 0 else [])
        if j == 0:
            ax.set_ylabel("Rank (1 = best)")
        ax.tick_params(length=0, pad=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0.0, 1.02, f"{c}, {MNAME[m]}", transform=ax.transAxes, fontsize=6.5, ha="left", va="bottom")
        p = ax.get_position()
        fig.text(p.x0 - (0.052 if j == 0 else 0.016), p.y1 + (0.008 if nrow > 1 else 0.02), "abcdefgh"[k], fontsize=8,
                 fontweight="bold", ha="left", va="bottom")
    cax = fig.add_axes([0.925, 0.36, 0.011, 0.36] if nrow > 1 else [0.925, 0.33, 0.011, 0.52])
    cb = matplotlib.colorbar.ColorbarBase(cax, cmap=cmap, norm=matplotlib.colors.Normalize(0, ncell),
                                          ticks=np.linspace(0, ncell, 4).round().astype(int))
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=1.5, width=0.4, labelsize=5.5)
    cb.set_label(f"Number of (scan, pattern) cells (of {ncell})", fontsize=6)
    save(fig, art, stem)
    return names, shown


def forest_order(st):
    key = lambda o: np.mean([st["gain"][f"{c}|head_psnr|{o}"]["pattern_mean_scans"]["mean"] for c in CONTRASTS])
    return sorted([o for o in OTHERS if o != "GS-single"], key=key)


def fig_gains(st, GP, m, order, art, stem):
    """gain of MC-GS over each other method for ONE metric: rows = contrast, columns = pattern; dot per person, mean and
    95 % interval over the persons; GS-single on its own axis; number at the right = scans in which MC-GS is better"""
    xl = {"head_psnr": "PSNR gain of MC-GS (dB)", "head_ssim": "SSIM gain of MC-GS", "head_nmse": "NMSE reduction by MC-GS (%)",
          "head_hfen": "HFEN reduction by MC-GS (%)"}
    ns, nscan = len(st["persons"]), len(st["scans"])
    fig = plt.figure(figsize=(183 * MM, 128 * MM))
    outer = fig.add_gridspec(len(CONTRASTS), len(PATS), left=0.105, right=0.988, top=0.935, bottom=0.075, wspace=0.09, hspace=0.21)

    def draw(ax, rows, c, a, p, left):
        vals = []
        for y, o in enumerate(rows):
            e = st["gain"][f"{c}|{m}|{o}"]["per_pattern"][p]
            d = GP[(c, m, o)][:, a]
            ep = e["persons"]
            assert abs(float(d.mean()) - ep["mean"]) < 1e-12
            vals += list(d) + ep["ci95"]
            ax.plot(ep["ci95"], [y, y], color=RED, lw=1.0, solid_capstyle="butt", zorder=3)
            ax.scatter(d, y + np.linspace(-0.24, 0.24, ns), s=7, facecolors="white", edgecolors=INK2, linewidths=0.5, zorder=4)
            ax.scatter([ep["mean"]], [y], s=15, marker="D", color=RED, linewidths=0, zorder=5)
            ax.text(0.995, y, f"{e['scans']['n_positive']}/{nscan}", transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=5.2, color=INK2)
        lo, hi = min(vals + [0.0]), max(vals + [0.0])
        span = hi - lo
        ax.set_xlim(lo - 0.05 * span, hi + 0.22 * span)
        ax.axvline(0, color=INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
        ax.set_ylim(len(rows) - 0.45, -0.55)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows if left else [])
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.spines["left"].set_visible(False)

    for i, c in enumerate(CONTRASTS):
        for j, p in enumerate(PATS):
            inner = outer[i, j].subgridspec(2, 1, height_ratios=[1.25, 9], hspace=0.3)
            top, bot = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
            draw(top, ["GS-single"], c, j, p, j == 0)
            draw(bot, order, c, j, p, j == 0)
            if i == len(CONTRASTS) - 1:
                bot.set_xlabel(xl[m])
            q = top.get_position()
            fig.text(q.x0 - (0.097 if j == 0 else 0.016), q.y1 + 0.014, "abcdef"[len(PATS) * i + j], fontsize=8, fontweight="bold",
                     ha="left", va="bottom")
            top.text(0.0, 1.22, f"{c}, {PLAB[p]}", transform=top.transAxes, fontsize=6.5, ha="left", va="bottom")
            top.text(0.995, 1.22, "scans won", transform=top.transAxes, fontsize=5.2, color=INK2, ha="right", va="bottom")
    save(fig, art, stem)


PERSON_COL = ["#3C5488", "#00A087", "#F39B7F", "#7E6148"]


def person_values(st, V, c, m):
    """(person, pattern, method): the scans of one person averaged first"""
    idx = [[st["scans"].index(s) for s in v] for v in st["persons"].values()]
    return np.array([V[c][m][i].mean(axis=0) for i in idx])


def fig_methods(st, V, m, order, art, stem):
    """ALL 11 methods, ONE metric: rows = contrast, columns = pattern; coloured dot = one person, thin line = the same
    person through the methods (the comparison is paired), diamond and bar = mean and 95 % interval over the persons,
    number at the right = that mean; heading = Friedman test over the 11 methods with the persons as blocks"""
    rows = ["MC-GS", "GS-single"] + list(order)
    assert sorted(rows) == sorted(LABELS)
    ri = [LABELS.index(l) for l in rows]
    scale = 100.0 if m == "head_nmse" else 1.0
    xl = {"head_psnr": "Head PSNR (dB)", "head_ssim": "Head SSIM", "head_nmse": "Head NMSE (×10$^{-2}$, log scale)",
          "head_hfen": "Head HFEN"}[m]
    fmt = {"head_psnr": "{:.2f}", "head_ssim": "{:.3f}", "head_nmse": "{:.2f}", "head_hfen": "{:.3f}"}[m]
    npers = len(st["persons"])
    assert npers <= len(PERSON_COL)
    off = np.linspace(-0.24, 0.24, npers)
    pv = lambda x: "< 0.0001" if x < 1e-4 else f"= {x:.4f}"
    out = {}
    fig = plt.figure(figsize=(183 * MM, 132 * MM))
    gs = fig.add_gridspec(len(CONTRASTS), len(PATS), left=0.105, right=0.988, top=0.925, bottom=0.115, wspace=0.09, hspace=0.27)
    for i, c in enumerate(CONTRASTS):
        VP = person_values(st, V, c, m) * scale                       # (person, pattern, method)
        for j, p in enumerate(PATS):
            ax = fig.add_subplot(gs[i, j])
            X = VP[:, j, :][:, ri]                                     # (person, row)
            for k in range(npers):
                ax.plot(X[k], np.arange(len(rows)) + off[k], color=PERSON_COL[k], lw=0.35, alpha=0.55, zorder=2)
                ax.scatter(X[k], np.arange(len(rows)) + off[k], s=6, color=PERSON_COL[k], linewidths=0, zorder=4)
            lo, hi = float(X.min()), float(X.max())
            for y, l in enumerate(rows):
                e = summary(X[:, y])
                col = RED if l == "MC-GS" else INK
                assert m != "head_nmse" or e["ci95"][0] > 0
                ax.plot(e["ci95"], [y, y], color=col, lw=0.9, solid_capstyle="butt", zorder=5)
                ax.scatter([e["mean"]], [y], s=14, marker="D", color=col, linewidths=0, zorder=6)
                ax.text(0.995, y, fmt.format(e["mean"]), transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=5.2, color=col, fontweight="bold" if l == "MC-GS" else "normal")
                lo, hi = min(lo, e["ci95"][0]), max(hi, e["ci95"][1])
                out[f"{c}|{p}|{l}"] = dict(mean=e["mean"] / scale, ci95=[v / scale for v in e["ci95"]],
                                            persons=[float(v) / scale for v in X[:, y]])
            if m == "head_nmse":
                ax.set_xscale("log")
                a, b = math.log10(lo), math.log10(hi)
                ax.set_xlim(10 ** (a - 0.04 * (b - a)), 10 ** (b + 0.20 * (b - a)))
                ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=12))
                ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            else:
                ax.set_xlim(lo - 0.04 * (hi - lo), hi + 0.20 * (hi - lo))
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            ax.axhspan(-0.5, 0.5, color=RED, alpha=0.06, lw=0, zorder=0)
            ax.set_ylim(len(rows) - 0.45, -0.55)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels(rows if j == 0 else [])
            for t, l in zip(ax.get_yticklabels(), rows):
                method_label(t, l)
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
            if i == len(CONTRASTS) - 1:
                ax.set_xlabel(xl)
            fr = st["friedman"][f"{c}|{m}"]["per_pattern"][p]["persons"]
            ax.text(0.0, 1.085, f"{c}, {PLAB[p]}", transform=ax.transAxes, fontsize=6.5, ha="left", va="bottom")
            ax.text(0.0, 1.02, f"Friedman $\\chi^2$ = {fr['chi2']:.1f}, W = {fr['kendall_w']:.2f}, P {pv(fr['p_perm'])}",
                    transform=ax.transAxes, fontsize=5.2, color=INK2, ha="left", va="bottom")
            ax.text(0.995, 1.02, "mean", transform=ax.transAxes, fontsize=5.2, color=INK2, ha="right", va="bottom")
            q = ax.get_position()
            fig.text(q.x0 - (0.097 if j == 0 else 0.016), q.y1 + 0.04, "abcdef"[len(PATS) * i + j], fontsize=8,
                     fontweight="bold", ha="left", va="bottom")
    hs = [Line2D([], [], marker="o", ms=3, lw=0.5, color=PERSON_COL[k], label=f"Person {k + 1}") for k in range(npers)]
    hs.append(Line2D([], [], marker="D", ms=3.2, lw=0.9, color=INK, label=f"Mean and 95% interval (n = {npers} persons)"))
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), fontsize=5.8, handlelength=1.6, columnspacing=1.6,
               bbox_to_anchor=(0.55, 0.012))
    save(fig, art, stem)
    return out


TAB = [("head_psnr", "PSNR (dB) ↑", "{:.2f}", 1.0), ("head_ssim", "SSIM ↑", "{:.3f}", 1.0),
       ("head_nmse", "NMSE (×10$^{-2}$) ↓", "{:.2f}", 100.0)]


def table_stats(V):
    """T[c][pattern][metric] = (mean, sd) arrays over the scans (sd with n - 1), in the unit of the table"""
    return {c: {p: {m: (V[c][m][:, a, :].mean(axis=0) * sc, V[c][m][:, a, :].std(axis=0, ddof=1) * sc)
                    for m, _, _, sc in TAB} for a, p in enumerate(PATS)} for c in CONTRASTS}


def fig_table(st, V, art, stem):
    """the statistical table as a figure: mean ± s.d. over the scans of head PSNR, SSIM and NMSE; rows = contrast x method,
    columns = pattern x metric; bold = best of the column within a contrast, underlined = second best"""
    T = table_stats(V)
    nl, nm, n = len(LABELS), len(TAB), len(st["scans"])
    gap, x_first = 0.22, 2.55                          # between pattern groups; left edge of the first data column
    colx = lambda a, b: x_first + a * (nm + gap) + b    # left edge of column (pattern a, metric b), width 1
    right = colx(len(PATS) - 1, nm - 1) + 1
    head, blockgap = 2.25, 0.35
    rowy = lambda ci, i: head + ci * (nl + blockgap) + i + 0.5
    bottom = head + len(CONTRASTS) * nl + (len(CONTRASTS) - 1) * blockgap
    fig = plt.figure(figsize=(183 * MM, 118 * MM))
    ax = fig.add_axes([0.012, 0.055, 0.976, 0.935])
    ax.set_xlim(0, right)
    ax.set_ylim(bottom + 0.15, -0.15)
    ax.axis("off")
    rule = lambda y, lw, x0=0.0, x1=None: ax.plot([x0, right if x1 is None else x1], [y, y], color=INK, lw=lw, solid_capstyle="butt")
    rule(0, 0.9)
    for a, p in enumerate(PATS):
        ax.text(colx(a, 0) + nm / 2, 0.58, PLAB[p], ha="center", va="center", fontsize=6.8, fontweight="bold")
        rule(1.12, 0.4, colx(a, 0) + 0.06, colx(a, nm - 1) + 0.94)
        for b, (m, name, _, _) in enumerate(TAB):
            ax.text(colx(a, b) + 0.5, 1.68, name, ha="center", va="center", fontsize=6)
    ax.text(0.95, 1.68, "Method", ha="left", va="center", fontsize=6)
    rule(head, 0.6)
    under = []
    for ci, c in enumerate(CONTRASTS):
        y0 = head + ci * (nl + blockgap)
        if ci:
            rule(y0 - blockgap / 2, 0.4)
        ax.text(0.36, y0 + nl / 2, c, ha="center", va="center", rotation=90, fontsize=7, fontweight="bold")
        mc = LABELS.index("MC-GS")
        ax.add_patch(Rectangle((0.85, y0 + mc), right - 0.85, 1, facecolor=RED, alpha=0.07, lw=0))
        for i, l in enumerate(LABELS):
            method_label(ax.text(0.95, rowy(ci, i), l, ha="left", va="center", fontsize=6), l)
        for a, p in enumerate(PATS):
            for b, (m, _, fmt, _) in enumerate(TAB):
                mean, sd = T[c][p][m]
                order = np.argsort(-mean if HIGHER[m] else mean, kind="stable")
                for i in range(nl):
                    t = ax.text(colx(a, b) + 0.5, rowy(ci, i), f"{fmt.format(mean[i])} ± {fmt.format(sd[i])}", ha="center",
                                va="center", fontsize=5.7, fontweight="bold" if i == order[0] else "normal")
                    if i == order[1]:
                        under.append(t)
    rule(bottom, 0.9)
    fig.canvas.draw()
    inv = ax.transData.inverted()
    for t in under:
        bb = t.get_window_extent()
        (xa, ya), (xb, _) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y0]])
        ax.plot([xa, xb], [ya + 0.03, ya + 0.03], color=INK, lw=0.4, solid_capstyle="butt")
    fig.text(0.012, 0.02, f"Mean ± s.d. over the {n} test scans ({len(st['persons'])} persons), AF 16, one seed. "
             "Bold: best of the column within a contrast; underlined: second best.", fontsize=5.4, color=INK2, ha="left", va="center")
    save(fig, art, stem)
    return {f"{c}|{p}|{m}": dict(mean={l: float(v) for l, v in zip(LABELS, T[c][p][m][0])}, sd={l: float(v) for l, v in zip(LABELS, T[c][p][m][1])})
            for c in CONTRASTS for p in PATS for m, _, _, _ in TAB}


PROF_STYLE = {"MC-GS": ("#E64B35", 1.7, "-"), "GS-single": ("#3C5488", 1.1, "-"), "ZS-SSDU": ("#00A087", 1.1, "-"),
              "L1-SPIRiT": ("#4DBBD5", 0.9, "-"), "CS-SENSE": ("#F39B7F", 0.9, "-"), "Joint SENSE": ("#8491B4", 0.9, "-"),
              "3D-DIP": ("#7E6148", 0.9, "-"), "CG-SENSE": ("#91D1C2", 0.9, "-"), "MC-INR": ("#B09C85", 0.9, "-"),
              "3D-INR": ("#8a8a8a", 0.9, (0, (3, 1.5))), "ZF": ("#555555", 0.9, (0, (1, 1.2)))}
PROF = [("head_psnr", "PSNR distance from the best method (dB)", 0.1, [0, 0.1, 0.2, 0.5, 1, 2, 5, 10]),
        ("head_ssim", "SSIM distance from the best method", 0.005, [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4])]


def deficits(V, m):
    """(cell, method), >= 0: distance of every method from the best method of the cell; cell = scan x pattern x contrast"""
    out = []
    for c in CONTRASTS:
        x = V[c][m].reshape(-1, len(LABELS))
        out.append(x.max(axis=1, keepdims=True) - x if HIGHER[m] else x - x.min(axis=1, keepdims=True))
    return np.concatenate(out)


def fig_robust(st, V, GP, order, art, stem):
    """a, b: share of the cells (scan x pattern x contrast) in which a method is within a given distance of the best
    method of the cell (performance profile in the sense of Dolan and More 2002, with the absolute distance), PSNR and SSIM;
    c: scans in which MC-GS is better than each other method, per pattern and contrast; d: PSNR gain of MC-GS over each
    other method with the three patterns pooled (a person's scans and patterns averaged first), mean and 95 % interval"""
    assert set(PROF_STYLE) == set(LABELS)
    rivals = ["GS-single"] + list(order)
    mc, nscan = LABELS.index("MC-GS"), len(st["scans"])
    npers = len(st["persons"])
    fmtx = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    fig = plt.figure(figsize=(183 * MM, 150 * MM))
    prof = {}
    for j, (m, xl, thr, ticks) in enumerate(PROF):
        ax = fig.add_axes([0.068 + j * 0.405, 0.615, 0.335, 0.335])
        D = deficits(V, m)
        n = D.shape[0]
        xmax = max(float(ticks[-1]), 1.08 * float(D.max()))
        for l in sorted(LABELS, key=lambda l: l == "MC-GS"):          # MC-GS drawn last, on top
            col, lw, ls = PROF_STYLE[l]
            d = np.sort(D[:, LABELS.index(l)])
            nb = int((d == 0).sum())                                   # cells in which the method is the best
            ax.step(np.r_[0.0, d[nb:], xmax], np.r_[nb, np.arange(nb + 1, n + 1), n] * 100.0 / n, where="post", color=col, lw=lw,
                    ls=ls, zorder=5 if l == "MC-GS" else 3)
            if nb:
                ax.plot([0], [100.0 * nb / n], marker="o", ms=3.4 if l == "MC-GS" else 2.6, color=col, lw=0, clip_on=False, zorder=7)
            prof[f"{m}|{l}"] = dict(n_cells=int(n), best=nb, median=float(np.median(d)), max=float(d.max()),
                                    within={f"{t:g}": int((d <= t).sum()) for t in ticks[1:]})
        ax.set_xscale("symlog", linthresh=thr, linscale=0.5)
        ax.set_xlim(0, xmax)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(fmtx)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylim(0, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel(xl)
        if j == 0:
            ax.set_ylabel(f"Cells within this distance (% of {n})")
        q = ax.get_position()
        fig.text(q.x0 - 0.058, q.y1 + 0.012, "ab"[j], fontsize=8, fontweight="bold", ha="left", va="bottom")
    hs = [Line2D([], [], color=PROF_STYLE[l][0], lw=PROF_STYLE[l][1], ls=PROF_STYLE[l][2], label=l) for l in ["MC-GS"] + rivals]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.828, 0.962), fontsize=5.8, handlelength=2.4, labelspacing=0.6)
    # ---- c: scans won
    kw = dict(top=0.455, bottom=0.075, height_ratios=[1.25, 9], hspace=0.3)
    gsc = fig.add_gridspec(2, 1, left=0.105, right=0.585, **kw)
    W, g1, g2, gb = 6.0, 0.8, 2.4, 9.5
    maskw = len(CONTRASTS) * W + (len(CONTRASTS) - 1) * g1
    blockw = len(PATS) * maskw + (len(PATS) - 1) * g2
    bx = lambda b, a, k: b * (blockw + gb) + a * (maskw + g2) + k * (W + g1)
    wm = [m for m, _, _, _ in PROF]
    note = dict(xycoords=("data", "axes fraction"), textcoords="offset points", ha="center", va="bottom")
    wins = {}
    for r, rows in enumerate((rivals[:1], rivals[1:])):
        ax = fig.add_subplot(gsc[r])
        for y, o in enumerate(rows):
            oi = LABELS.index(o)
            for b, m in enumerate(wm):
                tot = 0
                for a, p in enumerate(PATS):
                    for k, c in enumerate(CONTRASTS):
                        w = int((CS.improvement(m, V[c][m][:, a, mc], V[c][m][:, a, oi]) > 0).sum())
                        tot += w
                        wins[f"{m}|{o}|{p}|{c}"] = [w, nscan]
                        x0 = bx(b, a, k)
                        ax.add_patch(Rectangle((x0, y - 0.31), W, 0.62, facecolor="#e9e9e9", edgecolor="none", zorder=1))
                        ax.add_patch(Rectangle((x0, y - 0.31), W * w / nscan, 0.62, facecolor=RED, edgecolor="none", zorder=2))
                        ax.text(x0 + W / 2, y + 0.02, str(w), ha="center", va="center", fontsize=5.0,
                                color="white" if w / nscan > 0.6 else INK, zorder=3)
                ax.text(b * (blockw + gb) + blockw + 0.9, y, f"{tot}/{nscan * len(PATS) * len(CONTRASTS)}", ha="left", va="center",
                        fontsize=5.4, color=INK2)
        ax.set_xlim(-0.4, len(wm) * blockw + (len(wm) - 1) * gb + 7.5)
        ax.set_ylim(len(rows) - 0.45, -0.55)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if r == 0:
            for b, m in enumerate(wm):
                ax.annotate(MNAME[m], xy=(b * (blockw + gb) + blockw / 2, 1), xytext=(0, 18.5), fontsize=6.5, fontweight="bold", **note)
                for a, p in enumerate(PATS):
                    ax.annotate(PLAB[p], xy=(bx(b, a, 0) + maskw / 2, 1), xytext=(0, 9.5), fontsize=5.6, **note)
                    for k, c in enumerate(CONTRASTS):
                        ax.annotate(c, xy=(bx(b, a, k) + W / 2, 1), xytext=(0, 2.5), fontsize=4.8, color=INK2, **note)
            q = ax.get_position()
            fig.text(0.008, q.y1 + 0.052, "c", fontsize=8, fontweight="bold", ha="left", va="bottom")
        else:
            ax.set_xlabel(f"Scans in which MC-GS is better than the method (of {nscan}); right: of all cells")
    # ---- d: gain with the patterns pooled
    gsd = fig.add_gridspec(2, len(CONTRASTS), left=0.640, right=0.990, wspace=0.14, **kw)
    m = "head_psnr"
    for j, c in enumerate(CONTRASTS):
        for r, rows in enumerate((rivals[:1], rivals[1:])):
            ax = fig.add_subplot(gsd[r, j])
            vals = []
            for y, o in enumerate(rows):
                e = st["gain"][f"{c}|{m}|{o}"]["pattern_mean_persons"]
                d = GP[(c, m, o)].mean(axis=1)
                assert abs(float(d.mean()) - e["mean"]) < 1e-12
                vals += list(d) + e["ci95"]
                ax.plot(e["ci95"], [y, y], color=RED, lw=1.0, solid_capstyle="butt", zorder=3)
                ax.scatter(d, y + np.linspace(-0.24, 0.24, npers), s=7, facecolors="white", edgecolors=INK2, linewidths=0.5, zorder=4)
                ax.scatter([e["mean"]], [y], s=15, marker="D", color=RED, linewidths=0, zorder=5)
            lo, hi = min(vals + [0.0]), max(vals + [0.0])
            ax.set_xlim(lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))
            ax.axvline(0, color=INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
            ax.set_ylim(len(rows) - 0.45, -0.55)
            ax.set_yticks([])
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            ax.spines["left"].set_visible(False)
            if r == 0:
                ax.annotate(c, xy=(0, 1), xycoords="axes fraction", xytext=(0, 2.5), textcoords="offset points", ha="left",
                            va="bottom", fontsize=6.5)
                if j == 0:
                    q = ax.get_position()
                    fig.text(q.x0 - 0.024, q.y1 + 0.052, "d", fontsize=8, fontweight="bold", ha="left", va="bottom")
        fig.text(0.815, 0.012, "PSNR gain of MC-GS, patterns pooled (dB)", fontsize=6, ha="center", va="bottom")
    save(fig, art, stem)
    return prof, wins


def fig_joint(st, GP, art, stem):
    """gain of MC-GS over GS-single (the same representation, each contrast alone) per sampling pattern and pooled:
    coloured dot = one person, thin line = the same person through the patterns, diamond and bar = mean and 95 % interval
    over the persons; number above = scans in which MC-GS is better"""
    yl = {"head_psnr": "PSNR gain (dB)", "head_ssim": "SSIM gain", "head_nmse": "NMSE reduction (%)"}
    npers, nscan, npat = len(st["persons"]), len(st["scans"]), len(PATS)
    xs = np.r_[np.arange(npat), npat + 0.35]
    off = np.linspace(-0.26, 0.10, npers)
    fig = plt.figure(figsize=(183 * MM, 108 * MM))
    gs = fig.add_gridspec(len(CONTRASTS), len(METRICS), left=0.072, right=0.992, top=0.935, bottom=0.165, wspace=0.29, hspace=0.30)
    for i, c in enumerate(CONTRASTS):
        for j, m in enumerate(METRICS):
            ax = fig.add_subplot(gs[i, j])
            e = st["gain"][f"{c}|{m}|GS-single"]
            D = GP[(c, m, "GS-single")]                                # (person, pattern)
            sums = [e["per_pattern"][p]["persons"] for p in PATS] + [e["pattern_mean_persons"]]
            vals = [0.0]
            for k in range(npers):
                yk = np.r_[D[k], D[k].mean()]
                ax.plot(xs[:npat] + off[k], D[k], color=PERSON_COL[k], lw=0.4, alpha=0.6, zorder=2)
                ax.scatter(xs + off[k], yk, s=7, color=PERSON_COL[k], linewidths=0, zorder=4)
                vals += list(yk)
            for x, sm in zip(xs, sums):
                ax.plot([x + 0.30, x + 0.30], sm["ci95"], color=RED, lw=1.0, solid_capstyle="butt", zorder=5)
                ax.scatter([x + 0.30], [sm["mean"]], s=15, marker="D", color=RED, linewidths=0, zorder=6)
                vals += sm["ci95"]
            assert abs(float(D.mean(axis=1).mean()) - sums[-1]["mean"]) < 1e-12
            lo, hi = min(vals), max(vals)
            ax.set_ylim(lo - 0.07 * (hi - lo), hi + 0.20 * (hi - lo))
            for a, p in enumerate(PATS):
                ax.text(xs[a], 0.985, f"{e['per_pattern'][p]['scans']['n_positive']}/{nscan}", transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=5.2, color=INK2)
            ax.axhline(0, color=INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
            ax.axvline(npat - 0.33, color="#cfcfcf", lw=0.5, zorder=1)
            ax.set_xlim(-0.55, xs[-1] + 0.6)
            ax.set_xticks(xs)
            ax.set_xticklabels([PLAB[p] for p in PATS] + ["Pooled"] if i == len(CONTRASTS) - 1 else [])
            ax.tick_params(axis="x", length=0, pad=3)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            ax.set_ylabel(yl[m])
            ax.text(0.0, 1.03, f"{c}, {MNAME[m]}", transform=ax.transAxes, fontsize=6.5, ha="left", va="bottom")
            q = ax.get_position()
            fig.text(q.x0 - 0.064, q.y1 + 0.012, "abcdef"[len(METRICS) * i + j], fontsize=8, fontweight="bold", ha="left", va="bottom")
    hs = [Line2D([], [], marker="o", ms=3, lw=0.5, color=PERSON_COL[k], label=f"Person {k + 1}") for k in range(npers)]
    hs.append(Line2D([], [], marker="D", ms=3.2, lw=0.9, color=RED, label=f"Mean and 95% interval (n = {npers} persons)"))
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), fontsize=5.8, handlelength=1.6, columnspacing=1.6, bbox_to_anchor=(0.53, 0.050))
    fig.text(0.53, 0.022, f"Numbers above the points: scans in which MC-GS is better than GS-single (of {nscan}). "
             "Pooled: the three patterns of a person averaged.", fontsize=5.4, color=INK2, ha="center", va="center")
    save(fig, art, stem)


def fig_slices(st, viol, scans, art, stem):
    """a, b: per-slice PSNR gain over GS-single per scan and pattern; c: share of slices won against GS-single and against
    the non-GS method with the best mean rank"""
    ns, npat, rival = len(scans), len(PATS), st["rival"]
    step = 0.82 / ns
    fig = plt.figure(figsize=(183 * MM, 112 * MM))
    for j, c in enumerate(CONTRASTS):
        ax = fig.add_axes([0.075 + j * 0.495, 0.505, 0.42, 0.395])
        trims = np.array([np.percentile(viol[(s, p, c)], [2.5, 97.5]) for s in scans for p in PATS])
        lo, hi = min(0.0, float(trims[:, 0].min())), float(trims[:, 1].max())     # every violin is drawn whole
        for a, p in enumerate(PATS):
            for k, s in enumerate(scans):
                d = viol[(s, p, c)]
                pos = a + (k - (ns - 1) / 2) * step
                q0, q1, med, q3, q4 = np.percentile(d, [2.5, 25, 50, 75, 97.5])
                yy = np.linspace(q0, q4, 200)                       # density of ALL slices, drawn between the percentiles
                dens = gaussian_kde(d)(yy)
                w = 0.44 * step * dens / dens.max()
                ax.fill_betweenx(yy, pos - w, pos + w, facecolor=SCAN_COL[k], edgecolor=SCAN_COL[k], alpha=0.55, linewidth=0.3)
                ax.plot([pos, pos], [q1, q3], color=INK, lw=0.7, solid_capstyle="round", zorder=3)
                ax.scatter([pos], [med], s=4.5, color="white", edgecolor=INK, lw=0.4, zorder=4)
        ax.axhline(0, color=INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
        pad = 0.06 * (hi - lo)
        ax.set_ylim(lo - pad, hi + 2.6 * pad)
        ax.set_xlim(-0.55, npat - 0.45)
        ax.set_xticks(range(npat))
        ax.set_xticklabels([PLAB[p] for p in PATS])
        ax.tick_params(axis="x", length=0)
        if j == 0:
            ax.set_ylabel("Per-slice PSNR gain of MC-GS\nover GS-single (dB)")
        ax.text(0.012, 0.975, c, transform=ax.transAxes, fontsize=6.5, ha="left", va="top")
        q = ax.get_position()
        fig.text(q.x0 - (0.068 if j == 0 else 0.032), q.y1 + 0.008, "ab"[j], fontsize=8, fontweight="bold", ha="left", va="bottom")
    h = [Line2D([], [], marker="s", ls="", ms=4, mfc=SCAN_COL[k], mec=SCAN_COL[k], alpha=0.75, label=SHORT(s)) for k, s in enumerate(scans)]
    fig.legend(handles=h, loc="upper center", ncol=ns, bbox_to_anchor=(0.53, 0.995), fontsize=6, handletextpad=0.2, columnspacing=1.4)
    cmap = LinearSegmentedColormap.from_list("d", [BLUE, "#ffffff", RED])
    gap, nc, rgap = 0.6, len(CONTRASTS), 0.45
    ax = fig.add_axes([0.20, 0.03, 0.70, 0.36])
    rows = [(o, c) for o in ("GS-single", rival) for c in CONTRASTS]
    ypos = [r + (rgap if r >= nc else 0.0) for r in range(len(rows))]
    for a, p in enumerate(PATS):
        x0 = a * (ns + gap)
        for k, s in enumerate(scans):
            for y, (o, c) in zip(ypos, rows):
                w = 100 * st["slice"][f"{s}|{p}|{c}|{o}"]["head_psnr"]["win_share"]
                ax.add_patch(Rectangle((x0 + k, y), 1, 1, facecolor=cmap(w / 100), edgecolor="white", lw=0.5))
                ax.text(x0 + k + 0.5, y + 0.52, f"{w:.0f}", ha="center", va="center", fontsize=5.6,
                        color="white" if abs(w - 50) > 30 else INK)
            ax.text(x0 + k + 0.5, ypos[-1] + 1.38, SHORT(s), ha="center", va="center", fontsize=5.2, color=INK2)
        ax.text(x0 + ns / 2, -0.4, PLAB[p], ha="center", va="center", fontsize=6)
    for y, (o, c) in zip(ypos, rows):
        ax.text(-0.15, y + 0.52, c, ha="right", va="center", fontsize=6.5)
    for g, o in enumerate(("GS-single", rival)):
        ax.text(-2.1, ypos[g * nc] + nc / 2, f"vs {o}", ha="right", va="center", fontsize=6.5)
    ax.set_xlim(-0.02, npat * ns + (npat - 1) * gap + 0.02)
    ax.set_ylim(ypos[-1] + 1.8, -0.8)
    ax.axis("off")
    fig.text(0.008, 0.03 + 0.36, "c", fontsize=8, fontweight="bold", ha="left", va="top")
    cax = fig.add_axes([0.92, 0.09, 0.011, 0.22])
    cb = matplotlib.colorbar.ColorbarBase(cax, cmap=cmap, norm=matplotlib.colors.Normalize(0, 100), ticks=[0, 25, 50, 75, 100])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=1.5, width=0.4, labelsize=5.5)
    cb.set_label("Slices with MC-GS\nhigher PSNR (%)", fontsize=6)
    save(fig, art, stem)


# ===================================================================== documents
def disclosure(st):
    n, tot = len(st["scans"]), len(SCANS)
    base = (f"{', '.join(SHORT(s) for s in st['scans'])}; {len(st['persons'])} persons; "
            f"persons with two scans: {', '.join('/'.join(SHORT(s) for s in v) for v in st['persons'].values() if len(v) > 1) or 'none'}")
    if n == tot:
        return f"All {tot} test scans ({base})."
    return (f"{n} of the {tot} test scans ({base}). {', '.join(SHORT(s) for s in st['left_out'])} left out by the --scans "
            f"option; the six-scan result is in table_3patterns.md.")


def write_legends(st, order, art, stem):
    dis = disclosure(st)
    n, npers, rival = len(st["scans"]), len(st["persons"]), st["rival"]
    f1, t1 = st["first_total"]
    rest = [o for o in OTHERS if o not in ("GS-single", rival)]
    wmin = {c: min(100 * st["slice"][f"{s}|{p}|{c}|{o}"]["head_psnr"]["win_share"] for s in st["scans"] for p in PATS
                   for o in rest) for c in CONTRASTS}
    pats = ", ".join(PLONG[p] for p in PATS)
    L = [
        f"{stem}_fig1_means: Mean head PSNR, SSIM and NMSE over the {n} scans of every method for the three sampling patterns "
        f"({pats}) at AF 16, T1 (a) and FLAIR (b). Colour: one scale per metric block, darker = better (ZF clipped). Outlined "
        f"bold cell: best method of the column. One seed. {dis}",
        f"{stem}_fig2_ranks: Ranking heat map (form of Wiesenfarth et al., Sci. Rep. 11, 2369 (2021)) for "
        f"{' and '.join(MNAME[m] for m in st['rank_metrics_shown'])}, T1 and FLAIR (panel headings)"
        + ("" if len(st["rank_metrics_shown"]) == len(METRICS) else
           "; " + ", ".join(MNAME[m] for m in METRICS if m not in st["rank_metrics_shown"]) + " gives the same rank as PSNR in every cell and is not drawn")
        + f": number of the {n * len(PATS)} (scan, pattern) cells in which a method takes a rank (1 = best); empty cell = never. "
        f"Methods ordered by their mean rank over all panels. MC-GS is first in {f1} of {t1} columns (cell x contrast x metric). "
        f"The cells are {n} scans of {npers} persons under three patterns and are not independent: the map describes "
        f"consistency. Friedman test over the 11 methods (blocks = persons, permutation p) and Kendall's W are given in the "
        f"statistics file; they show that the methods differ and rank consistently between persons, not that MC-GS beats a "
        f"particular method. {dis}",
    ]
    for m, what in (("head_psnr", "head PSNR"), ("head_ssim", "head SSIM"), ("head_nmse", "head NMSE (relative reduction)")):
        L.append(
            f"{stem}_fig3_gains_{MNAME[m].lower()}: Gain of MC-GS over each of the 10 other methods in {what} for the three "
            f"sampling patterns at AF 16 (columns: {pats}), T1 (a-c) and FLAIR (d-f). Open circle: one person (the scans of one "
            f"person averaged first); red diamond and bar: mean and 95% interval over the persons (t distribution, n = {npers} "
            f"persons, {n} scans). GS-single has its own axis. Numbers at the right: scans in which MC-GS is better, of {n}. "
            f"Dashed line: no difference. Rows in one order for all panels: the PSNR gain averaged over the patterns and the two "
            f"contrasts. The exact two-sided Wilcoxon signed-rank p cannot be below {2 / 2 ** npers:.4g} with {npers} persons, "
            f"so no pairwise p value is shown. {dis}")
    L.append(
        f"{stem}_fig4_slices: a, b, Per-slice head PSNR gain of MC-GS over GS-single for every scan and sampling pattern "
        f"(slices whose head covers at least 5% of the slice, three planes pooled), T1 (a) and FLAIR (b). Dot, median; bar, "
        f"interquartile range; violin, kernel density of all slices drawn between the 2.5 and 97.5 percentiles, every violin "
        f"scaled to the same width. c, Share of slices (%) on which MC-GS has the higher PSNR than GS-single and than {rival} "
        f"(the non-GS method with the best mean rank), per scan and pattern. Against each of the eight other methods this "
        f"share is at least {wmin['T1']:.0f}% (T1) and {wmin['FLAIR']:.0f}% (FLAIR) in every scan and pattern (source data). "
        f"Slices of one volume are not independent: this shows the consistency within a scan, not a significance test. {dis}")
    for m, what in (("head_psnr", "head PSNR"), ("head_ssim", "head SSIM"), ("head_nmse", "head NMSE (logarithmic axis)")):
        L.append(
            f"{stem}_fig5_methods_{MNAME[m].lower()}: {what[0].upper() + what[1:]} of all 11 methods for the three sampling "
            f"patterns at AF 16 (columns: {pats}), T1 (a-c) and FLAIR (d-f). Coloured dot: one person (the scans of one person "
            f"averaged first); thin line: the same person through the methods; diamond and bar: mean and 95% interval over the "
            f"persons (t distribution, n = {npers} persons, {n} scans); number at the right: that mean. MC-GS in red. Rows in "
            f"one order for all panels (MC-GS, GS-single, then the other methods by the PSNR gain of MC-GS over them). Panel "
            f"heading: Friedman test over the 11 methods with the persons as blocks (chi-squared, Kendall's W, permutation p, "
            f"{NPERM} permutations); it shows that the methods differ and rank consistently between persons, not that MC-GS "
            f"beats a particular method. The intervals describe the spread between persons, which is larger than the "
            f"differences between the leading methods; the comparison between methods is paired (lines) and is quantified in "
            f"{stem}_fig3_gains_{MNAME[m].lower()}. {dis}")
    L.append(
        f"{stem}_fig6_table: Head PSNR, SSIM and NMSE (mean ± s.d. over the {n} test scans, s.d. with n - 1) of all 11 methods "
        f"for the three sampling patterns at AF 16 ({pats}), T1 (upper block) and FLAIR (lower block). NMSE in units of 10^-2. "
        f"Bold: best method of the column within a contrast; underlined: second best. The s.d. is the spread between the scans "
        f"({npers} persons; two persons have two scans each) and is larger than the differences between the leading methods; "
        f"the paired comparison is in {stem}_fig3_gains_*. {dis}")
    ncell = n * len(PATS) * len(CONTRASTS)
    pm, ps = st["profile"]["head_psnr|MC-GS"], st["profile"]["head_ssim|MC-GS"]
    L.append(
        f"{stem}_fig7_robust: Consistency of MC-GS over the three sampling patterns at AF 16 ({pats}). a, b, Share of the "
        f"{ncell} cells (scan x pattern x contrast) in which a method lies within a given distance of the best method of the "
        f"cell, for head PSNR (a) and head SSIM (b); the distance is 0 for the best method of a cell (dot on the left axis: "
        f"share of cells in which the method is the best). Horizontal axis linear up to {PROF[0][2]:g} dB (a) and "
        f"{PROF[1][2]:g} (b), logarithmic beyond. MC-GS is the best in {pm['best']} (PSNR) and {ps['best']} (SSIM) of the "
        f"{ncell} cells and is never further than {pm['max']:.2f} dB and {ps['max']:.3f} from the best method. NMSE gives "
        f"the same order as PSNR in every cell. c, Scans in which MC-GS is better than each other method, per pattern and "
        f"contrast (of {n}); right of each block: of all {ncell} cells. d, PSNR gain of MC-GS over each other method with the "
        f"three patterns pooled (the scans and patterns of one person averaged first): open circle, one person; red diamond "
        f"and bar, mean and 95% interval over the persons (t distribution, n = {npers}); GS-single has its own axis; rows as "
        f"in c. The cells are {n} scans of {npers} persons under three patterns and are not independent: a-c describe "
        f"consistency and are not significance tests. One seed. {dis}")
    L.append(
        f"{stem}_fig8_joint_gain: Gain of MC-GS over GS-single (the same Gaussian representation fitted to each contrast "
        f"alone) for the three sampling patterns at AF 16 and with the patterns pooled, T1 (a-c) and FLAIR (d-f), in head "
        f"PSNR, SSIM and NMSE (relative reduction). Coloured dot: one person (the scans of one person averaged first); thin "
        f"line: the same person through the patterns; red diamond and bar: mean and 95% interval over the persons (t "
        f"distribution, n = {npers} persons, {n} scans). Numbers above: scans in which MC-GS is better, of {n}. Dashed line: "
        f"no difference. The exact two-sided Wilcoxon signed-rank p cannot be below {2 / 2 ** npers:.4g} with {npers} "
        f"persons, so no p value is shown. One seed. {dis}")
    hx = st["extra"][XMETRIC]
    hdef = ("HFEN: the reconstruction error after a 3-D Laplacian-of-Gaussian filter (sigma = 1.5 voxels, 15-point kernel per "
            "axis), 2-norm over the head mask, relative to the equally filtered reference (definition of Ravishankar and "
            "Bresler, IEEE TMI 30, 1028 (2011), with a 3-D filter); lower is better")
    L.append(
        f"{stem}_fig9_hfen_gains: Relative reduction of the high-frequency error norm (HFEN) by MC-GS against each of the 10 "
        f"other methods for the three sampling patterns at AF 16 (columns: {pats}), T1 (a-c) and FLAIR (d-f). {hdef}. Open "
        f"circle: one person (the scans of one person averaged first); red diamond and bar: mean and 95% interval over the "
        f"persons (t distribution, n = {npers} persons, {n} scans). GS-single has its own axis. Numbers at the right: scans in "
        f"which MC-GS has the lower HFEN, of {n}. Dashed line: no difference. MC-GS has the lowest HFEN in "
        f"{hx['first_total'][0]} of {hx['first_total'][1]} cells (scan x pattern x contrast). No p value is shown (see "
        f"{stem}_fig3_gains_psnr). One seed. {dis}")
    L.append(
        f"{stem}_fig9_hfen_methods: HFEN of all 11 methods for the three sampling patterns at AF 16 (columns: {pats}), T1 "
        f"(a-c) and FLAIR (d-f). {hdef}. Symbols, row order and panel headings as in {stem}_fig5_methods_psnr. {dis}")
    (art / f"{stem}_legends.txt").write_text("\n\n".join(L) + "\n", encoding="utf-8")


def write_csv(st, V, art, stem):
    rows = ["scan,person,pattern,contrast,method,head_psnr,head_ssim,head_nmse,head_hfen"]
    for si, s in enumerate(st["scans"]):
        for a, p in enumerate(PATS):
            for c in CONTRASTS:
                for i, l in enumerate(LABELS):
                    rows.append(f"{s},{SCANS[s]['person']},{p},{c},{l}," + ",".join(f"{V[c][m][si, a, i]:.8g}" for m in list(METRICS) + [XMETRIC]))
    (art / f"{stem}_source_volume.csv").write_text("\n".join(rows) + "\n")
    rows = ["scan,pattern,contrast,other_method,metric,n_slices,median,q1,q3,mean,win_share"]
    for k, ent in st["slice"].items():
        s, p, c, o = k.split("|")
        for m in METRICS:
            e = ent[m]
            rows.append(f"{s},{p},{c},{o},{MNAME[m]},{e['n']},{e['median']:.6g},{e['q1']:.6g},{e['q3']:.6g},{e['mean']:.6g},{e['win_share']:.6f}")
    (art / f"{stem}_source_slice.csv").write_text("\n".join(rows) + "\n")
    rows = ["contrast,metric,pattern,other_method,mean_persons,ci95_low,ci95_high,persons_positive,n_persons,scans_positive,n_scans,"
            "wilcoxon_p_persons,wilcoxon_p_scans"]
    for k, g in st["gain"].items():
        c, m, o = k.split("|")
        for p in PATS:
            e = g["per_pattern"][p]
            pp, ss = e["persons"], e["scans"]
            rows.append(f"{c},{MNAME[m]},{p},{o},{pp['mean']:.6g},{pp['ci95'][0]:.6g},{pp['ci95'][1]:.6g},{pp['n_positive']},{pp['n']},"
                        f"{ss['n_positive']},{ss['n']},{pp['wilcoxon_p_exact']:.4g},{ss['wilcoxon_p_exact']:.4g}")
    for k, g in st["gain"].items():
        c, m, o = k.split("|")
        pp, ss = g["pattern_mean_persons"], g["pattern_mean_scans"]
        rows.append(f"{c},{MNAME[m]},pooled,{o},{pp['mean']:.6g},{pp['ci95'][0]:.6g},{pp['ci95'][1]:.6g},{pp['n_positive']},{pp['n']},"
                    f"{ss['n_positive']},{ss['n']},{pp['wilcoxon_p_exact']:.4g},{ss['wilcoxon_p_exact']:.4g}")
    (art / f"{stem}_source_gain.csv").write_text("\n".join(rows) + "\n")
    rows = ["metric,method,n_cells,best_cells,median_distance,max_distance,within(threshold:cells)"]
    for k, e in st["profile"].items():
        m, l = k.split("|")
        rows.append(f"{MNAME[m]},{l},{e['n_cells']},{e['best']},{e['median']:.6g},{e['max']:.6g}," + " ".join(f"{t}:{v}" for t, v in e["within"].items()))
    (art / f"{stem}_source_profile.csv").write_text("\n".join(rows) + "\n")
    rows = ["metric,other_method,pattern,contrast,scans_won_by_mcgs,n_scans"]
    for k, (w, nn) in st["wins"].items():
        m, o, p, c = k.split("|")
        rows.append(f"{MNAME[m]},{o},{p},{c},{w},{nn}")
    (art / f"{stem}_source_wins.csv").write_text("\n".join(rows) + "\n")
    rows = ["contrast,metric,pattern,method,mean_persons,ci95_low,ci95_high," + ",".join(f"person{k + 1}" for k in range(len(st["persons"])))]
    for m in st["method_person"]:
        for k, e in st["method_person"][m].items():
            c, p, l = k.split("|")
            rows.append(f"{c},{MNAME[m]},{p},{l},{e['mean']:.8g},{e['ci95'][0]:.8g},{e['ci95'][1]:.8g}," + ",".join(f"{v:.8g}" for v in e["persons"]))
    (art / f"{stem}_source_method_person.csv").write_text("\n".join(rows) + "\n")
    rows = ["contrast,pattern,method," + ",".join(f"{MNAME[m].lower()}_mean,{MNAME[m].lower()}_sd" for m in METRICS) + ",n_scans,nmse_unit"]
    for c in CONTRASTS:
        for p in PATS:
            for l in LABELS:
                rows.append(f"{c},{p},{l}," + ",".join(f"{st['table_mean_sd'][f'{c}|{p}|{m}']['mean'][l]:.8g},{st['table_mean_sd'][f'{c}|{p}|{m}']['sd'][l]:.8g}"
                                                      for m in METRICS) + f",{len(st['scans'])},1e-2")
    (art / f"{stem}_source_table.csv").write_text("\n".join(rows) + "\n")


def table_md(st):
    fm = {"head_psnr": "{:.2f}", "head_ssim": "{:.3f}", "head_nmse": "{:.2f}"}
    L = [f"## 5a. 统计表：平均 ± 标准差（{len(st['scans'])} 次扫描，标准差用 n − 1；NMSE 单位 10⁻²）", ""]
    for c in CONTRASTS:
        L += [f"### {c}", "", "| 方法 | " + " | ".join(f"{PZH[p]} {MNAME[m]}" for p in PATS for m in METRICS) + " |",
              "|---|" + "---|" * (len(PATS) * len(METRICS))]
        for l in LABELS:
            cells = []
            for p in PATS:
                for m in METRICS:
                    e = st["table_mean_sd"][f"{c}|{p}|{m}"]
                    best = (max if HIGHER[m] else min)(e["mean"], key=e["mean"].get)
                    t = f"{fm[m].format(e['mean'][l])} ± {fm[m].format(e['sd'][l])}"
                    cells.append(f"**{t}**" if l == best else t)
            L.append(f"| {l} | " + " | ".join(cells) + " |")
        L.append("")
    return L


def robust_md(st, order):
    npers = len(st["persons"])
    ncell = st["profile"]["head_psnr|MC-GS"]["n_cells"]
    rows = ["MC-GS", "GS-single"] + list(order)
    L = [f"## 5b. 换掩膜后的稳定性：与最优方法的距离（{ncell} 个单元 = 扫描 × 掩膜 × 对比度）", "",
         "| 方法 | PSNR 第一 | ≤ 0.1 dB | ≤ 0.5 dB | ≤ 1 dB | 最大距离（dB） | SSIM 第一 | ≤ 0.005 | ≤ 0.01 | 最大距离 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for l in rows:
        a, b = st["profile"][f"head_psnr|{l}"], st["profile"][f"head_ssim|{l}"]
        L.append(f"| {l} | {a['best']} | {a['within']['0.1']} | {a['within']['0.5']} | {a['within']['1']} | {a['max']:.2f} | "
                 f"{b['best']} | {b['within']['0.005']} | {b['within']['0.01']} | {b['max']:.3f} |")
    L += ["", "距离 = 该单元里最优方法的数值减去这个方法的数值。NMSE 的名次在每个单元里都与 PSNR 相同。单元之间不独立，这里只描述一致性。", "",
          f"MC-GS 胜出的单元数（共 {ncell} 个）：", "", "| 对照 | PSNR | SSIM |", "|---|---|---|"]
    for o in rows[1:]:
        w = {m: sum(v[0] for k, v in st["wins"].items() if k.startswith(f"{m}|{o}|")) for m in ("head_psnr", "head_ssim")}
        L.append(f"| {o} | {w['head_psnr']} / {ncell} | {w['head_ssim']} / {ncell} |")
    fmtv = {"head_psnr": "{:+.3f}", "head_ssim": "{:+.4f}", "head_nmse": "{:+.2f}"}
    L += ["", f"## 5c. 三种掩膜合并后的增益（同一个人的扫描和掩膜先取平均；n = {npers} 人）", "",
          "| 对照 | 对比度 | 指标 | 平均差 | 95% 区间 | 为正的人 |", "|---|---|---|---|---|---|"]
    for o in rows[1:3]:
        for c in CONTRASTS:
            for m in METRICS:
                q = st["gain"][f"{c}|{m}|{o}"]["pattern_mean_persons"]
                L.append(f"| {o} | {c} | {MNAME[m]}{'（相对降低 %）' if m == 'head_nmse' else ''} | {fmtv[m].format(q['mean'])} | "
                         f"{fmtv[m].format(q['ci95'][0])} 到 {fmtv[m].format(q['ci95'][1])} | {q['n_positive']} / {q['n']} |")
    L += ["", "其余 8 个方法的合并增益在 `masks_*_source_gain.csv`（pattern = pooled）。", ""]
    return L


def hfen_md(st):
    m, n, npers, rival = XMETRIC, len(st["scans"]), len(st["persons"]), st["rival"]
    ex = st["extra"][m]
    L = ["## 5d. 高频误差 HFEN（越低越好）", "",
         "定义：重建误差经三维 LoG 滤波（σ = 1.5 体素，每轴 15 点）后在头部掩膜内的 2-范数，除以参考图像同样滤波后的 2-范数"
         "（Ravishankar 和 Bresler 2011 的定义，这里用三维滤波）。定义在算出任何 HFEN 数值之前写定（`stats_hfen.py` 开头）。"
         "参考图像、头部掩膜、体数据文件与评分程序完全相同（每个体数据重算头部 PSNR 并与 table.json 核对）。", "",
         f"{ex['first_total'][1]} 列（扫描 × 掩膜 × 对比度）中 MC-GS 的 HFEN 最低 {ex['first_total'][0]} 列。", "",
         "| 掩膜 | 对比度 | MC-GS 第一 | 不是第一的扫描（名次） |", "|---|---|---|---|"]
    for p in PATS:
        for c in CONTRASTS:
            nf = "，".join(f"{SHORT(s)} 第 {r}" for s, r in ex["mcgs_rank"][f"{p}|{c}"].items() if r != 1) or "无"
            L.append(f"| {PZH[p]} | {c} | {ex['first_counts'][f'{p}|{c}'][0]} / {n} | {nf} |")
    L += ["", f"平均 ± 标准差（{n} 次扫描，n − 1）：", ""]
    for c in CONTRASTS:
        L += [f"### {c}", "", "| 方法 | " + " | ".join(PZH[p] for p in PATS) + " |", "|---|" + "---|" * len(PATS)]
        for l in LABELS:
            cells = []
            for p in PATS:
                mu, sd = ex["mean"][f"{p}|{c}"], ex["sd"][f"{p}|{c}"]
                t = f"{mu[l]:.3f} ± {sd[l]:.3f}"
                cells.append(f"**{t}**" if l == min(mu, key=mu.get) else t)
            L.append(f"| {l} | " + " | ".join(cells) + " |")
        L.append("")
    L += [f"MC-GS 的 HFEN 相对降低（%；同一个人的扫描先取平均，n = {npers} 人）：", "",
          "| 掩膜 | 对比度 | 对照 | 平均 | 95% 区间 | 为正的人 | 为正的扫描 |", "|---|---|---|---|---|---|---|"]
    for p in list(PATS) + ["pooled"]:
        for c in CONTRASTS:
            for o in ("GS-single", rival):
                g = st["gain"][f"{c}|{m}|{o}"]
                q, a = (g["pattern_mean_persons"], g["pattern_mean_scans"]) if p == "pooled" else (g["per_pattern"][p]["persons"], g["per_pattern"][p]["scans"])
                L.append(f"| {'三种掩膜合并' if p == 'pooled' else PZH[p]} | {c} | {o} | {q['mean']:+.2f} | {q['ci95'][0]:+.2f} 到 {q['ci95'][1]:+.2f} | "
                         f"{q['n_positive']} / {q['n']} | {a['n_positive']} / {a['n']} |")
    L.append("")
    return L


def write_md(st, order, art, stem):
    n, npers, rival = len(st["scans"]), len(st["persons"]), st["rival"]
    fmtv = {"head_psnr": "{:+.3f}", "head_ssim": "{:+.4f}", "head_nmse": "{:+.2f}"}
    unit = {"head_psnr": "dB", "head_ssim": "", "head_nmse": "%"}
    pv = lambda x: "< 0.0001" if x < 1e-4 else format(x, ".4f")
    L = [f"# 测试集三种采样掩膜（AF16，T1 + FLAIR）：{n} 次扫描、{npers} 个人的统计", "",
         f"> 由 `{CS.RESULTS_REL}/stats_masks.py` 生成。分析方案写在脚本开头（沿用加速倍数研究的方案，把加速倍数换成采样掩膜）。", "",
         f"**范围：** {'、'.join(SHORT(s) for s in st['scans'])}（{npers} 个人；vol2 与 vol6 是同一个人，vol4 与 vol7 是同一个人）。"
         "变密度泊松取自加速倍数研究的 AF16 结果，均匀密度和伪径向取自本研究；两边用同一套评分程序。", ""]
    if st["left_out"]:
        L += [f"**注意：** {'、'.join(SHORT(s) for s in st['left_out'])} 没有计入（`--scans` 选项）。", ""]
    L += ["## 1. MC-GS 是否第一", "",
          f"{st['first_total'][1]} 列（扫描 × 掩膜 × 对比度 × 指标）中 MC-GS 第一 {st['first_total'][0]} 列。", "",
          "| 掩膜 | 对比度 | PSNR | SSIM | NMSE |", "|---|---|---|---|---|"]
    for p in PATS:
        for c in CONTRASTS:
            L.append(f"| {PZH[p]} | {c} | " + " | ".join("{} / {}".format(*st["first_counts"][f"{p}|{c}|{m}"]) for m in METRICS) + " |")
    L += ["", "MC-GS 不是第一的列（名次）：", ""]
    nf = [f"- {PZH[p]} {c} {MNAME[m]}：" + "，".join(f"{SHORT(s)} 第 {r}" for s, r in st["mcgs_rank"][f"{p}|{c}|{m}"].items() if r != 1)
          for p in PATS for c in CONTRASTS for m in METRICS if any(r != 1 for r in st["mcgs_rank"][f"{p}|{c}|{m}"].values())]
    L += nf or ["- 无"]
    L += ["", "## 2. 11 个方法的整体检验（Friedman，区组 = 人）", "",
          "| 对比度 | 指标 | 掩膜 | χ² | Kendall W | 置换 p | MC-GS 平均名次 |", "|---|---|---|---|---|---|---|"]
    for c in CONTRASTS:
        for m in METRICS:
            e = st["friedman"][f"{c}|{m}"]
            for name, x in [(PZH[p], e["per_pattern"][p]["persons"]) for p in PATS] + [("三种掩膜平均", e["pattern_mean"]["persons"])]:
                L.append(f"| {c} | {MNAME[m]} | {name} | {x['chi2']:.1f} | {x['kendall_w']:.3f} | {pv(x['p_perm'])} | {x['mean_rank']['MC-GS']:.2f} |")
    L += ["", f"区组数 N = {npers}（人），方法数 k = {len(LABELS)}，置换 p 的下限是 1 / {NPERM + 1}。"
          "这个检验说明 11 个方法有差别、各人之间名次一致，不说明 MC-GS 胜过某个特定方法。按扫描为区组的结果在 json 里。", "",
          "## 3. MC-GS 对其余 10 个方法，分掩膜（同一个人的扫描先取平均；单位是人）", ""]
    for m in METRICS:
        L += [f"### {MNAME[m]}{'（相对降低 %）' if m == 'head_nmse' else '（' + unit[m] + '）' if unit[m] else ''}", "",
              f"| 掩膜 | 对比度 | 对照 | 平均差（按人） | 95% 区间（t，n = {npers} 人） | 为正的人 | 为正的扫描 |", "|---|---|---|---|---|---|---|"]
        for p in PATS:
            for c in CONTRASTS:
                for o in ["GS-single"] + order[::-1]:
                    e = st["gain"][f"{c}|{m}|{o}"]["per_pattern"][p]
                    a, q = e["scans"], e["persons"]
                    L.append(f"| {PZH[p]} | {c} | {o} | {fmtv[m].format(q['mean'])} | {fmtv[m].format(q['ci95'][0])} 到 {fmtv[m].format(q['ci95'][1])} | "
                             f"{q['n_positive']} / {q['n']} | {a['n_positive']} / {a['n']} |")
        L.append("")
    L += [f"{npers} 个人时精确双侧 Wilcoxon p 最小是 {2 / 2 ** npers:.3f}，任何成对检验都到不了 0.05，"
          "所以结论靠效应量和一致性，不写显著性。95% 区间包含 0 的行，表示这一项上 MC-GS 的优势没有被 4 个人的数据确认。", "",
          "## 4. 逐层面（只在一次扫描之内）", "", "MC-GS 的 PSNR 高于对照的层面占比（6 次扫描的最小值到最大值）：", "",
          "| 对照 | 掩膜 | T1 | FLAIR |", "|---|---|---|---|"]
    for o in ["GS-single", rival]:
        for p in PATS:
            row = []
            for c in CONTRASTS:
                w = [100 * st["slice"][f"{s}|{p}|{c}|{o}"]["head_psnr"]["win_share"] for s in st["scans"]]
                row.append(f"{min(w):.0f}% 到 {max(w):.0f}%")
            L.append(f"| {o} | {PZH[p]} | {row[0]} | {row[1]} |")
    L += ["", f"{rival} 是除两个 GS 方法之外平均名次最好的方法。同一体积的层面彼此不独立，这里只说明一次扫描之内的一致性，不做显著性检验。", "",
          "## 5. 限制", "", f"- {npers} 个人，{n} 次扫描。", "- 一个随机种子。",
          "- 所有设置取自调参病例，没有在测试扫描上调参；真值只用于评分。",
          "- 三种掩膜用的是同一批扫描，掩膜之间不独立。",
          ""]
    L += table_md(st)
    L += robust_md(st, order)
    L += hfen_md(st)
    L += ["## 6. 图", "",
          f"`{stem}_fig1_means`、`_fig2_ranks`、`_fig3_gains_psnr` / `_ssim` / `_nmse`、`_fig4_slices`、`_fig5_methods_psnr` / `_ssim` / `_nmse`（全部 11 个方法的数值，按人）、`_fig6_table`（统计表：PSNR、SSIM、NMSE 的平均 ± 标准差，按扫描）、`_fig7_robust`（与最优方法的距离曲线、胜出扫描数、三种掩膜合并的增益）、`_fig8_joint_gain`（对 GS-single 的增益，分掩膜和合并）、`_fig9_hfen_gains` / `_fig9_hfen_methods`（高频误差 HFEN）（PNG 600 dpi + PDF，存服务器，不入库）；"
          f"图注在 `{stem}_legends.txt`。"]
    (art / f"{stem}.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scans", nargs="+", choices=list(SCANS), default=list(SCANS))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--save_dir", default="", help="server folder for a checksum-verified copy of everything written")
    args = ap.parse_args()
    scans = [s for s in SCANS if s in args.scans]
    tag = args.tag or ("all" if len(scans) == len(SCANS) else f"n{len(scans)}")
    stem = f"masks_{tag}"
    art = Path(os.environ.get("MCGS_ARTIFACT_DIR", "masks_out")).resolve()
    art.mkdir(parents=True, exist_ok=True)
    cells = gather()
    st, V, R, GP, viol = analyse(cells, scans)
    analyse_extra(st, V, R, GP, gather_hfen(), scans)
    if len(scans) == len(SCANS):                    # the rank-1 counts must equal the stored three-pattern table
        ref = json.load(open(HERE / "table_3patterns.json"))["summary"]
        for p in PATS:
            for c in CONTRASTS:
                assert ref[f"{p}:{c}"]["n_complete"] == len(SCANS), (p, c)
                for m in METRICS:
                    assert st["first_counts"][f"{p}|{c}|{m}"][0] == ref[f"{p}:{c}"][m]["first"], (p, c, m)
        log("rank-1 counts equal table_3patterns.json")
    style()
    fig_means(V, art, f"{stem}_fig1_means")
    st["rank_order"], st["rank_metrics_shown"] = fig_ranks(R, scans, art, f"{stem}_fig2_ranks")
    order = forest_order(st)
    for m in METRICS:
        fig_gains(st, GP, m, order, art, f"{stem}_fig3_gains_{MNAME[m].lower()}")
    fig_slices(st, viol, scans, art, f"{stem}_fig4_slices")
    st["forest_order"] = order
    st["method_rows"] = ["MC-GS", "GS-single"] + list(order)
    st["profile"], st["wins"] = fig_robust(st, V, GP, order, art, f"{stem}_fig7_robust")
    fig_joint(st, GP, art, f"{stem}_fig8_joint_gain")
    st["table_mean_sd"] = fig_table(st, V, art, f"{stem}_fig6_table")
    st["method_person"] = {m: fig_methods(st, V, m, order, art, f"{stem}_fig5_methods_{MNAME[m].lower()}") for m in METRICS}
    fig_gains(st, GP, XMETRIC, order, art, f"{stem}_fig9_hfen_gains")
    st["method_person"][XMETRIC] = fig_methods(st, V, XMETRIC, order, art, f"{stem}_fig9_hfen_methods")
    st["disclosure"] = disclosure(st)
    (art / f"{stem}_stats.json").write_text(json.dumps(st, indent=1))
    write_csv(st, V, art, stem)
    write_legends(st, order, art, stem)
    write_md(st, order, art, stem)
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
            assert sha256(f) == sha256(t), f.name
        (dst / f"{stem}_sha256.txt").write_text("".join(f"{sha256(f)}  {f.name}\n" for f in sorted(art.glob(f"{stem}*"))))
        log(f"copied to {dst} (checksums verified)")
    log(f"MC-GS first in {st['first_total'][0]} / {st['first_total'][1]} columns of {len(scans)} scans; rival {st['rival']}")
    log("MASKS_DONE")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colorbar
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from scipy.stats import gaussian_kde, rankdata
    from scipy.stats import t as tdist
    main()
