#!/usr/bin/env python3
"""stats_seed.py -- second random seed of MC-GS and GS-single on the test scans (three sampling patterns, AF 16).

Question: is the gain of joint modelling (MC-GS over GS-single) larger than the change from one training seed to another?

Runs
  seed 42 = the runs of the two studies (this one: uniform density and pseudo-radial; ../t1flair_af_testset_20261121 at
            AF 16: variable-density Poisson);
  seed 7  = run_gs_seed.py: per row the same command and yaml with --set training.seed=7, outputs in OUT/seed_runs/.
  Only MC-GS and GS-single have a second seed. The nine other methods have one run each.

ANALYSIS PLAN (fixed on 2026-11-28, before any seed-7 volume was scored. Known at that time: all seed-42 results, and the
head PSNR that the trainer printed for two 30-iteration smoke rows.)
  Scoring. Every volume of both seeds goes through collect_stats.eval_scan of the study the row belongs to (the same
    reference, head mask and metric code as the tables), cached in OUT/stats_cache_seed (a new folder; the studies'
    stats_cache folders are not touched). The seed-42 values must equal that study's table.json.
  Scans used. A scan enters when all nine seed-7 rows of the scan are done (3 patterns x joint / single T1 / single FLAIR).
    A scan with fewer rows is left out completely and is named. A cell = (scan, pattern, contrast).
  Units of a difference ("improvement"): PSNR in dB, SSIM absolute, NMSE as relative reduction in %; positive = better.
  1. Change from seed to seed, per method, contrast and metric: d = improvement of the seed-7 run over the seed-42 run of
     the same cell. Mean, s.d. and largest |d| over the cells; run-to-run s.d. of ONE run, s_run = sqrt(mean(d^2) / 2).
  2. Gain of MC-GS over GS-single for the four pairings (MC-GS seed a, GS-single seed b), a, b in {42, 7}. Per cell:
     g42 = (42, 42), g7 = (7, 7), seed mean = (g42 + g7) / 2. Counted: cells with g42 > 0, with g7 > 0, and with MC-GS
     better in all four pairings.
  3. Run-to-run s.d. of ONE gain, s_gain = sqrt(mean((g7 - g42)^2) / 2) over the cells of a contrast; the mean gain is
     also given in units of s_gain.
  4. Person level (the independent unit: a person's scans averaged first; per pattern and with the patterns averaged):
     gain at seed 42, at seed 7 and as seed mean; mean, s.d., 95 % t interval over the persons, persons with a positive
     gain. No p value (with four persons an exact signed-rank p cannot be below 0.125).
  5. Rank of MC-GS among the 11 methods when the seed-7 volumes take the place of the seed-42 volumes of MC-GS and
     GS-single (the other nine unchanged): columns (cell x metric) with MC-GS first at seed 42 and at seed 7, same cells.
  Every number is reported, whatever it shows. Two seeds give a rough estimate of the run-to-run spread, not a precise one.

Figures (183 mm wide, 5-7 pt sans-serif, lower-case bold panel letters, no in-figure title, 600 dpi PNG + vector PDF):
  fig1  a-c gain at seed 7 against gain at seed 42 per cell; d-f change between the seeds of MC-GS and of GS-single next
        to the gain, per cell
  fig2  gain over GS-single per person at the two seeds, per pattern and pooled

  gpu.py run --cpu -- @python autoresearch/diffmask_testset_20261122/stats_seed.py [--save_dir <server folder>]
  ... --selfcheck    the seed-42 volumes in the place of the seed-7 volumes: every change must be exactly zero (tests the
                     reading, scoring and drawing; the stem is seedcheck, nothing of it is a result)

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
IS_CHILD = len(sys.argv) > 2 and sys.argv[1] == "--child"
sys.path.insert(0, sys.argv[2] if IS_CHILD else str(HERE))     # the study whose rows are read: its modules come first
GS = ("MC-GS", "GS-single")
KINDS = ("joint", "singleT1", "singleFLAIR")
log = lambda *a: print(*a, flush=True)


# ===================================================================== one study, in its own process
def child():
    study, outp, afs, seed_root, cache_dir, seed, same = (sys.argv[2], sys.argv[3], json.loads(sys.argv[4]), Path(sys.argv[5]),
                                                          sys.argv[6], int(sys.argv[7]), sys.argv[8] == "1")
    import multiprocessing as mp
    import collect_stats as CS
    import run_gs as RG
    import ts_common as TS
    for mod in (CS, RG, TS):
        assert Path(mod.__file__).resolve().parent == Path(study).resolve(), mod.__file__
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    table = json.load(open(Path(study) / "table.json"))["cells"]
    roots = {42: TS.OUT, seed: TS.OUT if same else seed_root}

    def entry(sd, row, label, c):
        p = RG.row_paths(roots[sd], row)
        s = json.load(open(p["score"]))
        if sd == 42 or same:
            assert not any("training.seed" in a for a in s["argv"]), (row, s["argv"])
        else:
            assert f"training.seed={seed}" in s["argv"], (row, s["argv"])
        if s["plain_name"] == c:
            blk = s["plain"]
        else:
            assert label == "MC-GS" and s["contrast_name"] == c, (row, s["plain_name"], s["contrast_name"])
            blk = s["contrast"]
        slot = ("recT1_complex" if c == "T1" else "recFL_complex") if label == "MC-GS" else "recT1_complex"
        return str(p["outs"][3]), slot, dict(head_psnr=blk["head_psnr"], head_ssim=blk["head_ssim"], nmse=blk["nmse"])

    tasks, tags, blocks = {}, {}, {}
    for scan in TS.SCANS:
        for af in afs:
            rows = {k: f"{scan}:{af}:{k}" for k in KINDS}
            n = sum(RG.row_state(roots[seed], r) == "done" and RG.row_paths(roots[seed], r)["outs"][3].exists() for r in rows.values())
            blocks[f"{scan}|{af}"] = n
            if n < len(KINDS):
                continue
            for sd in (42, seed):
                for label in GS:
                    for c in CS.CONTRASTS:
                        file, slot, logged = entry(sd, rows["joint"] if label == "MC-GS" else rows[f"single{c}"], label, c)
                        tasks.setdefault(scan, []).append((af, c, label, file, slot, logged))
                        tags.setdefault(scan, []).append(sd)
    jobs = [(s, t, cache_dir) for s, t in tasks.items()]
    cells, worst = {}, 0.0
    if jobs:
        with mp.get_context("spawn").Pool(min(6, len(jobs))) as pool:
            res = pool.map(CS._worker, jobs, chunksize=1)
        for (scan, t, _), rr in zip(jobs, res):
            assert len(rr) == len(t) == len(tags[scan])
            bad = {r["af"] for r in rr if "error" in r}
            for af in bad:                              # a volume still being written: the whole block waits
                blocks[f"{scan}|{af}"] = "unreadable"
            for r, sd in zip(rr, tags[scan]):
                if r["af"] in bad:
                    continue
                k = f"{scan}|{r['af']}|{r['contrast']}"
                cell = cells.setdefault(k, dict(scan=scan, af=r["af"], contrast=r["contrast"], runs={l: {} for l in GS}, logged={l: {} for l in GS},
                                                table={l: {m: table[k]["methods"][l][m] for m in CS.METRICS} for l in CS.LABELS}))
                cell["runs"][r["label"]][str(sd)] = {m: r["rc"][m] for m in CS.METRICS}
                cell["logged"][r["label"]][str(sd)] = r["logged"]
                if sd == 42:
                    worst = max(worst, max(abs(r["rc"][m] - table[k]["methods"][r["label"]][m]) for m in CS.METRICS))
    assert worst < 1e-6, f"seed-42 values differ from table.json by {worst}"
    json.dump(dict(labels=list(CS.LABELS), cells=cells, blocks=blocks, worst=worst), open(outp, "w"))
    log(f"CHILD_OK cells {len(cells)}; blocks {json.dumps(blocks)}; largest difference of the seed-42 values from table.json {worst:.3g}")


# ===================================================================== parent: data
def gather(seed, same):
    tmp = Path(tempfile.mkdtemp(prefix="stats_seed_"))
    cells, blocks, worst = {}, {}, 0.0
    for name, d, take in (("own", HERE, {"uniform": "uniform", "radial": "radial"}), ("af", AFDIR, {16: "vdpoisson"})):
        f = tmp / f"{name}.json"
        o = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", str(d), str(f), json.dumps(list(take)),
                            str(SEED_ROOT / f"seed{seed}_{name}"), str(OUT / "stats_cache_seed"), str(seed), "1" if same else "0"],
                           cwd=str(d), capture_output=True, text=True)
        assert o.returncode == 0, (name, o.stderr[-3000:])
        log(name, [l for l in o.stdout.splitlines() if l.startswith("CHILD_OK")][0])
        got = json.load(open(f))
        assert got["labels"] == list(LABELS), "the two studies list different methods"
        worst = max(worst, got["worst"])
        for c in got["cells"].values():
            cells[f"{c['scan']}|{take[c['af']]}|{c['contrast']}"] = c
        for k, n in got["blocks"].items():
            s, af = k.split("|")
            blocks.setdefault(s, {})[take[int(af) if name == "af" else af]] = n
    shutil.rmtree(tmp)
    scans = [s for s in SCANS if all(f"{s}|{p}|{c}" in cells for p in PATS for c in CONTRASTS)]
    return cells, scans, blocks, worst


def summary(d, names):
    d = np.asarray(d, float)
    n = d.size
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    half = float(tdist.ppf(0.975, n - 1) * sd / math.sqrt(n)) if n > 1 else float("nan")
    return dict(n=int(n), mean=mean, sd=sd, ci95=[mean - half, mean + half], min=float(d.min()), max=float(d.max()),
                n_positive=int((d > 0).sum()), values={s: float(v) for s, v in zip(names, d)})


def analyse(cells, scans, seed):
    S = str(seed)
    persons = {}
    for s in scans:
        persons.setdefault(SCANS[s]["person"], []).append(s)
    pnames = sorted(persons)
    pidx = [[scans.index(s) for s in persons[p]] for p in pnames]
    by_person = lambda a: np.array([a[i].mean(axis=0) for i in pidx])       # (scan, pattern) -> (person, pattern)
    st = dict(seed=seed, scans=list(scans), persons={p: persons[p] for p in pnames}, patterns=list(PATS),
              left_out=[s for s in SCANS if s not in scans])
    X, D, G, GPm = {}, {}, {}, {}
    change, gain, pers = {}, {}, {}
    for c in CONTRASTS:
        for m in METRICS:
            x = np.array([[[[cells[f"{s}|{p}|{c}"]["runs"][l][k][m] for k in ("42", S)] for l in GS] for p in PATS] for s in scans])
            X[(c, m)] = x                                                    # (scan, pattern, method, seed)
            for i, l in enumerate(GS):
                d = CS.improvement(m, x[:, :, i, 1], x[:, :, i, 0])          # positive: the seed-7 run is better
                D[(c, m, l)] = d
                change[f"{c}|{m}|{l}"] = dict(n=int(d.size), mean=float(d.mean()), sd=float(d.std(ddof=1)) if d.size > 1 else float("nan"),
                                              max_abs=float(np.abs(d).max()), s_run=float(np.sqrt((d ** 2).mean() / 2)),
                                              n_positive=int((d > 0).sum()))
            g = np.array([[CS.improvement(m, x[:, :, 0, a], x[:, :, 1, b]) for b in (0, 1)] for a in (0, 1)])   # (a, b, scan, pattern)
            g42, g7 = g[0, 0], g[1, 1]
            gm = (g42 + g7) / 2
            G[(c, m)] = g
            s_gain = float(np.sqrt(((g7 - g42) ** 2).mean() / 2))
            all4 = (g > 0).all(axis=(0, 1))
            gain[f"{c}|{m}"] = dict(
                n_cells=int(g42.size), mean_seed42=float(g42.mean()), mean_seed7=float(g7.mean()), mean_seedmean=float(gm.mean()),
                min_seed42=float(g42.min()), min_seed7=float(g7.min()), n_pos_seed42=int((g42 > 0).sum()), n_pos_seed7=int((g7 > 0).sum()),
                n_pos_all4=int(all4.sum()), s_gain=s_gain, mean_over_s_gain=float(gm.mean() / s_gain) if s_gain > 0 else None,
                per_pattern={p: dict(n_cells=int(g42[:, a].size), mean_seed42=float(g42[:, a].mean()), mean_seed7=float(g7[:, a].mean()),
                                     n_pos_seed42=int((g42[:, a] > 0).sum()), n_pos_seed7=int((g7[:, a] > 0).sum()),
                                     n_pos_all4=int(all4[:, a].sum())) for a, p in enumerate(PATS)})
            for name, arr in (("seed42", g42), ("seed7", g7), ("seedmean", gm)):
                dp = by_person(arr)
                GPm[(c, m, name)] = dp
                pers[f"{c}|{m}|{name}"] = dict(per_pattern={p: summary(dp[:, a], pnames) for a, p in enumerate(PATS)},
                                               pooled=summary(dp.mean(axis=1), pnames))
    st["seed_change"], st["gain"], st["gain_person"] = change, gain, pers
    mc, gi = LABELS.index("MC-GS"), LABELS.index("GS-single")
    first = {}
    for m in METRICS:
        n42 = n7 = tot = 0
        for c in CONTRASTS:
            for s in scans:
                for p in PATS:
                    cell = cells[f"{s}|{p}|{c}"]
                    v42 = np.array([cell["table"][l][m] for l in LABELS])
                    v7 = v42.copy()
                    v7[mc], v7[gi] = cell["runs"]["MC-GS"][S][m], cell["runs"]["GS-single"][S][m]
                    best = np.argmax if HIGHER[m] else np.argmin
                    n42, n7, tot = n42 + int(best(v42) == mc), n7 + int(best(v7) == mc), tot + 1
        first[m] = dict(seed42=n42, seed7=n7, n=tot)
    st["first"] = first
    st["first_total"] = dict(seed42=sum(v["seed42"] for v in first.values()), seed7=sum(v["seed7"] for v in first.values()),
                             n=sum(v["n"] for v in first.values()))
    return st, X, D, G, GPm


# ===================================================================== figures
INK, INK2, RED = "#1a1a1a", "#555555", "#E64B35"
PCOL = {"vdpoisson": "#3C5488", "uniform": "#00A087", "radial": "#F39B7F"}
PERSON_COL = ["#3C5488", "#00A087", "#F39B7F", "#7E6148"]
PATS = ("vdpoisson", "uniform", "radial")
PLAB = {"vdpoisson": "VD-Poisson", "uniform": "Uniform", "radial": "Pseudo-radial"}
PZH = {"vdpoisson": "变密度泊松", "uniform": "均匀密度", "radial": "伪径向"}
MM = 1 / 25.4
UNIT = {"head_psnr": "dB", "head_ssim": "", "head_nmse": "%"}
GAINLAB = {"head_psnr": "PSNR gain", "head_ssim": "SSIM gain", "head_nmse": "NMSE reduction"}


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


def with_unit(text, m):
    return f"{text} ({UNIT[m]})" if UNIT[m] else text


def fig_cells(st, D, G, art, stem):
    """a-c: gain of MC-GS over GS-single at seed 7 against the gain at seed 42, one point per cell. d-f: per cell, the
    change between the two seeds of MC-GS and of GS-single (seed 7 minus seed 42, as improvement) and the gain (seed mean)"""
    seed, nscan = st["seed"], len(st["scans"])
    fig = plt.figure(figsize=(183 * MM, 122 * MM))
    top = fig.add_gridspec(1, len(METRICS), left=0.070, right=0.990, top=0.955, bottom=0.580, wspace=0.34)
    bot = fig.add_gridspec(1, len(METRICS), left=0.215, right=0.990, top=0.445, bottom=0.150, wspace=0.16)
    for j, m in enumerate(METRICS):
        ax = fig.add_subplot(top[0, j])
        vals, note = [0.0], []
        for c in CONTRASTS:
            g = G[(c, m)]
            for a, p in enumerate(PATS):
                x, y = g[0, 0][:, a], g[1, 1][:, a]
                ax.scatter(x, y, s=9, marker="o" if c == "T1" else "s", facecolors=PCOL[p] if c == "T1" else "white",
                           edgecolors=PCOL[p], linewidths=0.6, zorder=4)
                vals += list(x) + list(y)
            e = st["gain"][f"{c}|{m}"]
            note.append(f"{c}: {int(((g[0, 0] > 0) & (g[1, 1] > 0)).sum())}/{e['n_cells']}")
        lo, hi = min(vals), max(vals)
        pad = 0.09 * (hi - lo) if hi > lo else 1.0
        lim = (lo - pad, hi + pad)
        ax.plot(lim, lim, color=INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
        ax.axhline(0, color="#b8b8b8", lw=0.5, zorder=1)
        ax.axvline(0, color="#b8b8b8", lw=0.5, zorder=1)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_box_aspect(1)
        loc = matplotlib.ticker.MaxNLocator(5)
        ax.xaxis.set_major_locator(loc)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.set_xlabel(with_unit(f"{GAINLAB[m]}, seed 42", m))
        ax.set_ylabel(with_unit(f"{GAINLAB[m]}, seed {seed}", m))
        ax.text(0.97, 0.04, "Above zero at both seeds\n" + ", ".join(note), transform=ax.transAxes, fontsize=5.4, color=INK2, ha="right", va="bottom")
        q = ax.get_position()
        fig.text(q.x0 - 0.058, q.y1 + 0.006, "abc"[j], fontsize=8, fontweight="bold", ha="left", va="bottom")
    rows = [(c, k) for c in CONTRASTS for k in range(3)]
    rlab = [f"MC-GS, seed {seed} − seed 42", f"GS-single, seed {seed} − seed 42", "MC-GS − GS-single (gain)"]
    ypos = np.array([ci * 3.7 + k for ci, c in enumerate(CONTRASTS) for k in range(3)], float)
    for j, m in enumerate(METRICS):
        ax = fig.add_subplot(bot[0, j])
        for (c, k), y in zip(rows, ypos):
            arr = D[(c, m, GS[k])] if k < 2 else (G[(c, m)][0, 0] + G[(c, m)][1, 1]) / 2
            for a, p in enumerate(PATS):
                v = arr[:, a]
                jit = np.linspace(-0.08, 0.08, len(v)) if len(v) > 1 else np.zeros(1)
                ax.scatter(v, y + (a - 1) * 0.22 + jit, s=6, color=PCOL[p], linewidths=0, zorder=4)
            ax.plot([arr.mean()] * 2, [y - 0.40, y + 0.40], color=INK, lw=0.9, zorder=5)
        ax.axvline(0, color=INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
        ax.set_ylim(ypos[-1] + 0.75, ypos[0] - 0.75)
        ax.set_yticks(ypos)
        ax.set_yticklabels(rlab * len(CONTRASTS) if j == 0 else [])
        ax.tick_params(axis="y", length=0, pad=3)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.set_xlabel(with_unit({"head_psnr": "PSNR difference", "head_ssim": "SSIM difference", "head_nmse": "NMSE reduction"}[m], m))
        if j == 0:
            for ci, c in enumerate(CONTRASTS):
                ax.text(-0.80, ypos[3 * ci + 1], c, transform=ax.get_yaxis_transform(), fontsize=6.5, ha="center", va="center", rotation=90)
        q = ax.get_position()
        fig.text(q.x0 - (0.205 if j == 0 else 0.012), q.y1 + 0.006, "def"[j], fontsize=8, fontweight="bold", ha="left", va="bottom")
    hs = [Line2D([], [], marker="o", ms=3.2, lw=0, color=PCOL[p], label=PLAB[p]) for p in PATS]
    hs += [Line2D([], [], marker="o", ms=3.2, lw=0, color=INK2, label="T1 (a–c)"),
           Line2D([], [], marker="s", ms=3.0, lw=0, markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=0.6, label="FLAIR (a–c)"),
           Line2D([], [], lw=0.9, color=INK, label="Mean over the cells (d–f)")]
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), fontsize=5.8, handlelength=1.4, columnspacing=1.6, bbox_to_anchor=(0.53, 0.040))
    fig.text(0.53, 0.018, f"One point = one cell (scan × sampling pattern × contrast; {nscan} scans). Dashed line in a–c: the same gain at both seeds.",
             fontsize=5.4, color=INK2, ha="center", va="center")
    save(fig, art, stem)


def fig_person(st, GPm, art, stem):
    """gain of MC-GS over GS-single per person at the two seeds, per sampling pattern and pooled: open circle = seed 42,
    filled circle = seed 7, line = the same person; diamonds and bars = mean and 95 % interval over the persons"""
    seed, npers, npat = st["seed"], len(st["persons"]), len(PATS)
    yl = {"head_psnr": "PSNR gain (dB)", "head_ssim": "SSIM gain", "head_nmse": "NMSE reduction (%)"}
    xs = np.r_[np.arange(npat), npat + 0.35]
    off = np.linspace(-0.035, 0.035, npers) if npers > 1 else np.zeros(1)
    fig = plt.figure(figsize=(183 * MM, 108 * MM))
    gs = fig.add_gridspec(len(CONTRASTS), len(METRICS), left=0.072, right=0.992, top=0.935, bottom=0.165, wspace=0.29, hspace=0.30)
    for i, c in enumerate(CONTRASTS):
        for j, m in enumerate(METRICS):
            ax = fig.add_subplot(gs[i, j])
            vals = [0.0]
            both = {}
            for name in ("seed42", "seed7"):
                dp = GPm[(c, m, name)]
                both[name] = np.c_[dp, dp.mean(axis=1)]                    # (person, pattern + pooled)
            for k in range(npers):
                for a, x in enumerate(xs):
                    y0, y1 = both["seed42"][k, a], both["seed7"][k, a]
                    ax.plot([x - 0.13 + off[k], x + 0.13 + off[k]], [y0, y1], color=PERSON_COL[k], lw=0.45, alpha=0.7, zorder=2)
                    ax.scatter([x - 0.13 + off[k]], [y0], s=7, facecolors="white", edgecolors=PERSON_COL[k], linewidths=0.6, zorder=4)
                    ax.scatter([x + 0.13 + off[k]], [y1], s=7, color=PERSON_COL[k], linewidths=0, zorder=4)
                    vals += [y0, y1]
            for name, dx, face in (("seed42", -0.36, "white"), ("seed7", 0.36, RED)):
                e = st["gain_person"][f"{c}|{m}|{name}"]
                for x, sm in zip(xs, [e["per_pattern"][p] for p in PATS] + [e["pooled"]]):
                    if sm["n"] > 1:
                        ax.plot([x + dx, x + dx], sm["ci95"], color=RED, lw=1.0, solid_capstyle="butt", zorder=5)
                        vals += sm["ci95"]
                    ax.scatter([x + dx], [sm["mean"]], s=15, marker="D", facecolors=face, edgecolors=RED, linewidths=0.7, zorder=6)
            lo, hi = min(vals), max(vals)
            span = (hi - lo) if hi > lo else 1.0
            ax.set_ylim(lo - 0.07 * span, hi + 0.10 * span)
            ax.axhline(0, color=INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
            ax.axvline(npat - 0.33, color="#cfcfcf", lw=0.5, zorder=1)
            ax.set_xlim(-0.62, xs[-1] + 0.62)
            ax.set_xticks(xs)
            ax.set_xticklabels([PLAB[p] for p in PATS] + ["Pooled"] if i == len(CONTRASTS) - 1 else [])
            ax.tick_params(axis="x", length=0, pad=3)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            ax.set_ylabel(yl[m])
            ax.text(0.0, 1.03, f"{c}, {MNAME[m]}", transform=ax.transAxes, fontsize=6.5, ha="left", va="bottom")
            q = ax.get_position()
            fig.text(q.x0 - 0.064, q.y1 + 0.012, "abcdef"[len(METRICS) * i + j], fontsize=8, fontweight="bold", ha="left", va="bottom")
    hs = [Line2D([], [], marker="o", ms=3, lw=0.5, color=PERSON_COL[k], label=f"Person {k + 1}") for k in range(npers)]
    hs += [Line2D([], [], marker="o", ms=3, lw=0, markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=0.6, label="Seed 42"),
           Line2D([], [], marker="o", ms=3, lw=0, color=INK2, label=f"Seed {seed}"),
           Line2D([], [], marker="D", ms=3.2, lw=0.9, color=RED, markerfacecolor="white", label="Mean and 95% interval, seed 42"),
           Line2D([], [], marker="D", ms=3.2, lw=0.9, color=RED, label=f"Mean and 95% interval, seed {seed}")]
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), fontsize=5.6, handlelength=1.5, columnspacing=1.2, bbox_to_anchor=(0.53, 0.050))
    fig.text(0.53, 0.022, f"n = {npers} persons ({len(st['scans'])} scans; a person's scans averaged). Pooled: the three patterns of a person averaged.",
             fontsize=5.4, color=INK2, ha="center", va="center")
    save(fig, art, stem)


# ===================================================================== text
def fmt(v, m, signed=True):
    return (f"{v:+.4f}" if signed else f"{v:.4f}") if m == "head_ssim" else (f"{v:+.3f}" if signed else f"{v:.3f}")


def write_md(st, art, stem, check):
    seed = st["seed"]
    u = {"head_psnr": "dB", "head_ssim": "", "head_nmse": "%"}
    L = [f"# 第二颗随机种子（种子 {seed} 对种子 42）：MC-GS 与 GS-single", ""]
    if check:
        L += ["**这是自检输出：用种子 42 的体数据充当第二颗种子，所有变化都应为 0。不是结果。**", ""]
    L += [f"- 使用的扫描（九行全部完成）：{len(st['scans'])} 次，{len(st['persons'])} 人：{', '.join(st['scans']) or '无'}。",
          f"- 未进入的扫描：{', '.join(st['left_out']) or '无'}。各扫描各掩膜已完成的行数（满 3 才算）：`{json.dumps(st['blocks'], ensure_ascii=False)}`。",
          f"- 评分：两颗种子的体数据都用各自研究的 collect_stats.eval_scan；种子 42 的重算值与 table.json 的最大差 {st['worst_vs_table']:.3g}。",
          "- 差值的单位：PSNR 为 dB，SSIM 为绝对值，NMSE 为相对降低的百分比；正数表示更好。",
          "- 只有 MC-GS 和 GS-single 有第二颗种子，其余九种方法各只有一次运行。两颗种子只能粗略估计运行间的波动。", "",
          "## 1. 换种子引起的变化（每个单元格：种子 7 相对种子 42 的改善）", "",
          "| 对比度 | 指标 | 方法 | 单元格数 | 平均 | 标准差 | 最大绝对值 | 单次运行的波动 s_run |", "|---|---|---|---|---|---|---|---|"]
    for c in CONTRASTS:
        for m in METRICS:
            for l in GS:
                e = st["seed_change"][f"{c}|{m}|{l}"]
                L.append(f"| {c} | {MNAME[m]} ({u[m] or '绝对值'}) | {l} | {e['n']} | {fmt(e['mean'], m)} | {fmt(e['sd'], m, False)} | "
                         f"{fmt(e['max_abs'], m, False)} | {fmt(e['s_run'], m, False)} |")
    L += ["", "## 2. MC-GS 对 GS-single 的增益，两颗种子", "",
          "| 对比度 | 指标 | 种子 42 平均 | 种子 7 平均 | 两颗种子平均 | 增益的运行间波动 s_gain | 平均增益 / s_gain | 增益为正的单元格：种子 42 | 种子 7 | 四种配对全部为正 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c in CONTRASTS:
        for m in METRICS:
            e = st["gain"][f"{c}|{m}"]
            r = "—" if e["mean_over_s_gain"] is None else f"{e['mean_over_s_gain']:.1f}"
            L.append(f"| {c} | {MNAME[m]} ({u[m] or '绝对值'}) | {fmt(e['mean_seed42'], m)} | {fmt(e['mean_seed7'], m)} | {fmt(e['mean_seedmean'], m)} | "
                     f"{fmt(e['s_gain'], m, False)} | {r} | {e['n_pos_seed42']}/{e['n_cells']} | {e['n_pos_seed7']}/{e['n_cells']} | {e['n_pos_all4']}/{e['n_cells']} |")
    L += ["", "四种配对 = MC-GS 的种子 a 对 GS-single 的种子 b，a、b 各取 42 和 7。", "",
          "### 分掩膜：增益为正的单元格（种子 42 / 种子 7 / 四种配对全部为正）", "",
          "| 对比度 | 指标 | " + " | ".join(PZH[p] for p in PATS) + " |", "|---|---|" + "---|" * len(PATS)]
    for c in CONTRASTS:
        for m in METRICS:
            pp = st["gain"][f"{c}|{m}"]["per_pattern"]
            L.append(f"| {c} | {MNAME[m]} | " + " | ".join(
                f"{pp[p]['n_pos_seed42']}/{pp[p]['n_cells']}，{pp[p]['n_pos_seed7']}/{pp[p]['n_cells']}，{pp[p]['n_pos_all4']}/{pp[p]['n_cells']}" for p in PATS) + " |")
    L += ["", f"## 3. 按人的增益（n = {len(st['persons'])} 人；同一人的扫描先平均）", "",
          "每格：平均 [95% 区间]，增益为正的人数。", "",
          "| 对比度 | 指标 | 种子 | " + " | ".join(PZH[p] for p in PATS) + " | 三种掩膜合并 |", "|---|---|---|" + "---|" * (len(PATS) + 1)]
    cell = lambda s, m: (f"{fmt(s['mean'], m)} [{fmt(s['ci95'][0], m)}, {fmt(s['ci95'][1], m)}]，{s['n_positive']}/{s['n']}" if s["n"] > 1
                         else f"{fmt(s['mean'], m)}（1 人，无区间）")
    for c in CONTRASTS:
        for m in METRICS:
            for name, zh in (("seed42", "42"), ("seed7", str(seed)), ("seedmean", "两者平均")):
                e = st["gain_person"][f"{c}|{m}|{name}"]
                L.append(f"| {c} | {MNAME[m]} | {zh} | " + " | ".join(cell(e["per_pattern"][p], m) for p in PATS) + f" | {cell(e['pooled'], m)} |")
    L += ["", "## 4. MC-GS 排第一的列数（11 种方法；种子 7 时只替换 MC-GS 和 GS-single 两种方法的体数据）", "",
          "| 指标 | 种子 42 | 种子 7 | 列数 |", "|---|---|---|---|"]
    for m in METRICS:
        e = st["first"][m]
        L.append(f"| {MNAME[m]} | {e['seed42']} | {e['seed7']} | {e['n']} |")
    e = st["first_total"]
    L += [f"| 合计 | {e['seed42']} | {e['seed7']} | {e['n']} |", "",
          "不做成对检验的 p 值：独立单位是人，只有 4 人，精确符号秩检验的 p 不可能小于 0.125。", ""]
    (art / f"{stem}.md").write_text("\n".join(L), encoding="utf-8")


def write_legends(st, art, stem):
    seed, ns, npers = st["seed"], len(st["scans"]), len(st["persons"])
    T = [f"{stem}_fig1_cells",
         f"Gain of joint modelling at two training seeds. a-c, Gain of MC-GS over GS-single at seed {seed} against the gain at seed 42 "
         f"(a, head PSNR; b, head SSIM; c, head NMSE, as relative reduction). One point is one cell (scan x sampling pattern x contrast; "
         f"{ns} scans, three patterns, two contrasts); colour = sampling pattern, filled circle = T1, open square = FLAIR. On the dashed "
         "line the gain is the same at both seeds; the text gives the number of cells in which the gain is above zero at both seeds. "
         f"d-f, For every cell: the change of MC-GS and of GS-single between the two seeds (seed {seed} minus seed 42, expressed as "
         "improvement) and the gain of MC-GS over GS-single (mean of the two seeds); black bar = mean over the cells. Only MC-GS and "
         "GS-single were trained a second time; the two runs of a row differ in the training seed only.", "",
         f"{stem}_fig2_person",
         f"Gain of MC-GS over GS-single per person at two training seeds. Rows: T1 and FLAIR; columns: head PSNR, SSIM and NMSE (relative "
         f"reduction). For each sampling pattern and for the three patterns pooled: open circle = seed 42, filled circle = seed {seed}, "
         f"line = the same person (n = {npers} persons from {ns} scans; the scans of a person are averaged); diamonds and bars = mean and "
         "95 % interval (t distribution) over the persons at seed 42 (open) and at seed "
         f"{seed} (filled). No p value is given: with four persons an exact signed-rank p cannot be below 0.125.", ""]
    (art / f"{stem}_legends.txt").write_text("\n".join(T), encoding="utf-8")


def write_csv(st, cells, art, stem):
    S = str(st["seed"])
    L = ["scan,person,pattern,contrast,metric,mcgs_seed42,mcgs_seed7,gssingle_seed42,gssingle_seed7,gain_seed42,gain_seed7,"
         "gain_mc42_gs7,gain_mc7_gs42,mcgs_seed_change,gssingle_seed_change"]
    for s in st["scans"]:
        for p in PATS:
            for c in CONTRASTS:
                r = cells[f"{s}|{p}|{c}"]["runs"]
                for m in METRICS:
                    a42, a7, b42, b7 = r["MC-GS"]["42"][m], r["MC-GS"][S][m], r["GS-single"]["42"][m], r["GS-single"][S][m]
                    imp = lambda x, y: float(CS.improvement(m, x, y))
                    L.append(",".join([s, SCANS[s]["person"], p, c, m] + [f"{v:.8g}" for v in (
                        a42, a7, b42, b7, imp(a42, b42), imp(a7, b7), imp(a42, b7), imp(a7, b42), imp(a7, a42), imp(b7, b42))]))
    (art / f"{stem}_source_cells.csv").write_text("\n".join(L) + "\n")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--selfcheck", action="store_true", help="seed-42 volumes in the place of the second seed: all changes must be 0")
    ap.add_argument("--save_dir", default="", help="server folder for a checksum-verified copy of everything written")
    args = ap.parse_args()
    assert args.seed != 42
    art = Path(os.environ.get("MCGS_ARTIFACT_DIR", "seed_out")).resolve()
    art.mkdir(parents=True, exist_ok=True)
    cells, scans, blocks, worst = gather(args.seed, args.selfcheck)
    log(f"scans with all nine seed-{args.seed} rows: {len(scans)} {scans}")
    if not scans:
        log(f"blocks {json.dumps(blocks)}")
        log("SEED_NOTHING_YET")
        return
    stem = "seedcheck" if args.selfcheck else f"seed{args.seed}_{'all' if len(scans) == len(SCANS) else f'n{len(scans)}'}"
    st, X, D, G, GPm = analyse(cells, scans, args.seed)
    st["blocks"], st["worst_vs_table"], st["selfcheck"] = blocks, worst, bool(args.selfcheck)
    if args.selfcheck:
        assert all(v["max_abs"] == 0 for v in st["seed_change"].values()), "selfcheck: a change is not zero"
        assert all(v["s_gain"] == 0 and v["mean_seed42"] == v["mean_seed7"] for v in st["gain"].values())
        assert st["first_total"]["seed42"] == st["first_total"]["seed7"]
        if len(scans) == len(SCANS):                # the rank-1 count must equal the stored three-pattern table
            ref = json.load(open(HERE / "table_3patterns.json"))["summary"]
            n = sum(ref[f"{p}:{c}"][m]["first"] for p in PATS for c in CONTRASTS for m in METRICS)
            assert st["first_total"]["seed42"] == n, (st["first_total"], n)
            log(f"selfcheck: rank-1 count {n} equals table_3patterns.json")
        log("selfcheck: every change is exactly zero")
    style()
    fig_cells(st, D, G, art, f"{stem}_fig1_cells")
    fig_person(st, GPm, art, f"{stem}_fig2_person")
    (art / f"{stem}_stats.json").write_text(json.dumps(st, indent=1))
    write_csv(st, cells, art, stem)
    write_legends(st, art, stem)
    write_md(st, art, stem, args.selfcheck)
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
    e = st["gain"]["T1|head_psnr"], st["gain"]["FLAIR|head_psnr"]
    log(f"PSNR gain seed 42 / seed {args.seed}: T1 {e[0]['mean_seed42']:+.3f} / {e[0]['mean_seed7']:+.3f} dB, "
        f"FLAIR {e[1]['mean_seed42']:+.3f} / {e[1]['mean_seed7']:+.3f} dB; MC-GS first {st['first_total']}")
    log("SEED_DONE")


if __name__ == "__main__":
    if IS_CHILD:
        child()
    else:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker
        import numpy as np
        from matplotlib.lines import Line2D
        from scipy.stats import t as tdist
        import collect_stats as CS
        from ts_common import OUT, SCANS
        LABELS, CONTRASTS, METRICS, MNAME, HIGHER = CS.LABELS, CS.CONTRASTS, CS.METRICS, CS.MNAME, CS.HIGHER
        SEED_ROOT = OUT / "seed_runs"
        main()
