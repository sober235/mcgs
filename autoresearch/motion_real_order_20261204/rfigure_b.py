#!/usr/bin/env python3
"""Figure of part 2 of the real-order study (PLAN_B.md; local, numpy + matplotlib; reads one small JSON file).

    python rfigure_b.py            -> figures/fig_real_order_detect.png / .pdf

Input: eval/rjudge_b.json (rjudge_b.py, fetched from the server). Rows not yet run are drawn as "not run".
Panels: a the junction statistic at the detection (iteration 1000) of the junction arm (Bj) without motion (C0) and in
the two held-out conditions (DTc persistent shift, DTa brief motion); b share of the T2W loss taken back; c size of the
non-reference state's pose error with no pose (identity) and with the learned pose; d the weights at the end of
training in the brief-motion condition around the moved trains (junction arm against the truth's weights; the shaded
band = the truth's moved trains).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "fig_real_order_detect"
NPG = dict(red="#E64B35", cyan="#4DBBD5", green="#00A087", blue="#3C5488", salmon="#F39B7F", grey="#8491B4",
           dark="#7E6148", brown="#B09C85")
ARM_COL = dict(B0="0.75", Ob=NPG["blue"], Bj=NPG["red"], Op=NPG["green"], Ow=NPG["green"])
ARM_LAB = dict(B0="B0: no motion handling", Ob="Ob: true boundary, pose learned from zero",
               Bj="Bj: junction rule, pose learned from zero", Op="Op / Ow: truth (time + pose / weights)")
ZB = 12.0

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6, "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
                     "legend.fontsize": 5.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42})


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def arr(v, fill=np.nan):
    return np.asarray([fill if x is None else x for x in v], dtype=float)


def panel_z(ax, d, label, last):
    if d is None or "z_detect" not in d.get("curves", {}):
        ax.text(0.5, 0.5, f"{label}: not run yet", transform=ax.transAxes, ha="center", va="center", color="0.5")
        ax.set_xticks([])
        ax.set_yticks([])
        clean(ax)
        return
    c = d["curves"]
    z = arr(c["z_detect"])
    t = np.arange(z.size)
    cont = np.asarray(c["truth_contaminated"], dtype=bool)
    rim = np.zeros(z.size, dtype=bool)
    rim[np.asarray(c.get("rim_trains") or [], dtype=int)] = True
    for a, b in _runs(rim):
        ax.axvspan(a - 0.5, b - 0.5, color="0.92", lw=0, zorder=0)
    exc = np.zeros(z.size, dtype=bool)
    exc[np.asarray(d.get("excursion") or [], dtype=int)] = True
    for a, b in _runs(exc):
        ax.axvspan(a - 0.5, b - 0.5, color=NPG["salmon"], alpha=0.35, lw=0, zorder=0)
    ax.axhline(ZB, ls=(0, (3, 2)), lw=0.6, color="0.3")
    ax.axhline(0, lw=0.4, color="0.6")
    ax.scatter(t[~cont & ~rim], z[~cont & ~rim], s=4, color=NPG["grey"], lw=0, zorder=3)
    ax.scatter(t[cont & ~rim], z[cont & ~rim], s=4, color=NPG["red"], lw=0, zorder=3)
    ax.scatter(t[rim], np.zeros(rim.sum()), s=4, marker="x", color="0.55", lw=0.5, zorder=3)
    for j in d.get("true_junctions") or []:
        ax.axvline(j - 0.5, ls=(0, (3, 2)), lw=0.6, color=NPG["red"])
    for j in d.get("junctions_found") or []:
        ax.plot(j - 0.5, 600, marker="v", ms=3.2, color="k", lw=0, zorder=4)
    ax.set_yscale("symlog", linthresh=10, linscale=1.0)
    ticks = [-5, 0, 5, 10, 100]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(v) for v in ticks])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(-8, 1200)
    ax.set_xlim(-1.5, z.size + 0.5)
    ax.set_ylabel(f"z, {label}")
    if last:
        ax.set_xlabel("echo train (acquisition order)")
    else:
        ax.set_xticklabels([])
    det = d.get("detection") or {}
    found = d.get("junctions_found") or []
    txt = f"junctions found: {found if found else 'none'}"
    if d.get("true_junctions"):
        txt += f"; true: {d['true_junctions']}"
    if det.get("extra"):
        txt += f"; extra: {det['extra']}"
    ax.text(1.0, 1.0, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=5)
    clean(ax)


def _runs(mask):
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def panel_rec(ax, rows):
    groups = [("Tc", ("Ob", "Op"), "persistent shift Tc\n(rule was read from it)"),
              ("DTc", ("Bj", "Op"), "persistent shift DTc\n(held out)"),
              ("DTa", ("Bj", "Ow"), "brief motion DTa\n(held out)")]
    wbar = 0.34
    for g, (cond, arms, lab) in enumerate(groups):
        for k, a in enumerate(arms):
            x = g + (k - 0.5) * wbar
            d = rows.get((cond, a))
            rec = (d or {}).get("recovered") or {}
            v = rec.get("value")
            if v is None:
                ax.text(x, 0.02, "not run", rotation=90, ha="center", va="bottom", fontsize=5, color="0.5")
                continue
            ax.bar(x, v, wbar * 0.9, color=ARM_COL[a], lw=0)
            ax.text(x, v + (0.02 if v >= 0 else -0.02), f"{round(v, 2) + 0.0:.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=5)
            if cond == "DTa" and d.get("minus_B0_dB") is not None:
                ax.text(x, -0.05, f"{d['minus_B0_dB']:+.3f}\ndB", ha="center", va="top", fontsize=4.8)
    for g, thr in ((0, 0.5), (0, 0.25), (1, 0.5)):
        ax.plot([g - 0.42, g + 0.42], [thr, thr], ls=(0, (3, 2)), lw=0.6, color="0.3")
    ax.text(2, 0.2, "judged in dB vs B0:\nBj needs ≥ +0.05", ha="center", va="bottom", fontsize=4.8, color="0.3")
    ax.axhline(0, lw=0.5, color="k")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[2] for g in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(-0.25, 1.38)
    ax.set_yticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("share of the T2W loss taken back")
    h = [plt.Rectangle((0, 0), 1, 1, color=ARM_COL[a], lw=0, label=ARM_LAB[a]) for a in ("Ob", "Bj", "Op")]
    h.append(plt.Line2D([], [], ls=(0, (3, 2)), lw=0.6, color="0.3", label="pre-registered threshold"))
    ax.legend(handles=h, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0), handlelength=1.0,
              borderaxespad=0.1)
    clean(ax)


def panel_pose(ax, rows):
    items = [("Tc", "Ob"), ("DTc", "Bj")]
    wbar = 0.36
    for g, (cond, a) in enumerate(items):
        d = rows.get((cond, a)) or {}
        s, s0 = d.get("states") or {}, d.get("states_identity") or {}
        for k, (v, col) in enumerate(((s0.get("tre_mean_mm_max"), "0.75"),
                                      (s.get("tre_mean_mm_max"), ARM_COL[a]))):
            x = g + (k - 0.5) * wbar
            if v is None:
                note = "not run" if not d else "states differ\nfrom truth"
                ax.text(x, 0.02, note, rotation=90, ha="center", va="bottom", fontsize=5, color="0.5")
                continue
            ax.bar(x, v, wbar * 0.9, color=col, lw=0)
            ax.text(x, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=5)
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([f"{c}, {a}" for c, a in items])
    ax.set_xlim(-0.6, len(items) - 0.4)
    ax.set_ylim(0, 2.6)
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_ylabel("pose error of the moved state\n(mean brain displacement, mm)")
    h = [plt.Rectangle((0, 0), 1, 1, color="0.75", lw=0, label="no pose (error = true motion)"),
         plt.Rectangle((0, 0), 1, 1, color=ARM_COL["Ob"], lw=0, label="learned pose, Ob"),
         plt.Rectangle((0, 0), 1, 1, color=ARM_COL["Bj"], lw=0, label="learned pose, Bj")]
    ax.legend(handles=h, frameon=False, loc="upper right", handlelength=1.0, borderaxespad=0.1)
    clean(ax)


def panel_w(ax, rows):
    bj, ow = rows.get(("DTa", "Bj")), rows.get(("DTa", "Ow"))
    ref = bj or ow
    if ref is None:
        ax.text(0.5, 0.5, "DTa: not run yet", transform=ax.transAxes, ha="center", va="center", color="0.5")
        clean(ax)
        return
    cont = np.asarray(ref["curves"]["truth_contaminated"], dtype=bool)
    for a, b in _runs(cont):
        ax.axvspan(a - 0.5, b - 0.5, ymax=0.71, color=NPG["red"], alpha=0.15, lw=0, zorder=0)
    for d, a, off in ((ow, "Ow", 0.0), (bj, "Bj", -0.03)):
        if d is None:
            continue
        w = arr(d["curves"]["w"], 1.0)
        found = d.get("junctions_found")
        lab = ("Ow: truth weights" if a == "Ow" else
               "Bj: no junction found, M2 weights only\n(drawn 0.03 lower)" if found == [] else
               "Bj: junction rule (drawn 0.03 lower)")
        ax.step(np.arange(w.size), w + off, where="mid", lw=0.8, color=ARM_COL[a], label=lab)
    on = np.flatnonzero(cont)
    lo, hi = (int(on.min()) - 12, int(on.max()) + 13) if on.size else (-1, cont.size)
    ax.set_ylim(-0.1, 1.6)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(lo - 0.5, hi - 0.5)
    ax.set_xlabel("echo train (acquisition order)")
    ax.set_ylabel("weight at the end, DTa")
    ax.legend(frameon=False, loc="upper left", handlelength=1.2, borderaxespad=0.1)
    clean(ax)


def main():
    j = json.loads((HERE / "eval" / "rjudge_b.json").read_text())
    rows = {(d["cond"], d["arm"]): d for d in j["rows"]}
    h_mm = 128
    fig = plt.figure(figsize=(183 / 25.4, h_mm / 25.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=0.36, left=0.075, right=0.985, top=0.905,
                          bottom=0.085)
    top = gs[0].subgridspec(3, 1, hspace=0.32)
    axz = [fig.add_subplot(top[i]) for i in range(3)]
    for i, (cond, lab) in enumerate((("C0", "C0 no motion"), ("DTc", "DTc"), ("DTa", "DTa"))):
        panel_z(axz[i], rows.get((cond, "Bj")), lab, i == 2)
    h = [plt.Line2D([], [], marker="o", ms=2, lw=0, color=NPG["grey"], label="train without motion"),
         plt.Line2D([], [], marker="o", ms=2, lw=0, color=NPG["red"], label="train with motion (truth)"),
         plt.Line2D([], [], marker="x", ms=2.5, lw=0, color="0.55", label="rim train: left out (z = 0)"),
         plt.Line2D([], [], ls=(0, (3, 2)), lw=0.6, color="0.3", label=f"junction threshold z = {ZB:g}"),
         plt.Line2D([], [], marker="v", ms=3, lw=0, color="k", label="junction found"),
         plt.Line2D([], [], ls=(0, (3, 2)), lw=0.6, color=NPG["red"], label="true motion start / end")]
    if any((rows.get((c, "Bj")) or {}).get("excursion") for c in ("C0", "DTc", "DTa")):
        h.append(plt.Rectangle((0, 0), 1, 1, color=NPG["salmon"], alpha=0.35, lw=0, label="brief excursion (weight 0)"))
    axz[0].legend(handles=h, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.16), ncol=4,
                  handlelength=1.2, columnspacing=1.0, borderaxespad=0.1)
    bot = gs[1].subgridspec(1, 3, width_ratios=[1.35, 0.8, 1.1], wspace=0.42)
    axb, axc, axd = (fig.add_subplot(bot[i]) for i in range(3))
    panel_rec(axb, rows)
    panel_pose(axc, rows)
    panel_w(axd, rows)
    dy = 3.5 / h_mm
    fig.text(axz[0].get_position().x0 - 0.06, 0.975, "a", fontsize=8, fontweight="bold", va="top")
    for ax, l in zip((axb, axc, axd), "bcd"):
        fig.text(ax.get_position().x0 - 0.06, ax.get_position().y1 + dy, l, fontsize=8, fontweight="bold",
                 va="bottom")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=600)
    fig.savefig(OUT.with_suffix(".pdf"), metadata={"CreationDate": None})
    print(OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
