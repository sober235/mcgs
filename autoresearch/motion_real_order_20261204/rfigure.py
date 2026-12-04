#!/usr/bin/env python3
"""Figure of the real-order check (local, numpy + matplotlib; reads small JSON files only).

    python rfigure.py            -> figures/fig_real_order_check.png / .pdf

Inputs: eval/rjudge_r2.json (rjudge.py, rigid rows), eval/rjudge_r3.json (third version's neval, non-rigid rows),
the second version's summary.json (interleaved and kz-linear rows), the third version's summary.json (interleaved
non-rigid rows), eval/rim_check.json (rim_check.py) and the real order's table (rorder.py). Panels: a recovered share
of the T2W loss per method under the three orders; b T2W head PSNR of the real-order rows; c, d the per-train
detection statistic of the second version (z) for the rigid conditions; e where the echo trains lie in k-space under
the real and the kz-linear order; f z of the trains without motion against the train's mean k-space radius.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.colors  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "motion_mild_adjust_20261121" / "summary.json"
V3 = HERE.parent / "motion_nonrigid_20261125" / "summary.json"
OUT = HERE / "figures" / "fig_real_order_check"
NPG = dict(red="#E64B35", cyan="#4DBBD5", green="#00A087", blue="#3C5488", salmon="#F39B7F", grey="#8491B4",
           dark="#7E6148", brown="#B09C85")
ORDER_COL = dict(il=NPG["cyan"], kz=NPG["green"], rl=NPG["red"])
ORDER_LAB = dict(il="interleaved (assumed in v2/v3)", kz="kz-linear (v2 control)", rl="real scanner order")

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6, "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
                     "legend.fontsize": 5.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42})


def load():
    r2 = json.loads((HERE / "eval" / "rjudge_r2.json").read_text())
    r3 = json.loads((HERE / "eval" / "rjudge_r3.json").read_text())
    s2 = json.loads(V2.read_text())
    s3 = json.loads(V3.read_text())
    rows = {(d["cond"], d["arm"]): d for d in r2["rows"]}
    rec = {}
    for o in ("il", "kz"):
        for c in ("Ta", "Tc"):
            for a, v in (s2["recovered"].get(f"{o}:{c}") or {}).items():
                if v and v.get("value") is not None:
                    rec[(o, c, a)] = v["value"]
    for a, v in s3["recovered"]["Nc"].items():
        rec[("il", "Nc", a)] = v["value"]
    for (c, a), d in rows.items():
        if d.get("recovered") and d["recovered"].get("value") is not None:
            rec[("rl", c, a)] = d["recovered"]["value"]
    n3 = {r["exp"].split("_")[4]: r for r in r3["runs"] if r.get("done")}
    if "N4" in n3 and "recovered" in n3["N4"]:
        rec[("rl", "Nc", "N4")] = n3["N4"]["recovered"]
    return r2, n3, rows, rec


def panel_a(ax, rec, ta_db=None):
    groups = [("Tc", "B123", "persistent rigid shift\nv2 method (B123)", 0.25, "<"),
              ("Tc", "Op", "persistent rigid shift\nknown time + pose (Op)", 0.5, ">="),
              ("Ta", "B123", "brief rigid motion\nv2 method (B123)", None, None),
              ("Nc", "N4", "persistent non-rigid\nv3 method (N4)", 0.25, "<")]
    orders = ("il", "kz", "rl")
    wbar = 0.26
    for g, (c, a, lab, thr, op) in enumerate(groups):
        for k, o in enumerate(orders):
            x = g + (k - 1) * wbar
            v = rec.get((o, c, a))
            if v is None:
                ax.text(x, 0.02, "not run", rotation=90, ha="center", va="bottom", fontsize=5, color="0.5")
                continue
            ax.bar(x, v, wbar * 0.92, color=ORDER_COL[o], label=ORDER_LAB[o] if g == 0 else None, lw=0)
            ax.text(x, v + (0.02 if v >= 0 else -0.02), f"{round(v, 2) + 0.0:.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=5)
        if thr is not None:
            ax.plot([g - 0.45, g + 0.45], [thr, thr], ls=(0, (3, 2)), lw=0.6, color="0.3")
            ax.text(g + 0.46, thr, f"{'<' if op == '<' else '≥'}{thr:g}", fontsize=5, va="center", ha="left",
                    color="0.3")
    if ("rl", "Ta", "B123") in rec and ta_db is not None:          # the Ta criterion of PLAN is in dB, not a share
        ax.text(1.9, 0.3, f"real order:\n{ta_db:+.2f} dB vs B0\n(< +0.05 needed)", ha="left", va="bottom",
                fontsize=5, color="0.3")
    ax.axhline(0, lw=0.5, color="k")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[2] for g in groups])
    ax.set_ylabel("recovered share of the T2W loss")
    ax.set_ylim(-0.15, 1.0)
    ax.set_xlim(-0.55, len(groups) - 0.35)
    ax.legend(frameon=False, loc="upper right", handlelength=1.0, borderaxespad=0.2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def panel_b(ax, r2, rows, n3):
    ref = r2["no_motion"]["T2"]
    conds = [("C0", "no motion"), ("Ta", "brief rigid"), ("Tc", "persistent rigid"), ("Nc", "persistent non-rigid")]
    arms = [("B0", "unchanged MC-GS (B0)", NPG["grey"]), ("M", "v2 / v3 method (B123 / N4)", NPG["blue"]),
            ("Op", "known time + pose (Op)", NPG["salmon"])]
    wbar = 0.26
    for g, (c, _) in enumerate(conds):
        for k, (a, lab, col) in enumerate(arms):
            if c == "Nc":
                d = n3.get("N4" if a == "M" else a)
                v = None if d is None else d["T2"]
            else:
                d = rows.get((c, "B123" if a == "M" else a))
                v = None if d is None else d["T2_eval"]
            if c == "C0" and a == "B0":
                v = ref
            if v is None:
                continue
            x = g + (k - 1) * wbar
            ax.bar(x, v - 28, wbar * 0.92, bottom=28, color=col, lw=0, label=lab if g == 2 else None)
            ax.text(x, v - 0.15, f"{v:.2f}", ha="center", va="top", fontsize=4.8, rotation=90, color="w")
    ax.axhline(ref, ls=(0, (3, 2)), lw=0.6, color="0.3")
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([c[1] for c in conds])
    ax.text(len(conds) - 0.45, ref + 0.12, "no motion", fontsize=5, ha="right", va="bottom", color="0.3")
    ax.set_ylim(28, 37.2)
    ax.set_xlim(-0.5, len(conds) - 0.4)
    ax.set_ylabel("T2W head PSNR (dB), real order")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), handlelength=1.0, borderaxespad=0.1,
              ncol=2, columnspacing=1.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def panel_z(ax, d, title_cond):
    p = d["per_train"]
    z = np.asarray([np.nan if v is None else v for v in p["z"]], dtype=float)
    c = np.asarray(p["contaminated"], dtype=bool)
    w = np.asarray([1.0 if v is None else v for v in p["w"]], dtype=float)
    t = np.arange(z.size)
    ax.axhline(0, lw=0.4, color="0.6")
    ax.scatter(t[~c], z[~c], s=4, color=NPG["grey"], lw=0, label="train without motion")
    ax.scatter(t[c], z[c], s=4, color=NPG["red"], lw=0, label="train with motion (truth)")
    dw = w < 1
    ax.scatter(t[dw], z[dw], s=14, facecolors="none", edgecolors="k", lw=0.5, label="down-weighted by M2")
    for b in np.flatnonzero(np.diff(c.astype(int)) != 0):          # truth: motion starts / ends between b and b+1
        ax.axvline(b + 0.5, ls=(0, (3, 2)), lw=0.6, color=NPG["red"])
    ax.set_yscale("symlog", linthresh=10, linscale=1.0)
    ticks = [-10, -5, 0, 5, 10, 100]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(v) for v in ticks])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(-12, 900)
    ax.set_xlim(-2, z.size + 1)
    ax.set_xlabel("echo train (acquisition order)")
    ax.set_ylabel(f"detection statistic z, {title_cond}")
    ax.plot([], [], ls=(0, (3, 2)), lw=0.6, color=NPG["red"], label="true motion start / end")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), handlelength=1.2, borderaxespad=0.1,
              markerscale=1.2, ncol=2, columnspacing=1.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def order_maps(geo):
    """Train of every (ky, kz) point: the real order (rorder's table) and the second version's kz-linear rule
    (raster kz outer, ky inner, 320 lines per train). Checked against rim_check.json's per-train mean radius."""
    import sys
    sys.path.insert(0, str(HERE))
    import rorder
    y, z, t, _ = rorder.real_positions()
    shape = tuple(geo["rl"]["shape"])
    rl = np.full(shape, -1)
    rl[y, z] = t
    sup = rl >= 0
    idx = np.cumsum(sup.T.reshape(-1)) - 1
    kz = np.where(sup.T.reshape(-1), idx // 320, -1).reshape(sup.T.shape).T
    n1, n2 = shape
    gy, gz = np.meshgrid(np.arange(n1) - n1 // 2, np.arange(n2) - n2 // 2, indexing="ij")
    r = np.sqrt((gy / (n1 / 2.0)) ** 2 + (gz / (n2 / 2.0)) ** 2)
    for name, m in (("rl", rl), ("kz", kz)):
        ok = m >= 0
        rm = np.bincount(m[ok], weights=r[ok]) / np.bincount(m[ok])
        ref = np.asarray(geo[name]["r_mean"], dtype=float)
        assert rm.size == ref.size and np.allclose(rm, ref, atol=2e-4), f"{name}: map differs from the server schedule"
    return dict(rl=rl, kz=kz)


RIM = 0.95                         # mean normalised radius from which a train counts as a rim train (panels e, f)


def panel_maps(fig, sub, geo):
    maps = order_maps(geo)
    axes = [fig.add_subplot(sub[0, k]) for k in range(2)]
    for ax, name, title in zip(axes, ("rl", "kz"), ("real scanner order", "kz-linear (v2 control)")):
        rim = np.flatnonzero(np.asarray(geo[name]["r_mean"], dtype=float) >= RIM)
        m = maps[name]
        n = int(m.max()) + 1
        img = np.where(m >= 0, m / (n - 1), np.nan).T
        n1, n2 = m.shape
        ext = [-n1 // 2 - 0.5, n1 - n1 // 2 - 0.5, -n2 // 2 - 0.5, n2 - n2 // 2 - 0.5]
        ax.imshow(img, origin="lower", cmap="Greys", vmin=-0.35, vmax=1.0, extent=ext, interpolation="nearest")
        hi = np.where(np.isin(m, rim), 1.0, np.nan).T
        ax.imshow(hi, origin="lower", cmap=matplotlib.colors.ListedColormap([NPG["red"]]), vmin=0, vmax=1,
                  extent=ext, interpolation="nearest")
        runs = np.split(rim, np.flatnonzero(np.diff(rim) > 1) + 1)
        txt = ", ".join(f"{r[0]}" if r.size == 1 else f"{r[0]}–{r[-1]}" for r in runs)
        ax.set_title(f"{title}\nrim trains {txt}", fontsize=5.5, pad=2)
        ax.set_xlabel("ky")
        ax.set_xticks([-100, 0, 100])
        ax.set_yticks([-80, 0, 80])
        if name == "rl":
            ax.set_ylabel("kz")
        else:
            ax.set_yticklabels([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
    axes[0].text(0.0, 1.25, "grey: first (light) to last (dark) echo train; red: trains with mean radius "
                 f"≥ {RIM:g}", transform=axes[0].transAxes, fontsize=5.5, va="bottom", ha="left")
    return axes


def panel_rim(ax, rc):
    """z (end of training) of every echo train without motion, against its mean k-space radius; rows without
    weights (B0). Trains with motion and two trains on either side are left out (they carry the junction peak)."""
    for order in ("il", "kz", "rl"):
        r = np.asarray(rc["geometry"][order]["r_mean"], dtype=float)
        first = True
        for d in rc["rows"]:
            if not d.get("done") or d["order"] != order or d["arm"] != "B0":
                continue
            z = np.asarray([np.nan if v is None else v for v in d["z_final"]], dtype=float)
            c = np.asarray(d["contaminated"], dtype=bool) if d["contaminated"] else np.zeros(z.size, bool)
            near = np.convolve(c.astype(float), np.ones(5), mode="same") > 0
            keep = ~near & np.isfinite(z)
            ax.scatter(r[keep], z[keep], s=4, lw=0, color=ORDER_COL[order], alpha=0.8,
                       label=ORDER_LAB[order] if first else None)
            first = False
    ax.axhline(6.0, ls=(0, (3, 2)), lw=0.6, color="0.3")
    ax.text(0.70, 6.6, "z0 = 6: M2 starts to down-weight", fontsize=5, color="0.3", va="bottom")
    ax.axvline(RIM, ls=":", lw=0.5, color=NPG["red"])
    ax.text(RIM - 0.005, 150, f"rim (≥ {RIM:g})", fontsize=5, color=NPG["red"], ha="right", va="center")
    ax.set_yscale("symlog", linthresh=10, linscale=1.0)
    ticks = [-10, -5, 0, 5, 10, 100]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(v) for v in ticks])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(-12, 200)
    ax.set_xlim(0.38, 1.01)
    ax.set_xlabel("mean normalised k-space radius of the echo train")
    ax.set_ylabel("z at the end, trains without motion (B0)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), handlelength=1.0, borderaxespad=0.1,
              markerscale=1.5, ncol=2, columnspacing=1.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    r2, n3, rows, rec = load()
    rc = json.loads((HERE / "eval" / "rim_check.json").read_text())
    h_mm = 172
    fig = plt.figure(figsize=(183 / 25.4, h_mm / 25.4))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.25, 1], height_ratios=[1, 0.85, 0.85], hspace=0.62, wspace=0.28,
                          left=0.07, right=0.985, top=0.93, bottom=0.055)
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axc, axd = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    axe = panel_maps(fig, gs[2, 0].subgridspec(1, 2, wspace=0.08), rc["geometry"])
    axf = fig.add_subplot(gs[2, 1])
    panel_rim(axf, rc)
    ta = rows.get(("Ta", "B123"))
    panel_a(axa, rec, None if ta is None else ta.get("minus_B0_dB"))
    panel_b(axb, r2, rows, n3)
    tc = rows.get(("Tc", "B123"))
    ta = ta or rows.get(("Ta", "B0"))
    if tc:
        panel_z(axc, tc, "Tc (B123)")
    if ta:
        panel_z(axd, ta, f"Ta ({ta['arm']})")
    dy = 7.1 / h_mm                                                                  # letters 7 mm above the axes
    for ax, l, ref in zip((axa, axb, axc, axd, axe[0], axf), "abcdef", (axb, axb, axd, axd, axf, axf)):
        x0 = ax.get_position().x0 - (0.055 if ax in (axa, axc, axe[0]) else 0.06)
        fig.text(x0, ref.get_position().y1 + dy, l, fontsize=8, fontweight="bold", va="bottom")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=600)
    fig.savefig(OUT.with_suffix(".pdf"), metadata={"CreationDate": None})
    print(OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
