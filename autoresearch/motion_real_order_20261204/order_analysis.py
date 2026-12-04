#!/usr/bin/env python3
"""order_analysis.py -- the real echo-train order of the hyw T2W scan (t2_order_hyw.npz, from probe_t2_order.py)
compared with the two orders the motion simulations assumed (schedule.build of the first version: "linear" = kz outer,
ky inner raster, consecutive points form a train; "interleaved" = raster point i goes to train i % n_trains).

    python order_analysis.py            writes order_summary.json and figures/fig_t2_order.png (+ .pdf)

Grid mapping (raw -> simulation arrays): ky -> array axis 1 index ky (centre 128 in both); kz -> array axis 2 index
kz - 44 (raw imaging partitions 44..219, centre 132 -> 88 = 176 // 2). The two repeats of a train (the two averages)
are acquired back to back on the same path; the analysis keeps the first repeat, time = (train + echo / ETL) / trains."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ETL_REAL, ETL_SIM = 315, 320
KZ0 = 44


def load():
    d = np.load(HERE / "t2_order_hyw.npz")
    tr, ec, ky, kz, fl = (d[k].astype(int) for k in ("train", "echo", "ky", "kz", "flag"))
    noise = (ky == 0) & (kz == 0) & (tr == 0)
    prescan = (fl == 1) & (tr == 0)          # 945 lines at the k-space centre before the first imaging train
    img = ~noise & ~prescan                  # flag 1 inside trains 88-133 marks the central (calibration) region: kept
    return tr, ec, ky, kz, fl, noise, img


def sim_order(support, etl, order):
    """Copy of schedule.build's train assignment (first version), without the segment bookkeeping."""
    n_pts = int(support.sum())
    n_trains = -(-n_pts // etl)
    idx = np.cumsum(support.T.reshape(-1)) - 1
    tf = np.where(support.T.reshape(-1), idx // etl if order == "linear" else idx % n_trains, -1)
    return tf.reshape(support.T.shape).T, n_trains


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def analyse():
    tr, ec, ky, kz, fl, noise, img = load()
    s = {"records": int(len(tr)), "prescan_lines_at_centre": int(((fl == 1) & (tr == 0)).sum()),
         "flagged_central_lines_in_trains": int(((fl == 1) & (tr > 0)).sum()),
         "noise_lines_at_00": int(noise.sum()), "imaging_lines": int(img.sum())}
    trains, cnt = np.unique(tr[img], return_counts=True)
    s["trains"] = int(len(trains))
    s["lines_per_train"] = {int(k): int(v) for k, v in zip(*np.unique(cnt, return_counts=True))}
    paths = {t: ky[img & (tr == t)] * 1000 + kz[img & (tr == t)] for t in trains}
    pairs = [t for t in trains[::2] if t + 1 in paths and np.array_equal(paths[t], paths[t + 1])]
    s["identical_back_to_back_pairs"] = len(pairs)
    first = img & (tr % 2 == 0)
    Y, Z, T, E = ky[first], kz[first] - KZ0, tr[first] // 2, ec[first]
    n_tr = int(T.max() + 1)
    pos = Y * 1000 + Z
    assert len(np.unique(pos)) == len(pos), "a position is acquired twice inside one repeat"
    s["distinct_trains"] = n_tr
    s["positions_per_repeat"] = int(len(pos))
    s["ky_used"] = [int(Y.min()), int(Y.max()), int(len(np.unique(Y)))]
    s["kz_used_sim_grid"] = [int(Z.min()), int(Z.max()), int(len(np.unique(Z)))]
    sup = np.zeros((256, 176), bool)
    sup[Y, Z] = True
    treal = np.full((256, 176), np.nan)
    treal[Y, Z] = (T + E / ETL_REAL) / n_tr
    s["time_fraction_at_kspace_centre"] = round(float(treal[128, 88]), 3)
    s["echo_at_ky128_median"] = float(np.median([E[(T == j) & (Y == 128)][0] for j in range(n_tr)
                                                 if np.any((T == j) & (Y == 128))]))
    kzspan = np.array([np.ptp(Z[T == j]) + 1 for j in range(n_tr)])
    s["real_kz_lines_per_train"] = {"median": float(np.median(kzspan)), "min": int(kzspan.min()), "max": int(kzspan.max())}
    sims = {}
    for order in ("linear", "interleaved"):
        t_of, n = sim_order(sup, ETL_SIM, order)
        tsim = np.where(t_of >= 0, t_of / n, np.nan)
        sims[order] = tsim
        zz = np.broadcast_to(np.arange(176), (256, 176))
        span = np.array([np.ptp(zz[t_of == j]) + 1 for j in range(n)])
        s[f"sim_{order}"] = {"trains": int(n), "spearman_with_real": round(spearman(treal[sup], tsim[sup]), 4),
                             "kz_lines_per_train_median": float(np.median(span)),
                             "mean_abs_time_difference": round(float(np.nanmean(np.abs(treal[sup] - tsim[sup]))), 4)}
    return s, treal, sims, (Y, Z, T, E, n_tr)


def figure(treal, sims, pts, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 6, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42})
    Y, Z, T, E, n_tr = pts
    mm = 1 / 25.4
    fig = plt.figure(figsize=(183 * mm, 60 * mm))
    gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 0.05, 0.66, 1.1], wspace=0.12)
    axs = [fig.add_subplot(gs[0, i]) for i in (0, 1, 2)]
    cax = fig.add_subplot(gs[0, 3])
    axs.append(fig.add_subplot(gs[0, 5]))
    maps = [(treal, "Real order (raw line headers)"), (sims["linear"], "Assumed linear (kz) order"),
            (sims["interleaved"], "Assumed interleaved order")]
    for i, (ax, (m, lab), letter) in enumerate(zip(axs[:3], maps, "abc")):
        im = ax.imshow(m, origin="lower", cmap="viridis", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        if i < 2:
            ax.contour(np.nan_to_num(m, nan=-1), levels=[0.25, 0.5, 0.75], colors="white", linewidths=0.4)
        ax.set_xlabel("kz (partition index)")
        if i == 0:
            ax.set_ylabel("ky (phase-encode index)")
        else:
            ax.set_yticklabels([])
        ax.set_title(lab, fontsize=6, pad=3)
        ax.plot(88, 128, marker="+", color="#E64B35", ms=5, mew=0.8)
        ax.text(-0.08 if i else -0.3, 1.06, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Acquisition time (fraction of the scan)")
    cb.outline.set_linewidth(0.5)
    ax = axs[3]
    cols = ["#3C5488", "#00A087", "#F39B7F", "#E64B35"]
    for j, c in zip([0, n_tr // 4, n_tr // 2, (3 * n_tr) // 4], cols):
        m = T == j
        ax.plot(Z[m], Y[m], "-", color=c, lw=0.5)
        ax.plot(Z[m][0], Y[m][0], "o", color=c, ms=2)
        ax.text(Z[m].mean(), 262, f"{j + 1}", color=c, ha="center", fontsize=5.5)
    ax.set_xlim(-2, 178)
    ax.set_ylim(-2, 272)
    ax.set_xlabel("kz (partition index)")
    ax.set_ylabel("ky (phase-encode index)")
    ax.set_title("Four real echo trains (dot = first echo)", fontsize=6, pad=3)
    ax.plot(88, 128, marker="+", color="k", ms=5, mew=0.8)
    ax.text(-0.25, 1.06, "d", transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    s, treal, sims, pts = analyse()
    (HERE / "figures").mkdir(exist_ok=True)
    figure(treal, sims, pts, HERE / "figures" / "fig_t2_order.png")
    (HERE / "order_summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
