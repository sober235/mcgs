#!/usr/bin/env python3
"""fig_coils.py -- coil sensitivity maps and the per-channel images of the CS-SENSE truth of one VWI subject (CPU).

For one scan and one plane:
  a  |S_c|            magnitude of the 24 virtual-coil ESPIRiT maps (cropped at eigenvalue 0.8, as used by the truth)
  b  arg S_c          their phase (black where the map is zero)
  c  |S_c x|          channel images of the CS-SENSE truth x (the model's coil images)
  d  |x|, sqrt(sum_c |S_c x|^2), sum_c |S_c|^2, ESPIRiT eigenvalue (contour 0.8), ZF-SENSE of the acquired data
--windows shared: blocks a and c use one window over all channels (P99.9 of the slice), so channel brightness can
be compared; own: each channel scaled to its own P99.9 (value printed), to see every channel's pattern.
Magnitudes of c and d are in units of the truth's P99.9 on the slice.
Display as the record figure: transverse = rot90(slice.T), coronal / sagittal as stored, origin lower.
Nothing is changed on disk except the new figure files.

Writes <OUT>/figures/coils/coils_<S>_<scan>_<plane><idx>.{png (600 dpi), pdf} + _legend.txt + .json, and a
300-dpi PNG + legend + json to MCGS_ARTIFACT_DIR.

  gpu.py run --cpu -- @python autoresearch/vwi3t_prepost_20261209/fig_coils.py --subject V01 --tra 321 --cor 150
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

OUT = Path("/data2/congcong/code/codex_artifacts/mcgs_vwi3t_prepost_20261209")
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))

ap = argparse.ArgumentParser()
ap.add_argument("--subject", required=True)
ap.add_argument("--scans", default="pre,post")
ap.add_argument("--tra", type=int, default=None, help="global readout index x of the transverse plane")
ap.add_argument("--cor", type=int, default=None, help="ky index of the coronal plane")
ap.add_argument("--sag", type=int, default=None, help="kz index of the sagittal plane")
ap.add_argument("--crop", default="0.8")
ap.add_argument("--windows", default="shared,own", help="shared: one window per block; own: each channel its own P99.9")
a = ap.parse_args()

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6, "axes.linewidth": 0.5, "pdf.fonttype": 42, "savefig.facecolor": "white"})
MM = 1 / 25.4
SUB = OUT / "subjects" / a.subject
sel = json.load(open(SUB / f"truth_crop{a.crop}" / "truth_selection.json"))
FIG = OUT / "figures" / "coils"
FIG.mkdir(parents=True, exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def take(arr, plane, idx):
    """2-D slice of a (..., x, ky, kz) array; leading axes kept."""
    if plane == "tra":
        return np.asarray(arr[..., idx, :, :])
    if plane == "cor":
        return np.asarray(arr[..., :, idx, :])
    return np.asarray(arr[..., :, :, idx])


def D(im, plane):
    return np.rot90(im.T, 1) if plane == "tra" else im


planes = [(p, i) for p, i in (("tra", a.tra), ("cor", a.cor), ("sag", a.sag)) if i is not None]
assert planes, "give at least one of --tra / --cor / --sag"
report = []
for scan in a.scans.split(","):
    s_sel = sel["scans"][scan]
    wc = SUB / f"work_{scan}_crop{a.crop}"
    crop = json.load(open(wc / "crop.json"))
    csm = np.load(wc / "csm.npy", mmap_mode="r")
    truth_p = Path(s_sel["truth"])
    tru = np.load(truth_p, mmap_mode="r")
    ev = np.load(SUB / f"work_{scan}" / "ev.npy", mmap_mode="r")
    zf = np.load(SUB / f"work_{scan}" / "zf_sense.npy", mmap_mode="r")
    nc = csm.shape[0]
    assert csm.shape[1:] == tru.shape == ev.shape == zf.shape, (csm.shape, tru.shape)
    truth_sha = sha(truth_p)
    for plane, idx in planes:
        S = take(csm, plane, idx)                      # (C, h, w) complex
        X = take(tru, plane, idx)
        E = take(ev, plane, idx).astype(np.float32)
        Z = np.abs(take(zf, plane, idx))
        Cimg = S * X[None]
        magS, magC = np.abs(S), np.abs(Cimg)
        ssq = (magS ** 2).sum(0)
        supp = ssq > 0
        rss = np.sqrt((magC ** 2).sum(0))
        xa = np.abs(X)
        vS = float(np.percentile(magS[:, supp], 99.9))
        vC = float(np.percentile(magC[:, supp], 99.9))
        vX = float(np.percentile(xa[supp], 99.9))
        vZ = float(np.percentile(Z[supp], 99.9))
        # identity check: rss = |x| sqrt(sum |S|^2)
        ident = float(np.max(np.abs(rss - xa * np.sqrt(ssq))) / max(xa.max(), 1e-12))
        energy = (magC ** 2).reshape(nc, -1).sum(1)
        energy = energy / energy.sum()

        # display units: magnitudes relative to the truth's P99.9 on this slice
        mC, xn, rn = magC / vX, xa / vX, rss / vX
        wS = np.array([np.percentile(magS[c][supp], 99.9) for c in range(nc)])
        wC = np.array([np.percentile(mC[c][supp], 99.9) for c in range(nc)])
        h, w = D(X, plane).shape
        ncol, nrow = 8, 10
        cbw = 0.09
        W = 183 * MM
        pw = W / (ncol + cbw + 0.75)
        H = pw * (h / w) * nrow + 2 * MM
        kw = dict(origin="lower", interpolation="none", aspect="auto")
        box = dict(boxstyle="square,pad=0.15", fc="k", ec="none", alpha=0.6)

        def blank(ax):
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)

        for win in a.windows.split(","):
            own = win == "own"
            fig = plt.figure(figsize=(W, H))
            gs = GridSpec(nrow, ncol + 1, figure=fig, width_ratios=[1] * ncol + [cbw], left=0.25 / (ncol + cbw + 0.75),
                          right=1 - 0.5 / (ncol + cbw + 0.75), top=1 - 1 * MM / H, bottom=1 * MM / H, wspace=0.03, hspace=0.03)
            if own:
                blocks = [("a", r"$|S_c|$ / channel P99.9", lambda c: magS[c] / wS[c], dict(cmap="gray", vmin=0, vmax=1), wS),
                          ("b", r"$\arg\,S_c$", lambda c: np.ma.masked_where(magS[c] == 0, np.angle(S[c])),
                           dict(cmap="twilight", vmin=-np.pi, vmax=np.pi), None),
                          ("c", r"$|S_c\,\hat{x}|$ / channel P99.9", lambda c: mC[c] / wC[c], dict(cmap="gray", vmin=0, vmax=1), wC)]
            else:
                blocks = [("a", r"$|S_c|$", lambda c: magS[c], dict(cmap="gray", vmin=0, vmax=vS), None),
                          ("b", r"$\arg\,S_c$", lambda c: np.ma.masked_where(magS[c] == 0, np.angle(S[c])),
                           dict(cmap="twilight", vmin=-np.pi, vmax=np.pi), None),
                          ("c", r"$|S_c\,\hat{x}|$", lambda c: mC[c], dict(cmap="gray", vmin=0, vmax=vC / vX), None)]
            for bi, (lab, name, f, ikw, wins) in enumerate(blocks):
                cm = plt.get_cmap(ikw["cmap"]).copy()
                cm.set_bad("black")
                ikw = dict(ikw, cmap=cm)
                for c in range(nc):
                    r, col = bi * 3 + c // ncol, c % ncol
                    ax = fig.add_subplot(gs[r, col])
                    im = ax.imshow(D(f(c), plane), **ikw, **kw)
                    blank(ax)
                    ax.text(0.03, 0.97, str(c + 1), color="w", fontsize=5, ha="left", va="top", transform=ax.transAxes)
                    if wins is not None:
                        ax.text(0.97, 0.97, f"{wins[c]:.3g}", color="w", fontsize=4.5, ha="right", va="top", transform=ax.transAxes)
                    if col == 0 and c // ncol == 0:
                        ax.text(-0.12, 1.0, lab, fontsize=8, fontweight="bold", ha="right", va="top", transform=ax.transAxes)
                    if col == 0 and c // ncol == 1:
                        ax.set_ylabel(name, fontsize=6 if own else 7, labelpad=1)
                cax = fig.add_subplot(gs[bi * 3:bi * 3 + 3, ncol])
                cb = fig.colorbar(im, cax=cax)
                cb.outline.set_linewidth(0.4)
                cb.ax.tick_params(labelsize=5, width=0.4, length=1.5, pad=1)
                if lab == "b":
                    cb.set_ticks([-np.pi, 0, np.pi])
                    cb.set_ticklabels([r"$-\pi$", "0", r"$\pi$"])
            drow = [(r"$|\hat{x}|$ (truth, $\lambda$ %g)" % s_sel["lam"], xn, dict(cmap="gray", vmin=0, vmax=1.0)),
                    (r"$\sqrt{\sum_c |S_c\hat{x}|^2}$", rn, dict(cmap="gray", vmin=0, vmax=1.0)),
                    (r"$\sum_c |S_c|^2$", ssq, dict(cmap="gray", vmin=0, vmax=1.0)),
                    ("ESPIRiT eigenvalue", E, dict(cmap="viridis", vmin=0, vmax=1.0)),
                    ("ZF-SENSE, acquired data", Z / vZ, dict(cmap="gray", vmin=0, vmax=1.0))]
            for j, (name, im2, ikw) in enumerate(drow):
                ax = fig.add_subplot(gs[9, j])
                ax.imshow(D(im2, plane), **ikw, **kw)
                if name.startswith("ESPIRiT"):
                    ax.contour(D(E, plane), levels=[float(a.crop)], colors="w", linewidths=0.3, origin="lower")
                blank(ax)
                ax.text(0.03, 0.03, name, color="w", fontsize=4.5, ha="left", va="bottom", transform=ax.transAxes, bbox=box)
                if j == 0:
                    ax.text(-0.12, 1.0, "d", fontsize=8, fontweight="bold", ha="right", va="top", transform=ax.transAxes)
            for j in range(len(drow), ncol):
                ax = fig.add_subplot(gs[9, j])
                blank(ax)
                if j == len(drow):
                    txt = "\n".join([f"{a.subject} {scan}-contrast", f"{dict(tra='transverse x', cor='coronal ky', sag='sagittal kz')[plane]} {idx}",
                                     f"{nc} virtual coils (SVD)", f"maps cropped at ev {a.crop}",
                                     f"kept {supp.mean():.3f} of slice", r"$\lambda$ %g%s" % (s_sel["lam"], " (edge)" if s_sel.get("at_edge") else ""),
                                     "windows: " + ("per channel" if own else "shared")])
                    ax.text(0.02, 0.98, txt, fontsize=5, ha="left", va="top", transform=ax.transAxes, linespacing=1.4)
            stem = f"coils_{a.subject}_{scan}_{plane}{idx}" + ("_own" if own else "")
            fig.savefig(FIG / f"{stem}.png", dpi=600)
            fig.savefig(FIG / f"{stem}.pdf")
            fig.savefig(ART / f"{stem}.png", dpi=300)
            plt.close(fig)
            wtxt_a = (f"each channel scaled to its own P99.9 (value in the panel's top right)" if own
                      else f"one window [0, {vS:.3f}] (P99.9 over all channels)")
            wtxt_c = (f"each channel scaled to its own P99.9 (value, relative to the truth's P99.9, in the top right)" if own
                      else f"one window [0, {vC / vX:.3f}] for all channels")
            legend = (f"{a.subject}, {scan}-contrast, {dict(tra='transverse', cor='coronal', sag='sagittal')[plane]} plane "
                      f"({dict(tra='readout x', cor='ky', sag='kz')[plane]} = {idx}, full grid 448 x 372 x 296, 0.52 mm). "
                      f"a, magnitude of the {nc} virtual-coil ESPIRiT maps (per-scan SVD compression of the receive channels, "
                      f"channel 1 = largest calibration energy; 2-D ESPIRiT per readout slice, phase referenced to one global "
                      f"virtual coil; zeroed where the eigenvalue <= {a.crop}); {wtxt_a}. "
                      f"b, phase of the same maps (black: map zeroed). c, channel images S_c x of the CS-SENSE truth x "
                      f"(lambda {s_sel['lam']:g}, refit on all acquired lines), in units of the truth's P99.9 on this slice; {wtxt_c}. "
                      f"d, truth magnitude; root-sum-of-squares of the channel images (equal to |x| sqrt(sum |S_c|^2), "
                      f"max deviation {ident:.1e} of max |x|); sum of squared map magnitudes; ESPIRiT eigenvalue with the "
                      f"{a.crop} contour (white); zero-filled SENSE of the acquired (vendor-undersampled) data with the uncropped "
                      f"maps, own P99.9 window. Display: transverse = rot90(slice.T), coronal / sagittal as stored, origin lower.")
            (FIG / f"{stem}_legend.txt").write_text(legend + "\n")
            (ART / f"{stem}_legend.txt").write_text(legend + "\n")
            rec = dict(subject=a.subject, scan=scan, plane=plane, index=idx, windows=win, coils=nc, crop=crop,
                       truth=str(truth_p), truth_sha256=truth_sha, lam=s_sel["lam"], at_edge=s_sel.get("at_edge"),
                       window_S=vS, window_coil_images_rel_truth=vC / vX, truth_p999_raw=vX, zf_p999_raw=vZ,
                       per_channel_p999_S=[float(v) for v in wS], per_channel_p999_coil_images_rel_truth=[float(v) for v in wC],
                       kept_fraction_slice=float(supp.mean()),
                       ssq_inside=dict(min=float(ssq[supp].min()), median=float(np.median(ssq[supp])), max=float(ssq[supp].max())),
                       rss_identity_max_rel_dev=ident,
                       max_abs_S_per_coil=[float(v) for v in magS.reshape(nc, -1).max(1)],
                       channel_energy_fraction=[float(v) for v in energy],
                       ev_inside_median=float(np.median(E[supp])),
                       png=str(FIG / f"{stem}.png"), png_sha256=sha(FIG / f"{stem}.png"))
            (FIG / f"{stem}.json").write_text(json.dumps(rec, indent=2))
            (ART / f"{stem}.json").write_text(json.dumps(rec, indent=2))
            report.append(rec)
            print("FIG_OK", stem, f"kept {supp.mean():.3f}", f"ssq median {np.median(ssq[supp]):.4f}",
                  f"ident {ident:.1e}", "energy top4", " ".join(f"{v:.3f}" for v in energy[:4]), flush=True)
print("DONE", len(report))
