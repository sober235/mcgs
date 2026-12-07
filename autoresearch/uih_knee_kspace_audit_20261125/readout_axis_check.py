#!/usr/bin/env python3
"""readout_axis_check.py -- (CPU, read-only) which plane of a UIH knee scan holds the two phase encodings, and is the
retrospective mask applied on that plane? (user, 2026-12-06, on the mask panels of the S15 figure: "Is it a transverse
section and are there two phase encodings?" ... "the mask display is incorrect.")

The files store kspace as (n0, coils, n2, n3). For the t1 and t2 files of one subject this script draws, for each of
the three array axes, (a) the image layer perpendicular to that axis through the object's centroid, so that the reader
can name the anatomical plane, (b) log10 of the coil-combined |k| on the k-space plane perpendicular to that axis
through the k-space centre, and (c) the share of positions on that plane whose energy summed along the third axis is
below 1 % of the plane's median ("not acquired"). An elliptical scan leaves the corners of the PHASE-ENCODE plane
empty; the readout axis is the one along which every line is complete. The last row shows the retrospective AF12 mask
of the prepared topic on the same three planes (topic layout X = n2, Y = n0, Z = n3).
Arrays as stored, no reorientation. No personal names are printed; no clock value is read or written.

  gpu.py run --cpu -- @python autoresearch/uih_knee_kspace_audit_20261125/readout_axis_check.py 15
"""
import glob
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage as nd

SI = int(sys.argv[1])
SRC_ROOT = "/data2/congcong/data/3D/3D_data20261112/kspace_csm/knee"
TOPIC = Path(f"/data0/congcong/code/GS/Results_20260908/KNEE_UIH_T1T2_AF12_S{SI:02d}")
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
log = lambda *a: print(*a, flush=True)
AX = ("n0", "n2", "n3")                                   # the three spatial axes of the file, in file order


def load(tag, sub):
    hit = sorted(glob.glob(sub + "/*_" + tag + "_mx3d*.mat"))
    assert len(hit) == 1, (tag, len(hit))
    with h5py.File(hit[0], "r") as f:
        k = f["kspace"][()]                               # (n0, C, n2, n3)
    if k.dtype.names:
        k = k["real"] + 1j * k["imag"]
    return np.moveaxis(k, 1, -1)                          # (n0, n2, n3, C)


def main():
    subs = sorted({os.path.dirname(p) for p in glob.glob(SRC_ROOT + "/**/*.mat", recursive=True)})
    R = {"subject": f"S{SI:02d}", "file_axes": "kspace stored as (n0, coils, n2, n3)", "contrasts": {}}
    P, E, IMG = {}, {}, {}
    for tag in ("t1", "t2"):
        k = load(tag, subs[SI - 1])
        P[tag] = (np.abs(k).astype(np.float64) ** 2).sum(-1)                     # power, (n0, n2, n3)
        acc = np.zeros(k.shape[:3])
        for c in range(k.shape[3]):
            acc += np.abs(np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(k[..., c].astype(np.complex128)), norm="ortho"))) ** 2
        IMG[tag] = np.sqrt(acc)
        del k
        cen = [int(np.argmax(P[tag].sum(axis=tuple(j for j in range(3) if j != i)))) for i in range(3)]
        row = {"grid_n0_n2_n3": list(P[tag].shape), "kspace_centre": cen, "empty_share_of_plane_perpendicular_to": {}}
        for i in range(3):                                # energy summed along axis i -> the plane of the other two axes
            Q = P[tag].sum(axis=i)
            empty = Q < 0.01 * np.median(Q)
            E[(tag, i)] = empty
            row["empty_share_of_plane_perpendicular_to"][AX[i]] = float(empty.mean())
        R["contrasts"][tag] = row
        log(f"{tag}: grid (n0, n2, n3) = {P[tag].shape}; share of positions with energy below 1 % of the median, on the plane "
            "perpendicular to " + ", ".join(f"{AX[i]}: {row['empty_share_of_plane_perpendicular_to'][AX[i]]:.3f}" for i in range(3)))
    # the axis whose perpendicular plane has empty corners is the readout axis (its plane = the phase-encode plane)
    sh = R["contrasts"]["t1"]["empty_share_of_plane_perpendicular_to"]
    ro = max(sh, key=sh.get)
    R["readout_axis_by_empty_corners"] = ro
    log(f"t1: the plane with unacquired positions is the one perpendicular to {ro} -> readout along {ro}; "
        f"the two phase encodings are along {', '.join(a for a in AX if a != ro)}")

    with h5py.File(TOPIC / "data/mask_af12_3d.h5", "r") as f:
        m = np.array(f["mask"]) > 0                       # topic layout (X = n2, Y = n0, Z = n3)
    m = np.transpose(m, (1, 0, 2))                        # -> (n0, n2, n3), the file order
    const = [bool(np.all(m == np.take(m, [0], axis=i))) for i in range(3)]
    R["mask"] = {"grid_n0_n2_n3": list(m.shape), "constant_along": {AX[i]: const[i] for i in range(3)},
                 "points_on_the_plane_perpendicular_to_n2": int(np.take(m, 0, axis=1).sum())}
    log("retrospective mask: constant along " + ", ".join(f"{AX[i]}: {const[i]}" for i in range(3))
        + f"; {R['mask']['points_on_the_plane_perpendicular_to_n2']} points on the (n0, n3) plane of {m.shape[0]} x {m.shape[2]}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mask_img = IMG["t1"] > 0.08 * np.quantile(IMG["t1"], 0.999)
    c_img = [int(round(v)) for v in nd.center_of_mass(mask_img)]
    R["image_layers"] = dict(zip(AX, c_img))
    f, ax = plt.subplots(5, 3, figsize=(12.5, 21))
    for i in range(3):
        o = [j for j in range(3) if j != i]               # the two in-plane axes, in file order (rows, columns)
        pl = f"plane perpendicular to {AX[i]}\n(rows {AX[o[0]]}, columns {AX[o[1]]})"
        im = np.take(IMG["t1"], c_img[i], axis=i)
        ax[0, i].imshow(im / np.quantile(IMG["t1"], 0.995), cmap="gray", vmin=0, vmax=1, aspect="equal")
        ax[0, i].set_title(f"t1 image, {pl}, {AX[i]} = {c_img[i]}", fontsize=9)
        for r, tag in ((1, "t1"), (2, "t2")):
            cen = R["contrasts"][tag]["kspace_centre"]
            kp = np.take(P[tag], cen[i], axis=i)
            ax[r, i].imshow(0.5 * np.log10(np.maximum(kp, 1e-300) / P[tag].max()), cmap="gray", vmin=-5, vmax=0, aspect="equal")
            ax[r, i].set_title(f"{tag} k-space, log10 |k| / max, {pl}\nthrough the k-space centre", fontsize=9)
        ax[3, i].imshow(E[("t1", i)], cmap="gray_r", vmin=0, vmax=1, aspect="equal", interpolation="nearest")
        ax[3, i].set_title(f"t1: positions with (almost) no energy summed along {AX[i]} (black)\n"
                           f"share {R['contrasts']['t1']['empty_share_of_plane_perpendicular_to'][AX[i]]:.3f}", fontsize=9)
        cen = R["contrasts"]["t1"]["kspace_centre"]
        ax[4, i].imshow(np.take(m, cen[i], axis=i), cmap="gray", vmin=0, vmax=1, aspect="equal", interpolation="nearest")
        ax[4, i].set_title(f"retrospective AF12 mask, {pl}\nthrough the k-space centre (white = sampled)", fontsize=9)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    f.suptitle(f"UIH knee S{SI:02d}: image layers, k-space and the AF12 mask on the three planes of the stored array "
               f"(n0, n2, n3); arrays as stored", fontsize=11, y=0.995)
    f.tight_layout()
    f.savefig(ART / f"readout_axis_check_S{SI:02d}.png", dpi=110)
    (ART / f"readout_axis_check_S{SI:02d}.json").write_text(json.dumps(R, indent=1))
    log("AXIS_CHECK_DONE")


if __name__ == "__main__":
    main()
