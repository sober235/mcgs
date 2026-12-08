#!/usr/bin/env python
"""mask_axes_check_all.py -- read-only review (CPU): was every knee reconstruction of one subject made from the
k-space that the drawn sampling mask leaves, with the mask at the drawn position?

User, 2026-12-07 (session Ablation), on the figure of fig_knee_reference_image_kspace_mask.py: "This shows the correct
mask positions and the different axial planes. Using the correspondences shown here, can we review whether the earlier
knee reconstruction was correct?"

Correspondences of that figure: volume and k-space on (X = readout / left-right, Y = head-foot, Z = anterior-posterior);
the mask data/mask_af12_pe.npy lives on (Y, Z) (the sagittal k-space plane) and is repeated along X.

This extends mask_axes_check.py (not edited) in three ways: the Gaussian runs are tested on data (their volume files
hold complex volumes), the control masks are mirrored about the k-space centre (there: about the first point of the
calibration block), and a second, exact test is added.

  gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/mask_axes_check_all.py 15

Test A, zero-filled identity (exact). Every pipeline stored the zero-filled volume it started from (comparison
scripts: zf_<slot>_complex.npy; the Gaussian trainer: zf*_complex of its volume file). Here the zero-filled volume is
recomputed from the fully acquired k-space as sum_c conj(csm_c) * IFFT(mask * ksp_c) with the drawn mask and with
control masks (mirrored in y, in z, in both, about the k-space centre; shifted by one point in y, in z).
rel = || stored - a * recomputed || / || stored ||, one complex scale a. The drawn mask must give rel near 0 and every
control a rel near 1; a pipeline that had used the mask on other axes, flipped, or one point off fails this.

Test B, data consistency of the reconstruction (as mask_axes_check.py, test 2). For each reconstruction x: the k-space
it predicts, F(csm * x), against the measured one, per phase-encode point (y, z): rel(y, z) = sum |a * pred - meas|^2
/ sum |meas|^2 over coils and readout. A method that fitted the drawn mask agrees with the measurement at the mask
points and less well elsewhere. auc = P(rel at a mask point < rel at a control point): 1.0 = perfectly separated,
0.5 = no relation. Controls: all unsampled points, and the mirrored masks (points not in the true mask). The
calibration block (|dy|, |dz| <= 16 about the centre) is left out everywhere; only acquired points are used.

Nothing is written outside MCGS_ARTIFACT_DIR. No clock value is read or written.
"""
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "8")
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import scipy.fft as sfft  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

os.nice(10)
SI = int(sys.argv[1]) if len(sys.argv) > 1 else 15
OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
TOPIC = Path(f"/data0/congcong/code/GS/Results_20260908/KNEE_UIH_T1T2_AF12_S{SI:02d}")
REC = OUT / f"arms/topics/knee_s{SI:02d}_af12/recon"
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
SLOT = {"T1": "T1", "T2": "FLAIR"}                       # the comparison scripts keep T2 in the FLAIR slot
JKEY = {"T1": "T1", "T2": "FL"}                          # member suffix of the joint volume file
ARM_FILES = {"ZF": "zf_{s}_complex.npy", "CG-SENSE": "cgsense_{s}_complex.npy", "CS-SENSE": "cssense_o200_lam*_{s}_complex.npy",
             "Joint SENSE": "jcssense_o200_lam*_{s}_complex.npy", "L1-SPIRiT": "spirit_ks5_lam*_{s}_complex.npy",
             "ZS-SSDU": "zsssdu_{s}_complex.npy", "3D-DIP": "dip_{s}_complex.npy", "3D-INR": "inr_{s}_complex.npy",
             "MC-INR": "mcinr_{s}_complex.npy"}
GS_SINGLE = {"T1": OUT / f"trainer/results_arc/knee_s{SI:02d}_gen_geo00875_single_T1_volumes.npz",
             "T2": OUT / f"trainer/results_arc/knee_s{SI:02d}_gen_geo0_single_T2_volumes.npz"}
GS_JOINT = OUT / f"trainer_k2t1/results_arc/knee_s{SI:02d}_k2s1fz_frozen_full_volumes.npz"       # MC-GS, knee4 recipe
AX = (0, 1, 2)
RINGS = ((0, 30), (30, 50), (50, 75), (75, 200))         # k-space radius in phase-encode points, about the k-space centre
log = lambda *a: print(*a, flush=True)  # noqa: E731


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def c_fft(x):
    return sfft.fftshift(sfft.fftn(sfft.ifftshift(x, axes=AX), axes=AX, norm="ortho", workers=8), axes=AX)


def c_ifft(x):
    return sfft.fftshift(sfft.ifftn(sfft.ifftshift(x, axes=AX), axes=AX, norm="ortho", workers=8), axes=AX)


def auc(a, b):
    """P(a < b) for two samples (rank statistic, ties count half)"""
    r = rankdata(np.concatenate([a, b]))
    return float(1.0 - (r[:a.size].sum() - a.size * (a.size + 1) / 2) / (a.size * b.size))


def rel_fit(stored, mine):
    """|| stored - a * mine || / || stored || with one complex scale a"""
    a = np.vdot(mine, stored) / np.vdot(mine, mine)
    return float(np.linalg.norm(stored - a * mine) / np.linalg.norm(stored)), a


rep = {"subject": f"S{SI:02d}", "axes": "X = readout (left-right), Y = head-foot, Z = anterior-posterior"}
with h5py.File(TOPIC / "data/mask_af12_3d.h5", "r") as f:
    mask3 = np.array(f["mask"]) > 0
m = np.load(TOPIC / "data/mask_af12_pe.npy") > 0
rep["mask"] = dict(sha256_pe=sha(TOPIC / "data/mask_af12_pe.npy"), sha256_3d=sha(TOPIC / "data/mask_af12_3d.h5"),
                   shape_xyz=list(mask3.shape), plane_shape_yz=list(m.shape), sampled_points=int(m.sum()),
                   mask3d_equals_pe_mask_along_readout=bool(np.array_equal(mask3, np.broadcast_to(m, mask3.shape))))
assert rep["mask"]["mask3d_equals_pe_mask_along_readout"]
SHAPE = mask3.shape
del mask3
log("MASK", json.dumps(rep["mask"]))
yy, zz = np.mgrid[:m.shape[0], :m.shape[1]]
rep["zero_filled_identity"], rep["data_consistency"], rep["centre_yz"] = {}, {}, {}

for c, s in SLOT.items():
    with h5py.File(TOPIC / f"data/ksp_{c}.h5", "r") as f:
        k = np.array(f["kspace"])                                           # (C, X, Y, Z)
    with h5py.File(TOPIC / f"data/csm_espirit_{c}.h5", "r") as f:
        csm = np.array(f["map"])
    assert k.shape[1:] == SHAPE and csm.shape == k.shape, (k.shape, csm.shape, SHAPE)
    sup = np.load(TOPIC / f"data/support_{c}.npy") > 0
    E3 = (np.abs(k).astype(np.float64) ** 2).sum(0)                         # (X, Y, Z)
    cx, cy, cz = (int(v) for v in np.unravel_index(np.argmax(E3), E3.shape))
    E = E3.sum(0)                                                           # (Y, Z)
    del E3
    rep["centre_yz"][c] = [cy, cz]
    acs = (np.abs(yy - cy) <= 16) & (np.abs(zz - cz) <= 16)
    rad = np.hypot(yy - cy, zz - cz)

    def mirror(a, fy, fz):
        out = np.zeros_like(a)
        ys = (2 * cy - yy) if fy else yy
        zs = (2 * cz - zz) if fz else zz
        ok = (ys >= 0) & (ys < a.shape[0]) & (zs >= 0) & (zs < a.shape[1])
        out[ok] = a[ys[ok], zs[ok]]
        return out

    CTRL = {"mirror_y": mirror(m, True, False), "mirror_z": mirror(m, False, True), "mirror_yz": mirror(m, True, True)}
    MASKS = {"drawn": m, **CTRL, "shift_y1": np.roll(m, 1, axis=0), "shift_z1": np.roll(m, 1, axis=1)}

    # ---- the stored volumes ---------------------------------------------------------------------------------------
    stored_zf, recon = {}, {}
    for label, pat in ARM_FILES.items():
        hit = sorted(glob.glob(str(REC / pat.format(s=s))))
        assert len(hit) == 1, f"{len(hit)} files match {pat.format(s=s)}"
        x = np.load(hit[0])
        assert np.iscomplexobj(x) and x.shape == SHAPE, (label, x.shape, x.dtype)
        recon[label] = x
    stored_zf["comparison scripts"] = recon["ZF"]
    with np.load(GS_SINGLE[c]) as z:
        rep.setdefault("gs_single_contrast_name", {})[c] = str(z["contrast_name"])
        recon["GS-single"], stored_zf["GS-single trainer"] = z["rec_complex"], z["zf_complex"]
    with np.load(GS_JOINT) as z:
        recon["MC-GS"], stored_zf["MC-GS trainer"] = z[f"rec{JKEY[c]}_complex"], z[f"zf{JKEY[c]}_complex"]
    for x in (*recon.values(), *stored_zf.values()):
        assert np.iscomplexobj(x) and x.shape == SHAPE

    # ---- test A: zero-filled identity -------------------------------------------------------------------------------
    A_rows = {n: {} for n in stored_zf}
    for mn, mk in MASKS.items():
        mine = np.zeros(SHAPE, np.complex128)
        for i in range(k.shape[0]):
            mine += np.conj(csm[i]) * c_ifft(k[i] * mk[None])
        for n, zf in stored_zf.items():
            r, a = rel_fit(zf.astype(np.complex128), mine)
            A_rows[n][mn] = r
            if mn == "drawn":
                A_rows[n]["scale_abs"], A_rows[n]["scale_phase_deg"] = float(abs(a)), float(np.degrees(np.angle(a)))
        del mine
    rep["zero_filled_identity"][c] = A_rows
    for n, r in A_rows.items():
        log(f"A {c} {n}: " + json.dumps({q: round(v, 5) for q, v in r.items()}))

    # ---- test B: data consistency of every reconstruction ---------------------------------------------------------
    Am = m & sup & ~acs
    regs = {"mask": Am, "unsampled": ~m & sup & ~acs, **{n: v & ~m & sup & ~acs for n, v in CTRL.items()}}
    rows = {"points": {n: int(r.sum()) for n, r in regs.items()}}
    log(f"B {c} points " + json.dumps(rows["points"]))
    pred = np.empty_like(k)
    for label, x in recon.items():
        num, den = 0j, 0.0
        for i in range(k.shape[0]):
            pred[i] = c_fft((csm[i] * x).astype(np.complex64))
            num += np.vdot(pred[i][:, sup], k[i][:, sup])
            den += float((np.abs(pred[i][:, sup]) ** 2).sum())
        a = num / den
        R = np.zeros(m.shape)
        for i in range(k.shape[0]):
            R += (np.abs(a * pred[i] - k[i]).astype(np.float64) ** 2).sum(0)
        rel = R / np.maximum(E, 1e-30)
        row = {}
        for n, r in regs.items():
            row[f"rel_energy_{n}"] = float(R[r].sum() / E[r].sum())
            row[f"rel_median_{n}"] = float(np.median(rel[r]))
        for n in ("unsampled", *CTRL):
            row[f"auc_vs_{n}"] = auc(rel[Am], rel[regs[n]])
        for lo, hi in RINGS:                                # the same test inside rings of k-space radius
            ring = (rad >= lo) & (rad < hi)
            ctl = (CTRL["mirror_y"] | CTRL["mirror_z"] | CTRL["mirror_yz"]) & ~m & sup & ~acs & ring
            a_ = Am & ring
            row[f"ring_{lo}_{hi}"] = dict(n_mask=int(a_.sum()), n_ctrl=int(ctl.sum()), auc=auc(rel[a_], rel[ctl]),
                                          rel_median_mask=float(np.median(rel[a_])), rel_median_ctrl=float(np.median(rel[ctl])))
        rows[label] = row
        log(f"B {c} {label}: " + json.dumps({q: round(v, 3) for q, v in row.items()
                                            if q.startswith("auc") or q in ("rel_median_mask", "rel_median_unsampled")})
            + " rings auc " + json.dumps([round(row[f"ring_{lo}_{hi}"]["auc"], 3) for lo, hi in RINGS]))
    rep["data_consistency"][c] = rows
    del k, csm, pred, recon, stored_zf

ART.mkdir(parents=True, exist_ok=True)
(ART / f"mask_axes_check_all_s{SI:02d}.json").write_text(json.dumps(rep, indent=1))
log("MASK_AXES_CHECK_ALL_DONE", f"S{SI:02d}")
