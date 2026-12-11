#!/usr/bin/env python3
"""prep_vwi.py -- k-space, prospective mask and coil maps of one 3T VWI subject (pre and post), CPU only, in the
layout of the plain / enhanced test set (../ce_prepost_testset_20261124/prep_cases.py):

OUT/subjects/<S>/work_<pre|post>/
    ksp_full.npy   (vcoil, x, ky, kz) complex64, exact zeros off the acquired points
    mask2d.npy     (x, ky, kz) float32, the prospective mask repeated along the readout
    csm.npy        (vcoil, x, ky, kz) complex64, ESPIRiT maps
    ev.npy         (x, ky, kz) float32, ESPIRiT eigenvalue map (for the --csm_crop of the truth step)
    zf_sense.npy   (x, ky, kz) complex64, sum_c conj(S_c) ifft3c(y_c) (a check, not used downstream)
    prep.json      shapes, mask, calibration, compression, map checks, sha256

k-space: uih_raw.read_lines (readout oversampling 896 -> 448), partitions cropped from the 1.5x-interpolated 444 grid
to the acquired 296 (probe_vwi.py checks that every line lies inside), DC at (224, 186, 148).

Coil compression (the vendor recon also compresses: CoilCompression true, ReconChannelNum 24): per scan, SVD of the
calibration block (centre 24 readout x 30 ky x 20 kz, the fully sampled region of the CAIPI reference lines);
K = the smallest multiple of 4 that keeps >= 99.5 % of its energy, clipped to [12, 24]; y_vc = U_K^H y.

Maps: the house ESPIRiT recipe (bart ecalib -t 0.001 -c 0.0 -m 1) with two changes forced by this data and grid:
  * calibration size 30 (ky) x 20 (kz) instead of 24 x 24 x 24: the largest fully sampled centred square is 20 x 20,
    the fully sampled region is rows 171-201 x cols 138-158 (probe of V01);
  * run per readout position on the hybrid (x, ky, kz) data (2D ESPIRiT of each x slice), because the 3D call would
    hold the image-space covariance (x*ky*kz * K(K+1)/2 complex) in memory. Each slice's maps are then rotated to the
    phase of one global virtual coil (the first principal component of the 3D calibration block), so the map phase
    is continuous along the readout (bart's own phase rotation is per call, i.e. per slice).
A complete directory (prep.json present) is skipped; an incomplete one is an error; nothing is overwritten.

  gpu.py run --cpu -- @python autoresearch/vwi3t_prepost_20261209/prep_vwi.py --subjects V01
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

READER_DIR = "/data0/congcong/code/GS/mcgs_peds_stage4_wt/uih_mtp"
sys.path.insert(0, READER_DIR)
import uih_raw as R  # noqa: E402

D = Path("/data2/congcong/data/3D/3D_VWI")
OUT = Path("/data2/congcong/code/codex_artifacts/mcgs_vwi3t_prepost_20261209")
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
BART = "/home/congcongliu/src/bart"
NSPE, NRO = 296, 448
CAL = (24, 30, 20)                       # readout, ky, kz (centred)
ECALIB = ["ecalib", "-t", "0.001", "-c", "0.0", "-r", f"{CAL[1]}:{CAL[2]}:1", "-m", "1"]
EXCLUDED = {"V13": "post scan aborted (2,288 of 14,614 lines)"}
WORKERS = 24
log = lambda *a: print(*a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def subjects():
    dirs = sorted(p for p in D.iterdir() if p.is_dir())
    return {f"V{i:02d}": p for i, p in enumerate(dirs, 1)}


def scan_files(p):
    raws = sorted(p.glob("*.raw"))
    post = [f for f in raws if f.name.endswith("+C.raw")]
    pre = [f for f in raws if not f.name.endswith("+C.raw")]
    assert len(pre) == 1 and len(post) == 1
    return {"pre": pre[0], "post": post[0]}


def c_axis(fn, x, axes, workers=32):
    import scipy.fft as sf
    return sf.fftshift(fn(sf.ifftshift(x, axes=axes), axes=axes, norm="ortho", workers=workers), axes=axes)


def ifft3c(x):
    import scipy.fft as sf
    return c_axis(sf.ifftn, x, (-3, -2, -1))


def write_cfl(base, a):
    Path(str(base) + ".hdr").write_text("# Dimensions\n" + " ".join(str(d) for d in a.shape) + "\n")
    np.asarray(a, dtype=np.complex64).ravel(order="F").tofile(str(base) + ".cfl")


def read_cfl(base):
    dims = [int(v) for v in Path(str(base) + ".hdr").read_text().split("\n")[1].split()]
    return np.fromfile(str(base) + ".cfl", dtype=np.complex64).reshape(dims, order="F")


def read_kspace(f):
    ix = R.scan_index(str(f))
    c = ix.counters
    s0 = ix.spe_center - NSPE // 2
    assert ix.samples == 2 * NRO and c["spe"].min() >= s0 and c["spe"].max() < s0 + NSPE
    assert sorted(set(zip(c["set_"].tolist(), c["con"].tolist(), c["u1"].tolist()))) == [(0, 0, 0)]
    k = R.read_lines(str(f), ix, 0, 0, 0, ro_crop=NRO)[:, :, :, s0:s0 + NSPE].copy()
    m2 = np.zeros((ix.pe_len, NSPE), bool)
    m2[c["pe"], c["spe"] - s0] = True
    return k, m2, dict(coils=int(ix.channels), lines=int(m2.sum()), spe_crop=[int(s0), int(s0 + NSPE)],
                       centre=[int(ix.ro_center), int(ix.pe_center), int(ix.spe_center - s0)])


def cal_block(k):
    _, nx, ny, nz = k.shape
    sl = [slice(n // 2 - w // 2, n // 2 - w // 2 + w) for n, w in zip((nx, ny, nz), CAL)]
    return k[:, sl[0], sl[1], sl[2]]


def ecalib_slice(args):
    i, tmp, env = args
    src, dst, ev = tmp / f"in_{i}", tmp / f"sens_{i}", tmp / f"ev_{i}"
    r = subprocess.run([f"{BART}/bart", *ECALIB, str(src), str(dst), str(ev)], env=env, capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout + r.stderr)[-800:]
    return i


def prep(sid, scan, f):
    wd = OUT / "subjects" / sid / f"work_{scan}"
    if (wd / "prep.json").is_file():
        log(f"PREP_OK {sid} {scan} (already)")
        return
    assert not wd.exists(), f"{wd} exists without prep.json (incomplete); decide by hand"
    wd.mkdir(parents=True)
    k, m2, info = read_kspace(f)
    nc, nx, ny, nz = k.shape
    cy, cz = ny // 2, nz // 2
    assert m2[cy - CAL[1] // 2:cy - CAL[1] // 2 + CAL[1], cz - CAL[2] // 2:cz - CAL[2] // 2 + CAL[2]].all(), \
        "calibration block is not fully sampled"
    # ---- coil compression ----
    cb = cal_block(k).reshape(nc, -1)
    u, s, _ = np.linalg.svd(cb.astype(np.complex128), full_matrices=False)
    energy = np.cumsum(s ** 2) / np.sum(s ** 2)
    K = next(kk for kk in range(4, nc + 1, 4) if energy[kk - 1] >= 0.995) if energy[-1] >= 0.995 else nc
    K = int(min(max(K, 12), 24, nc))
    U = u[:, :K].astype(np.complex64)                                    # (nc, K)
    kv = np.tensordot(U.conj().T, k, axes=(1, 0))                        # (K, x, ky, kz)
    del k
    kv *= m2[None, None]
    ksp = np.lib.format.open_memmap(wd / "ksp_full.npy", mode="w+", dtype=np.complex64, shape=kv.shape)
    ksp[:] = kv
    ksp.flush()
    del ksp
    np.save(wd / "mask2d.npy", np.broadcast_to(m2[None].astype(np.float32), (nx, ny, nz)).copy())
    log(f"[{sid} {scan}] {nc} coils -> {K} virtual (calibration energy {energy[K - 1]:.5f}); points {int(m2.sum())}, "
        f"AF {m2.size / m2.sum():.3f}")
    # ---- ESPIRiT per readout position on hybrid data ----
    import scipy.fft as sf
    h = sf.fftshift(sf.ifft(sf.ifftshift(kv, axes=1), axis=1, norm="ortho", workers=32), axes=1)   # readout -> image
    tmp = wd / "_ecalib_tmp"
    tmp.mkdir()
    for i in range(nx):
        write_cfl(tmp / f"in_{i}", np.moveaxis(h[:, i], 0, -1)[:, :, None, :])   # (ky, kz, 1, K)
    del h
    env = dict(os.environ, TOOLBOX_PATH=BART, PATH=f"{BART}:{os.environ.get('PATH', '')}", OMP_NUM_THREADS="2")
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(ecalib_slice, [(i, tmp, env) for i in range(nx)]))
    csm = np.zeros((K, nx, ny, nz), np.complex64)
    ev = np.zeros((nx, ny, nz), np.float32)
    for i in range(nx):
        s_i = read_cfl(tmp / f"sens_{i}")                                # (ky, kz, 1, K[, 1])
        csm[:, i] = np.moveaxis(s_i.reshape(ny, nz, K), -1, 0)
        ev[i] = np.abs(read_cfl(tmp / f"ev_{i}")).reshape(ny, nz)
    shutil.rmtree(tmp)
    # ---- one global phase reference: first principal component of the virtual-coil calibration block ----
    w = np.linalg.svd(cal_block(kv).reshape(K, -1).astype(np.complex128), full_matrices=False)[0][:, 0].astype(np.complex64)
    phi = np.tensordot(w.conj(), csm, axes=(0, 0))                       # (x, ky, kz)
    ok = np.abs(phi) > 1e-6
    rot = np.ones_like(phi)
    rot[ok] = np.conj(phi[ok]) / np.abs(phi[ok])
    csm *= rot[None]
    sos = np.sqrt((np.abs(csm) ** 2).sum(0))
    # continuity of the map phase along the readout inside the object (adjacent slices)
    obj = ev > 0.8
    d = np.angle(np.sum(csm[:, 1:] * np.conj(csm[:, :-1]), axis=0))     # (x-1, ky, kz)
    both = obj[1:] & obj[:-1]
    jump = float(np.percentile(np.abs(d[both]), 99)) if both.any() else None
    np.save(wd / "csm.npy", csm)
    np.save(wd / "ev.npy", ev)
    # ---- check image ----
    zf = np.zeros((nx, ny, nz), np.complex64)
    for c0 in range(0, K, 4):
        zf += (csm[c0:c0 + 4].conj() * ifft3c(kv[c0:c0 + 4])).sum(0)
    np.save(wd / "zf_sense.npy", zf)
    rep = dict(subject=sid, scan=scan, raw_file_size=f.stat().st_size, **info, virtual_coils=K,
               calib_energy=[float(e) for e in energy], compression="per-scan SVD of the calibration block",
               calib_block=list(CAL), shape_coil_x_ky_kz=[K, nx, ny, nz], mask_points=int(m2.sum()),
               af=float(m2.size / m2.sum()), ecalib=" ".join(ECALIB) + " (per readout slice, hybrid data)",
               phase_reference="first PC of the virtual-coil calibration block",
               csm_sos_in_object=[float(np.percentile(sos[obj], q)) for q in (1, 50, 99)] if obj.any() else None,
               ev_gt_0p8_fraction=float(obj.mean()), phase_jump_adjacent_slices_p99_rad=jump,
               zf_sense_abs_p999=float(np.percentile(np.abs(zf), 99.9)),
               reader_sha256=sha(Path(READER_DIR) / "uih_raw.py"),
               sha256={n: sha(wd / n) for n in ("ksp_full.npy", "mask2d.npy", "csm.npy", "ev.npy")})
    (wd / "prep.json").write_text(json.dumps(rep, indent=2))
    (ART / f"prep_{sid}_{scan}.json").write_text(json.dumps(rep, indent=2))
    figure(np.abs(zf), sos, ev, f"{sid} {scan}: SENSE-combined ZF | map SoS | eigenvalue", ART / f"prep_{sid}_{scan}.png")
    log(f"PREP_OK {sid} {scan}: K {K}, SoS in object {rep['csm_sos_in_object']}, ev>0.8 {rep['ev_gt_0p8_fraction']:.3f}, "
        f"phase jump p99 {jump}")


def figure(a, sos, ev, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nx, ny, nz = a.shape
    v = np.percentile(a, 99.9)
    fig, ax = plt.subplots(3, 3, figsize=(15, 15))
    for j, (sl, name) in enumerate([((nx // 2,), "x mid"), ((slice(None), ny // 2), "ky mid"), ((slice(None), slice(None), nz // 2), "kz mid")]):
        ax[0, j].imshow(a[sl], cmap="gray", vmin=0, vmax=v, origin="lower")
        ax[1, j].imshow(sos[sl], cmap="viridis", vmin=0, vmax=1.2, origin="lower")
        ax[2, j].imshow(ev[sl], cmap="viridis", vmin=0, vmax=1, origin="lower")
        ax[0, j].set_title(name)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


ap = argparse.ArgumentParser()
ap.add_argument("--subjects", nargs="+", required=True)
a = ap.parse_args()
S = subjects()
for sid in a.subjects:
    assert sid not in EXCLUDED, f"{sid}: {EXCLUDED[sid]}"
    for scan, f in scan_files(S[sid]).items():
        prep(sid, scan, f)
log("DONE")
