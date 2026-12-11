#!/usr/bin/env python3
"""probe_vwi.py -- read-only probe of the 3T vessel-wall (VWI) pre / post-contrast UIH raw pairs, CPU only.

Subjects are the sub-directories of /data2/congcong/data/3D/3D_VWI in sorted order, numbered V01..V20 (the
directory names are personal names and are never printed or written; the number -> path table is written
only on the server, OUT/subjects.json).

Per subject and scan (pre = *_4p5min.raw, post = *_4p5min+C.raw):
  * line index (uih_raw.scan_index), k-space (uih_raw.read_lines, readout oversampling removed: 896 -> 448)
  * the partition (SPE) axis is cropped from the 1.5x-interpolated 444 grid to the acquired 296 (SlicePerSlab),
    centred on the k-space centre; every acquired line must fall inside the crop
  * mask (PE x SPE), AF on the cropped grid, largest fully sampled calibration box, k-space peak per axis
  * zero-filled RSS image (centred orthonormal iFFT, the CE convention) -> head extent per axis (profile of the
    RSS > 5 % of its P99.9), centre slices + MIPs as PNG
Outputs: ART/probe_<subject>.json, ART/probe_<subject>_<scan>.png; server OUT/subjects/<s>/probe/ (json + zf_rss).
Nothing big is written.

  gpu.py run --cpu -- @python autoresearch/vwi3t_prepost_20261209/probe_vwi.py --subjects V01
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

READER_DIR = "/data0/congcong/code/GS/mcgs_peds_stage4_wt/uih_mtp"
sys.path.insert(0, READER_DIR)
import uih_raw as R  # noqa: E402

D = Path("/data2/congcong/data/3D/3D_VWI")
OUT = Path("/data2/congcong/code/codex_artifacts/mcgs_vwi3t_prepost_20261209")
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
NSPE = 296          # SlicePerSlab (acquired partitions); the 444 grid is the 1.5x slab interpolation
NRO = 448           # MatrixRO; raw readout has 2x oversampling
log = lambda *a: print(*a, flush=True)


def subjects():
    dirs = sorted(p for p in D.iterdir() if p.is_dir())
    return {f"V{i:02d}": p for i, p in enumerate(dirs, 1)}


def scan_files(p):
    raws = sorted(p.glob("*.raw"))
    post = [f for f in raws if f.name.endswith("+C.raw")]
    pre = [f for f in raws if not f.name.endswith("+C.raw")]
    assert len(pre) == 1 and len(post) == 1, f"{len(pre)} pre / {len(post)} post raw files"
    return {"pre": pre[0], "post": post[0]}


def header_value(path, tag):
    txt = open(path, "rb").read(8_000_000).decode("latin-1")
    m = re.search(r"<%s Type=\"\w+\">\s*<Value>([^<]*)</Value>" % tag, txt)
    return m.group(1).strip() if m else None


def calib_box(m2, c0, c1):
    """largest fully sampled square (side, offset) whose centre lies within +-2 of the k-space centre"""
    best = (0, (0, 0))
    for side in range(8, 64):
        ok = None
        for d0 in range(-2, 3):
            for d1 in range(-2, 3):
                a0, a1 = c0 - side // 2 + d0, c1 - side // 2 + d1
                if a0 >= 0 and a1 >= 0 and m2[a0:a0 + side, a1:a1 + side].all():
                    ok = (d0, d1)
                    break
            if ok:
                break
        if ok:
            best = (side, ok)
    return best


def ifft3c(x, workers=32):
    import scipy.fft as sf
    ax = (-3, -2, -1)
    return sf.fftshift(sf.ifftn(sf.ifftshift(x, axes=ax), axes=ax, norm="ortho", workers=workers), axes=ax)


def extent(rss, thr):
    out = {}
    for ax, name in enumerate(("x", "ky", "kz")):
        prof = rss.max(axis=tuple(a for a in range(3) if a != ax))
        idx = np.where(prof > thr)[0]
        out[name] = [int(idx.min()), int(idx.max()), int(rss.shape[ax])] if len(idx) else None
    return out


def figure(rss, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = np.percentile(rss, 99.9)
    fig, ax = plt.subplots(2, 3, figsize=(15, 10))
    nx, ny, nz = rss.shape
    sl = [rss[nx // 2], rss[:, ny // 2], rss[:, :, nz // 2]]
    mip = [rss.max(0), rss.max(1), rss.max(2)]
    names = [f"x = {nx // 2} (ky, kz)", f"ky = {ny // 2} (x, kz)", f"kz = {nz // 2} (x, ky)"]
    for j in range(3):
        ax[0, j].imshow(sl[j], cmap="gray", vmin=0, vmax=v, origin="lower")
        ax[0, j].set_title("slice " + names[j])
        ax[1, j].imshow(mip[j], cmap="gray", vmin=0, vmax=v * 1.5, origin="lower")
        ax[1, j].set_title("MIP along " + ("x", "ky", "kz")[j])
        for a in ax[:, j]:
            a.set_xlabel("axis 2 of the panel (columns)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def probe(sid, sdir):
    files = scan_files(sdir)
    pd = OUT / "subjects" / sid / "probe"
    pd.mkdir(parents=True, exist_ok=True)
    rep = dict(subject=sid, reader=READER_DIR + "/uih_raw.py",
               reader_sha256=hashlib.sha256(Path(READER_DIR, "uih_raw.py").read_bytes()).hexdigest(), scans={})
    masks = {}
    for scan, f in files.items():
        ix = R.scan_index(str(f))
        assert ix.samples == 2 * NRO, ix.samples
        assert header_value(f, "SlicePerSlab") == str(NSPE) and header_value(f, "MatrixRO") == str(NRO)
        c = ix.counters
        combos = sorted(set(zip(c["set_"].tolist(), c["con"].tolist(), c["u1"].tolist())))
        assert combos == [(0, 0, 0)], combos
        s0 = ix.spe_center - NSPE // 2
        assert 0 <= c["spe"].min() and c["spe"].min() >= s0 and c["spe"].max() < s0 + NSPE, (c["spe"].min(), c["spe"].max(), s0)
        k = R.read_lines(str(f), ix, 0, 0, 0, ro_crop=NRO)[:, :, :, s0:s0 + NSPE]   # (coil, x, ky, kz)
        m2 = np.zeros((ix.pe_len, NSPE), bool)
        m2[c["pe"], c["spe"] - s0] = True
        masks[scan] = m2
        nz = np.abs(k).sum(axis=(0, 1)) > 0
        assert (nz == m2).all(), "non-zero k-space differs from the line index"
        e = np.abs(k) ** 2
        peak = [int(np.argmax(e.sum(axis=tuple(a for a in range(4) if a != ax)))) for ax in (1, 2, 3)]
        del e
        side, off = calib_box(m2, ix.pe_center, NSPE // 2)
        img = ifft3c(k)
        rss = np.sqrt((np.abs(img) ** 2).sum(0)).astype(np.float32)
        del img
        p999 = float(np.percentile(rss, 99.9))
        np.save(pd / f"zf_rss_{scan}.npy", rss)
        r = dict(file_size_bytes=f.stat().st_size, coils=int(ix.channels), dhl_version=int(ix.dhl_version),
                 kspace_shape_coil_x_ky_kz=list(k.shape), spe_crop=[int(s0), int(s0 + NSPE)],
                 lines=int(m2.sum()), af_cropped_grid=float(m2.size / m2.sum()),
                 af_vendor_grid=float(ix.pe_len * ix.spe_len / m2.sum()),
                 centre_from_header=[int(ix.ro_center), int(ix.pe_center), int(ix.spe_center - s0)],
                 peak_x_ky_kz=peak, calib_box_side=side, calib_box_offset=list(off),
                 noise_lines=int(ix.n_noise), phasecor_lines=int(ix.n_phasecor), feedback_lines=int(ix.n_feedback),
                 rss_p999=p999, head_extent_5pct=extent(rss, 0.05 * p999),
                 rxgain_codes=sorted(set(ix.rxgain.tolist())))
        rep["scans"][scan] = r
        figure(rss, f"{sid} {scan}: zero-filled RSS, grid {rss.shape}, AF {r['af_cropped_grid']:.2f}", ART / f"probe_{sid}_{scan}.png")
        log(f"[{sid} {scan}] {json.dumps(r)}")
        del k, rss
    rep["same_mask_pre_post"] = bool((masks["pre"] == masks["post"]).all())
    (pd / "probe.json").write_text(json.dumps(rep, indent=2))
    (ART / f"probe_{sid}.json").write_text(json.dumps(rep, indent=2))
    log(f"PROBE_OK {sid}: same mask pre/post {rep['same_mask_pre_post']}")


ap = argparse.ArgumentParser()
ap.add_argument("--subjects", nargs="+", required=True)
a = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
S = subjects()
tab = OUT / "subjects.json"
if not tab.exists():
    tab.write_text(json.dumps({k: str(v) for k, v in S.items()}, indent=2))
for sid in a.subjects:
    probe(sid, S[sid])
log("DONE")
