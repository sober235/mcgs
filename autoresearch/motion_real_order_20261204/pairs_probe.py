#!/usr/bin/env python3
"""pairs_probe.py -- READ-ONLY, CPU. Can the two back-to-back repeats of every echo train of the real hyw T2W scan
reveal head motion? Runs on amax (any Python 3 + numpy) through gpu.py --cpu:

    @python autoresearch/motion_real_order_20261204/pairs_probe.py [--inject]

The raw file (UIH 'RAWDATA-V004': XML protocol, then records of a 704-byte line header + 32 channels x 512 complex
samples, channel-major; every float32 is stored as two little-endian 16-bit words, HIGH word first -- found
2026-12-04: read plainly the values are not finite, read this way the central line is an echo in every channel)
holds every train twice: trains 2j and 2j+1 follow the same path one TR apart (probe_t2_order.py). For every
pair j (0..111) this computes the relative difference of the two repeats,
    d_j = sum |y1 - a y2|^2 / sum (|y1|^2 + |a y2|^2),  a = <y2, y1> / <y2, y2>  (one complex factor per pair: drift),
also per channel-summed echo, and the same with a = 1. The noise lines (32 lines at ky = kz = 0 before the first train)
give the thermal-noise level: r_j = sum |y1 - a y2|^2 / (2 sigma^2 n) is ~1 when the repeats differ by noise only.

--inject: a known rigid translation (0.05 ... 1 mm along each axis) is applied to the second repeat of every pair as a
k-space phase ramp (exact for a translation), from echo 0 or from the middle echo on, and the same statistic is
recomputed; the result is how far the injected d_j stand above the distribution of the measured ones.

Only numbers leave the server (one JSON line 'RESULT {...}'): no name, date, time stamp, UID or the exam directory name.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

ROOT = "/data1/data1_congcong/data/MC_Jia"
STRIDE, HDR, NCH, NS = 131776, 704, 32, 512
FOV_MM = (512.0, 256.0, 176.0)       # readout (2x oversampled, 1 mm), phase encode 256, partitions 176 (1 mm)
KY0, KZ0 = 128, 132                  # k-space centre indices (raw grid)


def raw_path():
    d = sorted(glob.glob(ROOT + "/Train_3dBrain_huangyuwei*"))[0]
    p = [x for x in sorted(glob.glob(d + "/*.raw"))
         if re.sub(r"^UID_\d+_", "", os.path.basename(x)).startswith("t2_mx3d_sag_1mm_avg2")]
    assert len(p) == 1
    return p[0]


def open_records(path):
    with open(path, "rb") as fh:
        head = fh.read(1 << 20)
    assert head[:12] == b"RAWDATA-V004"
    xe = head.find(b"</UProtocol>") + len(b"</UProtocol>")
    n = (os.path.getsize(path) - xe) // STRIDE
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=xe, shape=(n, STRIDE))
    h = np.array(mm[:, :80]).view("<u2")
    idx = dict(train=h[:, 35].astype(int), echo=h[:, 36].astype(int), ky=h[:, 37].astype(int),
               kz=h[:, 38].astype(int), flag=h[:, 2].astype(int))
    return mm, idx


def lines(mm, rows):
    """(len(rows), 32, 512) complex64, channel-major (checked in main); float32 with swapped 16-bit halves."""
    w = np.array(mm[rows, HDR:]).view("<u2").astype(np.uint32).reshape(len(rows), -1, 2)
    f = ((w[..., 0] << 16) | w[..., 1]).view("<f4")
    return (f[..., 0::2] + 1j * f[..., 1::2]).astype(np.complex64).reshape(len(rows), NCH, NS)


def phase_ramp(ky, kz, shift_mm, s0):
    """exp(-2 pi i k.d) for every (line, sample): readout sample s -> kx = (s - s0) / 512 mm^-1, s0 = measured echo
    centre of the central line (a different s0 only adds a constant phase, which the fitted factor a absorbs)."""
    kx = (np.arange(NS) - s0) / FOV_MM[0]
    kyv = (ky - KY0) / FOV_MM[1]
    kzv = (kz - KZ0) / FOV_MM[2]
    ph = kx[None, :] * shift_mm[0] + (kyv * shift_mm[1] + kzv * shift_mm[2])[:, None]
    return np.exp(-2j * np.pi * ph).astype(np.complex64)


def stat(y1, y2, sigma2):
    a = np.vdot(y2, y1) / np.vdot(y2, y2)
    r = y1 - a * y2
    e = float(np.sum(np.abs(r) ** 2))
    s = float(np.sum(np.abs(y1) ** 2) + np.sum(np.abs(a * y2) ** 2))
    e1 = float(np.sum(np.abs(y1 - y2) ** 2))
    s1 = float(np.sum(np.abs(y1) ** 2) + np.sum(np.abs(y2) ** 2))
    per_echo = (np.sum(np.abs(r) ** 2, axis=(1, 2)) / (2 * sigma2 * NCH * NS)).astype(float)
    return dict(d=e / s, d_nodrift=e1 / s1, r=e / (2 * sigma2 * y1.size), a_abs=float(abs(a)),
                a_phase_deg=float(np.degrees(np.angle(a))), per_echo=per_echo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inject", action="store_true")
    args = ap.parse_args()
    mm, ix = open_records(raw_path())
    tr, ec, ky, kz, fl = ix["train"], ix["echo"], ix["ky"], ix["kz"], ix["flag"]
    noise = np.where((tr == 0) & (ky == 0) & (kz == 0))[0]
    nz = lines(mm, noise)
    sigma2 = float(np.mean(np.abs(nz) ** 2))                 # per complex sample, all channels pooled
    sig_ch = np.mean(np.abs(nz) ** 2, axis=(0, 2))
    # layout check: the imaging line at the k-space centre is an echo in every channel block (peak far above the
    # block's median, peaks of all channels within 160 samples: coil phase shifts them); the noise lines are not
    cen = np.where((tr > 0) & (ky == KY0) & (kz == KZ0))[0][:2]
    m = np.abs(lines(mm, cen)).mean(axis=0)
    pk = m.argmax(axis=1)
    ratio = float(np.median(m.max(axis=1) / np.median(m, axis=1)))
    nratio = float(np.median(np.abs(nz).max(axis=2) / np.median(np.abs(nz), axis=2)))
    layout_ok = bool(np.ptp(pk) < 160 and ratio > 100 and nratio < 10)
    s0 = float(np.median(pk))
    res = dict(n_records=int(len(tr)), noise_lines=int(len(noise)), sigma2=sigma2,
               noise_channel_ratio_max_min=float(sig_ch.max() / sig_ch.min()), echo_peak_samples=pk.tolist(),
               centre_peak_ratio=ratio, noise_peak_ratio=nratio, readout_centre=s0, layout_channel_major=layout_ok,
               pairs=[])
    assert layout_ok, f"unexpected sample layout: peaks {pk.tolist()}"
    img = ~((tr == 0) & ((fl == 1) | ((ky == 0) & (kz == 0))))
    shifts = [(ax, a) for ax in range(3) for a in (0.05, 0.1, 0.2, 0.5, 1.0)] if args.inject else []
    inj = {f"{ax}_{a}_{start}": [] for ax, a in shifts for start in ("all", "mid")}
    for j in range(int(tr.max()) // 2 + 1):
        r1 = np.where(img & (tr == 2 * j))[0]
        r2 = np.where(img & (tr == 2 * j + 1))[0]
        assert len(r1) == len(r2) and np.array_equal(ky[r1], ky[r2]) and np.array_equal(kz[r1], kz[r2]), j
        y1, y2 = lines(mm, r1), lines(mm, r2)
        s = stat(y1, y2, sigma2)
        pe = s.pop("per_echo")
        s.update(pair=j, n=int(len(r1)), kz_mean=float(kz[r1].mean()),
                 echo_r_max=float(pe.max()), echo_r_median=float(np.median(pe)))
        res["pairs"].append(s)
        for ax, a in shifts:
            d = np.zeros(3)
            d[ax] = a
            ramp = phase_ramp(ky[r2], kz[r2], d, s0)
            for start in ("all", "mid"):
                m = np.ones(len(r2), bool) if start == "all" else (ec[r2] >= len(r2) // 2)
                y2s = y2.copy()
                y2s[m] *= ramp[m][:, None, :]
                si = stat(y1, y2s, sigma2)
                inj[f"{ax}_{a}_{start}"].append((si["d"], si["r"]))
    d0 = np.array([p["d"] for p in res["pairs"]])
    r0 = np.array([p["r"] for p in res["pairs"]])
    res["d_quantiles"] = np.quantile(d0, [0, 0.05, 0.5, 0.95, 1]).tolist()
    res["r_quantiles"] = np.quantile(r0, [0, 0.05, 0.5, 0.95, 1]).tolist()
    if shifts:
        out = {}
        for k, v in inj.items():
            v = np.array(v)
            out[k] = {}
            for name, col, base in (("d", 0, d0), ("r", 1, r0)):
                x = v[:, col]
                out[k][name] = dict(median_ratio_to_own_pair=float(np.median(x / base)),
                                    frac_above_max_measured=float(np.mean(x > base.max())),
                                    frac_above_3x_median_measured=float(np.mean(x > 3 * np.median(base))))
        res["inject"] = out
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
