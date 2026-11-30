#!/usr/bin/env python3
"""stats_hfen.py -- high-frequency error norm (HFEN) of every reconstructed volume of ONE study, in its own process.

Called by stats_masks.py (not by hand):
  python stats_hfen.py <study folder> <out.json> <topic key as JSON> <AF / pattern values to take as JSON> <cache folder>

HFEN (Ravishankar and Bresler, IEEE TMI 30, 1028 (2011)): the reconstruction error after a Laplacian-of-Gaussian filter,
relative to the filtered reference. Here on the magnitude volumes, 3-D filter with sigma = 1.5 voxels and a 15-point kernel
per axis, summed over the head mask of the scoring code:
    HFEN = || LoG(|x| - ref) ||_2 (head) / || LoG(ref) ||_2 (head)            lower is better
The reference, the head mask and the volume files are exactly those of collect_stats.py (same Pair, same head_mask, same
availability()); as a check the head PSNR of every volume is recomputed and must equal the value in the study's table.json.

Definition fixed before any HFEN value of this study was computed (2026-11-28). Values are cached per volume file (content
key) in the cache folder given by the caller; the studies' own stats_cache folders are not touched.

Time rule: no server clock is read or printed.
"""
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])                 # the study whose volumes are read: its modules come first
import multiprocessing as mp                    # noqa: E402

import numpy as np                              # noqa: E402

import collect_stats as CS                      # noqa: E402
from ts_common import OUT                       # noqa: E402

SIGMA, TRUNC = 1.5, 4.5                         # radius int(4.5 * 1.5 + 0.5) = 7 -> 15 points per axis
VERSION = "hfen1"


def worker(args):
    scan, key, tasks, cache_dir = args
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = "4"
    import torch
    torch.set_num_threads(4)
    from scipy.ndimage import gaussian_laplace
    from run_arms import topic_dir
    T = topic_dir(scan, key, OUT)               # the clone collect_stats scores with
    sys.path.insert(0, str(T / "scripts"))
    import t1t2_common as TC
    assert Path(TC.R) == T, TC.R
    from diag_artefact.headonly import head_mask
    dev = torch.device("cpu")
    ref, out = {}, []
    for af, c, label, file, member, psnr in tasks:
        ck = Path(cache_dir) / f"{VERSION}_{scan}_af{af}_{c}_{label.replace(' ', '')}_{CS.crc_key(file, member)}.json"
        if ck.exists():
            res = json.load(open(ck))
        else:
            if c not in ref:
                g = TC.Pair(c, dev).gt.cpu().numpy()
                assert np.isrealobj(g), g.dtype
                head = head_mask(g)
                g = g.astype(np.float64)
                lg = gaussian_laplace(g, SIGMA, truncate=TRUNC, mode="nearest")
                ref[c] = (g, head, float(np.sqrt((lg[head] ** 2).sum())))
            g, head, den = ref[c]
            x = np.load(file) if member is None else np.load(file)[member]
            assert x.shape == g.shape, (x.shape, g.shape)
            r = np.abs(x).astype(np.float64)
            chk = 20 * np.log10(float(g.max())) - 10 * np.log10(float(((r[head] - g[head]) ** 2).sum()) / int(head.sum()))
            assert abs(chk - psnr) < 3e-3, (scan, af, c, label, chk, psnr)     # the same volume, reference and head mask
            e = gaussian_laplace(r - g, SIGMA, truncate=TRUNC, mode="nearest")
            res = dict(hfen=float(np.sqrt((e[head] ** 2).sum()) / den), psnr_check=float(chk))
            tmp = ck.with_name(ck.name + f".tmp{os.getpid()}")
            json.dump(res, open(tmp, "w"))
            os.replace(tmp, ck)
            print(f"[{scan}] {af} {c} {label} HFEN {res['hfen']:.4f}", flush=True)
        out.append(dict(res, scan=scan, af=af, contrast=c, label=label))
    return out


def main():
    study, outp, key, afs, cache_dir = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), json.loads(sys.argv[4]), sys.argv[5]
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    av = CS.availability()
    table = json.load(open(Path(study) / "table.json"))["cells"]
    tasks = {}
    for (scan, af, c, label), a in av.items():
        if af not in afs:
            continue
        assert not isinstance(a, str), (scan, af, c, label, a)
        tasks.setdefault(scan, []).append((af, c, label, str(a["file"]), a["member"],
                                           table[f"{scan}|{af}|{c}"]["methods"][label]["head_psnr"]))
    jobs = [(s, key, t, cache_dir) for s, t in tasks.items()]
    with mp.get_context("spawn").Pool(min(6, len(jobs))) as pool:
        res = [r for part in pool.map(worker, jobs, chunksize=1) for r in part]
    json.dump(res, open(outp, "w"))
    print(f"HFEN_OK {len(res)} volumes", flush=True)


if __name__ == "__main__":
    main()
