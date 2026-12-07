#!/usr/bin/env python3
"""cells_gen.py -- (local or CPU) cell counts of the knee generalisation study from gen_source.csv.

A cell = one subject x one contrast x one of head PSNR / SSIM / NMSE. Per recipe (knee, brain) it counts the cells in
which MC-GS is better than every non-Gaussian comparison method (zero-filled excluded) and better than GS-single of
the same recipe, over the held-out subjects and over all four; and the margin of MC-GS over the best non-Gaussian
method per subject (PSNR, SSIM), naming that method.

  python3 cells_gen.py tables/gen_source.csv
"""
import csv
import sys
from collections import defaultdict

src = sys.argv[1] if len(sys.argv) > 1 else "tables/gen_source.csv"
KEYS = (("head_psnr", False), ("head_ssim", False), ("head_nmse", True))       # (metric, lower is better)
HELD, ALL = ("S07", "S14", "S15"), ("S06", "S07", "S14", "S15")
S = defaultdict(dict)
for r in csv.DictReader(open(src)):
    S[r["subject"], r["contrast"]][r["method"]] = {k: float(r[k]) for k, _ in KEYS}
others = sorted({m for d in S.values() for m in d if "(" not in m and m != "Zero-filled"})
print(f"non-Gaussian comparison methods ({len(others)}): {', '.join(others)}; with GS-single: {len(others) + 1}")
for ed in ("knee", "brain"):
    mc, gs = f"MC-GS ({ed})", f"GS-single ({ed})"
    for name, subs in (("held-out", HELD), ("all four", ALL)):
        n = a = b = 0
        lost = []
        for s in subs:
            for c in ("T1", "T2"):
                d = S[s, c]
                missing = [m for m in others if m not in d]
                assert not missing, (s, c, missing)
                for k, low in KEYS:
                    better = (lambda x, y: x < y) if low else (lambda x, y: x > y)
                    n += 1
                    rivals = [m for m in others if not better(d[mc][k], d[m][k])]
                    a += not rivals
                    b += better(d[mc][k], d[gs][k])
                    if rivals:
                        lost.append(f"{s} {c} {k.split('_')[1]} behind {', '.join(rivals)}")
        print(f"{ed} recipe, {name}: MC-GS above all {len(others)} non-Gaussian methods {a}/{n}; above GS-single {b}/{n}"
              + (f"; not above all: {'; '.join(lost)}" if lost else ""))
    for c in ("T1", "T2"):
        parts = []
        for s in HELD:
            d = S[s, c]
            bp = max(others, key=lambda m: d[m]["head_psnr"])
            bs = max(others, key=lambda m: d[m]["head_ssim"])
            parts.append(f"{s} PSNR {d[mc]['head_psnr'] - d[bp]['head_psnr']:+.2f} dB ({bp}), "
                         f"SSIM {d[mc]['head_ssim'] - d[bs]['head_ssim']:+.4f} ({bs})")
        print(f"{ed} recipe {c}, MC-GS minus best non-Gaussian method: " + "; ".join(parts))
