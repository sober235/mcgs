#!/usr/bin/env python3
"""fig_knee_mask_af12.py -- the AF12 sampling mask of the UIH knee T1 + T2 study for one subject (default S07, the
subject of the supervisor-report knee figure), with each contrast's acquired k-space region.

Reads (read only) the topic's data/mask_af12_pe.npy (phase-encode plane, shared by T1 and T2) and
data/support_T{1,2}.npy (the region the scanner acquired, from prep_knee.py; outside it the k-space is set to zero and
treated as known zero). Panels: a mask; b mask over the T1 acquired region; c mask over the T2 acquired region. Points
outside a contrast's region carry no data for that contrast (red). Nature style, 600-dpi PNG + PDF + record JSON +
SHA256SUMS in OUT on amax (refuses to overwrite), copies to MCGS_ARTIFACT_DIR.
Run: gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/fig_knee_mask_af12.py [S07]
"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SUB = sys.argv[1] if len(sys.argv) > 1 else "S07"
T = Path(f"/data0/congcong/code/GS/Results_20260908/KNEE_UIH_T1T2_AF12_{SUB}")
OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_mask_af12_20261203")
NAME = f"knee_{SUB.lower()}_t1t2_af12_sampling_mask"
MM = 1 / 25.4


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


mask = np.load(T / "data/mask_af12_pe.npy") > 0
sup = {c: np.load(T / f"data/support_{c}.npy") > 0 for c in ("T1", "T2")}
for c, s in sup.items():
    assert s.shape == mask.shape, f"support {c} {s.shape} vs mask {mask.shape}"
prep = json.load(open(T / "logs/prep_knee.json"))
n, tot = int(mask.sum()), int(mask.size)
rec = dict(subject=SUB, mask_file=str(T / "data/mask_af12_pe.npy"), mask_sha256=sha(T / "data/mask_af12_pe.npy"),
           plane=list(mask.shape), points=n, plane_points=tot, af_whole_plane=tot / n, generator=prep.get("mask"),
           contrasts={})
for c, s in sup.items():
    inside = int((mask & s).sum())
    rec["contrasts"][c] = dict(support_fraction=float(s.mean()), points_inside=inside, points_outside=n - inside,
                               af_vs_acquired_region=float(s.sum() / inside),
                               prep_af_vs_own_support=prep["contrasts"][c]["AF_vs_own_support"])
    print(f"{SUB} {c}: acquired region {100 * s.mean():.1f} % of the plane, mask points inside {inside}, outside {n - inside}, "
          f"AF vs region {s.sum() / inside:.2f} (prep {prep['contrasts'][c]['AF_vs_own_support']:.2f})")
print(f"{SUB} mask {mask.shape}: {n} of {tot} points, AF whole plane {tot / n:.2f}")

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6, "axes.linewidth": 0.5, "pdf.fonttype": 42})
H, W = mask.shape
FW = 183 * MM
gap, left = 0.05, 0.04
pw = (1 - 2 * left - 2 * gap) / 3
TOP, BOT = 0.22, 0.50
PH = pw * FW * H / W
FH = TOP + PH + BOT
fig = plt.figure(figsize=(FW, FH))
ph, bottom = PH / FH, BOT / FH
panels = [("Sampling mask (T1 and T2)", None), ("Mask on the T1 acquired region", "T1"), ("Mask on the T2 acquired region", "T2")]
for k, (title, c) in enumerate(panels):
    a = fig.add_axes([left + k * (pw + gap), bottom, pw, ph])
    rgb = np.zeros((H, W, 3))
    if c is None:
        rgb[mask] = 1.0
        txt = f"{n:,} of {tot:,} points ({100 * n / tot:.1f} %)\nacceleration {tot / n:.1f}× over the whole plane"
    else:
        s, r = sup[c], rec["contrasts"][c]
        rgb[s] = 0.28                                    # acquired region: dark grey
        rgb[mask & s] = 1.0                              # mask points with data: white
        rgb[mask & ~s] = (0.90, 0.20, 0.15)              # mask points outside the region: red, no data
        txt = (f"acquired region (grey): {100 * r['support_fraction']:.0f} % of the plane\n"
               f"{r['points_outside']} mask points outside it (red, no data)\n"
               f"acceleration {r['af_vs_acquired_region']:.1f}× within the region")
    a.imshow(rgb, origin="lower", interpolation="nearest", aspect="equal")
    a.set_xticks([]), a.set_yticks([])
    for sp in a.spines.values():
        sp.set_color("#888888")
    a.set_xlabel(f"phase encode 2 ({W})", fontsize=5, labelpad=1.5)
    a.set_ylabel(f"phase encode 1 ({H})", fontsize=5, labelpad=1.5)
    fig.text(left + k * (pw + gap) - 0.025, bottom + ph + 0.04 / FH, "abc"[k], fontsize=8, weight="bold", ha="left", va="bottom")
    fig.text(left + k * (pw + gap), bottom + ph + 0.04 / FH, title, fontsize=7, ha="left", va="bottom")
    fig.text(left + k * (pw + gap) + pw / 2, bottom - 0.14 / FH, txt, fontsize=5.5, ha="center", va="top", linespacing=1.4)

OUT.mkdir(parents=True, exist_ok=True)
files = [OUT / f"{NAME}_600dpi.png", OUT / f"{NAME}.pdf", OUT / f"{NAME}_record.json"]
assert not any(f.exists() for f in files), f"refusing to overwrite {files[0]}"
fig.savefig(files[0], dpi=600)
fig.savefig(files[1])
files[2].write_text(json.dumps(rec, indent=2))
(OUT / f"{NAME}_SHA256SUMS").write_text("".join(f"{sha(f)}  {f.name}\n" for f in files))
print((OUT / f"{NAME}_SHA256SUMS").read_text(), end="")
art = os.environ.get("MCGS_ARTIFACT_DIR")
if art:
    for f in [files[0], files[2], OUT / f"{NAME}_SHA256SUMS"]:
        shutil.copy2(f, Path(art) / f.name)
print("OUT", OUT)
