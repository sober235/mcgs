#!/usr/bin/env python3
"""select_extra.py -- (CPU) the S06 sweep of the three further comparison methods: table and choice of the setting.

Reads <KOUT>/arms_extra/knee_s06_af12/logs/*.json (written by recon_extra.py; smoke runs are ignored) and, per method,
picks the setting with the highest head PSNR (the metric that every comparison method and the MC-GS knee recipe were
tuned on): l1wav and pnpbm4d per contrast, llr once for both contrasts (mean of the two head PSNR values, its
regulariser is shared). A choice at the edge of the swept range is flagged: the range must then be widened before the
setting is frozen. Prints the table and the proposed extra_selected.json; writes both to MCGS_ARTIFACT_DIR.

  gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/select_extra.py
"""
import json
import os
from pathlib import Path

KOUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
LOGS = KOUT / "arms_extra/knee_s06_af12/logs"
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
LABEL = {"l1wav": "L1-wavelet SENSE", "llr": "Multi-contrast LLR", "pnpbm4d": "PnP-BM4D"}
KEY = {"l1wav": "lam", "llr": "lam", "pnpbm4d": "sigma"}
CON = {"T1": "T1", "FLAIR": "T2"}

runs = {}                                       # (method, contrast) -> {value: row}
for p in sorted(LOGS.glob("*.json")):
    d = json.load(open(p))
    if d["params"].get("smoke"):
        continue
    m = d["params"]["method"]
    for r in d["rows"]:
        runs.setdefault((m, CON[r["contrast"]]), {})[d["params"][KEY[m]]] = dict(
            suffix=r["method"][len(m):], head_psnr=r["head_psnr"], head_ssim=r["head_ssim"], nmse=r["nmse"])
lines = ["| method | contrast | setting | head PSNR | head SSIM | NMSE |", "|---|---|---|---|---|---|"]
for (m, c), v in sorted(runs.items()):
    for val in sorted(v):
        r = v[val]
        lines.append(f"| {LABEL[m]} | {c} | {KEY[m]} {val:g} | {r['head_psnr']:.3f} | {r['head_ssim']:.4f} | {r['nmse']:.5f} |")
sel, notes = {}, []
for m in ("l1wav", "llr", "pnpbm4d"):
    if not all((m, c) in runs for c in ("T1", "T2")):
        notes.append(f"{LABEL[m]}: sweep incomplete, nothing chosen")
        continue
    if m == "llr":
        vals = sorted(set(runs[m, "T1"]) & set(runs[m, "T2"]))
        best = max(vals, key=lambda v: runs[m, "T1"][v]["head_psnr"] + runs[m, "T2"][v]["head_psnr"])
        pick = {"T1": best, "T2": best}
    else:
        pick = {c: max(runs[m, c], key=lambda v: runs[m, c][v]["head_psnr"]) for c in ("T1", "T2")}
    sel[LABEL[m]] = {"method": m, **{c: runs[m, c][pick[c]]["suffix"] for c in ("T1", "T2")},
                     "chosen_on": "S06", KEY[m]: {c: pick[c] for c in ("T1", "T2")}}
    for c in ("T1", "T2"):
        vals = sorted(runs[m, c])
        edge = pick[c] in (vals[0], vals[-1])        # also when only one value was swept
        notes.append(f"{LABEL[m]} {c}: {KEY[m]} {pick[c]:g} (swept {', '.join(f'{v:g}' for v in vals)})"
                     + ("  <-- AT THE EDGE of the range: widen before freezing" if edge else ""))
text = "\n".join(lines) + "\n\n" + "\n".join(notes) + "\n"
print(text)
print(json.dumps(sel, indent=1))
(ART / "extra_sweep_s06.md").write_text(text)
(ART / "extra_selected_proposed.json").write_text(json.dumps(sel, indent=1) + "\n")
