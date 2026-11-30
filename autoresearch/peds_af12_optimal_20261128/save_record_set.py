#!/usr/bin/env python3
"""save_record_set.py -- complete the server folder of the pediatric optimal figure once the user has designated an
edition as the record (user 2026-11-30: version 2 = the optimal result for the children's data; "the corresponding
original data and the 600 dpi pdf are saved to this GPU server").

Adds to the edition's folder (--src, written by fig_peds_optimal.py --out_dir):
  recon_data/            the full 3-D volumes behind every column of the figure: the reference of both contrasts, the
                         eleven reconstructions of both contrasts and the sampling mask, copied from the topic
                         (read-only there) and compared with the SHA-256 of the figure's record JSON
  recon_data/MANIFEST.json   column, contrast, key, source path, shape, dtype, bytes, SHA-256 of every file
and to the parent folder
  peds_af12_optimal_600dpi.pdf / peds_af12_optimal_600dpi.png   the record under fixed names (byte copies)
  RECORD.md              which edition is the record, what is in the folder, caveats, open points

Nothing is overwritten: the script stops if recon_data/ or a fixed-name file exists. CPU only, no training, no time
stamp of the server is read or written (dates come from --date, this Mac's clock).

  gpu.py run --cpu -- @python autoresearch/peds_af12_optimal_20261128/save_record_set.py --src FOLDER --date "YYYY-MM-DD HH:MM TZ"
"""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, help="the edition's folder on the server (holds record_*.json and MANIFEST.json)")
ap.add_argument("--date", required=True, help="local date and time of the user's designation (this Mac's clock)")
args = ap.parse_args()
log = lambda *a: print(*a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


src = Path(args.src)
top = src.parent
recs = sorted(src.glob("record_*.json"))
assert len(recs) == 1, recs
rec = json.loads(recs[0].read_text())
man = json.loads((src / "MANIFEST.json").read_text())
R = Path(rec["topic"])
dest = src / "recon_data"
assert not dest.exists(), f"{dest} exists: not overwriting"
pdf = next(k for k in man["files"] if k.endswith(".pdf"))
png = next(k for k in man["files"] if k.endswith("dpi.png"))
fixed = {top / "peds_af12_optimal_600dpi.pdf": src / pdf, top / "peds_af12_optimal_600dpi.png": src / png}
for f in (*fixed, top / "RECORD.md"):
    assert not f.exists(), f"{f} exists: not overwriting"
for k, v in man["files"].items():                       # the edition is intact before anything is added
    assert sha(src / k) == v["sha256"], f"{k}: differs from MANIFEST.json"
log(f"edition intact: {len(man['files'])} files equal MANIFEST.json")

todo = []                                               # (column, contrast, key, source, expected sha or None)
for c, s_ in rec["gt_sha256"].items():
    todo.append(("GT (reference)", c, "gt", R / f"recon/gt_{c}_complex.npy", s_))
for c, cols in rec["volumes"].items():
    for lab, v in cols.items():
        todo.append((lab, c, v["key"], Path(v["path"]), v["sha256"]))
todo.append(("sampling mask", "T1w + T2s", "mask_af12_3d", R / "data/mask_af12_3d.h5", None))
names = [t[3].name for t in todo]
assert len(set(names)) == len(names), "two source files share a name"
dest.mkdir()
files, total = {}, 0
for lab, c, key, p, want in todo:
    got_src = sha(p)
    assert want is None or got_src == want, f"{p}: the topic's file changed since the figure was drawn"
    q = dest / p.name
    shutil.copyfile(p, q)
    got = sha(q)
    assert got == got_src, f"{q}: the copy differs from its source"
    e = dict(column=lab, contrast=c, key=key, source=str(p), bytes=q.stat().st_size, sha256=got,
             equals_figure_record=want is not None)
    if q.suffix == ".npy":
        a = np.load(q, mmap_mode="r")
        e.update(shape=list(a.shape), dtype=str(a.dtype))
    files[q.name] = e
    total += e["bytes"]
    log(f"  {q.name:<44} {lab:<15} {c:<9} {e['bytes'] / 2**20:7.1f} MiB  {got[:12]}")
(dest / "MANIFEST.json").write_text(json.dumps(dict(
    what="full 3-D volumes behind every column of the pediatric optimal figure (volume axes RO, PE, SPE; voxels "
         "0.7 x 0.7 x 1.35 mm; *_complex.npy complex, *_mag.npy magnitude; the figure draws magnitudes), and the "
         "sampling mask Omega",
    figure_record=recs[0].name, topic=str(R), files=files, total_bytes=total), indent=2))
log(f"recon_data: {len(files)} files, {total / 2**30:.2f} GiB, every copy equals its source; "
    f"{sum(f['equals_figure_record'] for f in files.values())} equal the SHA-256 of the figure's record")

for q, p in fixed.items():
    shutil.copyfile(p, q)
    assert sha(q) == man["files"][p.name]["sha256"], q
    log("fixed name:", q.name, "=", p.name)

n_img = ppi = "?"
try:                                                    # resolution of the panels inside the PDF
    out = subprocess.run(["pdfimages", "-list", str(src / pdf)], capture_output=True, text=True, check=True).stdout.splitlines()[2:]
    n_img, ppi = len(out), sorted({ln.split()[12] for ln in out})
except Exception as ex:                                 # pdfimages missing: say so, do not guess
    log("pdfimages not run:", ex)
log(f"PDF panels: {n_img} images, x-ppi {ppi}")

rows = "\n".join(f"| {k} | {v['mcgs_psnr']:.3f} | {v['lead_psnr']:+.3f} | {v['vs']} |" for k, v in man["per_row"].items())
(top / "RECORD.md").write_text(f"""# Pediatric T1w + T2* AF12: optimal result (record)

**Record: `{src.name}/`** -- designated by the user on {args.date} ("Record v2 as the optimal solution for children").
Fixed names in this folder (byte copies of the record): `peds_af12_optimal_600dpi.pdf`, `peds_af12_optimal_600dpi.png`.
`v1_lesion_46_149_171/` is the earlier edition (arrows at each panel's own largest error); kept, not the record.

## What the record is

{man['what']}.
Data: one 16-year-old patient with tuberous sclerosis, T1w + T2*, acceleration factor 12; topic `{R}`.
Columns: {', '.join(man['columns'])}. MC-GS first on PSNR, SSIM and NMSE in all six rows: {man['mcgs_first_on_every_row_and_metric']}.

| row | MC-GS PSNR (dB) | lead (dB) | over |
|---|---|---|---|
{rows}

## Files of `{src.name}/`

- `{pdf}` -- the figure as PDF: text as vectors (TrueType embedded), {n_img} panels embedded at {ppi} ppi.
- `{png}` -- the figure as PNG at {man['files'][png].get('dpi', 600)} dpi, {man['files'][png].get('px')} pixels.
- `*_data.npz` -- every slice that is drawn (reference, eleven reconstructions, head mask, error region, sampling-mask
  planes) with the zoom box and the arrow positions in `meta_json`.
- `recon_data/` -- the original data: the full 3-D volumes of every column for both contrasts and the sampling mask
  ({len(files)} files, {total / 2**30:.2f} GiB), `recon_data/MANIFEST.json` with shape, dtype and SHA-256; every volume
  equals the SHA-256 written in the figure's record JSON.
- `record_*.json` -- every number, every volume's path and SHA-256, the arrow rule; `MANIFEST.json` -- sizes and
  SHA-256 of the figure files; `fig_peds_optimal.py` -- the script as run.
- Regenerate: `{man['regenerate']}`

## Caveats

{man['caveats']}. No reader study: the figure shows that the nodules stay visible at 12-fold acceleration, not that a
diagnosis is better. The arrows mark two T2* signal voids at the ventricular wall; the lesion description is visual,
not a radiological reading, and the body side is not known (no orientation record in the data). "GT" is the
GRAPPA-completed 2x reference, not a fully sampled acquisition.
""")
log("wrote", top / "RECORD.md")
log("DONE")
