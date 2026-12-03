#!/usr/bin/env python3
"""promote_record.py -- make a later edition of the pediatric optimal figure the record of the stage, keeping the
previous record (user 2026-12-02 21:19 PST: the tuned MC-GS figure, planes 46 / 166 / 174, "recorded as the phased
optimal 'for children' experiment", 600-dpi PDF on the GPU server).

In the record folder (the parent of --src):
  previous_record_<prev>/   RECORD.md and the two fixed-name files of the previous record, MOVED here (renamed, not
                            rewritten) after checking that the fixed-name files are byte copies of the previous
                            edition's 600-dpi files
  peds_af12_optimal_600dpi.pdf / .png   byte copies of the new edition's 600-dpi files
  RECORD.md                 the new record, with the history of the earlier editions
In the new edition's folder (--src):
  recon_data/               the MC-GS volumes of the tuning run (the npz of the worktree, byte copy, both contrasts,
                            magnitude and complex) and training_settings.json (the run's ledger row without
                            scores of other runs, the trainer command); MANIFEST.json lists every other column's
                            volume as a file of the previous record's recon_data/, each checked against the SHA-256 in
                            the new figure's record JSON (those volumes are not copied a second time)

Stops before changing anything if the edition differs from its MANIFEST.json, a volume differs from the record JSON,
or recon_data/ already exists. CPU only; no server time stamp is read or written (dates come from --date).

  gpu.py run --cpu -- @python autoresearch/peds_af12_optimal_20261128/promote_record.py --src NEW_FOLDER \
      --prev v2_lesion_arrows_46_149_171 --date "YYYY-MM-DD HH:MM TZ" --words "..."
"""
import argparse
import csv
import hashlib
import json
import shlex
import shutil
import subprocess
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, help="the new edition's folder (written by fig_peds_optimal.py --out_dir)")
ap.add_argument("--prev", required=True, help="folder name of the current record's edition (holds recon_data/)")
ap.add_argument("--date", required=True, help="local date and time of the user's designation (this Mac's clock)")
ap.add_argument("--words", required=True, help="the user's words")
ap.add_argument("--ledger", default="/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_peds_af12_tune_20261130/experiments.jsonl")
ap.add_argument("--worktree", default="/data0/congcong/code/GS/mcgs_peds_wt")
ap.add_argument("--base_exp", default="p5_ptvp001c002_i8000", help="the registered gs_joint_p5 run in the worktree ledger")
args = ap.parse_args()
log = lambda *a: print(*a, flush=True)
FIXED = ("peds_af12_optimal_600dpi.pdf", "peds_af12_optimal_600dpi.png")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


src = Path(args.src)
top = src.parent
prev = top / args.prev
recs = sorted(src.glob("record_*.json"))
assert len(recs) == 1, recs
rec = json.loads(recs[0].read_text())
man = json.loads((src / "MANIFEST.json").read_text())
run = rec["mcgs_key"]
assert run.startswith("p6_"), f"the new edition's MC-GS is not a tuning run: {run}"
dest = src / "recon_data"
assert not dest.exists(), f"{dest} exists: not overwriting"
moved = top / f"previous_record_{args.prev.split('_')[0]}"
assert not moved.exists(), f"{moved} exists: not overwriting"

# ---- checks before anything is changed ----
for k, v in man["files"].items():
    assert sha(src / k) == v["sha256"], f"{k}: differs from MANIFEST.json"
log(f"new edition intact: {len(man['files'])} files equal its MANIFEST.json")
pman = json.loads((prev / "MANIFEST.json").read_text())
ppdf = next(k for k in pman["files"] if k.endswith("dpi.pdf"))
ppng = next(k for k in pman["files"] if k.endswith("dpi.png"))
for f, p in zip(FIXED, (ppdf, ppng)):
    assert sha(top / f) == pman["files"][p]["sha256"], f"{f} is not a byte copy of {args.prev}/{p}"
log(f"fixed-name files are byte copies of {args.prev}/ (nothing is lost by moving them)")
assert (top / "RECORD.md").exists()

prev_data = json.loads((prev / "recon_data/MANIFEST.json").read_text())["files"]
elsewhere = {}
for c, s_ in rec["gt_sha256"].items():                 # the reference
    n = f"gt_{c}_complex.npy"
    got = sha(prev / "recon_data" / n)
    assert got == s_ == prev_data[n]["sha256"], f"{n}: not the reference of the new figure"
    elsewhere[f"GT (reference) {c}"] = dict(file=f"../../{args.prev}/recon_data/{n}", sha256=got)
mc_src = None
for c, cols in rec["volumes"].items():
    for lab, v in cols.items():
        p = Path(v["path"])
        if lab == "MC-GS":
            assert p.name == f"{run}_volumes.npz", p
            mc_src = p
            continue
        got = sha(prev / "recon_data" / p.name)
        assert got == v["sha256"] == prev_data[p.name]["sha256"], f"{lab} {c}: {p.name} differs from the new figure's volume"
        elsewhere[f"{lab} {c}"] = dict(file=f"../../{args.prev}/recon_data/{p.name}", key=v["key"], sha256=got)
n = "mask_af12_3d.h5"
elsewhere["sampling mask"] = dict(file=f"../../{args.prev}/recon_data/{n}", sha256=sha(prev / "recon_data" / n))
assert elsewhere["sampling mask"]["sha256"] == prev_data[n]["sha256"]
want = {rec["volumes"][c]["MC-GS"]["sha256"] for c in rec["volumes"]}
assert len(want) == 1 and sha(mc_src) == next(iter(want)), "the tuning run's npz changed since the figure was drawn"
log(f"{len(elsewhere)} volumes equal the previous record's recon_data/; MC-GS npz equals the figure's record")

row = [r for r in map(json.loads, open(args.ledger)) if r.get("exp") == run]
assert len(row) == 1 and row[0]["rc"] == 0, f"ledger rows for {run}: {len(row)}"
row = row[0]
with open(Path(args.worktree) / "autoresearch_peds.tsv") as f:
    bt = shlex.split({r["exp"]: r["args"] for r in csv.DictReader(f, delimiter="\t")}[args.base_exp])
head = subprocess.run(["git", "-C", args.worktree, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

# ---- changes ----
dest.mkdir()
q = dest / mc_src.name
shutil.copyfile(mc_src, q)
assert sha(q) == next(iter(want)), "copy differs"
with np.load(q) as z:
    keys = {k: dict(shape=list(z[k].shape), dtype=str(z[k].dtype)) for k in z.files}
settings = dict(
    run=run, seed=row["seed"], iterations=row["iters"], gaussians=row["npts"],
    trainer=f"arc/cycle.py in {args.worktree} (git HEAD {head})",
    command="arc/cycle.py " + shlex.join([run if x == args.base_exp else x for i, x in enumerate(bt)
                                          if x != "--gpu" and (i == 0 or bt[i - 1] != "--gpu")]
                                         + row["keeper"] + row["change"]),
    command_note=f"the registered gs_joint_p5 command ({args.base_exp}, worktree ledger autoresearch_peds.tsv) plus the "
                 "kept changes of the tuning loop; the later --set of a key wins (T1w wavelet weight 0.045 -> 0.03); "
                 "--gpu is the card gpu.py gave the job",
    changes_vs_gs_joint_p5=row["keeper"] + row["change"],
    head_scores=row["primary"],
    head_margins_over_best_other_arm=row["primary_margins"],
    margins_note="the topic's scripts/score_candidate.py: this run minus the best value any other arm reaches in "
                 "logs/rescore.json (every GS-single run counted, joint GS arms excluded); positive = MC-GS better",
    ledger=args.ledger)
(dest / "training_settings.json").write_text(json.dumps(settings, indent=2))
files = {q.name: dict(column="MC-GS", contrast="T1w + T2s", keys=keys, source=str(mc_src), bytes=q.stat().st_size,
                      sha256=sha(q), npz_keys="recT1 = T1w, recFL = T2* (the trainer calls the second contrast FL)")}
files["training_settings.json"] = dict(bytes=(dest / "training_settings.json").stat().st_size,
                                       sha256=sha(dest / "training_settings.json"))
(dest / "MANIFEST.json").write_text(json.dumps(dict(
    what="original data of the record figure: the tuned MC-GS volumes here; every other column (reference, ten other "
         "methods per contrast) and the sampling mask are files of the previous record's recon_data/, checked to have "
         "the SHA-256 that the new figure's record JSON wrote",
    figure_record=recs[0].name, files=files, other_columns_in=elsewhere), indent=2))
log(f"recon_data/: {q.name} ({q.stat().st_size / 2**20:.0f} MiB), training_settings.json, MANIFEST.json")

moved.mkdir()
for f in ("RECORD.md", *FIXED):
    (top / f).rename(moved / f)
log(f"previous record moved to {moved.name}/")
pdf = next(k for k in man["files"] if k.endswith("dpi.pdf"))
png = next(k for k in man["files"] if k.endswith("dpi.png"))
for f, p in zip(FIXED, (pdf, png)):
    shutil.copyfile(src / p, top / f)
    assert sha(top / f) == man["files"][p]["sha256"], f
    log("fixed name:", f, "=", p)

n_img = ppi = "?"
try:
    out = subprocess.run(["pdfimages", "-list", str(src / pdf)], capture_output=True, text=True, check=True).stdout.splitlines()[2:]
    n_img, ppi = len(out), sorted({ln.split()[12] for ln in out})
except Exception as ex:
    log("pdfimages not run:", ex)
fonts = []
try:
    out = subprocess.run(["pdffonts", str(src / pdf)], capture_output=True, text=True, check=True).stdout.splitlines()[2:]
    fonts = [f"{ln.split()[0]} (embedded {ln.split()[-5]})" for ln in out]
except Exception as ex:
    log("pdffonts not run:", ex)
log(f"PDF panels: {n_img} images, x-ppi {ppi}; fonts: {', '.join(fonts)}")

rows = "\n".join(f"| {k} | {v['mcgs_psnr']:.3f} | {v['lead_psnr']:+.3f} | {v['vs']} |" for k, v in man["per_row"].items())
(top / "RECORD.md").write_text(f"""# Pediatric T1w + T2* AF12: optimal result of the stage (record)

**Record: `{src.name}/`** -- designated by the user on {args.date} ("{args.words}").
Fixed names in this folder (byte copies of the record): `{FIXED[0]}`, `{FIXED[1]}`.

Earlier editions (kept, not the record):
- `{args.prev}/` -- the record from 2026-11-30 05:56 PST to {args.date} (planes 46 / 149 / 171, registered gs_joint_p5);
  its RECORD.md and fixed-name copies are in `{moved.name}/`, its original data in `{args.prev}/recon_data/`.
- `v3_through_nodule_A_46_166_174/` -- the same planes as the record, registered (untuned) gs_joint_p5.
- `v1_lesion_46_149_171/` -- arrows at each panel's own largest error.

## What the record is

{man['what']}.
Data: one 16-year-old patient with tuberous sclerosis, T1w + T2*, acceleration factor 12; topic `{rec['topic']}`.
Columns: {', '.join(man['columns'])}; the top row of method names keeps the font of the viewing figure (the user asked
to keep it; same script and settings, fonts in the PDF: {', '.join(f.split(' (')[0] for f in fonts) or 'not listed'}).
MC-GS first on PSNR, SSIM and NMSE in all six rows:
{man['mcgs_first_on_every_row_and_metric']}.
MC-GS = `{run}`: gs_joint_p5 with the two changes the tuning loop of 2026-11-30 .. 2026-12-02 kept (T1w wavelet weight
0.045 -> 0.03, edge-TV weight floor 0.10 -> 0.05), seed 42; whole-volume head PSNR T1w {row['m_T1w_head_psnr']:.3f} dB
(gs_joint_p5 39.003); a second seed (7) gave 39.135. Settings: `recon_data/training_settings.json`.

| row | MC-GS PSNR (dB) | lead (dB) | over |
|---|---|---|---|
{rows}

## Files of `{src.name}/`

- `{pdf}` -- the figure as PDF: text as vectors ({', '.join(fonts) or 'fonts not listed'}), {n_img} panels
  embedded at {ppi} ppi.
- `{png}` -- the figure as PNG at {man['files'][png].get('dpi', 600)} dpi, {man['files'][png].get('px')} pixels.
- `*_data.npz` -- every slice that is drawn, with the zoom box and the arrow positions in `meta_json`.
- `recon_data/` -- the original data: `{q.name}` (the tuned MC-GS volumes, both contrasts) and
  `training_settings.json`; the volumes of every other column and the sampling mask are those of
  `{args.prev}/recon_data/` (same SHA-256, listed in `recon_data/MANIFEST.json`, not copied a second time).
- `record_*.json` -- every number, every volume's path and SHA-256; `MANIFEST.json` -- sizes and SHA-256 of the
  figure files; `fig_peds_optimal.py` -- the script as run.
- Regenerate: `{man['regenerate']}`

## Caveats

{man['caveats']}. No reader study: the figure shows that the nodules stay visible at 12-fold acceleration, not that a
diagnosis is better. The arrows mark the nodule at the ventricular wall; the lesion description is visual, not a
radiological reading, and the body side is not known (no orientation record in the data). "GT" is the
GRAPPA-completed 2x reference, not a fully sampled acquisition.
""")
log("wrote", top / "RECORD.md", sha(top / "RECORD.md"))
log("DONE")
