#!/usr/bin/env python3
"""save_recon_data_knee.py -- (CPU) keep the reconstructed volumes behind a knee figure next to it on the server.

User, 2026-12-06, on the S15 figure with the error range 0-0.15: "Store the reconstructed rawdata and the 600 dpi pdf
on the GPU server."

Reads the figure's record JSON in <output root>/gen/figures_afformat (every column's file and npz member), and copies
into  <output root>/gen/figures_afformat/recon_data_<subject>_<edition>/  the original files, unchanged:
  the nine comparison columns (ZF included)  <arm>_<T1|FLAIR>_complex.npy   complex volumes, FLAIR = T2 of the knee;
  GS-single                                  two *_volumes.npz (member rec);
  MC-GS and the two references               one *_full_volumes.npz (members recT1 / recFL, gtT1 / gtFL);
  the sampling                               mask_af12_3d.h5, mask_af12_pe.npy, support_T1.npy, support_T2.npy.
Every copy is re-hashed against its source. MANIFEST.json says which file and member is which column, how the figure
scales it, and the SHA-256 of the figure files (PNG, 600-dpi PDF) it belongs to. The volumes are those of the whole
subject, so a later figure of the same subject and edition (other layers or boxes) is added to the manifest with
--add instead of copying the data again. Read-only on the sources; nothing existing is overwritten.
No clock value is read or written; no personal name is printed.

  gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/save_recon_data_knee.py --stem <figure stem>
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--stem", required=True, help="stem of the figure in <output root>/gen/figures_afformat")
ap.add_argument("--add", action="store_true", help="the data folder exists: check it against this figure's record and add the figure")
args = ap.parse_args()
OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
FIG = OUT / "gen/figures_afformat"
log = lambda *a: print(*a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


rec = json.load(open(FIG / f"record_{args.stem}.json"))
SID, ED = rec["subject"], rec["edition"]
dest = FIG / f"recon_data_{SID.lower()}_{ED}"
topic = Path(f"/data0/congcong/code/GS/Results_20260908/KNEE_UIH_T1T2_AF12_{SID}")
figs = {}
for ext in (".png", ".pdf", "_caption.txt", "_script.py"):
    p = FIG / f"{args.stem}{ext}"
    assert p.exists(), f"missing figure file {p.name}"
    figs[p.name] = dict(sha256=sha(p), bytes=p.stat().st_size)
figs[f"record_{args.stem}.json"] = dict(sha256=sha(FIG / f"record_{args.stem}.json"))
log("figure files on the server:", ", ".join(f"{n} ({v.get('bytes', 0) / 2 ** 20:.1f} MiB)" for n, v in figs.items()))

columns, files = {}, {}
for c, cols in rec["volumes"].items():
    for lab, v in cols.items():
        src = Path(v["path"])
        files[src.name] = src
        columns[f"{c} / {lab}"] = dict(
            file=src.name, member=v["member"], volume_tissue_psnr=v["volume_tissue_psnr"],
            figure_scaling=("magnitude of the stored complex volume, as it is" if v["member"] is None else
                            f"member divided by the 99.9th percentile of the reference member of that contrast"))
mc = Path(next(v["path"] for v in rec["volumes"]["T1"].values() if v["member"] == "recT1"))
for c, key in (("T1", "gtT1"), ("T2", "gtFL")):
    columns[f"{c} / Reference"] = dict(file=mc.name, member=key, figure_scaling="member divided by its own 99.9th percentile")
for n in ("mask_af12_3d.h5", "mask_af12_pe.npy", "support_T1.npy", "support_T2.npy"):
    files[n] = topic / "data" / n
need = sum(p.stat().st_size for p in files.values())
log(f"{len(files)} source files, {need / 2 ** 30:.2f} GiB; {len(columns)} columns")

if args.add:
    man = json.load(open(dest / "MANIFEST.json"))
    for n, p in files.items():
        assert man["files"][n]["sha256"] == sha(p) == sha(dest / n), f"{n}: the stored copy is not this figure's source"
    assert args.stem not in man["figures"], "this figure is already listed"
    man["figures"][args.stem] = figs
    log("the stored data are this figure's sources (all SHA-256 equal); figure added to the manifest")
else:
    assert not dest.exists(), f"{dest} exists: use --add"
    free = shutil.disk_usage(FIG).free
    assert free > 10 * need, f"only {free / 2 ** 30:.0f} GiB free"
    dest.mkdir()
    man = dict(subject=SID, edition=ED, what="original reconstructed volumes of every column of the knee figures of this subject "
               "and edition, the two references and the sampling; files copied unchanged",
               layout="volumes (X = readout, left-right; Y = head-foot; Z = anterior-posterior), shape (190, 210, 176); "
                      "sagittal = v[x], coronal = v[:, :, z].T, transverse = v[:, y, :].T; FLAIR in a file name = T2 of the knee",
               references="T1: coil combination of the acquired k-space (corners of the phase-encode plane not acquired); "
                          "T2: the same with the partial-Fourier band also not acquired (zero-filled)",
               files={}, columns=columns, figures={args.stem: figs})
    for n, p in sorted(files.items()):
        shutil.copyfile(p, dest / n)
        h = sha(p)
        assert sha(dest / n) == h, f"{n}: copy differs from the source"
        man["files"][n] = dict(source=str(p), sha256=h, bytes=p.stat().st_size)
        log(f"  copied {n} ({p.stat().st_size / 2 ** 20:.1f} MiB)")
    (dest / "SHA256SUMS").write_text("".join(f"{v['sha256']}  {n}\n" for n, v in sorted(man["files"].items())))
(dest / "MANIFEST.json").write_text(json.dumps(man, indent=1))
log("data folder:", dest)
log("RECON_DATA_DONE", len(man["files"]), "files,", len(man["figures"]), "figure(s)")
