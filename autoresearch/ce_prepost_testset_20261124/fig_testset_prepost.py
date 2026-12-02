#!/usr/bin/env python3
"""fig_testset_prepost.py -- the plain-scan / enhanced three-plane figure of record, drawn for one TEST subject at AF12.

The figure of record (clinical verification, ../ce_af12_rerun_20261112/figures/results_optimal) is drawn by
../ce_af16_lesion_figs_20261107/fig_lesion_plane_prepost.py in topic mode. As ../ce_af12_rerun_20261112/fig_af12_prepost.py
does for the record subject, this wrapper reads that script, replaces a fixed list of texts (each must occur exactly
once, otherwise it stops) and runs it, so drawing, panel arithmetic and checks are the record script's own; the script
file is not edited. Replacements:
  mask / AF label / file stem   AF12 mask of the subject's topic, "nominal AF 12", stem ce_testset_<subject>_...
  lesion                        <subject>/lesion/lesion_roi.npz ("lesion", from the truth, lesion_roi.py) instead of the
                                record study's lesion core; captions say "lesion" instead of "lesion core"
  volumes                       the swept arms at the lambda / kernel of the subject's table (tables/table_<subject>.json,
                                best head PSNR per scan) instead of the topic's logs/summary.json (test topics have none);
                                MC-GS = gs_joint_tuned_<scan>_mag.npy (tuned final config, the MC-GS row of the table);
                                3D-DIP / 3D-INR = the output-support versions (passed with --arm)
  gate                          after loading, the head PSNR of every drawn volume (the script's own head mask and peak)
                                must equal its table value within 0.01 dB
  arrow                         lesion mode, one point per plane for BOTH scans (rule for patient figures, 2026-11-29: the
                                arrow marks the lesion, same place in every panel and in both contrasts, head on the lesion
                                rim): the rim point where the summed error gap (other methods' median minus MC-GS, both
                                scans) is largest; the record script chooses one point per row
  zoom window                   a magnified image box in which more than 2 % of the lesion pixels of the GT lie above the row
                                window (an enhancing mass) is shown in its own window, P99.7 of those lesion pixels; the
                                whole slices keep the record window (slice P99.9 / brightness); the caption names the boxes
Only the three test topics of this study are accepted as --topic.
  gpu.py run --cpu -- @python autoresearch/ce_prepost_testset_20261124/fig_testset_prepost.py \
      --topic <OUT>/subjects/<s>/topic_af12 --three TRA COR SAG --out DIR --label "..." [record-script options]
After drawing, the PNG / PDF / preview / record JSON are copied to MCGS_ARTIFACT_DIR. No clock value is read or written.
"""
import hashlib
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "ce_af16_lesion_figs_20261107" / "fig_lesion_plane_prepost.py"
OUT = "/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_ce_prepost_testset_20261124"
SUBJECTS = ("9003136585", "9002944080", "9000103445")

argv = sys.argv[1:]
assert "--topic" in argv and "--out" in argv and "--three" in argv, "--topic, --out and --three are required"
topic = argv[argv.index("--topic") + 1].rstrip("/")
subj = next((s for s in SUBJECTS if topic == f"{OUT}/subjects/{s}/topic_af12"), None)
assert subj is not None, f"--topic must be one of the test topics {OUT}/subjects/<subject>/topic_af12"
assert "--mc_npz" not in argv, "MC-GS of a test subject is gs_joint_tuned_<scan>_mag.npy of its topic"
out = Path(argv[argv.index("--out") + 1])
TABLE = f"{OUT}/subjects/{subj}/tables/table_{subj}.json"
LESION = f"{OUT}/subjects/{subj}/lesion/lesion_roi.npz"

PATCH = [
    # AF12 mask, label, stems (as fig_af12_prepost.py)
    ('with h5py.File(TOPIC / "sim/mask/mask_af16_3d.h5", "r") as f:',
     'with h5py.File(TOPIC / "sim/mask/mask_af12_3d.h5", "r") as f:'),
    ('AF_LABEL = f"nominal AF 16, actual {NPL / NSAMP:.2f}x"',
     'AF_LABEL = f"nominal AF 12, actual {NPL / NSAMP:.2f}x"'),
    ('f"ce_af16_lesion_three_planes_{t}_{c_}_{s_}_prepost_{SAFE}"',
     f'f"ce_testset_{subj}_three_planes_{{t}}_{{c_}}_{{s_}}_prepost_{{SAFE}}"'),
    ('f"ce_af16_lesion_{ANAT[axis].lower()}{idx}_prepost_{SAFE}"',
     f'f"ce_testset_{subj}_{{ANAT[axis].lower()}}{{idx}}_prepost_{{SAFE}}"'),
    # volumes: lambda / kernel from the subject's table, MC-GS = tuned final config
    ('    summ = json.load(open(TOPIC / "logs/summary.json"))\n'
     '    for s in SCANS:\n'
     '        sel = {r["method"]: r for r in summ if r["contrast"] == s}\n',
     f'    summ = json.load(open("{TABLE}"))["rows"]\n'
     '    for s in SCANS:\n'
     '        sel = {r["method"]: dict(r, lam=(float(r["lam"]) if r.get("lam") is not None else None),\n'
     '                                 ksize=(int(r["ksize"]) if r.get("ksize") is not None else None))\n'
     '               for r in summ if r["contrast"] == s}\n'),
    ('"GS-single": R_ / f"gs_single_{s}_mag.npy", MC: R_ / f"gs_joint_{s}_mag.npy"}',
     '"GS-single": R_ / f"gs_single_{s}_mag.npy", MC: R_ / f"gs_joint_tuned_{s}_mag.npy"}'),
    # lesion of the test subject + gate of the drawn volumes against the table
    ('with np.load(ROI, allow_pickle=False) as z:\n'
     '    names = [str(n) for n in z["names"]]\n'
     "    core = z[f\"roi{names.index('病灶核心')}\"] > 0\n",
     f'_tab = {{(r["method"], r["contrast"]): float(r["head_psnr"]) for r in json.load(open("{TABLE}"))["rows"]}}\n'
     '_key = {"ZF": "zf", "CG-SENSE": "cgsense", "CS-SENSE": "cssense_o200", "Joint SENSE": "jcssense", "L1-SPIRiT": "spirit",\n'
     '        "ZS-SSDU": "zsssdu", "3D-DIP": "dip", "3D-INR": "inr", "MC-INR": "mcinr", "GS-single": "gs_single", MC: "gs_joint"}\n'
     'GATE = {}\n'
     'for s in SCANS:\n'
     '    for lab, key in _key.items():\n'
     '        _d = vol[s][lab][head[s]].astype(np.float64) - gt[s][head[s]]\n'
     '        _hp = float(20 * np.log10(gmax[s]) - 10 * np.log10(np.mean(_d ** 2)))\n'
     '        GATE[f"{lab}:{s}"] = dict(drawn=_hp, table=_tab[(key, s)])\n'
     '        assert abs(_hp - _tab[(key, s)]) <= 0.01, f"GATE {lab} {s}: drawn volume head PSNR {_hp:.4f} vs table {_tab[(key, s)]:.4f}"\n'
     'log(f"gate: all {len(GATE)} drawn volumes reproduce their table head PSNR within 0.01 dB")\n'
     f'with np.load("{LESION}", allow_pickle=False) as z:\n'
     '    core = z["lesion"] > 0\n'),
    # arrow: one rim point per plane for both scans
    ('            yy, xx = np.unravel_index(np.argmax(sc), sc.shape)\n',
     '            yy, xx = np.unravel_index(np.argmax(sc), sc.shape)\n'
     '            r["_sc"], r["_sm"] = sc, {lab: D(sm[lab], axis)[zs] for lab in sm}\n'),
    ('    log(f"{ANAT[axis]} {idx}: all {len(LABELS) * 2 * 3} panel numbers match the evaluator; "\n',
     '    if args.arrow:                     # one point for both scans of the plane (patient-figure rule, 2026-11-29)\n'
     '        tot = out[0]["_sc"] + out[1]["_sc"]\n'
     '        yy, xx = np.unravel_index(np.argmax(tot), tot.shape)\n'
     '        assert np.isfinite(tot[yy, xx]) and tot[yy, xx] > 0, f"{ANAT[axis]} {idx}: no rim point where MC-GS is better summed over both scans"\n'
     '        for r in out:\n'
     '            at = {lab: float(r["_sm"][lab][yy, xx]) for lab in r["_sm"]}\n'
     '            r["arrow"], r["arrow_gap"] = (int(xx), int(yy)), float(r["_sc"][yy, xx])\n'
     '            r["arrow_worse"] = sorted(lab for lab in at if lab != MC and at[lab] > at[MC])\n'
     '            log(f"  arrow (both scans) {ANAT[axis]} {idx} {r[\'scan\']}: box pixel ({xx}, {yy}), error gap {r[\'arrow_gap\']:+.4f}, "\n'
     '                f"higher than MC-GS in {len(r[\'arrow_worse\'])} of {len(at) - 1} other reconstructions")\n'
     '        for r in out:\n'
     '            del r["_sc"], r["_sm"]\n'
     '    log(f"{ANAT[axis]} {idx}: all {len(LABELS) * 2 * 3} panel numbers match the evaluator; "\n'),
    # magnified image box: own window where the lesion is brighter than the row window (an enhancing mass would be a
    # flat white blob in the record window = slice P99.9 / brightness); the whole slices keep the record window
    ('    for r in rows:\n        r["vmax"] /= args.brightness\n',
     '    for r in rows:\n        r["vmax"] /= args.brightness\n'
     '        zz = r["zoom"]\n'
     '        zb = (slice(zz["y0"], zz["y0"] + zz["w"]), slice(zz["x0"], zz["x0"] + zz["w"]))\n'
     '        lv = D(r["g2"], r["axis"])[zb][D(core[r["sl"]], r["axis"])[zb]]    # lesion pixels of the GT box\n'
     '        sat = float(np.mean(lv > r["vmax"])) if lv.size else 0.0\n'
     '        r["zvmax"] = max(r["vmax"], float(np.quantile(lv, 0.997))) if sat > 0.02 else r["vmax"]\n'
     '        if r["zvmax"] > r["vmax"]:\n'
     '            log(f"  zoom window {ANAT[r[\'axis\']]} {r[\'idx\']} {r[\'scan\']}: {100 * sat:.1f} % of the lesion in the GT box above the "\n'
     '                f"row window -> own window P99.7 of the lesion = {r[\'zvmax\'] / r[\'vmax\']:.2f} x the row window")\n'),
    ('bL.imshow(crop(D(r["g2"], axis), z), cmap="gray", vmin=0, vmax=r["vmax"], origin="lower", aspect="auto")',
     'bL.imshow(crop(D(r["g2"], axis), z), cmap="gray", vmin=0, vmax=r["zvmax"], origin="lower", aspect="auto")'),
    ('bL.imshow(crop(D(v, axis), z), cmap="gray", vmin=0, vmax=r["vmax"], origin="lower", aspect="auto")',
     'bL.imshow(crop(D(v, axis), z), cmap="gray", vmin=0, vmax=r["zvmax"], origin="lower", aspect="auto")'),
    ('    fig.text(0.5, 1 - 0.40 / fh, ";   ".join(cap[:2]) + "\\n" + ";   ".join(cap[2:]) + "\\n" + cap2,\n',
     '    zown = [f"{ANAT[r[\'axis\']].lower()} {SCAN_NAME[r[\'scan\']].lower()}" for r in rows if r["zvmax"] > r["vmax"]]\n'
     '    if zown:\n'
     '        h_, s_, t_ = cap2.partition("\\n")\n'
     '        cap2 = (h_ + "; magnified image box of " + ", ".join(zown) + ": own window (P99.7 of the lesion in the GT box), "\n'
     '                "as more than 2 % of the lesion is brighter than the row window" + s_ + t_)\n'
     '    fig.text(0.5, 1 - 0.40 / fh, ";   ".join(cap[:2]) + "\\n" + ";   ".join(cap[2:]) + "\\n" + cap2,\n'),
    # captions
    ('+ " (same place along a row): where the error of the other methods (median of the nine "',
     '+ " (same place in every panel of a plane, plain and enhanced scan): where the error of the other methods (median of the nine "'),
    ('"reconstructions other than ZF and MC-GS, 7x7 mean) exceeds that of MC-GS the most inside the box"',
     '"reconstructions other than ZF and MC-GS, 7x7 mean) exceeds that of MC-GS the most inside the box, summed over both scans"'),
    ('(", on the boundary of the lesion core" if args.arrow_mode == "lesion" else "")',
     '(", on the boundary of the lesion" if args.arrow_mode == "lesion" else "")'),
    ('f"in every panel, the {args.inset}x{args.inset} box centred on the lesion core of that plane is outlined on the "',
     'f"in every panel, the {args.inset}x{args.inset} box centred on the lesion of that plane is outlined on the "'),
]

text = SRC.read_text()
print(f"fig_testset_prepost: {SRC.name} sha256 {hashlib.sha256(text.encode()).hexdigest()[:16]}; subject {subj}", flush=True)
for old, new in PATCH:
    assert text.count(old) == 1, f"{SRC.name}: expected exactly one occurrence of\n{old}\nfound {text.count(old)}"
    text = text.replace(old, new)
assert "mask_af16" not in text and "nominal AF 16" not in text and "ce_af16_lesion" not in text and "病灶核心" not in text
sys.argv = [str(SRC), *argv]
before = set(out.glob("*")) if out.exists() else set()
exec(compile(text, str(SRC), "exec"), {"__name__": "__main__", "__file__": str(SRC)})
if "--save_data" in argv:      # keep the code that drew the figure beside its data
    (out / "fig_lesion_plane_prepost_as_run_testset.py").write_text(text)
    shutil.copy2(__file__, out / Path(__file__).name)
art = Path(os.environ.get("MCGS_ARTIFACT_DIR", ""))
if art.is_dir():
    for p in sorted(set(out.glob("*")) - before):
        if p.suffix in (".png", ".pdf", ".jpg", ".json"):
            shutil.copy2(p, art / p.name)
            print(f"artifact {p.name} ({p.stat().st_size} bytes)", flush=True)
