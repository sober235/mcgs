#!/usr/bin/env python3
"""fig_vwi_record.py -- the record-format three-plane pre / post figure for one VWI subject at AF12 on its readout slab.

Draws with ../t1flair_af_record_fig_20261120/fig_t1flair_af_record_format.py (the record format for subjects without
a lesion ROI: rows transverse / coronal / sagittal x pre / post, a zoom row under each image row, head-masked slice
PSNR / SSIM / NMSE in every panel, best of each row in bold, one grey and one error bar). As the house wrappers do,
it reads that script, replaces a fixed list of texts (each must occur exactly once, otherwise it stops) and runs it,
so drawing, panel arithmetic and checks are that script's own; the script file is not edited. Replacements:
  topic        the subject's topic_af12_x<slab> instead of the jiangyizhou T1 + FLAIR topic; contrasts pre / post
  volumes      the rows of the subject's table (tables/table_<S>.json, vwi_table.py): swept arms at their best
               lambda / kernel; 3D-DIP / 3D-INR = the output-support versions (cmp_support_x<slab>/logs/record_*.json);
               GS-single = gs_single (registered); MC-GS = gs_joint_tuned (tuned final config, the MC-GS row)
  gate         the script's own: each volume's head PSNR is recomputed and must equal the table within 0.005 dB
  mask / text  sim/mask/mask_af12_3d.h5; title, caption, row labels and file stem name the VWI subject and slab
Slice indices are slab-local (transverse = readout x - x0). Choose slices and boxes by anatomy (fig_pick.py).

  gpu.py run --cpu -- @python autoresearch/vwi3t_prepost_20261209/fig_vwi_record.py --subject V01 --slab 249-400 \
      --slices 72 150 148 --box_centres 135 148 60 148 60 145 [other options of the record script]
Writes into MCGS_ARTIFACT_DIR (PNG, preview JPEG, record JSON). No clock value is read or written.
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "t1flair_af_record_fig_20261120" / "fig_t1flair_af_record_format.py"
OUT = "/data2/congcong/code/codex_artifacts/mcgs_vwi3t_prepost_20261209"

argv = sys.argv[1:]
mine = {}
for k in ("--subject", "--slab"):
    assert k in argv, f"{k} is required"
    i = argv.index(k)
    mine[k] = argv[i + 1]
    del argv[i:i + 2]
SUBJ, SLAB = mine["--subject"], mine["--slab"]
assert "--af" not in argv and "--single" not in argv, "AF12 and the registered GS-single only"
TOPIC = f"{OUT}/subjects/{SUBJ}/topic_af12_x{SLAB}"
SUP = f"{OUT}/subjects/{SUBJ}/cmp_support_x{SLAB}"
TABLE = f"{OUT}/subjects/{SUBJ}/tables/table_{SUBJ}.json"
STEM = f"vwi{SUBJ}_x{SLAB.replace('-', '_')}"

PATCH = [
    ('ap.add_argument("--af", type=int, required=True, choices=[12, 16, 20, 24])',
     'ap.add_argument("--af", type=int, default=12, choices=[12])'),
    ('R = Path(f"/data0/congcong/code/GS/Results_20260908/T1FLAIR_AF{args.af}_v3_jiangyizhou")',
     f'R = Path("{TOPIC}")\nSUP = Path("{SUP}")'),
    ('GSKEY = "p14" if args.af == 12 else "p3"', 'GSKEY = "tuned"'),
    ('CONTRASTS = ("T1", "FLAIR")', 'CONTRASTS = ("pre", "post")'),
    ('    rows = {r["method"]: r for r in json.load(open(R / "logs/summary.json")) if r["contrast"] == c}\n',
     f'    rows = {{r["method"]: r for r in json.load(open("{TABLE}"))["rows"] if r["contrast"] == c}}\n'),
    ('("L1-SPIRiT", "spirit", (R / f"recon/spirit_ks{sp[\'ksize\']}_lam{sp[\'lam\']:g}_{c}_complex.npy",\n'
     '                                     f"ks {sp[\'ksize\']} lam {sp[\'lam\']:g}")),',
     '("L1-SPIRiT", "spirit", (R / f"recon/spirit_ks{int(sp[\'ksize\'])}_lam{float(sp[\'lam\']):g}_{c}_complex.npy",\n'
     '                                     f"ks {int(sp[\'ksize\'])} lam {float(sp[\'lam\']):g}")),'),
    ('("3D-DIP", "dip", (R / f"recon/dip_{c}_complex.npy", "")),',
     '("3D-DIP", "dip", (Path(json.load(open(SUP / f"logs/record_dip_{c}.json"))["volume"]), "output support")),'),
    ('("3D-INR", "inr", (R / f"recon/inr_{c}_complex.npy", "")),',
     '("3D-INR", "inr", (Path(json.load(open(SUP / f"logs/record_inr_{c}.json"))["volume"]), "output support")),'),
    ('("GS-single", f"gs_single_{GSKEY}", (R / f"recon/gs_single_{GSKEY}_{c}_mag.npy", GSKEY)),',
     '("GS-single", "gs_single", (R / f"recon/gs_single_{c}_mag.npy", "registered")),'),
    ('(MC, f"gs_joint_{GSKEY}", (R / f"recon/gs_joint_{GSKEY}_{c}_mag.npy", GSKEY))]',
     '(MC, "gs_joint", (R / f"recon/gs_joint_tuned_{c}_mag.npy", "tuned final config"))]'),
    ('LABELS = list(SRC["T1"])', 'LABELS = list(SRC["pre"])'),
    ('SHAPE = gt["T1"].shape\nassert gt["FLAIR"].shape == SHAPE', 'SHAPE = gt["pre"].shape\nassert gt["post"].shape == SHAPE'),
    ('with h5py.File(R / f"data/mask_af{args.af}_3d.h5", "r") as f:', 'with h5py.File(R / "sim/mask/mask_af12_3d.h5", "r") as f:'),
    ('TITLE = (f"jiangyizhou T1 + FLAIR, vd-Poisson mask, nominal AF {args.af}, actual {AFR:.2f}x"',
     f'TITLE = (f"3T vessel-wall imaging {SUBJ}, pre / post-contrast, readout slab x {SLAB}, Poisson-disc mask, '
     f'nominal AF {{args.af}}, actual {{AFR:.2f}}x"'),
    ('    TITLE = (f"{args.role}: T1 + FLAIR, acceleration factor {args.af}, vd-Poisson mask"',
     '    TITLE = (f"{args.role}: pre / post-contrast vessel-wall imaging, acceleration factor {args.af}, Poisson-disc mask"'),
    ('fl = EX["contrasts"]["FLAIR"]\n', ''),
    ('       f"AF = {NPL} plane points / {NSAMP} sampled points, one mask for both contrasts; the FLAIR scan acquired "\n'
     '       f"{round(fl[\'support_frac\'] * NPL)} of the {NPL} lines, so {round(fl[\'sampled_frac_of_plane\'] * NPL)} sampled points carry FLAIR data",\n',
     '       f"AF = {NPL} plane points / {NSAMP} sampled points, one mask for both scans; GT = CS-SENSE of all acquired lines; "\n'
     '       "slice indices are slab-local",\n'),
    ('(f"MC-GS / GS-single = the registered {GSKEY} arms" if args.single == "registered" else',
     '("MC-GS = tuned final config (seed 42); GS-single = the registered single arm; 3D-DIP / 3D-INR with output support"'
     ' if args.single == "registered" else'),
    ('"; CS-SENSE (converged TV), Joint SENSE and L1-SPIRiT at the lambda of the topic summary"',
     '"; CS-SENSE, Joint SENSE and L1-SPIRiT at the lambda / kernel of their best head PSNR"'),
    ('f"one {args.box}-voxel box per plane (the same for T1 and FLAIR), placed where MC-GS\'s error is furthest below the "\n'
     '        f"best other method (chosen against GT, for display only)")',
     'f"one {args.box}-voxel box per plane (the same for both scans), placed on the arteries by anatomy")'),
    ('            label(a, c, bold=True, line=1, fs=13, hh=h)',
     '            label(a, {"pre": "Pre-contrast", "post": "Post-contrast"}[c], bold=True, line=1, fs=13, hh=h)'),
    ('stem = f"t1flair_af{args.af}_three_planes_', f'stem = f"{STEM}_af{{args.af}}_three_planes_'),
]

text = SRC.read_text()
print(f"fig_vwi_record: {SRC.name} sha256 {hashlib.sha256(text.encode()).hexdigest()[:16]}; subject {SUBJ}, slab {SLAB}",
      flush=True)
for old, new in PATCH:
    assert text.count(old) == 1, f"{SRC.name}: expected exactly one occurrence of\n{old}\nfound {text.count(old)}"
    text = text.replace(old, new)
for bad in ('"T1"', '"FLAIR"', 'open(R / "logs/summary.json")', "T1FLAIR_AF{", "t1flair_af{"):
    assert bad not in text, f"left in the patched script: {bad}"
sys.argv = [str(SRC), *argv]
exec(compile(text, str(SRC), "exec"), {"__name__": "__main__", "__file__": str(SRC)})
