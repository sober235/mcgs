# Pediatric T1w + T2* AF12: optimal result of the stage

User, 2026-11-28 (session "Children"): the pediatric data had a paper figure (lesion planes, user 2026-09-18) but no
"optimal result of the stage" edition like the plain-scan / enhanced, different-mask and acceleration studies.
This folder holds that edition. Nothing was retrained; only the figure is new.

## RECORD (user, 2026-11-30 05:56 PST)

**Version 2 is the optimal result for the children's data** (user: "Record v2 as the optimal solution for children.
Then the corresponding original data and the 600 dpi pdf are saved to this GPU server.").

- Figure to show: `figures/peds_af12_optimal_46_149_171_T1w_T2s_lesionarrow.png` (200 dpi, local, ignored by git).
- Server (amax): `/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_peds_af12_optimal_20261128/`
  - `RECORD.md` — which edition is the record and what the folder holds;
  - `peds_af12_optimal_600dpi.pdf`, `peds_af12_optimal_600dpi.png` — the record under fixed names;
  - `v2_lesion_arrows_46_149_171/` — the record: 600-dpi PDF (vector text, 218 panels at 600 ppi) and PNG, the drawn
    slices (`*_data.npz`), the record JSON, the script as run, and `recon_data/` = the original data: the full 3-D
    volumes of all twelve columns for both contrasts and the sampling mask (25 files, see `recon_data/MANIFEST.json`),
    each equal to the SHA-256 in the figure's record JSON (`save_record_set.py`).
- Still open, the user's to decide: planes through lesion A for the coronal / sagittal rows; "GT" or "Reference".

## Version 3 (2026-11-30): the planes through nodule A

User, 2026-11-30, on the two points left open in the record: "Still use GT to draw the section passing through
nodule A." -> the column name "GT" stays; the coronal and the sagittal plane now pass through nodule A.

- Planes: transverse 46 / coronal 166 / sagittal 174. 166 and 174 are the planes nearest the centre of nodule A
  (RO 165.6 / PE 173.9); they were chosen on that, not on the ranking. All three planes now cut the same nodule;
  the transverse and the sagittal plane also cut lesion B, which is marked there too. A third T2* void in the lower
  right of the sagittal box (RO 174 / PE 172.5 / SPE 51) is not marked: its nature is unknown.
- Everything else is version 2: box, windows, colours, arrow rule, title without a side, "consistent with".
- MC-GS is first on PSNR, SSIM and NMSE in all six rows among the eleven drawn methods (18 of 18); the 110 drawn
  PSNR / SSIM values that the topic's per-slice record holds equal it (difference 0).

| plane | contrast | MC-GS PSNR (dB) | lead over the drawn GS-single (dB) | lead over the best of all single runs (dB) |
|---|---|---|---|---|
| transverse 46 | T1w | 39.813 | +0.051 | +0.040 |
| transverse 46 | T2* | 34.739 | +0.220 | +0.220 |
| coronal 166 | T1w | 39.489 | +0.006 | +0.002 |
| coronal 166 | T2* | 33.964 | +0.078 | +0.078 |
| sagittal 174 | T1w | 39.302 | +0.001 | **-0.010** |
| sagittal 174 | T2* | 34.049 | +0.168 | +0.168 |

  On sagittal 174 T1w MC-GS leads the drawn GS-single by 0.001 dB and is 0.010 dB behind another GS-single run of
  the topic that is not drawn (`run:p5_single_T1w_n96_i6000`). These are ties, not differences.
- Files: `figures/peds_af12_optimal_46_166_174_T1w_T2s_lesionarrow.png` (200 dpi, local), `..._preview.jpg`,
  `figures/record_..._46_166_174_..._lesionarrow.json`, `figures/MANIFEST_v3.json`; server
  `.../mcgs_peds_af12_optimal_20261128/v3_through_nodule_A_46_166_174/` (600-dpi PDF with 218 panels at 600 ppi and
  embedded fonts, 600-dpi PNG, drawn slices, record, script). Its 24 volumes are the ones already saved in
  `v2_lesion_arrows_46_149_171/recon_data/` (same SHA-256), so the original data were not copied a second time.
- Run: `gpu.py run --cpu -- @python autoresearch/peds_af12_optimal_20261128/fig_peds_optimal.py --slices 46 166 174
  --what "three planes through the same ventricular-wall nodule, consistent with a subependymal nodule"`.
- Status: drawn at the user's instruction; the user-designated record is still version 2 until the user says that
  version 3 replaces it.

## What it shows

- Data: one 16-year-old patient with tuberous sclerosis (TSC), T1w + T2*, acceleration factor 12 (2635 of 31616
  phase-encoding points, one mask for both contrasts). Topic on amax:
  `/data0/congcong/code/GS/Results_20260908/Peds_TSC_MTP_AF12_retro` (read only).
- Planes: transverse 46 / coronal 149 / sagittal 171 = the lesion planes of the paper's figure (topic README, user
  2026-09-18).
- Zoom box: 48 x 48 x 24 voxels = 33.6 x 33.6 x 32.4 mm, centred between the two nodules (RO 157 / PE 171 / SPE 46,
  the centre of the paper figure's box; the paper figure used 48 x 48 x 16 voxels, here 24 along SPE so that the
  magnified box is square on the page as in the other optimal figures).
- Columns: GT, ZF, CG-SENSE, CS-SENSE, Joint SENSE, L1-SPIRiT, ZS-SSDU, 3D-DIP, 3D-INR, MC-INR, GS-single, MC-GS.
  MC-GS = `gs_joint_p5` (stage 5); GS-single = `gs_single_p3f` on T1w, `gs_single_ar` on T2*.
- Look: both contrasts in one figure (record format with zoom rows), error map inferno [0, 0.08], panel text in a corner
  clear of the outlined box, red arrows only in the magnified weighted-image boxes.

## Version 2 (2026-11-29): arrows at the nodules — the record

The user asked whether version 1 was clinically reasonable. Three points were not, and version 2 (user: "yeah")
changes them. The numbers, planes, box, windows and colours are those of version 1.

1. **Arrows.** Version 1 put the arrow of every panel at that panel's own largest error (the rule of the
   different-mask figure, a volunteer without a lesion). In a patient figure an arrow is read as "the lesion is here":
   on transverse T1w only about 5 of 12 arrows were on the ring nodule, and on transverse T2* nearly all pointed at the
   other void. Version 2 draws the same arrows in all twelve panels of a row and in both contrasts, with the head at
   the rim of each nodule that the plane cuts (`--arrow_mode lesion`, the default; `--arrow_mode own` redraws version 1).
2. **Side.** The title said "right subependymal nodules" (copied from the topic README). The nodules lie on the
   image-right side of the transverse panel, the reference data carry no orientation record, and under the
   radiological display convention image right is the patient's left. The side is not known; the title no longer
   names one.
3. **Diagnosis wording.** The topic README states that the lesion appearances are visual, not a radiological reading.
   The title now says "ventricular-wall nodules consistent with subependymal nodules".

What the arrows mark (`probe_nodules.py`: connected components of T2* < 0.5 x the box median in the reference):

| lesion | centre RO / PE / SPE | size | T1w | T2* | cut by |
|---|---|---|---|---|---|
| A | 165.6 / 173.9 / 46.5 | 4.9 x 4.9 x 5.4 mm, 40 mm3 | bright ring, dark centre | round void | transverse 46 only |
| B | 147.7 / 172.8 / 44.7 | 5.6 x 6.3 x 4.1 mm, 32 mm3 | no ring, slightly dark | void, elongated left-right | transverse 46, coronal 149, sagittal 171 |

- A is the convincing nodule (ring on T1w, void on T2*). The coronal and the sagittal plane of the paper's set do not
  pass through it: they pass through B, 12 mm away. Whether B is a calcified nodule or a vein cannot be told from
  these two contrasts by me; it needs a radiologist.
- Planes through A would be coronal 165-167 and sagittal 172-176. In the topic's per-slice record MC-GS is first on
  both contrasts at coronal 165-167, but on sagittal 172-176 T1w it is 0.002 to 0.028 dB behind the best GS-single
  run (T2* ahead by 0.13 to 0.21 dB). The planes were not changed: they are the user's set of 2026-09-18.
- Not changed, to be decided by the user: the column name "GT" (the reference is GRAPPA-completed 2x data, not a
  fully sampled truth) and the title head "Pediatric case (16 y, tuberous sclerosis)".
- What the figure supports: at 12-fold acceleration both nodules stay visible in MC-GS (and in several other methods;
  not in ZF, blurred in 3D-DIP). It does not support "diagnostically better": the PSNR leads are hundredths to
  tenths of a dB, on one subject, without a reader study.

## Result

MC-GS is first on PSNR, SSIM and NMSE in all six rows (18 of 18). The 120 drawn PSNR / SSIM values equal the topic's
per-slice record `logs/find_slice_all_first_<c>.json` (difference 0).

| plane | contrast | MC-GS PSNR (dB) | GS-single PSNR (dB) | lead (dB) | lead over the best of all single runs (dB) |
|---|---|---|---|---|---|
| transverse 46 | T1w | 39.813 | 39.762 | +0.051 | +0.040 |
| transverse 46 | T2* | 34.739 | 34.518 | +0.220 | +0.220 |
| coronal 149 | T1w | 39.069 | 39.036 | +0.032 | +0.018 |
| coronal 149 | T2* | 33.877 | 33.808 | +0.068 | +0.068 |
| sagittal 171 | T1w | 39.249 | 39.243 | +0.006 | +0.006 |
| sagittal 171 | T2* | 33.856 | 33.655 | +0.201 | +0.201 |

"lead" is against the GS-single column that is drawn. The last column is the topic's stricter count, against every
GS-single run that was ever made on this subject (the numbers quoted in the topic README).

Caveats (from the topic README): one subject; MC-GS and the GS-single arms were tuned on this subject against its
reference; ZS-SSDU, 3D-DIP, 3D-INR and MC-INR were not tuned; the reference is GRAPPA-completed 2x data; the T1w leads
are hundredths of a dB. The arrows are placed with the help of GT and are for display only; the lesion positions
are my visual reading of the reference, not a radiologist's.

## Files

- `fig_peds_optimal.py` — draws the figure on the server CPU:
  `gpu.py run --cpu -- @python autoresearch/peds_af12_optimal_20261128/fig_peds_optimal.py [--out_dir NEW_FOLDER]`.
  Derived from `../peds_af12_lead_fig_20261111/fig_peds_prepost_format.py`; the arrow rule is that of
  `../diffmask_af16_masks_20261111/fig_masks_record_format.py --arrow_mode own`, with distances in mm because the
  voxels here are 0.7 x 0.7 x 1.35 mm.
- `save_record_set.py` — copies the full volumes behind the figure into the record's server folder and checks them
  against the figure's record JSON; writes the fixed-name copies and `RECORD.md`.
- `probe_nodules.py` — lists the T2* signal voids inside the zoom box and which planes cut them (the source of
  `LESIONS` in the figure script).
- `figures/peds_af12_optimal_46_149_171_T1w_T2s_lesionarrow_preview.jpg` — 2400-pixel preview of version 2;
  `figures/record_..._lesionarrow.json` — every number, every volume's path and SHA-256, the arrow positions;
  `figures/MANIFEST_v2.json` — the server folder's file list with sizes and SHA-256.
- Version 1 (arrows at each panel's own largest error): `figures/peds_af12_optimal_46_149_171_T1w_T2s_preview.jpg`,
  `figures/record_peds_af12_optimal_46_149_171_T1w_T2s.json`, `figures/MANIFEST.json`. Kept for the record; not the
  edition to show.
- Full resolution (not in git): amax
  `/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_peds_af12_optimal_20261128/` with
  `v2_lesion_arrows_46_149_171/` (current) and `v1_lesion_46_149_171/`, each with the 600-dpi PNG, the PDF (vector
  text, panels at 600 dpi), `..._data.npz` (every drawn slice), the record JSON and the script as run. 200-dpi viewing
  PNGs are in the local `figures/` folder (ignored by git).
