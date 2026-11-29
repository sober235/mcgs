# Pediatric T1w + T2* AF12: optimal result of the stage

User, 2026-11-28 (session "Children"): the pediatric data had a paper figure (lesion planes, user 2026-09-18) but no
"optimal result of the stage" edition like the plain-scan / enhanced, different-mask and acceleration studies.
This folder holds that edition. Nothing was retrained; only the figure is new.

## What it shows

- Data: one 16-year-old patient with tuberous sclerosis (TSC), T1w + T2*, acceleration factor 12 (2635 of 31616
  phase-encoding points, one mask for both contrasts). Topic on amax:
  `/data0/congcong/code/GS/Results_20260908/Peds_TSC_MTP_AF12_retro` (read only).
- Planes: transverse 46 / coronal 149 / sagittal 171, the planes through the right subependymal nodules = the figure of
  the paper (topic README, user 2026-09-18).
- Zoom box: 48 x 48 x 24 voxels = 33.6 x 33.6 x 32.4 mm, centred between the two nodules (RO 157 / PE 171 / SPE 46,
  the centre of the paper figure's box; the paper figure used 48 x 48 x 16 voxels, here 24 along SPE so that the
  magnified box is square on the page as in the other optimal figures).
- Columns: GT, ZF, CG-SENSE, CS-SENSE, Joint SENSE, L1-SPIRiT, ZS-SSDU, 3D-DIP, 3D-INR, MC-INR, GS-single, MC-GS.
  MC-GS = `gs_joint_p5` (stage 5); GS-single = `gs_single_p3f` on T1w, `gs_single_ar` on T2*.
- Look: both contrasts in one figure (record format with zoom rows), error map inferno [0, 0.08], panel text in a corner
  clear of the outlined box, red arrows only in the magnified weighted-image boxes, in every panel at the largest
  error of that panel's own error box (at least 19.6 mm inside the head outline, 5.6 mm inside the box frame).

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
are hundredths of a dB. The arrows are placed with the help of GT and are for display only.

## Files

- `fig_peds_optimal.py` — draws the figure on the server CPU:
  `gpu.py run --cpu -- @python autoresearch/peds_af12_optimal_20261128/fig_peds_optimal.py [--out_dir NEW_FOLDER]`.
  Derived from `../peds_af12_lead_fig_20261111/fig_peds_prepost_format.py`; the arrow rule is that of
  `../diffmask_af16_masks_20261111/fig_masks_record_format.py --arrow_mode own`, with distances in mm because the
  voxels here are 0.7 x 0.7 x 1.35 mm.
- `figures/peds_af12_optimal_46_149_171_T1w_T2s_preview.jpg` — 2400-pixel preview.
- `figures/record_peds_af12_optimal_46_149_171_T1w_T2s.json` — every number, every volume's path and SHA-256, the
  arrow positions.
- `figures/MANIFEST.json` — the server folder's file list with sizes and SHA-256.
- Full resolution (not in git): amax
  `/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_peds_af12_optimal_20261128/v1_lesion_46_149_171/`
  with the 600-dpi PNG, the PDF (vector text, panels at 600 dpi), `..._data.npz` (every drawn slice), the record JSON
  and the script as run. A 200-dpi viewing PNG is in the local `figures/` folder (ignored by git).
