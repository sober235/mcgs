# Pediatric T1w + T2* AF12: optimal result of the stage (record)

**Record: `v4_tuned_f1_46_166_174/`** -- designated by the user on 2026-12-02 about 21:20 PST ("OK, please keep the font of the "Comparison Method" row on the top of the result chart. Then it was converted to a 600 dpi PDF and saved on the server of the GPU. Then it was recorded as the phased optimal "for children" experiment.").
Fixed names in this folder (byte copies of the record): `peds_af12_optimal_600dpi.pdf`, `peds_af12_optimal_600dpi.png`.

Earlier editions (kept, not the record):
- `v2_lesion_arrows_46_149_171/` -- the record from 2026-11-30 05:56 PST to 2026-12-02 about 21:20 PST (planes 46 / 149 / 171, registered gs_joint_p5);
  its RECORD.md and fixed-name copies are in `previous_record_v2/`, its original data in `v2_lesion_arrows_46_149_171/recon_data/`.
- `v3_through_nodule_A_46_166_174/` -- the same planes as the record, registered (untuned) gs_joint_p5.
- `v1_lesion_46_149_171/` -- arrows at each panel's own largest error.

## What the record is

pediatric TSC T1w + T2* AF12 (Peds_TSC_MTP_AF12_retro): planes transverse 46 / coronal 166 / sagittal 174 in the optimal-result look (inferno [0, 0.08], zoom-box arrows at the nodules, the same in all panels).
Data: one 16-year-old patient with tuberous sclerosis, T1w + T2*, acceleration factor 12; topic `/data0/congcong/code/GS/Results_20260908/Peds_TSC_MTP_AF12_retro`.
Columns: GT, ZF, CG-SENSE, CS-SENSE, Joint SENSE, L1-SPIRiT, ZS-SSDU, 3D-DIP, 3D-INR, MC-INR, GS-single, MC-GS; the top row of method names keeps the font of the viewing figure (the user asked
to keep it; same script and settings, fonts in the PDF: EVICAO+DejaVuSans-Bold, BMQQDV+DejaVuSans).
MC-GS first on PSNR, SSIM and NMSE in all six rows:
True.
MC-GS = `p6_f1_wfloor005`: gs_joint_p5 with the two changes the tuning loop of 2026-11-30 .. 2026-12-02 kept (T1w wavelet weight
0.045 -> 0.03, edge-TV weight floor 0.10 -> 0.05), seed 42; whole-volume head PSNR T1w 39.136 dB
(gs_joint_p5 39.003); a second seed (7) gave 39.135. Settings: `recon_data/training_settings.json`.

| row | MC-GS PSNR (dB) | lead (dB) | over |
|---|---|---|---|
| Transverse 46 T1w | 39.925 | +0.163 | GS-single |
| Transverse 46 T2s | 34.780 | +0.261 | GS-single |
| Coronal 166 T1w | 39.626 | +0.142 | GS-single |
| Coronal 166 T2s | 33.952 | +0.066 | GS-single |
| Sagittal 174 T1w | 39.366 | +0.065 | GS-single |
| Sagittal 174 T2s | 34.066 | +0.185 | GS-single |

## Files of `v4_tuned_f1_46_166_174/`

- `peds_af12_optimal_46_166_174_T1w_T2s_lesionarrow_tuned_f1_600dpi.pdf` -- the figure as PDF: text as vectors (EVICAO+DejaVuSans-Bold (embedded yes), BMQQDV+DejaVuSans (embedded yes)), 218 panels
  embedded at ['600'] ppi.
- `peds_af12_optimal_46_166_174_T1w_T2s_lesionarrow_tuned_f1_600dpi.png` -- the figure as PNG at 600 dpi, [19569, 13011] pixels.
- `*_data.npz` -- every slice that is drawn, with the zoom box and the arrow positions in `meta_json`.
- `recon_data/` -- the original data: `p6_f1_wfloor005_volumes.npz` (the tuned MC-GS volumes, both contrasts) and
  `training_settings.json`; the volumes of every other column and the sampling mask are those of
  `v2_lesion_arrows_46_149_171/recon_data/` (same SHA-256, listed in `recon_data/MANIFEST.json`, not copied a second time).
- `record_*.json` -- every number, every volume's path and SHA-256; `MANIFEST.json` -- sizes and SHA-256 of the
  figure files; `fig_peds_optimal.py` -- the script as run.
- Regenerate: `gpu.py run --cpu -- @python autoresearch/peds_af12_optimal_20261128/fig_peds_optimal.py --slices 46 166 174 --what 'three planes through the same ventricular-wall nodule, consistent with a subependymal nodule' --mcgs_run p6_f1_wfloor005 --mcgs_expect transverse:46:T1w:39.925476 coronal:166:T1w:39.625748 sagittal:174:T1w:39.365887 sagittal:174:T2s:34.0663 --mcgs_title 'gs_joint_p5 tuned (T1w wavelet 0.03, TV floor 0.05)' --tag _tuned_f1 --out_dir '<new folder>' --note 'user 2026-12-02 21:19 PST: header row font kept, 600-dpi PDF on the server, recorded as the stage-optimal result for children'`

## Caveats

one subject; MC-GS and the GS-single arms were tuned on this subject against its reference; the reference is GRAPPA-completed 2x data; the T1w leads are hundredths of a dB; MC-GS = tuning run p6_f1_wfloor005 (seed 42), not a registered arm of the topic: its settings were chosen on this subject's T1w head PSNR and differ per contrast, and GS-single was not re-run with the same settings, so the lead over GS-single is tuned MC-GS against the registered arms, not evidence for joint modelling. No reader study: the figure shows that the nodules stay visible at 12-fold acceleration, not that a
diagnosis is better. The arrows mark the nodule at the ventricular wall; the lesion description is visual, not a
radiological reading, and the body side is not known (no orientation record in the data). "GT" is the
GRAPPA-completed 2x reference, not a fully sampled acquisition.
