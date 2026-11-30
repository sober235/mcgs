# Pediatric T1w + T2* AF12: optimal result (record)

**Record: `v2_lesion_arrows_46_149_171/`** -- designated by the user on 2026-11-30 05:56 PST ("Record v2 as the optimal solution for children").
Fixed names in this folder (byte copies of the record): `peds_af12_optimal_600dpi.pdf`, `peds_af12_optimal_600dpi.png`.
`v1_lesion_46_149_171/` is the earlier edition (arrows at each panel's own largest error); kept, not the record.

## What the record is

pediatric TSC T1w + T2* AF12 (Peds_TSC_MTP_AF12_retro): the paper's lesion planes transverse 46 / coronal 149 / sagittal 171 in the optimal-result look (inferno [0, 0.08], zoom-box arrows at the nodules, the same in all panels).
Data: one 16-year-old patient with tuberous sclerosis, T1w + T2*, acceleration factor 12; topic `/data0/congcong/code/GS/Results_20260908/Peds_TSC_MTP_AF12_retro`.
Columns: GT, ZF, CG-SENSE, CS-SENSE, Joint SENSE, L1-SPIRiT, ZS-SSDU, 3D-DIP, 3D-INR, MC-INR, GS-single, MC-GS. MC-GS first on PSNR, SSIM and NMSE in all six rows: True.

| row | MC-GS PSNR (dB) | lead (dB) | over |
|---|---|---|---|
| Transverse 46 T1w | 39.813 | +0.051 | GS-single |
| Transverse 46 T2s | 34.739 | +0.220 | GS-single |
| Coronal 149 T1w | 39.069 | +0.032 | GS-single |
| Coronal 149 T2s | 33.877 | +0.068 | GS-single |
| Sagittal 171 T1w | 39.249 | +0.006 | GS-single |
| Sagittal 171 T2s | 33.856 | +0.201 | GS-single |

## Files of `v2_lesion_arrows_46_149_171/`

- `peds_af12_optimal_46_149_171_T1w_T2s_lesionarrow_600dpi.pdf` -- the figure as PDF: text as vectors (TrueType embedded), 218 panels embedded at ['600'] ppi.
- `peds_af12_optimal_46_149_171_T1w_T2s_lesionarrow_600dpi.png` -- the figure as PNG at 600 dpi, [19569, 13011] pixels.
- `*_data.npz` -- every slice that is drawn (reference, eleven reconstructions, head mask, error region, sampling-mask
  planes) with the zoom box and the arrow positions in `meta_json`.
- `recon_data/` -- the original data: the full 3-D volumes of every column for both contrasts and the sampling mask
  (25 files, 1.66 GiB), `recon_data/MANIFEST.json` with shape, dtype and SHA-256; every volume
  equals the SHA-256 written in the figure's record JSON.
- `record_*.json` -- every number, every volume's path and SHA-256, the arrow rule; `MANIFEST.json` -- sizes and
  SHA-256 of the figure files; `fig_peds_optimal.py` -- the script as run.
- Regenerate: `gpu.py run --cpu -- @python autoresearch/peds_af12_optimal_20261128/fig_peds_optimal.py --slices 46 149 171 --box_center 157 171 46 --err_vmax 0.08 --out_dir <new folder>`

## Caveats

one subject; MC-GS and the GS-single arms were tuned on this subject against its reference; the reference is GRAPPA-completed 2x data; the T1w leads are hundredths of a dB. No reader study: the figure shows that the nodules stay visible at 12-fold acceleration, not that a
diagnosis is better. The arrows mark two T2* signal voids at the ventricular wall; the lesion description is visual,
not a radiological reading, and the body side is not known (no orientation record in the data). "GT" is the
GRAPPA-completed 2x reference, not a fully sampled acquisition.
