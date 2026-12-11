# 3T vessel-wall (VWI) pre / post-contrast study: CS-SENSE truth, then all reconstruction methods

User, 2026-12-09 (session vwl), after the LAN search found the 3T VWI raw pairs:
"executing cs-sense for GT, and then recon using whole methods including the proposed mcgs".

## Data

`/data2/congcong/data/3D/3D_VWI/`: 20 subject folders (folder names are personal names: never printed or committed;
subjects are numbered V01..V20 in sorted path order, the number -> path table exists only on the server,
`OUT/subjects.json`). Each folder: `UID_*_acs_mx3d_0p5mm_4p5min.raw` (pre-contrast) and `..._4p5min+C.raw` (post).

- UIH RAWDATA-V004, DHL v4; 3D T1w variable-flip-angle FSE (`fse_mx_caipi`, MFAMode 3), 3 T (128.28 MHz),
  TR 900 ms, TE 14.46 ms, ETL ~55, fat sat, 0.52 mm isotropic, FOV 232 x 192 mm, slab 296 partitions.
- Prospective CAIPI 2 x 2 + compressed sensing (`CombinedAccel` 12): 14,614 acquired lines on the vendor
  372 x 444 grid (444 = 1.5x slab interpolation of 296), net AF 11.30 on that grid; same mask pre and post.
- 32 or 36 receive channels (two coil configurations; V17 pre 36 / post 32).
- **V13 post is an aborted scan (2,288 lines): excluded -> 19 usable pairs.**
- Reader: `/data0/congcong/code/GS/mcgs_peds_stage4_wt/uih_mtp/uih_raw.py` (sha256 recorded by the scripts).

## Pipeline (that of `../ce_prepost_testset_20261124`, the plain / enhanced test set)

0. `probe_vwi.py` (CPU, read only): k-space (readout oversampling removed, partitions cropped to the acquired 296),
   mask, calibration box, k-space peak, zero-filled images, head extent.
1. Prepare (CPU): `ksp_full.npy` (coil, x, ky, kz), `mask2d.npy`, ESPIRiT maps (house recipe), eigenvalue map.
2. Truth = CS-SENSE of all acquired data (CE_pre_post_contrast ADMM, 200 outer iterations); lambda per scan by the
   lowest residual on 5 % held-out acquired lines (split seed 0), grid extended at an edge, refit on all lines.
   No reference enters.
3. Simulation: k-space = F(S x_truth) + complex Gaussian noise at the level of the acquired data, BART Poisson-disc
   mask, seed 0, ACS 24 x 24, one mask for both scans. **AF: 12 by default** (the project's current plain / enhanced
   standard; the prospective AF is ~7.5 on the acquired 372 x 296 grid, so AF12 is 1.6x further).
4. The 11 methods of the AF12 table: ZF, CG-SENSE, CS-SENSE, Joint SENSE, L1-SPIRiT, ZS-SSDU, 3D-DIP, 3D-INR,
   MC-INR, GS-single, MC-GS (tuned final config of `../ce_af12_tune_20261122`, seed 42).
5. Head-masked PSNR / SSIM / NMSE / HFEN against the truth; per-subject tables, then statistics.

Order: pilot subject V01 end to end (checks the ports, memory and time at this grid), then the other subjects.

## Server outputs

`/data2/congcong/code/codex_artifacts/mcgs_vwi3t_prepost_20261209/` (`/data0` has only ~1.3 TB free).

## Status

See `PROGRESS.md`.
