## V01 — AF12 (9176 points on 372 x 296, readout slab x 249-400 (152 slices), 24 coils; truth lambda 0.008 / 0.008)

### pre-contrast

| method | head PSNR (dB) | head SSIM | head NMSE | head HFEN | note |
|---|---|---|---|---|---|
| ZF | 30.905 | 0.8502 | 0.03389 | 0.8102 |  |
| CG-SENSE | 32.877 | 0.7568 | 0.02152 | 0.3701 |  |
| CS-SENSE | 40.139 | 0.9658 | 0.00404 | 0.2793 | lam 0.0028 |
| Joint SENSE | 40.064 | 0.9655 | 0.00411 | 0.2862 | lam 0.0039 |
| L1-SPIRiT | 38.049 | 0.9265 | 0.00654 | 0.3421 | lam 0.004, kernel 5 |
| ZS-SSDU | 39.590 | 0.9500 | 0.00459 | 0.2490 |  |
| 3D-DIP (support) | **41.844** | **0.9779** | **0.00273** | **0.2248** |  |
| 3D-INR (support) | 41.316 | 0.9689 | 0.00308 | 0.2496 |  |
| MC-INR | 33.286 | 0.7746 | 0.01959 | 0.3570 |  |
| GS-single | 38.638 | 0.9260 | 0.00571 | 0.2822 |  |
| MC-GS, registered recipe (extra) | 39.301 | 0.9361 | 0.00490 | 0.2999 |  |
| MC-GS (tuned final config) | 38.808 | 0.9312 | 0.00549 | 0.2560 |  |

MC-GS head_psnr: 38.8082; best of the ten others 3D-DIP (support) 41.8445; margin -3.0363 (NOT first)

MC-GS head_ssim: 0.9312; best of the ten others 3D-DIP (support) 0.9779; margin -0.0467 (NOT first)

MC-GS head_nmse: 0.0055; best of the ten others 3D-DIP (support) 0.0027; margin -0.0028 (NOT first)

MC-GS head_hfen: 0.2560; best of the ten others 3D-DIP (support) 0.2248; margin -0.0312 (NOT first)

methods without a result: none

### post-contrast

| method | head PSNR (dB) | head SSIM | head NMSE | head HFEN | note |
|---|---|---|---|---|---|
| ZF | 29.833 | 0.8263 | 0.04862 | 0.8185 |  |
| CG-SENSE | 33.600 | 0.7932 | 0.02042 | 0.3169 |  |
| CS-SENSE | 40.023 | 0.9672 | 0.00465 | 0.2423 | lam 0.002 |
| Joint SENSE | 39.857 | 0.9657 | 0.00484 | 0.2524 | lam 0.0028 |
| L1-SPIRiT | 38.436 | 0.9398 | 0.00671 | 0.3002 | lam 0.004, kernel 5 |
| ZS-SSDU | 40.084 | 0.9582 | 0.00459 | 0.2064 |  |
| 3D-DIP (support) | **41.821** | **0.9793** | **0.00308** | **0.1962** |  |
| 3D-INR (support) | 41.530 | 0.9727 | 0.00329 | 0.2082 |  |
| MC-INR | 32.566 | 0.7501 | 0.02592 | 0.2955 |  |
| GS-single | 39.687 | 0.9435 | 0.00503 | 0.2467 |  |
| MC-GS, registered recipe (extra) | 40.374 | 0.9528 | 0.00429 | 0.2359 |  |
| MC-GS (tuned final config) | 40.003 | 0.9506 | 0.00468 | 0.2018 |  |

MC-GS head_psnr: 40.0031; best of the ten others 3D-DIP (support) 41.8205; margin -1.8175 (NOT first)

MC-GS head_ssim: 0.9506; best of the ten others 3D-DIP (support) 0.9793; margin -0.0288 (NOT first)

MC-GS head_nmse: 0.0047; best of the ten others 3D-DIP (support) 0.0031; margin -0.0016 (NOT first)

MC-GS head_hfen: 0.2018; best of the ten others 3D-DIP (support) 0.1962; margin -0.0056 (NOT first)

methods without a result: none
