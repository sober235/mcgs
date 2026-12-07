| method | contrast | setting | head PSNR | head SSIM | NMSE |
|---|---|---|---|---|---|
| L1-wavelet SENSE | T1 | lam 0.0003 | 29.378 | 0.7716 | 0.03981 |
| L1-wavelet SENSE | T1 | lam 0.001 | 31.098 | 0.8320 | 0.02211 |
| L1-wavelet SENSE | T1 | lam 0.002 | 31.468 | 0.8483 | 0.01858 |
| L1-wavelet SENSE | T1 | lam 0.003 | 31.346 | 0.8486 | 0.01852 |
| L1-wavelet SENSE | T1 | lam 0.005 | 30.937 | 0.8411 | 0.01983 |
| L1-wavelet SENSE | T1 | lam 0.01 | 30.105 | 0.8200 | 0.02353 |
| L1-wavelet SENSE | T2 | lam 0.0003 | 29.586 | 0.7913 | 0.03902 |
| L1-wavelet SENSE | T2 | lam 0.0005 | 29.977 | 0.8060 | 0.03193 |
| L1-wavelet SENSE | T2 | lam 0.001 | 30.131 | 0.8133 | 0.02799 |
| L1-wavelet SENSE | T2 | lam 0.002 | 29.910 | 0.8083 | 0.02805 |
| L1-wavelet SENSE | T2 | lam 0.003 | 29.653 | 0.8007 | 0.02926 |
| L1-wavelet SENSE | T2 | lam 0.01 | 28.491 | 0.7575 | 0.03706 |
| Multi-contrast LLR | T1 | lam 0.001 | 26.760 | 0.6565 | 0.08691 |
| Multi-contrast LLR | T1 | lam 0.003 | 28.564 | 0.7371 | 0.04680 |
| Multi-contrast LLR | T1 | lam 0.01 | 31.179 | 0.8357 | 0.02008 |
| Multi-contrast LLR | T1 | lam 0.02 | 32.137 | 0.8659 | 0.01539 |
| Multi-contrast LLR | T1 | lam 0.03 | 32.351 | 0.8735 | 0.01444 |
| Multi-contrast LLR | T1 | lam 0.05 | 32.275 | 0.8750 | 0.01450 |
| Multi-contrast LLR | T1 | lam 0.1 | 31.725 | 0.8674 | 0.01629 |
| Multi-contrast LLR | T1 | lam 0.3 | 30.125 | 0.8364 | 0.02355 |
| Multi-contrast LLR | T1 | lam 1 | 26.736 | 0.7250 | 0.05082 |
| Multi-contrast LLR | T2 | lam 0.001 | 27.169 | 0.6926 | 0.09861 |
| Multi-contrast LLR | T2 | lam 0.003 | 28.971 | 0.7745 | 0.04760 |
| Multi-contrast LLR | T2 | lam 0.01 | 30.680 | 0.8388 | 0.02386 |
| Multi-contrast LLR | T2 | lam 0.02 | 31.007 | 0.8497 | 0.02147 |
| Multi-contrast LLR | T2 | lam 0.03 | 30.957 | 0.8488 | 0.02166 |
| Multi-contrast LLR | T2 | lam 0.05 | 30.702 | 0.8421 | 0.02296 |
| Multi-contrast LLR | T2 | lam 0.1 | 30.051 | 0.8236 | 0.02653 |
| Multi-contrast LLR | T2 | lam 0.3 | 28.456 | 0.7707 | 0.03745 |
| Multi-contrast LLR | T2 | lam 1 | 25.814 | 0.6666 | 0.06616 |
| PnP-BM4D | T1 | sigma 0.0025 | 30.635 | 0.8323 | 0.02408 |
| PnP-BM4D | T1 | sigma 0.005 | 30.808 | 0.8394 | 0.02205 |
| PnP-BM4D | T1 | sigma 0.01 | 31.004 | 0.8387 | 0.02005 |
| PnP-BM4D | T1 | sigma 0.02 | 30.475 | 0.8248 | 0.02180 |
| PnP-BM4D | T1 | sigma 0.04 | 29.852 | 0.8111 | 0.02456 |
| PnP-BM4D | T2 | sigma 0.0025 | 29.300 | 0.7984 | 0.03653 |
| PnP-BM4D | T2 | sigma 0.005 | 29.363 | 0.8014 | 0.03398 |
| PnP-BM4D | T2 | sigma 0.01 | 29.377 | 0.7896 | 0.03116 |
| PnP-BM4D | T2 | sigma 0.02 | 28.774 | 0.7542 | 0.03475 |
| PnP-BM4D | T2 | sigma 0.04 | 28.092 | 0.7254 | 0.04023 |

L1-wavelet SENSE T1: lam 0.002 (swept 0.0003, 0.001, 0.002, 0.003, 0.005, 0.01)
L1-wavelet SENSE T2: lam 0.001 (swept 0.0003, 0.0005, 0.001, 0.002, 0.003, 0.01)
Multi-contrast LLR T1: lam 0.03 (swept 0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.3, 1)
Multi-contrast LLR T2: lam 0.03 (swept 0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.3, 1)
PnP-BM4D T1: sigma 0.01 (swept 0.0025, 0.005, 0.01, 0.02, 0.04)
PnP-BM4D T2: sigma 0.01 (swept 0.0025, 0.005, 0.01, 0.02, 0.04)
