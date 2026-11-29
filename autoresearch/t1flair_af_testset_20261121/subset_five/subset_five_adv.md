# 五次扫描统计的补充图：MC-GS 对 GS-single 的细看

> 由 `autoresearch/t1flair_af_testset_20261121/stats_subset_adv.py` 生成；数字来自 `stats_subset.py` 的同一次计算，没有增加检验、p 值或自助法。2026-11-28 按三条标准审查过（有意义、是已有的规范图型、没有画错），去掉和改动的内容写在脚本开头。

**范围：** 5 of the 6 test scans (vol1, vol2, vol4, vol5, vol6; 4 persons). vol7 left out by the user's decision (2026-11-27); in the six-scan result MC-GS is second in 13 of 24 columns of that scan, 12 behind GS-single and 1 behind ZS-SSDU (STATUS.md, RESULTS.md).

## 图

`_fig5_gs_single`：a、b 为各加速倍数下 MC-GS 减 GS-single 的 PSNR 增益（每个人一个点，平均值和按人算的 95% 区间）；c 为探索性补充。逐层面的结果见 `_fig4_slices`。

## 探索性补充（2026-11-28 加，看到结果之后才加，不属于事先定的方案）

MC-GS 的增益是否随加速倍数变化：每次扫描对四个加速倍数做最小二乘拟合，取 AF12 到 AF24 的拟合变化量，同一个人的扫描取平均。

| 对比度 | 对照 | 指标 | 平均变化（按人） | 95% 区间（t，n = 4 人） | 为正的人 | 为正的扫描 |
|---|---|---|---|---|---|---|
| T1 | GS-single | PSNR | +0.041 dB | +0.018 到 +0.065 | 4 / 4 | 5 / 5 |
| T1 | GS-single | SSIM | +0.0025  | +0.0023 到 +0.0027 | 4 / 4 | 5 / 5 |
| T1 | GS-single | NMSE | +0.91 个百分点 | +0.39 到 +1.42 | 4 / 4 | 5 / 5 |
| FLAIR | GS-single | PSNR | +0.026 dB | +0.002 到 +0.049 | 4 / 4 | 5 / 5 |
| FLAIR | GS-single | SSIM | +0.0016  | +0.0012 到 +0.0019 | 4 / 4 | 5 / 5 |
| FLAIR | GS-single | NMSE | +0.58 个百分点 | +0.05 到 +1.11 | 4 / 4 | 5 / 5 |

这是描述，不作为结论的依据：只有 4 个人，而且这个问题是看到图之后才提出的。其余 9 个对照的同一数值在 `subset_five_adv_stats.json` 的 `af_trend_exploratory` 里。
