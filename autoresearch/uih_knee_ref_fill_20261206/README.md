# 用并行成像补全膝关节 Reference 的实验（S15，2026-12-06，本机时间 PST）

用户：“First, let's conduct an experiment. We need to complete the filling of the above data 'Reference' through
parallel imaging, including the four corners.”

## 背景

UIH 膝关节扫描在相位编码平面（矢状面，210 × 176）上有没采的位置：T1 是椭圆外四角（S15 占 18.4%），T2 是四角加前后方向
一侧的部分傅里叶带（S15 占 25.1%）。图里的 Reference 是补零 k 空间的线圈合并图（与训练器的 gt 相同，相关系数 1.0000）。

## 做法（`ref_fill_pi.py`，CPU）

- **补全：** 解 SENSE 问题 min ‖P F S x − y‖² (+ λ‖x‖²)，P 是已采位置，S 是 topic 里的 ESPIRiT 线圈图；已采的样本原样保留，
  没采的位置填 F S x；新参考图用同样的线圈合并。
- **检验（真值已知）：** 把已测的数据藏起来再用同一方法补回，与实测值比较。
  - ring：藏掉已采区域最外 12 个样本宽的一圈（T2 还包括部分傅里叶边缘）。
  - pf：在 T1 上只保留 T2 采到的位置（T1 的部分傅里叶带是实测的）。
  - 指标：被藏样本的“解释比例”1 − |预测 − 实测|² / |实测|²（0 = 与补零一样，负 = 比补零差）；上限 = 同一模型在得到这些样本时能解释的比例。
- 没采的位置离已采数据的距离：中位数 10–11 个样本，最远 37–38 个样本。

## 结果

| 检验 | 补零的图像 PSNR | 无正则，10 次迭代 | Tikhonov 最好的 λ | 上限（给了数据） |
|---|---|---|---|---|
| T1 ring | 42.53 dB | 解释 −0.50，41.78 dB | λ 0.3：解释 +0.020，42.70 dB（λ 0.1：42.78 dB） | 0.47–0.50 |
| T1 pf | 43.90 dB | 解释 −0.24，43.46 dB | λ 0.1：解释 +0.036，44.12 dB | 0.65–0.69 |
| T2 ring | 38.39 dB | 解释 −0.12，38.75 dB | λ 0.1：解释 +0.104，38.91 dB（λ 0.03：39.07 dB） | 0.73 |

- **无正则：** 每个距离上都比补零差，迭代越多越差（100 次迭代时补进去的能量是真值的 48–82 倍），是噪声放大。
- **加正则：** 只有紧挨已采数据的第 1 个样本补得出一部分（解释 18–48%），第 2 个样本 2–9%，第 3 个样本起为 0。
- **补全后的参考图与原参考图：** T1 相差 70.7 dB（组织内 NRMSE 0.10%），T2 相差 63.3 dB（0.27%）；补进去的能量是实测总能量的
  5.8e-6（T1）和 6.5e-5（T2）。T2 部分傅里叶带里补进去的能量只有镜像位置实测能量的 0.8%。

## 结论

并行成像不能补全四角和部分傅里叶带：线圈灵敏度是平滑的，在 k 空间里只把相邻 1–2 个样本联系起来，而要补的位置离数据
中位数 10 个样本、最远 38 个样本。补出来的参考图实际上等于原参考图。

## 文件

- 服务器：`codex_artifacts/mcgs_uih_knee_ref_fill_20261206/S15`（第一轮，无正则）、`S15_tikhonov`（第二轮）、
  `S15_tikhonov_fig`（第二轮的三个 λ，排版改好的图）；各含补全后的参考图（复数 npy）、SENSE 图像、JSON、图、SHA256SUMS。
- 本地（不进 Git）：`../results/fetched/uih_knee_ref_fill_20261206/`。

```sh
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_ref_fill_20261206/ref_fill_pi.py 15
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_ref_fill_20261206/ref_fill_pi.py 15 --lams 0.003 0.01 0.03 0.1 0.3 1 --tag _tikhonov
```
