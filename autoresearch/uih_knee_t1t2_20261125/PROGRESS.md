# 多部位实验（multi-part）阶段进展：UIH 3D 膝关节（2026-11-25 至 2026-12-02）

来自会话 "multi-part"（原名 "Experiments on different body parts"）。时间均为本机时间（PST）。

这条线的目标是把 MC-GS 用到脑以外的部位；用户 2026-11-29 说明：选膝关节是为了验证所提方法的泛化性。
到目前为止完成了十个阶段：数据采样检查、对比度查看、信噪比评估、公开数据检索、第一次 MC-GS 训练、
S06 上 11 种方法比较、S06 上调参、其他受试者上的验证、泛化性验证（四名受试者 × 11 种方法）、
按用户要求把对比方法补足到 12 种（ZF 不计，GS-single 计入）。

**当前结论（第十阶段）：** 三名没有参与调参的受试者上，MC-GS（膝关节配方）在 T1、T2 的 PSNR、SSIM、NMSE
共 18 格中全部高于 11 种非高斯对比方法（PSNR 比每人最好的一种平均高 1.59 / 0.82 dB）；与同样调过参的
GS-single 基本持平（平均 +0.011 / +0.034 dB，18 格中领先 8 格）。脑部配方原样搬用时，PSNR 和 NMSE 仍全部
高于 11 种非高斯方法，T2 的 SSIM 在三名留出受试者中的两名上低于 ZS-SSDU 和 Multi-contrast LLR。
本文档开头到第五阶段的"当前结论"是当时的阶段结论，以此处为准。

相关目录：

- `autoresearch/uih_knee_kspace_audit_20261125/`：阶段一至三的脚本、表格和图（另有 `README.md` 详述阶段一、二）。
- `autoresearch/uih_knee_t1t2_20261125/`（本目录）：阶段五的脚本、数据整理报告、评分和图。

## 数据

- 位置（amax）：`/data2/congcong/data/3D/3D_data20261112/kspace_csm/knee/`。16 人，每人 T1、T2、PD 各一个文件，
  共 48 个，69 GB。12 线圈，3D，体素约 0.67 mm 各向同性，多数网格为 210 × n2 × n3。
- 每个文件两个键：`kspace`（多线圈，尚未做通道合并）和 `s_maps`（线圈灵敏度图，形状与 `kspace` 相同；
  数值没有核查过，本条线里没有使用）。
- 子文件夹名里有人名，所有脚本和文档只用按路径排序的编号 S01–S16。
- 服务器上没有原始 raw 和协议文件，所以场强、TR、TE 都查不到。

## 阶段一：采样检查（2026-11-25）

脚本 `audit_sampling.py`，结果 `audit.tsv` / `audit.json`（在采样检查目录）。

| 对比度 | 未采集部分 | 结论 |
|---|---|---|
| T1、PD（16 人） | 只有椭圆外的四个角（相位编码平面的 15–19%） | 椭圆内全采样 |
| T2（S01–S15） | 四个角加一条单侧部分傅里叶条带（合计 20–25%，椭圆内缺 4–7%） | 不是全采样 |

- 例外：S10 的 PD 是另一种导出（网格 480 × 240 × 210，与该人的 T1、T2 不同）；S16 的 T2 两端都缺条带，
  读出轴也与该人的 T1、PD 不同；S04 和 S16 的 k 空间外缘接近零（阶段三发现），也是另一种导出。
- 没有并行成像补出来的行，外缘没有共轭对称填充。
- **更正（阶段五发现）：** 未采集位置的数值并不接近零，只比行能量的中位数低 2–4 个数量级，
  没有清晰的分界。采样检查 README 里"很小的非零值"的说法不够准确，判定要用阈值规则（见阶段五）。

## 阶段二：对比度查看

- 读出方向是膝关节左右方向：垂直于读出的层是矢状面，读出截面是冠状面。
- T1 与 PD 的对比度很接近（S01、S05、S12：对数强度相关系数 0.87–0.95），标签没有标反，只是 T1 加权弱。
  T2 与 PD 的差别明显更大（0.77–0.87）。
- 对比图（T1、PD、T2 同一位置，加 T1/PD、T2/PD 比值图）：S01 和 S05 各一张，脚本 `fig_contrast_compare.py`
  （现在接受受试者编号作参数），预览 `figures/uih_knee_S0{1,5}_t1_pd_t2_contrast_compare_preview.jpg`。

## 阶段三：信噪比评估（2026-11-25）

问题：图上看起来噪声大，这批数据的信噪比是不是很低？

方法：平方和合成图像；噪声取单线圈单个实分量的标准差，用两种独立方法估计（k 空间最外层实采区域、
图像空气背景），两者之比 0.8–1.2。脚本 `snr_check.py`、`snr_check_skmtea.py`，表格 `snr_uih.tsv`、`snr_skmtea.tsv`。

| 数据 | 膝内信噪比中位数 | 最暗 5% 体素 |
|---|---|---|
| UIH PD（16 人） | 32–59（各人中位 46） | 约 21 |
| UIH T1（16 人） | 30–59（各人中位 43） | 约 16 |
| UIH T2（16 人） | 27–57（各人中位 40） | 约 8 |
| SKM-TEA 第一回波（7 人，3 T） | 28–39 | 约 14 |
| SKM-TEA 第二回波（7 人，3 T） | 约 10 | 约 5 |

- **UIH 不算低。** 弱点只在 T2 的暗组织（肌肉、软骨一带约 7–9）。
- **图上的颗粒感不是热噪声。** 5×5×5 邻域内的起伏是 10–25%，热噪声只能解释约 2%；其余来自图像细结构
  和显示方式（灰度上限由脂肪决定、最近邻显示、平方和合成抬高暗区）。这个指标分不开解剖结构和伪影。
- S04、S16 的 k 空间外缘噪声估计无效，表中改用空气背景估计（43–54）。
- SKM-TEA 的数字用的是空气背景噪声；按 k 空间外缘噪声算只有 11–16 / 约 5。两种估计差 2–3 倍，原因没有查清。

服务器上其他名字里带 knee 的数据都不是同一人的多对比度：另一用户目录下的 `T1_T2_knee` 是 fastMRI 的 PD 和
脂肪抑制 PD，同一编号的两个文件来自不同病人；fastMRI 膝关节每个文件只有一种对比度。

## 阶段四：公开数据检索（2026-11-25）

条件：同一人、多对比度、膝关节、带 k 空间；3 T 或 1.5 T 均可（用户放宽）。**没有找到确认符合的公开数据。**

| 候选 | 场强 | 情况 |
|---|---|---|
| fastMRI 膝关节 | 1.5 T / 3 T | PD 与脂肪抑制 PD 不是同一批人配对，2D |
| MosaicMRI（2026） | 1.5 T | 膝关节 243 个体数据、七类对比度，但公开文件不含病人编号，无法确认配对；需申请 |
| Hammernik 2018 变分网络数据 | 3 T | 五个 2D 序列各 20 人（冠状 PD 与冠状脂肪抑制 PD 同矩阵），是否同一批人未确认 |
| 联影（UIH）公开数据 | — | 没有找到膝关节多对比度的公开数据 |

以上来自网页检索和论文页面，下载链接是否有效没有检查。结论：服务器上的 UIH 数据仍是最合适的。

## 阶段五：第一次 MC-GS 训练，S06，T1 + T2，AF12（2026-11-25 至 26）

用户 2026-11-25："executing using uih dataset covering t1 and t2"。

### 5.1 对齐筛查：`screen_knee_t1t2.py`

T2 相对 T1 的刚性偏移（体素，NMI / NGF，存储轴 n0 / n2 / n3），与脑部筛查同一套度量。
结果 `results/screen_knee_t1t2_rows.jsonl`。

| 受试者 | n0 | n2（读出） | n3 |
|---|---|---|---|
| S01 | −0.15 / −0.90 | +0.10 / +0.75 | +0.05 / +0.20 |
| S02 | +0.55 / +0.70 | 0 / 0 | 0 / +0.15 |
| S03 | 0 / +0.15 | 0 / 0 | +0.35 / +0.50 |
| S05 | 0 / +0.25 | +1.00 / +0.95 | 0 / +0.25 |
| **S06** | **+0.15 / +0.20** | **0 / +0.05** | **+0.15 / +0.25** |

S06 是这 5 人里唯一不用平移就对齐的（≤ 0.25 体素），信噪比也在前列（T1 49，T2 46）。其余 8 个常规格式
受试者的结果因服务器连接中断没有取回。

### 5.2 数据整理：`prep_knee.py 6`

服务器数据目录 `/data0/congcong/code/GS/Results_20260908/KNEE_UIH_T1T2_AF12_S06/`，报告 `prep/prep_knee_S06.json`，
配置 `prep/knee_uih_t1t2_af12_S06.yaml`，检查图 `prep/prep_qc_S06.jpg`。

- **布局：** 写成 (线圈, X = 读出, Y, Z) = (12, 171, 210, 176)，读出轴 0，与脑部课题一致。
- **已采集区域：** 用采样检查的规则（读出方向外侧能量不低于中位数 1% 的相位编码行算已采集），再限制为与
  中心连通的区域。T1 0.815（与采样检查一致），T2 0.751（采样检查 0.758；差别是条带外侧 256 条泄漏行，
  与中心不连通，归为未采集）。区域外的行置为严格的零，去掉的能量占比 T1 1.3e-5、T2 8.3e-5；
  区域图交给训练器的 `known_zero_support`，这些行按"已知零"处理。
- **后果：** T2 的参考图是部分傅里叶补零的图像，不是全采样参考。
- **对齐：** T2 不需要平移，残余偏移 ≤ 0.25 体素。
- **掩膜：** 组内的变密度泊松生成器（BART poisson，种子 0，24 × 24 中心块，无椭圆遮挡），210 × 176 平面上
  3080 个点，两个对比度共用。加速倍数：按整个平面 12.00；按各自已采集区域 T1 10.76、T2 10.45。
- **线圈灵敏度图：** 组内固定的 ESPIRiT 配方重新估计，平方和全部在 1 的 5% 以内。
- **一次返工：** 第一版用"行能量直方图的最大空隙"判定已采集区域，判成了 99.5%（错）。发现后改用上面的规则
  重建；错误的那份改名为 `KNEE_UIH_T1T2_AF12_S06_badsupport_20261125` 留在服务器上，没有训练读过它。
- **已知小瑕疵：** T2 条带边界有几行的锯齿（阈值在边界处的抖动），没有修。

### 5.3 训练：`run_knee.py --subject 6 --rows full single_T1 single_T2`

- 三个训练：MC-GS 联合模型、单独 T1、单独 T2（单对比训练器，各自的几何）。4000 步，种子 42，240 万个高斯。
- 配方：脑部 T1+T2 的最终配方（V32 + T2 小波 0.08 + rotation_lr 0.008 + scale_lr 0.004；联合模型另有
  lambda_edge 0.001、edge_kappa 100），**原样沿用，没有在膝关节上调参**。单独模型用同样的设置、
  该对比度自己的小波权重、跨对比权重全为 0。
- 代码：`mcgs_sg2x2_wt` 的 54f8a2a 训练器，复制后逐文件核对（62 个文件）。
- 输出：服务器 `codex_artifacts/mcgs_uih_knee_t1t2_20261125/`（训练器副本、`results_arc`、图）。
- 5 号卡，一张卡上依次跑。本机计时：00:34 启动，01:46 由本机轮询看到结束，约 70 分钟。
  峰值显存：联合 10.0 GB，单独 7.6 GB。
- 30 步冒烟测试先行通过：已知零区全部被识别（T1 279 / 3080、T2 425 / 3080 个采样点落在未采集区域，无冲突）。

### 5.4 结果（训练器口径，组织掩膜内）

| 模型 | T1 PSNR | SSIM | HFEN | NMSE | T2 PSNR | SSIM | HFEN | NMSE |
|---|---|---|---|---|---|---|---|---|
| MC-GS（联合） | 33.213 | 0.8886 | 0.2361 | 0.01173 | 31.102 | 0.8351 | 0.2497 | 0.02116 |
| GS-single（各自单独） | 33.217 | 0.8878 | 0.2372 | 0.01172 | 31.214 | 0.8393 | 0.2446 | 0.02074 |
| 联合 − 单独（PSNR） | −0.004 dB | | | | −0.112 dB | | | |

评分文件 `results/knee_s06_*_score.json`（服务器测得的运行时长已删去）。
图 `figures/knee_s06_t1t2_af12_recon.pdf`，预览 `figures/knee_s06_t1t2_af12_recon_preview.jpg`；600 dpi PNG 不进 Git，
服务器副本已用 sha256 校验（`figures/SHA256SUMS`）。

### 5.5 读法和限定

1. **联合模型没有优于单独训练。** T1 持平（−0.004 dB），T2 低 0.11 dB。
2. 这与脑部 T1+T2 在调参之前的情形相同：配方原样搬用时联合模型的 T2 落后，脑部是靠后续调参才翻过来的。
   膝关节上没有调过，所以不能说联合建模在膝关节上无效，也不能说有效。
3. 图上两种重建的误差几乎分不出差别，误差集中在骨小梁纹理和组织边界；两者都比参考图平滑。
4. 限定：一个受试者、一个种子，0.1 dB 量级不能当结论；T2 参考图是部分傅里叶补零图像；没有跑其他对比方法。

## 显卡规则变更（用户 2026-11-25 20:06 PST）

- 整个 mcgs 项目所有会话合计最多 3 张卡（原为 4 张）。
- 已有任务的卡不再放新任务，每张卡只跑一个任务；"两个任务合并到一张卡"和"与轻量任务共享"两条旧规则作废。
- 规则写在工作区的 `CLAUDE.md`（不在本仓库内）。本阶段的训练按此规则只用了一张卡。

## 没有做的事和可选的下一步

没有做：其余受试者的训练、第二个种子、T1+PD 组合、其余 8 人的对齐筛查结果取回。
其他对比方法和膝关节上的调参在本文档写成之后已经开始，见文末第六、第七阶段。

可选的下一步（需要用户决定）：

1. 加一两个受试者和种子，确认 T2 落后是否稳定出现。
2. 在膝关节上调联合模型的耦合参数（参照脑部 T1+T2 的调参过程）。
3. 补对比方法。
4. 改跑 T1+PD：两个都是椭圆内全采样，参考图更干净，但对比度相近。

## 复现

在 `mcgs/` 目录下：

```sh
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_kspace_audit_20261125/snr_check.py 1 2 3 4
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_t1t2_20261125/screen_knee_t1t2.py
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_t1t2_20261125/prep_knee.py 6
/usr/bin/python3 ../gpu-tools/gpu.py run --gpu N -- @python autoresearch/uih_knee_t1t2_20261125/run_knee.py --subject 6 --rows full single_T1 single_T2
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_t1t2_20261125/fig_knee.py 6
```

`prep_knee.py` 拒绝覆盖已有的数据目录；`run_knee.py` 拒绝覆盖已有输出，已占位的行会跳过。

## 第六阶段：11 种方法同图比较（2026-11-26，S06，AF12）

在同一受试者、同一掩模上补跑了 9 种对比方法（`run_knee_arms.py`，沿用脑部 T1+FLAIR 测试集的对比方法流程和
冻结参数，没有在膝关节上调过；克隆脚本只认 T1 / FLAIR 两个名字，膝关节 T2 以 FLAIR 的名字链接，T2 用 FLAIR 的参数）。
11 种方法由同一个函数（`score_headonly`，幅值，对训练器的参考图）统一评分，图由 `fig_knee_11methods.py 6` 绘制：
`figures/knee_s06_t1t2_af12_11methods.{png,pdf}`（PNG 不入库，服务器副本在输出目录的 `figures_11methods/`）。

| 方法 | T1 PSNR (dB) | T1 SSIM | T2 PSNR (dB) | T2 SSIM |
|---|---|---|---|---|
| Zero-filled | 27.32 | 0.7505 | 25.98 | 0.6761 |
| CG-SENSE | 30.42 | 0.8303 | 29.05 | 0.7944 |
| CS-SENSE | 32.11 | 0.8677 | 30.16 | 0.8177 |
| Joint CS-SENSE | 32.10 | 0.8680 | 30.18 | 0.8173 |
| SPIRiT | 31.55 | 0.8588 | 30.65 | 0.8331 |
| ZS-SSDU | 29.25 | 0.8470 | 30.49 | **0.8569** |
| 3D-DIP | 29.96 | 0.8187 | 28.09 | 0.7358 |
| 3D-INR | 29.16 | 0.7615 | 27.76 | 0.7322 |
| MC-INR | 31.02 | 0.8347 | 29.53 | 0.8126 |
| GS-single | **33.22** | 0.8878 | **31.21** | 0.8393 |
| MC-GS | 33.21 | **0.8886** | 31.10 | 0.8351 |

限定：一个受试者、一个种子；对比方法没有被告知未采集的支撑区；T2 参考图是部分傅里叶补零图像。

另外核对了 S06 的三种对比度（`uih_knee_kspace_audit_20261125/fig_contrast_compare.py`）：T1 的 T1 加权很弱（T1/PD 比值
5–95 % 分位 0.71–1.26），T2 是不压脂的 3D FSE（肌肉暗、关节液亮，T2/PD 0.45–1.56）；扫描协议未知。

## 第七阶段：膝关节上的 MC-GS 调参循环（2026-11-26 至 2026-11-28，S06 上已结束）

目录 `autoresearch/uih_knee_tune_20261126/`：`program.md`（问题、指标、规则）、`tune_knee.py`（一轮的执行器，
可带 `--seed`、多个 `--row`）、`chain.py`（一个作业内依次跑几轮 / 几名受试者）、`rounds/*.json`（每轮的保留项和候选）、
`experiments.jsonl`（全部结果）。
指标 = 联合模型 T1 与 T2 头部 PSNR 的均值；每个候选只改一项；均值升高超过 0.02 dB 且任一对比度不下降超过 0.02 dB 才保留；
连续三轮没有保留项就停下来问用户。全部训练：S06，AF12，种子 42（另有说明者除外），时间均为本机时钟。

### 7.1 各轮结果（联合模型，T1 / T2 头部 PSNR，dB）

| 轮 | 候选（相对当轮保留项只改一项） | T1 | T2 | 均值 | 相对保留项 | 结论 |
|---|---|---|---|---|---|---|
| — | 基线（脑部配方） | 33.213 | 31.102 | 32.158 | — | — |
| r1 | 小波权重减半 | 32.943 | 31.009 | 31.976 | −0.182 | 不保留 |
| r1 | `lambda_geo` 0.07 → 0.035 | 33.547 | 31.383 | 32.465 | +0.307 | **保留** |
| r1 | 初始点数 240 万 → 360 万 | 33.154 | 31.068 | 32.111 | −0.047 | 不保留 |
| r1 | 迭代 4000 → 6000 | 33.212 | 31.104 | 32.158 | 0.000 | 不保留 |
| r1 | `lambda_edge` 0.001 → 0 | 33.241 | 31.108 | 32.175 | +0.017 | 低于门槛 |
| r2 | `lambda_geo` 0.0175 | 33.656 | 31.495 | 32.575 | +0.110 | **保留** |
| r2 | `lambda_geo` 0.025 | 33.618 | 31.451 | 32.534 | +0.069 | 不如 0.0175 |
| r2 | `tv_eps` 0.04 → 0.02 | 33.540 | 31.346 | 32.443 | −0.022 | 不保留 |
| r3 | `lambda_geo` 0.00875 | 33.677 | 31.536 | 32.607 | +0.032 | 略低于 0 |
| r3 | `lambda_geo` 0（关掉 TV） | 33.663 | 31.562 | 32.612 | +0.037 | **保留** |
| r3 | 小波权重 ×1.5 | 33.536 | 31.287 | 32.411 | −0.164 | 不保留 |
| r3 | `edge_tv_wfloor` 0.10 → 0.20 | 33.565 | 31.440 | 32.503 | −0.072 | 不保留 |
| r3 | `kspace_high` 2.2 → 3.0 | 33.539 | 31.546 | 32.543 | −0.032 | 不保留 |
| r4 | `lambda_edge` 0.001 → 0 | 33.704 | 31.518 | 32.611 | −0.001 | 不保留 |
| r4 | `lambda_edge` 0.004 | 33.180 | 31.347 | 32.264 | −0.348 | 不保留 |
| r4 | `warmup` 500 → 1000 | 33.663 | 31.561 | 32.612 | 0.000 | 无作用 |
| r4 | `warmup` 500 → 1 | 33.663 | 31.562 | 32.613 | +0.001 | 无作用 |
| r4 | `lambda_dtv` 0 → 0.01 | 33.662 | 31.583 | 32.623 | +0.011 | 低于门槛 |
| r5 | `lambda_dtv` 0.03 | 33.652 | 31.481 | 32.566 | −0.046 | 不保留 |
| r5 | `lambda_dtv` 0.1 | 33.600 | 30.921 | 32.260 | −0.352 | 不保留 |
| r5 | `lambda_vtv` 0 → 0.01 | 33.353 | 31.286 | 32.320 | −0.292 | 不保留 |
| r5 | `lambda_edge` 0.001 → 0.0005 | 33.743 | 31.578 | 32.661 | +0.048 | **保留** |
| r5 | `edge_kappa` 100 → 30 | 33.614 | 31.522 | 32.568 | −0.044 | 不保留 |
| r6 | `lambda_edge` 0.00025 | 33.751 | 31.565 | 32.658 | −0.003 | 不保留 |
| r6 | `lambda_edge` 0.00075 | 33.709 | 31.574 | 32.642 | −0.020 | 不保留 |

第二轮中途服务器断电（2026-11-27）：`edge_tv_wfloor` 0.20 和 `kspace_high` 3.0 两个候选没有跑完，移到第三轮对新的保留项重测；
服务器上那一行半成品输出（`claims/knee_s06_r2_wfloor20_full`）没有动。

**S06 上的最终配方 = 脑部配方 + `--lambda_geo 0 --lambda_edge 0.0005`**，均值 32.661 dB（基线 32.158，+0.503），
SSIM 0.9014 / 0.8594（基线 0.8886 / 0.8351）。

### 7.2 与 GS-single 的比较（GS-single 同样扫了 TV 权重，各对比度取最优）

GS-single，种子 42：`lambda_geo` 0 → T1 33.687 / T2 31.562；0.00875 → 33.703 / 31.553；0.0175 → 33.681 / 31.530。

| 种子 | 模型 | T1 PSNR | T1 SSIM | T2 PSNR | T2 SSIM |
|---|---|---|---|---|---|
| 42 | MC-GS（最终配方） | 33.743 | 0.9014 | 31.578 | 0.8594 |
| 42 | GS-single（各取最优） | 33.703 | 0.9004 | 31.562 | 0.8603 |
| 42 | 差值 | +0.040 | +0.0010 | +0.016 | −0.0009 |
| 7 | MC-GS（最终配方） | 33.735 | 0.9012 | 31.573 | 0.8593 |
| 7 | GS-single（各取最优） | 33.690 | 0.9001 | 31.555 | 0.8601 |
| 7 | 差值 | +0.045 | +0.0011 | +0.018 | −0.0008 |

种子 7 下联合模型关掉边缘耦合（`lambda_edge` 0）：33.695 / 31.513，即耦合开着高 0.040 / 0.060 dB。

### 7.3 读法和限定

1. 主要收益来自关掉 TV（`lambda_geo` 0.07 → 0）：联合模型 +0.45 dB，GS-single 同样受益，这不是联合建模带来的。
2. 联合模型相对调过参的 GS-single 的 PSNR 领先是 T1 +0.04 dB、T2 +0.02 dB，两个种子一致，同一设置换种子约变动 0.01 dB；
   T2 的 SSIM 反而低 0.0009。领先很小。
3. 边缘耦合权重在 0.00025–0.00075 之间是平的；`lambda_dtv`、`lambda_vtv`、`edge_kappa` 30、小波权重（加大或减小）、
   点数、迭代数、`warmup`、`tv_eps`、`edge_tv_wfloor`、`kspace_high` 都没有帮助。
4. 以上全部在 S06 上得到，S06 是调参对象；T2 参考图是部分傅里叶补零图像。

## 第八阶段：在其他受试者上验证（2026-11-28 至 2026-11-29，已完成）

1. 按原规定（整数体素平移后残余不超过 0.3 体素）筛查了全部 13 名可用受试者，只有 S06 通过
   （`results/screen_knee_t1t2_rows.jsonl`、`results/screen_knee_t1t2_rows_s07_s15.jsonl`）；S05 和 S02 被准备脚本拒绝。
2. 用户 2026-11-28 批准亚体素平移：`prep_knee.py N subvoxel` 在整数平移后按两种度量的平均值在 k 空间上乘线性相位
   （不插值，最多三遍，0.3 体素上限不变，支撑区不变）。S14、S15、S07 一遍通过：
   施加的平移（体素）S14 (−0.2, 0.375, 0)，S15 (0, 0.3, 0.325)，S07 (0.1, 0.2, 0.35)；平移后最大残余 0.05 / 0.10 / 0.25。
3. 验证训练（配方不再改动，种子 42）：每人联合模型（最终配方）+ GS-single（`lambda_geo` 0 与 0.00875，T1、T2 各两次）。
   2026-11-28 21:14 PST 起在 5 号卡（`chain.py 14,15,7 x1`），21:40 PST 起 6 号卡并行（`chain.py 7,15 x1`，
   用户当晚把项目上限临时提到 6 张）；两条链靠 `run_knee.py` 的占位机制互不重复。6 号卡的链在跑完 S07 联合模型后
   按"每个课题一张卡"的规则让出（`hold.py` 占位，22:23 PST 结束）；S07 余下的四次 GS-single 中三次于
   2026-11-29 00:20 PST 起在 4 号卡完成（`chain.py 7 x1`）。两张卡均已让出，15 个分数文件齐全。

### 8.1 结果（训练器口径，组织掩膜内，种子 42，每格一次训练）

| 受试者 | 模型 | T1 PSNR | T1 SSIM | T2 PSNR | T2 SSIM |
|---|---|---|---|---|---|
| S07 | MC-GS（最终配方） | 34.733 | 0.9107 | 32.947 | 0.8750 |
| S07 | GS-single，`lambda_geo` 0 | 34.738 | 0.9112 | 32.830 | 0.8735 |
| S07 | GS-single，`lambda_geo` 0.00875 | 34.742 | 0.9112 | 32.860 | 0.8736 |
| S14 | MC-GS（最终配方） | 32.581 | 0.8960 | 31.329 | 0.8649 |
| S14 | GS-single，`lambda_geo` 0 | 32.567 | 0.8958 | 31.370 | 0.8674 |
| S14 | GS-single，`lambda_geo` 0.00875 | 32.610 | 0.8965 | 31.376 | 0.8663 |
| S15 | MC-GS（最终配方） | 32.679 | 0.8970 | 31.567 | 0.8696 |
| S15 | GS-single，`lambda_geo` 0 | 32.577 | 0.8953 | 31.541 | 0.8698 |
| S15 | GS-single，`lambda_geo` 0.00875 | 32.609 | 0.8955 | 31.531 | 0.8681 |

联合模型减 GS-single。"固定"= GS-single 用它在 S06 上最优的设置（T1 0.00875，T2 0），两种模型都在 S06 上定死；
"逐人最优"= 每人取两个 GS-single 设置中 PSNR 较高的一个（用了参考图，偏向 GS-single）。

| 受试者 | T1 PSNR（固定 = 逐人最优） | T2 PSNR 固定 | T2 PSNR 逐人最优 | T1 SSIM 固定 | T2 SSIM 固定 |
|---|---|---|---|---|---|
| S06（调参对象） | +0.041 | +0.017 | +0.017 | +0.0010 | −0.0009 |
| S07 | −0.009 | +0.117 | +0.087 | −0.0005 | +0.0016 |
| S14 | −0.029 | −0.042 | −0.047 | −0.0004 | −0.0026 |
| S15 | +0.070 | +0.026 | +0.026 | +0.0016 | −0.0002 |
| 三名验证受试者平均 | +0.011 | +0.034 | +0.022 | +0.0002 | −0.0004 |

图：`../uih_knee_tune_20261126/figures/knee_t1t2_af12_verify_joint_minus_single.png`（脚本 `fig_verify.py`，
服务器副本 `<输出根>/figures_verify/`，校验和一致）。

### 8.2 读法和限定

1. S06 上的领先（+0.04 / +0.02 dB）在其他受试者上**没有一致地重现**：S15 两个对比度都领先，S14 两个都落后，
   S07 的 T2 领先 0.09–0.12 dB、T1 持平（−0.009 dB，与换种子的变动同量级）。PSNR 六格中领先三格，SSIM 六格中领先两格。
2. 所有差值都在 0.12 dB 以内，符号不一。膝关节 T1 + T2 上，联合模型与同样调过 TV 权重的 GS-single 基本持平，
   不能说联合模型更好，也不能说更差。
3. 差值与亚体素平移后的残余偏移没有看出对应关系（残余最小的 S14 落后，残余最大的 S07 的 T2 领先最多），三人不足以下结论。
4. 没有做的事：验证受试者只跑了一个种子；没有在这三人上跑脑部原配方，所以"关掉 TV 提高约 0.45 dB"只在 S06 上测过；
   验证训练不保存体数据，没有图像对比；其余九种方法没有在这三人上跑。

## 复现（第七、八阶段）

在 `mcgs/` 目录下：

```sh
/usr/bin/python3 ../gpu-tools/gpu.py run --gpu N -- @python autoresearch/uih_knee_tune_20261126/tune_knee.py --subject 6 --round r5
/usr/bin/python3 ../gpu-tools/gpu.py run --gpu N -- @python autoresearch/uih_knee_tune_20261126/tune_knee.py --subject 6 --round s1 --row single_T1 single_T2
/usr/bin/python3 ../gpu-tools/gpu.py run --gpu N -- @python autoresearch/uih_knee_tune_20261126/chain.py 6 c6
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu   -- @python autoresearch/uih_knee_t1t2_20261125/prep_knee.py 14 subvoxel
/usr/bin/python3 ../gpu-tools/gpu.py run --gpu N -- @python autoresearch/uih_knee_tune_20261126/chain.py 14,15,7 x1
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu   -- @python autoresearch/uih_knee_tune_20261126/fig_verify.py
```

## 第九阶段：泛化性验证，四名受试者 × 11 种方法（2026-11-30，已完成）

用户 2026-11-29："The knee joint was selected for the study aimed at verifying the generalizability of the proposed method."
据此补齐了泛化性研究需要的内容。目录 `autoresearch/uih_knee_generalize_20261130/`。

### 9.1 设计

- **受试者：** S06 是调参对象，单列；S07、S14、S15 没有参与调参，统计只算这三人（n = 3）。
- **方法：** 11 种。九种对比方法沿用脑部 T1+FLAIR 调参受试者上冻结的参数（T2 用 FLAIR 的参数），没有在膝关节上调过，
  也没有被告知未采集的支撑区。MC-GS 和 GS-single 各跑两版：
  - 膝关节配方：第七阶段在 S06 上定下后不再改动（MC-GS：`lambda_geo 0` + `lambda_edge 0.0005`；
    GS-single：T1 `lambda_geo 0.00875`，T2 `lambda_geo 0`）；
  - 脑部配方：原样搬用，膝关节上没有调过任何参数。
- **评分：** 全部方法由同一个函数、对同一幅参考图评分（`collect_gen.py`：PSNR、SSIM、HFEN 用 `score_headonly`，
  NMSE 用 T1+FLAIR 测试集研究的定义，均在组织掩膜内、整个体积）。对比方法的参考图与训练器的参考图最大相差 7e-7；
  重算的 PSNR 与训练器记录的相差 0.0000 dB。一个种子（42）。

### 9.2 执行

`run_gen.py`：每名受试者一张卡，依次为对比方法克隆 → 冒烟测试 → 膝关节配方三次训练（存体数据）→ 八组对比方法
（九种方法）→ 脑部配方三次训练。4 号卡 S07（之后补 S06 的膝关节配方三次训练），6 号卡 S14，7 号卡 S15。
上卡前两次空卡检查（05:59、06:11 PST），06:11–06:14 PST 启动；本机 18:08 PST 轮询时三条链均已结束
（中间一段没有轮询，实际结束更早），全部步骤 rc = 0，之后不占卡。
带体数据的膝关节配方重跑与第八阶段不存体数据的分数一致（差值不超过 0.001 dB）。

### 9.3 结果

三名留出受试者的均值 ± 标准差（样本标准差，n − 1）。逐人的表在 `uih_knee_generalize_20261130/tables/gen_table.md`。

| 方法 | T1 PSNR (dB) | T1 SSIM | T1 NMSE | T2 PSNR (dB) | T2 SSIM | T2 NMSE |
|---|---|---|---|---|---|---|
| Zero-filled | 26.63 ± 0.35 | 0.7355 ± 0.0032 | 0.03545 ± 0.01170 | 26.25 ± 0.65 | 0.6790 ± 0.0053 | 0.04802 ± 0.01602 |
| CG-SENSE | 30.05 ± 1.06 | 0.8289 ± 0.0158 | 0.01571 ± 0.00237 | 29.55 ± 1.14 | 0.8081 ± 0.0146 | 0.02203 ± 0.00453 |
| CS-SENSE | 31.73 ± 1.06 | 0.8675 ± 0.0104 | 0.01066 ± 0.00162 | 30.67 ± 0.95 | 0.8341 ± 0.0120 | 0.01712 ± 0.00433 |
| Joint CS-SENSE | 31.69 ± 1.02 | 0.8672 ± 0.0096 | 0.01078 ± 0.00174 | 30.71 ± 0.97 | 0.8339 ± 0.0125 | 0.01697 ± 0.00421 |
| SPIRiT | 31.19 ± 1.35 | 0.8582 ± 0.0158 | 0.01204 ± 0.00108 | 31.04 ± 0.97 | 0.8459 ± 0.0087 | 0.01573 ± 0.00393 |
| ZS-SSDU | 30.46 ± 1.78 | 0.8602 ± 0.0339 | 0.01419 ± 0.00032 | 30.14 ± 1.87 | 0.8457 ± 0.0397 | 0.01951 ± 0.00534 |
| 3D-DIP | 29.65 ± 0.97 | 0.8132 ± 0.0111 | 0.01726 ± 0.00296 | 28.56 ± 0.84 | 0.7506 ± 0.0106 | 0.02797 ± 0.00793 |
| 3D-INR | 28.55 ± 1.13 | 0.7511 ± 0.0185 | 0.02217 ± 0.00292 | 27.56 ± 0.71 | 0.7126 ± 0.0075 | 0.03541 ± 0.01119 |
| MC-INR | 30.81 ± 1.08 | 0.8368 ± 0.0158 | 0.01322 ± 0.00219 | 29.88 ± 1.02 | 0.8206 ± 0.0123 | 0.02054 ± 0.00510 |
| GS-single（膝关节配方） | 33.32 ± 1.23 | 0.9010 ± 0.0088 | 0.00738 ± 0.00083 | 31.91 ± 0.80 | **0.8702 ± 0.0030** | 0.01295 ± 0.00380 |
| MC-GS（膝关节配方） | **33.33 ± 1.22** | **0.9013 ± 0.0082** | **0.00736 ± 0.00083** | **31.95 ± 0.87** | 0.8698 ± 0.0051 | **0.01281 ± 0.00352** |
| GS-single（脑部配方） | 32.89 ± 1.17 | 0.8890 ± 0.0082 | 0.00815 ± 0.00104 | 31.65 ± 0.90 | 0.8531 ± 0.0077 | 0.01371 ± 0.00367 |
| MC-GS（脑部配方） | 32.87 ± 1.15 | 0.8891 ± 0.0075 | 0.00820 ± 0.00105 | 31.55 ± 1.00 | 0.8493 ± 0.0109 | 0.01396 ± 0.00336 |

MC-GS 的逐格比较（每格 = 一名受试者 × 一个对比度 × PSNR / SSIM / NMSE 之一）：

| 配方 | 范围 | 高于全部九种非高斯方法 | 高于 GS-single |
|---|---|---|---|
| 膝关节配方 | 三名留出受试者 | 18 / 18 | 8 / 18 |
| 膝关节配方 | 四人（含 S06） | 24 / 24 | 13 / 24 |
| 脑部配方 | 三名留出受试者 | 16 / 18 | 5 / 18 |
| 脑部配方 | 四人（含 S06） | 21 / 24 | 6 / 24 |

- 膝关节配方下，MC-GS 相对九种方法中最好的一种（逐人取最好）的 PSNR 差：T1 +1.77 / +1.45 / +1.55 dB（平均 +1.59），
  T2 +0.80 / +0.92 / +0.92 dB（平均 +0.88）；SSIM 差：T1 +0.015 / +0.033 / +0.036，T2 +0.005 / +0.025 / +0.002。
- 脑部配方下：T1 +1.24 / +1.04 / +1.10 dB，T2 +0.55 / +0.48 / +0.41 dB；没有赢的 3 格都是 T2 的 SSIM 低于 ZS-SSDU
  （S06、S07、S15；S15 差 0.023）。
- MC-GS 减 GS-single 的 PSNR（S07 / S14 / S15）：膝关节配方 T1 −0.009 / −0.030 / +0.070，T2 +0.118 / −0.042 / +0.026 dB；
  脑部配方 T1 −0.046 / −0.061 / +0.042，T2 +0.026 / −0.189 / −0.120 dB。
- 膝关节配方相对脑部配方（MC-GS，PSNR）：S06 +0.530 / +0.477，S07 +0.533 / +0.241，S14 +0.403 / +0.439，
  S15 +0.452 / +0.509 dB。第七阶段只在 S06 上测过的这项提升，在三名留出受试者上同样出现（平均 +0.46 / +0.40 dB）。

### 9.4 图

均在 `uih_knee_generalize_20261130/figures/`（PNG 不入库；服务器副本 `<输出根>/gen/figures/`，校验和一致）：

- `knee_gen_stats_knee.png`：统计图，膝关节配方。样式同平扫 / 增强测试集的统计图（柱 = 三名留出受试者的均值，
  黑线 = 标准差，白点 = 每名受试者，灰色菱形 = S06，不计入均值）。
- `knee_gen_stats_brain.png`：同上，脑部配方。
- `knee_s{06,07,14,15}_t1t2_af12_11methods_knee_ownarrow.png`：每名受试者的 11 种方法对比图（膝关节配方），
  箭头只在放大框内，每格指向该格自己的最大误差（7 × 7 局部均值）。

### 9.5 读法和限定

1. 泛化性：方法从脑部换到膝关节（另一厂商、另一组线圈、T2 为部分傅里叶采集）后仍然成立，
   高斯表示明显优于九种对比方法；这一点在两版配方下都成立（PSNR、NMSE 全部领先）。
2. 联合建模相对单独训练的增益在膝关节 T1 + T2 上没有显示出来：两者持平，符号不一，差值在 0.2 dB 以内。
3. 不对等之处要写明：膝关节配方的 MC-GS 和 GS-single 在 S06 上调过，九种对比方法没有在膝关节上调过；
   "脑部配方原样"一版是对等的比较，该版本下 T2 的 SSIM 在四人中的三人（S06、S07、S15）上低于 ZS-SSDU。
4. 限定：n = 3（另加 S06），一个种子；T2 参考图是部分傅里叶补零图像；S07、S14、S15 的 T2 在准备数据时
   做过亚体素平移；对比图只画了质心处的一个矢状层。

### 9.6 复现

```sh
/usr/bin/python3 ../gpu-tools/gpu.py run --gpu N -- @python autoresearch/uih_knee_generalize_20261130/run_gen.py 7:all 6:gs
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu   -- @python autoresearch/uih_knee_generalize_20261130/run_gen.py --status 6 7 14 15
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu   -- @python autoresearch/uih_knee_generalize_20261130/collect_gen.py 6 7 14 15
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu   -- @python autoresearch/uih_knee_generalize_20261130/fig_gen_stats.py --edition knee
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu   -- @python autoresearch/uih_knee_generalize_20261130/fig_gen_11methods.py 7 --edition knee
```

## 第十阶段：补足对比方法到 12 种（2026-12-02，已完成）

用户 2026-12-02："For different parts of the body, at least 11 different comparison methods are required."
计数口径（用户答复）："ZF is not included. GS-Single is included as the comparison method."
第九阶段只有 9 种对比方法（CG-SENSE、CS-SENSE、Joint CS-SENSE、L1-SPIRiT、ZS-SSDU、3D-DIP、3D-INR、MC-INR、
GS-single），因此补 3 种，选的是现有集合里还没有的方法族（这是我的选择，不是用户指定的）：

| 方法 | 族 | 实现（`uih_knee_generalize_20261130/recon_extra.py`） |
|---|---|---|
| L1-wavelet SENSE | 稀疏变换（小波） | FISTA 100 次；db4、4 层、零延拓（与 SigPy L1WaveletRecon 相同的复数软阈值，近似系数不收缩）；每个对比度单独 |
| Multi-contrast LLR | 低秩（跨对比度） | FISTA 100 次；8³ 块，每块把 T1、T2 两列做奇异值软阈值（2 × 2 Gram 特征分解），每次迭代随机循环平移块网格；两个对比度联合 |
| PnP-BM4D | 即插即用去噪先验 | ADMM 12 次，rho 1.0；数据步共轭梯度 8 次（热启动）；先验步 BM4D 分别作用于实部和虚部；初值为 CG-SENSE（Tikhonov 0.01，60 次） |

- 前向算子、线圈灵敏度、掩膜、参考图和评分函数都与第九阶段相同（`t1t2_common.Pair`，`collect_gen.py`）。
  这三种方法同样不知道哪些 k 空间位置未采集（不给支撑区）。
- **参数选择：** 只在 S06 上扫，按头部 PSNR 选（与九种方法和膝关节配方调参时用的指标相同）：L1-小波和 BM4D
  每个对比度单独选；LLR 的正则化两个对比度共用，按两者头部 PSNR 之和选。选定值落在扫描范围的边上时先扩大范围，
  选定值两侧都扫到之后才冻结，冻结后用于 S07、S14、S15。这比原来九种方法的待遇好（那九种没有在膝关节上调过），
  偏向对比方法一侧，不偏向 MC-GS。

### 10.1 执行（本机时间，PST）

- **冒烟测试：** 3 号卡（两次空卡检查 01:47、01:48，01:53 启动）。LLR 的零阈值恒等误差 1.2e-6；BM4D 正常运行。
  L1-小波的小波往返自检失败（相对误差 7e-4，CPU 上为 4e-6）：GPU 上 cuDNN 卷积默认用 TF32。在 `recon_extra.py`
  里关闭 TF32 后，往返误差为 6e-7。
- **S06 扫参：** 2 号卡。第一批 02:28 启动，与 Ablation 会话的一个 mcgs 训练共卡（两次检查 02:26、02:28 都只有该
  进程，占 30.7 GB；本任务 4 个进程实测共约 18 GB），已通知 Ablation。之后按结果分三批补扫（02:37、02:51、03:31，
  每批之前都有间隔约 75 s 的两次检查）：LLR 最初的最优值 0.03 在下边，补 0.01 / 0.003 / 0.001，再补 0.02 / 0.05；
  BM4D 最初的最优值 0.01 在下边，补 0.005 / 0.0025；L1-小波在最优值两侧加密。
- **冻结运行：** L1-小波 02:51、LLR 03:02、BM4D 04:44 在 2 号卡上启动（BM4D 前两次检查时该卡完全空闲）；本机 06:08
  轮询时全部结束，所有行 rc = 0，之后不占卡。BM4D 每次 ADMM 迭代约 5–6 分钟（CPU 去噪），其余两种几分钟一组。
- **评分和图：** `collect_gen.py` 读取 `extra_selected.json`（三种方法冻结的参数，与 `select_extra.py` 的选择逐字节
  相同），仍用同一个函数、同一幅参考图。原有方法的重算分数与第九阶段完全一致；GS 两种方法与训练器记录的分数
  相差 0.0000 dB；参考图之间最大相差 7e-7。服务器上第九阶段的汇总留在 `<输出根>/gen/collect/stage9_11methods/`，
  本地留在 `tables/stage9_11methods/`。

### 10.2 S06 扫参（头部 PSNR，dB；完整表 `uih_knee_generalize_20261130/tables/extra_sweep_s06.md`）

| 方法 | 对比度 | 扫过的值 → 头部 PSNR | 冻结 |
|---|---|---|---|
| L1-wavelet SENSE | T1 | 3e-4 29.38，1e-3 31.10，**2e-3 31.47**，3e-3 31.35，5e-3 30.94，1e-2 30.11 | lambda 0.002 |
| L1-wavelet SENSE | T2 | 3e-4 29.59，5e-4 29.98，**1e-3 30.13**，2e-3 29.91，3e-3 29.65，1e-2 28.49 | lambda 0.001 |
| Multi-contrast LLR | T1 / T2 | 0.01 31.18 / 30.68，0.02 32.14 / 31.01，**0.03 32.35 / 30.96**，0.05 32.28 / 30.70，0.1 31.73 / 30.05（另扫 0.001、0.003、0.3、1，均更低） | lambda 0.03 |
| PnP-BM4D | T1 | 0.0025 30.64，0.005 30.81，**0.01 31.00**，0.02 30.48，0.04 29.85 | sigma 0.01 |
| PnP-BM4D | T2 | 0.0025 29.30，0.005 29.36，**0.01 29.38**，0.02 28.77，0.04 28.09 | sigma 0.01 |

### 10.3 结果（三名留出受试者，均值 ± 标准差，n = 3；逐人的表 `uih_knee_generalize_20261130/tables/gen_table.md`）

新增三种方法（原有方法和 GS 两种方法的数字与 9.3 相同，不重复）：

| 方法 | T1 PSNR (dB) | T1 SSIM | T1 NMSE | T2 PSNR (dB) | T2 SSIM | T2 NMSE |
|---|---|---|---|---|---|---|
| L1-wavelet SENSE | 31.04 ± 1.43 | 0.8458 ± 0.0219 | 0.01242 ± 0.00076 | 30.51 ± 1.12 | 0.8258 ± 0.0160 | 0.01768 ± 0.00374 |
| Multi-contrast LLR | 31.51 ± 1.26 | 0.8601 ± 0.0152 | 0.01119 ± 0.00126 | 31.05 ± 1.13 | 0.8506 ± 0.0158 | 0.01562 ± 0.00337 |
| PnP-BM4D | 30.63 ± 1.15 | 0.8377 ± 0.0160 | 0.01371 ± 0.00183 | 30.01 ± 1.23 | 0.8130 ± 0.0243 | 0.01974 ± 0.00362 |
| （对照）MC-GS，膝关节配方 | 33.33 ± 1.22 | 0.9013 ± 0.0082 | 0.00736 ± 0.00083 | 31.95 ± 0.87 | 0.8698 ± 0.0051 | 0.01281 ± 0.00352 |

逐格比较（`cells_gen.py`；每格 = 一名受试者 × 一个对比度 × PSNR / SSIM / NMSE 之一）：

| 配方 | 范围 | 高于全部 11 种非高斯对比方法 | 高于 GS-single |
|---|---|---|---|
| 膝关节配方 | 三名留出受试者 | 18 / 18 | 8 / 18 |
| 膝关节配方 | 四人（含 S06） | 24 / 24 | 13 / 24 |
| 脑部配方 | 三名留出受试者 | 16 / 18 | 5 / 18 |
| 脑部配方 | 四人（含 S06） | 21 / 24 | 6 / 24 |

- 计数与第九阶段完全相同。膝关节配方下，新增的三种方法没有在任何一格超过 MC-GS。脑部配方下，
  Multi-contrast LLR 在 T2 SSIM 的 3 格（S06、S07、S15）超过 MC-GS；这 3 格原本就输给 ZS-SSDU，所以计数不变。
- Multi-contrast LLR 是新增方法里最强的，在 S15 的 T1 和 S07、S15 的 T2 上成为最好的非高斯方法。膝关节配方下
  MC-GS 相对最好的非高斯方法的 PSNR 差：T1 +1.77 / +1.45 / +1.55 dB（不变，平均 +1.59），T2 +0.63 / +0.92 /
  +0.90 dB（原为 +0.80 / +0.92 / +0.92，平均从 +0.88 降到 +0.82）。脑部配方 T2：+0.38 / +0.48 / +0.39 dB。
- PnP-BM4D 在新增方法里最弱（T2 比 CG-SENSE 高约 0.5 dB）。可能的原因是只做了 12 次 ADMM 迭代、rho 没有扫；
  没有进一步调，写作时要说明。

### 10.4 读法和限定

1. 按用户的口径（ZF 不计、GS-single 计入），对比方法现在是 12 种，满足"至少 11 种"。
2. 结论不变：MC-GS 在两版配方下都明显优于全部非高斯方法，与 GS-single 持平。
3. 新增三种方法在 S06 上调过参数，原有八种非高斯方法没有在膝关节上调过；两组待遇不同，写作时要说明。
4. 第九阶段的限定（n = 3，一个种子，T2 参考图为部分傅里叶补零图像，S07 / S14 / S15 的 T2 做过亚体素平移）照旧。

### 10.5 图

均在 `uih_knee_generalize_20261130/figures/`（PNG 不入库；服务器副本 `<输出根>/gen/figures/`，校验和一致）。
第九阶段的 11 种方法版本保留不动。

- `knee_gen_stats_knee_14methods.png` / `knee_gen_stats_brain_14methods.png`：统计图，14 列（ZF + 12 种对比方法
  + MC-GS），按方法族排列，样式同 9.4。
- `knee_s{06,07,14,15}_t1t2_af12_14methods_knee_ownarrow.png`：每名受试者参考图 + 14 种方法（膝关节配方），
  用统计图里的短名，字号略小，其余同 9.4。

### 10.6 复现

```sh
/usr/bin/python3 ../gpu-tools/gpu.py run --gpu N -- @python autoresearch/uih_knee_generalize_20261130/run_extra.py --parallel 4 --threads 8 6:llr:0.03 6:l1wav:0.002:T1 6:pnpbm4d:0.01:T2
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu   -- @python autoresearch/uih_knee_generalize_20261130/select_extra.py
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu   -- @python autoresearch/uih_knee_generalize_20261130/collect_gen.py
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu   -- @python autoresearch/uih_knee_generalize_20261130/fig_gen_stats.py --edition knee
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu   -- @python autoresearch/uih_knee_generalize_20261130/fig_gen_11methods.py 7 --edition knee
python3 autoresearch/uih_knee_generalize_20261130/cells_gen.py autoresearch/uih_knee_generalize_20261130/tables/gen_source.csv
```

行的格式是 `受试者:方法:值[:T1|T2]`，不写对比度时两个对比度一起跑（LLR 必须一起）。重建在
`<输出根>/arms_extra/knee_sNN_af12/recon/`，日志在 `.../logs/` 和 `<输出根>/arms_extra/run_logs/`。

### 10.7 与不同加速倍数研究对齐方法表（2026-12-02 晚，本机时间 PST）

用户："You need to first identify the corresponding comparison methods, such as those used for different acceleration
ratios. Then, here as well, alignment and comparison methods related to different acceleration factors need to be
addressed." 问对齐方式时，用户答："Then, the above-mentioned 9 comparison result figures will be drawn first."

- **核对结果：** 不同加速倍数研究（`t1flair_af_testset_20261121`，`collect_stats.py` 的 `LABELS`，以及 jiangyizhou
  记录图）的方法表是 ZF、CG-SENSE、CS-SENSE、Joint SENSE、L1-SPIRiT、ZS-SSDU、3D-DIP、3D-INR、MC-INR、GS-single、
  MC-GS。按用户口径是 9 种对比方法。膝关节第九阶段用的是同一组方法、同一套脚本，只是图里的名字不同
  （Zero-filled / Joint CS-SENSE / SPIRiT，对方是 ZF / Joint SENSE / L1-SPIRiT）。第十阶段新增的三种在对方没有。
- **先画这 9 种对比方法的图**（新增三种不进这批图；它们的重建和分数留着，没有删）：
  - `stats_table_fig.py`（新）：版式取自不同加速倍数研究的统计记录图（`stats_table_fig.py`，两对比度版式同
    `ce_prepost_testset_20261124/stats_table_fig.py`）：a = 每个指标一个表块，11 种方法 × T1 | T2，均值 ± 标准差，
    三名留出受试者；b = MC-GS、GS-single 和其余九种里均值最好的方法，以及 MC-GS 相对 GS-single 的逐人差值。名字与对方
    一致。门槛：所有均值和标准差与第九阶段统计图的 json 相同（差 < 1e-9），通过。
  - `fig_gen_11methods.py` 加 `--methods af`：只画对方那 11 种方法，用对方的名字，文件名带 `_afaligned`。
- **表图结果（膝关节配方）：** MC-GS 在 6 列里 5 列均值最好，T2 SSIM 由 GS-single 最好（0.8702 对 0.8698，三位小数
  都显示 0.870）。逐人相对 GS-single 的差值：T1 PSNR +0.011 ± 0.053 dB，T2 +0.034 ± 0.080 dB，与第九阶段相同。
  脑部配方版本也画了（`_brain_afaligned`）：MC-GS 只在 T1 SSIM 一列均值最好（0.8891 对 0.8890），其余 5 列都是
  GS-single 略好（PSNR T1 32.89 对 32.87，T2 31.65 对 31.55 dB）。两版里 MC-GS 的均值都高于九种其他方法中最好的
  那种（T1 是 CS-SENSE，T2 是 L1-SPIRiT）。

图（`uih_knee_generalize_20261130/figures/`，服务器副本 `<输出根>/gen/figures/`，校验和一致）：
- `knee_gen_stats_table_mean_sd_knee_afaligned.png` / `..._brain_afaligned.png`，以及同名 `.csv`、
  `_gain_vs_gs_single.csv`、`_legend.txt`。
- `knee_s{06,07,14,15}_t1t2_af12_11methods_knee_afaligned_ownarrow.png`：每名受试者的参考图和 11 种方法（膝关节配方）。
  与第九阶段同名图相比，只有列名不同：层面、放大框、箭头和分数逐项相同（params.json 里分数差 0）。

各图都用 `gpu.py run --cpu` 生成，20:18 起启动，20:28 全部取回，所有作业 rc = 0，没有用 GPU。

```sh
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/stats_table_fig.py --edition knee
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/fig_gen_11methods.py 7 --edition knee --methods af
```

## 第十一阶段：第二轮调参的冻结配方（knee2）和留出受试者的图（2026-12-04，本机时间 PST）

- **来由：**
  - 用户 12-02："OK, start the parameter tuning. The MCGS method should outperform all the comparison methods
    using Karpathy's autoresearch."
  - 第二轮调参（`uih_knee_tune2_20261202/`）按停止规则结束后，用户选了"冻结并验证"，又选了"先做 1（用冻结参数更新
    留出受试者的统计图和对比图，如实标出输给 GS-single 的格子），再做 2"。
  - 12-03 用户定下对比方法：ZF、CG-SENSE、CS-SENSE、Joint SENSE、L1-SPIRiT、ZS-SSDU、3D-DIP、3D-INR、MC-INR、
    GS-single。也就是不同加速倍数研究那一套，ZF 只展示不计数。
- **冻结配方 knee2：**
  - MC-GS = 膝关节配方 + T1 引导的 T2 方向性 TV（lambda_dtv 0.01，权重下限 0）。
  - GS-single 不变，仍是它在 S06 上的最佳设置（T1 的 TV 0.00875，T2 的 TV 0）。
  - S06 只在不存体数据的情况下调过，所以图只有三名留出受试者。
- **统一打分：**
  - `collect_gen.py` 加了 knee2 版本，所有方法用同一函数、对同一参考打分。
  - 改写 `<输出根>/gen/collect/` 之前，原第十阶段的版本已保存在 `stage10_14methods/`。
  - 检查都通过：
    - 各配方看到的参考完全相同；
    - 训练器自己的分数与统一打分的 PSNR 差 0.0000 dB。
  - 表图的门槛：每名受试者的数值与另一个作业里算出的 `frozen_check.json` 逐项比对，最大差 0。
- **结果（三名留出受试者）：**
  - 均值：MC-GS 在 6 列里 5 列最好，只有 T2 SSIM 由 GS-single 最好（0.8702 对 0.8700）。
  - 逐人相对 GS-single 的差值：
    - T1：PSNR +0.016 ± 0.057 dB，SSIM +0.0002，NMSE 降 0.003 个百分点；
    - T2：PSNR +0.114 ± 0.099 dB，SSIM −0.0002，NMSE 降 0.038 个百分点。
  - 逐格（3 人 × 2 对比度 × 3 指标）：MC-GS 在 18 格里 10 格超过全部 9 种对比方法。
  - 另 8 格都输给 GS-single：S07 T1（PSNR、SSIM、NMSE），S14 T1（三项），S14 T2 SSIM，S15 T2 SSIM。
  - 这 8 格已写进表图的图注。
  - 对其余 8 种方法，MC-GS 18 格全部第一。
  - 换成每名受试者所有 GS-single 运行里最好的一次（更严格），结果仍是 10/18。
- **图：**
  - 600 dpi 的 PNG/PDF 取到项目外的 `../results/fetched/uih_knee_knee2_20261204/`，因为这个文件夹已有 71 MB，
    放进来会让 gpu.py 的快照超过 100 MiB。
  - 文字、CSV 和参数文件放在 `uih_knee_generalize_20261130/figures/`。
  - 校验和清单是 `SHA256SUMS_knee2_afaligned_all`，17 个文件全部一致。
  - 服务器原件在 `<输出根>/gen/figures/`。
  - 文件：
    - `knee_gen_stats_table_mean_sd_knee2_afaligned.png`：表图；
    - `knee_s{07,14,15}_t1t2_af12_11methods_knee2_afaligned_ownarrow.png`：逐人对比图。
- **作业和复现：** 都用 `gpu.py run --cpu`，rc = 0，没有用 GPU。

```sh
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/collect_gen.py 6 7 14 15
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/stats_table_fig.py --edition knee2
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/fig_gen_11methods.py 7 --edition knee2 --methods af
```

## 第十二阶段：T2 引导 T1 的方向性 TV（knee3）和留出受试者的图（2026-12-04，本机时间 PST）

- **来由：** 用户 12-04："First do 1, then do 2." 第 2 项 = 另找能提升 T1 的联合机制（例如反过来用 T2 引导 T1 的
  方向性 TV），训练器没有这一项，要改代码。
- **改代码（原训练器不动）：**
  - `uih_knee_tune2_20261202/patch_trainer.py` 从源工作树（54f8a2a）复制出补丁副本 `<输出根>/trainer_k2t1`。
  - 只改 `paired_gs/trainers/joint_trainer.py` 一个文件（sha256 89b602a5…），新增三个开关，默认全关：
    - T2 引导 T1 的方向性 TV；
    - 分对比度的 TV 强度；
    - T2 渲染传给共享几何的梯度缩放。
  - `run_knee.py --trainer_dir trainer_k2t1` 每次运行前核对 PATCHED.json，其余文件逐个与源比对。
  - 新开关全关时，补丁副本与原训练器只差约 1e-6 dB（GPU 计算误差）。
- **S06 上的一轮（k2t1，种子 42）：**
  - T2 引导 T1 的方向性 TV（权重 0.01，下限 0）让 T1 比第一次冻结配方高 0.175 dB。
  - 领先 GS-single 的幅度：T1 +0.220、T2 +0.083 dB；种子 7 复现（+0.225 / +0.084）。
  - 只给 T1 加 TV 只多 0.017 dB；几何梯度减半无效。
- **冻结配方 knee3：** knee2 + T2 引导 T1 的方向性 TV（0.01，下限 0），双向方向性 TV。GS-single 不变。
- **留出受试者的冻结验证（`uih_knee_tune2_20261202/frozen/frozen_check_k2t1fz_frozen.json`）：**
  - 18 格里 MC-GS 16 格超过全部 9 种对比方法（knee2 是 10 格）。
  - T1 的 6 格全部翻成第一：相对 knee2，T1 PSNR 涨 0.101 / 0.176 / 0.226 dB（S07 / S14 / S15）。
  - 输的 2 格都是 T2 SSIM，输给 GS-single：S14 −0.0036，S15 −0.0001。
  - 对其余 8 种方法 18 格全部第一。
- **统一打分和图：**
  - `collect_gen.py` 加了 knee3 版本（联合体数据在补丁副本的结果目录里，`full_res`）。
  - 改写 `<输出根>/gen/collect/` 之前，knee2 的版本已保存在 `stage11_knee2/`。
  - 表图门槛：每名受试者的数值与另一个作业算出的 `frozen_check_k2t1fz_frozen.json` 逐项比对，最大差 0。
  - 均值：MC-GS 在 6 列里 5 列最好。T2 SSIM 一列由 GS-single 最好，两者均值都是 0.870（三位小数）。
  - 逐人相对 GS-single 的差值（GS-single 取有体数据的 gen 运行）：
    - T1：PSNR +0.183 ± 0.112 dB，SSIM +0.0036 ± 0.0024，NMSE 降 0.030 个百分点；
    - T2：PSNR +0.125 ± 0.095 dB，SSIM −0.0002 ± 0.0034，NMSE 降 0.041 个百分点。
  - 冻结验证里 GS-single 取 gen 和 x1s 运行中最好的一次（更严格），T2 PSNR 均值差为 +0.113，格数同为 16/18。
- **图：**
  - 600 dpi 的 PNG/PDF 在项目外的 `../results/fetched/uih_knee_knee3_20261204/`。
  - 文字、CSV 和参数文件在 `uih_knee_generalize_20261130/figures/`。
  - 校验和清单 `SHA256SUMS_knee3_afaligned_all`，17 个文件与服务器一致。
  - 服务器原件在 `<输出根>/gen/figures/`。
  - 文件：
    - `knee_gen_stats_table_mean_sd_knee3_afaligned.png`：表图；
    - `knee_s{07,14,15}_t1t2_af12_11methods_knee3_afaligned_ownarrow.png`：逐人对比图。
  - knee2 的图保持不动。
- **作业：**
  - GPU：S06 一轮 4 个任务在 1 张卡上；冻结验证 4 个任务在卡 2、3 上，每张卡 2 个。
  - 打分和画图都用 `gpu.py run --cpu`，rc = 0。
- **仍未达到：** 18/18。差的只有 T2 SSIM。第二轮调参在 S06 上试过的设置里，T2 SSIM 从来没有超过 GS-single
  （最好差 0.0009）。

```sh
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_tune2_20261202/frozen_check.py --tag k2t1fz_frozen --trainer_dir trainer_k2t1
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/collect_gen.py 6 7 14 15
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/stats_table_fig.py --edition knee3
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/fig_gen_11methods.py 7 --edition knee3 --methods af
```

## 第十三阶段：提升 T2 SSIM 的“边缘促进”方向性 TV（knee4）和留出受试者的图（2026-12-04 至 2026-12-06，本机时间 PST）

- **来由：** 用户 12-04 21:13 PST："continue"。knee3 之后只剩 T2 SSIM 两格输给 GS-single，这一阶段只针对 T2 SSIM。
- **必须随结果一起说明：** S07 / S14 / S15 在这一轮调参里已是第三次被冻结配方打分（knee2、knee3、knee4）。每次的
  设置都只在 S06 上选，但 knee4 的留出结果不是“只验证一次”的结果。
- **先诊断，不训练（S06，CPU）：**
  - `ssim_diag.py`：MC-GS 的 T2 比 GS-single 的 T2 略平滑（局部方差比 0.822 对 0.838），SSIM 输在
    对比度-结构项，位置在骨髓纹理；T1 正好相反。
  - `guide_probe.py`：用 T1 做引导滤波只会更差（最好 −0.108 dB）；轻度锐化反而 +0.088 dB、SSIM +0.0032。
    结论：T2 需要更多高频，而不是更多平滑。
- **机制（不改代码，只属于联合模型）：** T1 引导 T2 的方向性 TV 的权重下限 `loss.dtv_w_floor` 取负值。
  权重 w = 下限 + (1 − 下限)·exp(−|∇T1|/η)，下限为负时，T1 边缘强的地方 w 为负，T2 在那里的边缘受到奖励。
- **S06 上的一轮（k2s1，种子 42，补丁副本 `trainer_k2t1`）：** 领先 GS-single 的幅度（T1 / T2）：

  | 下限 | PSNR（dB） | SSIM |
  |---|---|---|
  | 0（knee3） | +0.220 / +0.083 | +0.0042 / −0.0016 |
  | −0.1 | +0.228 / +0.118 | +0.0043 / −0.0004 |
  | −0.2 | +0.236 / +0.152 | +0.0045 / +0.0008 |
  | −0.4 | +0.251 / +0.214 | +0.0047 / +0.0030 |
  | **−0.8** | **+0.280 / +0.312** | **+0.0053 / +0.0069** |

  - 响应近似线性，到 −0.8 还没有变平；24 次开发训练的预算在这里用完，没有再往下试。
  - 另一个候选（T2 传给共享几何的梯度放大 4 倍）无效（+0.087 dB），未保留。
  - −0.4 和 −0.8 的体数据：各径向频段的误差谱都低于 GS-single；放大图里没有光晕或振铃。
- **冻结配方 knee4（`rounds/k2s1fz.json`）：** knee3 的配方，只把 `loss.dtv_w_floor` 从 0 改成 −0.8。GS-single 不变。
- **留出受试者的冻结验证（`uih_knee_tune2_20261202/frozen/frozen_check_k2s1fz_frozen.json`，sha256 4a1d1353…）：**
  - **18 格里 MC-GS 18 格超过全部 9 种对比方法**（knee2 10 格，knee3 16 格）。
  - 领先最好的 GS-single（gen 和 x1s 运行中取最好）的幅度：

    | 受试者 | T1 PSNR | T1 SSIM | T2 PSNR | T2 SSIM |
    |---|---|---|---|---|
    | S07 | +0.122 | +0.0019 | +0.257 | +0.0075 |
    | S14 | +0.191 | +0.0041 | +0.229 | +0.0044 |
    | S15 | +0.388 | +0.0076 | +0.437 | +0.0098 |
    | 均值 | +0.233 | +0.0045 | +0.308 | +0.0072 |

  - 相对 knee3：T1 PSNR 涨 0.031 / 0.039 / 0.080 dB，T2 PSNR 涨 0.072 / 0.209 / 0.305 dB。
  - 对其余 8 种方法 PSNR 领先 0.97–1.90 dB。
  - S06 换种子 7：+0.284 / +0.313 dB，SSIM +0.0054 / +0.0069，与种子 42 一致。
- **统一打分和图：**
  - `collect_gen.py` 加了 knee4 版本；改写 `<输出根>/gen/collect/` 之前，knee3 的版本已保存在 `stage12_knee3/`。
  - 表图门槛：每名受试者的数值与 `frozen_check_k2s1fz_frozen.json` 逐项比对，最大差 0。
  - 均值：MC-GS 在 6 列里 6 列最好。
  - 逐人相对 GS-single 的差值（GS-single 取有体数据的 gen 运行）：
    - T1：PSNR +0.233 ± 0.138 dB，SSIM +0.0046 ± 0.0028，NMSE 降 0.038 个百分点；
    - T2：PSNR +0.320 ± 0.105 dB，SSIM +0.0073 ± 0.0027，NMSE 降 0.091 个百分点。
- **图：**
  - 600 dpi 的 PNG/PDF 在项目外的 `../results/fetched/uih_knee_knee4_20261206/`。
  - 文字、CSV 和参数文件在 `uih_knee_generalize_20261130/figures/`。
  - 校验和清单 `SHA256SUMS_knee4_afaligned_all`，17 个文件与服务器一致。
  - 文件：`knee_gen_stats_table_mean_sd_knee4_afaligned.png`（表图）；
    `knee_s{07,14,15}_t1t2_af12_11methods_knee4_afaligned_ownarrow.png`（逐人对比图）。
  - 图注里写明了“留出受试者被三个先后冻结的配方各打分一次”。knee2、knee3 的图保持不动。
- **作业（本机时钟）：**
  - 12-05 起改用工作区的抢卡工具 `gpu-tools/gpu_claim.py`。S07 / S14 / S15 于 22:01–22:03 PST 在卡 4 启动，
    约 02:12 PST 结束（卡上共四个训练，约 4 小时 10 分）。
  - S06 种子 7 第一次因显存不足退出（另一个 mcgs 会话的作业同时落在卡 4；日志和运行目录保留）。
    换名 `k2s1fz_frozen_r2` 用相同设置重跑（卡 3，与 Ablation 会话的作业共用，已通知），rc = 0。
    `frozen_check.py --seed7_tag` 读取这次重跑。
  - 打分和画图都用 `gpu.py run --cpu`，rc = 0。
- **没有做的：** 低于 −0.8 的下限；T2 引导 T1 那一项取负下限；在从未用过的受试者上验证（其余膝关节受试者
  还没有跑对比方法）。

```sh
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_tune2_20261202/frozen_check.py --tag k2s1fz_frozen --trainer_dir trainer_k2t1 --prev_tag k2t1fz_frozen --prev_dir trainer_k2t1 --seed7_tag k2s1fz_frozen_r2
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/collect_gen.py 6 7 14 15
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/stats_table_fig.py --edition knee4
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/fig_gen_11methods.py 7 --edition knee4 --methods af
```

### 13.1 S15 图的另一版：误差范围 0–0.13，放大框放在误差最大处（2026-12-06 05:03 PST）

- **来由：** 用户看 S15 的图后："Change the colorbar range to [0, 0.13], and then use the zoom-in function to display the
  largest area of the error map."
- **脚本：** `fig_gen_11methods.py` 新增 `--box_rule maxerr`、`--box_inner`（默认 8）；`--emax 0.13` 时文件名带
  `_err0.13`。默认值不变，旧图可照原样重画。
- **放框规则（沿用 12-03 不同掩膜图的规则）：** 同一矢状层面内，T1 和 T2 共用一个 56 体素的框；取“除 ZF 外 10 个重建的
  误差中位数图，T1 + T2 相加”在框内的均值最大的位置；整个框至少在组织轮廓内 8 个体素。
- **结果：** 框从 (80, 63) 移到 (77, 54)，框内均值 0.0714 → 0.0747（原来的框已经靠近误差最大处）。
  框内平均误差：T1 最低是 MC-GS（0.0336；ZS-SSDU 0.0338）；**T2 最低是 ZS-SSDU（0.0321），MC-GS 第二（0.0328）**。
  面板上的 PSNR / SSIM 是整个体积的数值，没有变化。
- **文件：** `../results/fetched/uih_knee_knee4_20261206/knee_s15_t1t2_af12_11methods_knee4_afaligned_boxmaxerr_ownarrow_err0.13.{png,pdf}`，
  文字和参数在 `uih_knee_generalize_20261130/figures/`，4 个文件与服务器校验和一致。原来的 S15 图保留。

```sh
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/fig_gen_11methods.py 15 --edition knee4 --methods af --emax 0.13 --box_rule maxerr
```

### 13.2 按不同加速倍数那张图的画法重画 S15（2026-12-06 05:40 PST）

- **来由：** 用户："Keep the drawing method of the knee consistent with that of different acceleration multiples."
  中途用户怀疑 T1W / T2W 弄混，任务暂停；核对后用户确认是 T1 和 T2（"I was mistaken"），核对记录见
  `uih_knee_kspace_audit_20261125/README.md` 第 4 节。
- **脚本：** `uih_knee_generalize_20261130/fig_knee_af_record_format.py`，绘图代码取自
  `t1flair_af_record_fig_20261120/fig_t1flair_af_record_format.py`（AF16 / AF20 文章图 v2 的样式）：
  三个切面 × T1 / T2 共 6 行，12 列；每行下面是放大框和框内误差图，参考列放采样掩膜；每格标该层面的 PSNR / SSIM / NMSE；
  inferno 误差图；粗体标题、不画说明小字；红色箭头只在放大框的图像里，指各自误差最大处（离组织轮廓 28 体素、离框边 8 像素）。
- **沿用用户当天对膝关节图的两项要求：** 误差范围 0–0.13；每个切面一个 48 体素的框（T1、T2 共用），放在
  “除 ZF 外 10 个重建的误差中位数、T1 + T2 相加”框内均值最大的位置，整个框在组织轮廓内至少 8 个体素。
- **与脑部图不同之处：** 第一列写 Reference（T2 的参考是部分傅里叶补零图）；层面取组织质心（横断 104、冠状 92、矢状 90）；
  每行灰度窗取本层 P99.9。
- **核对：** 22 个体数据的组织内 PSNR 与 `collect_gen.py` 缓存的分数最大差 0。
- **结果（S15，knee4）：** 18 个格子（6 行 × 3 个指标）里 MC-GS 17 格第一；输的一格是横断面 T2 的 SSIM
  （0.8306，ZS-SSDU 0.8492）。框内平均误差最低的方法：横断 T1 是 MC-GS，其余 5 行是 ZS-SSDU。
- **文件：** `../results/fetched/uih_knee_knee4_20261206/afformat/knee_s15_t1t2_af12_three_planes_104_92_90_afformat_knee4_boxmaxerr_err0.13_arrow_own_in28_nocap.{png,pdf}`
  （PNG 200 dpi，PDF 内图像 600 dpi），服务器 `<输出根>/gen/figures_afformat/`，5 个文件校验和一致。S07 / S14 未画。

```sh
/usr/bin/python3 ../gpu-tools/gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/fig_knee_af_record_format.py 15 --edition knee4 --err_vmax 0.13 --pdf
```

### 13.3 相位编码平面排在最前（2026-12-06 06:06 PST）

- **来由：** 用户认为二维掩膜应放在最前面的切面上才直观（"the middle column of the mask in the figure should be placed on
  the leftmost corresponding plane"）。核对结果（`uih_knee_kspace_audit_20261125/README.md` 第 5 节）：这套膝关节数据的两个
  相位编码在矢状面，读出沿左右方向。
- **做法：** `fig_knee_af_record_format.py --plane_order pe_first`：行的顺序改为矢状、冠状、横断，二维掩膜因此落在最上面
  两行（脑部图里最上面的横断面也是相位编码平面）。没有把二维掩膜画到横断面图像旁边：那等于说相位编码平面是横断面，与数据不符。
- **文件：** `../results/fetched/uih_knee_knee4_20261206/afformat/knee_s15_t1t2_af12_three_planes_90_92_104_afformat_knee4_pefirst_boxmaxerr_err0.13_arrow_own_in28_nocap.{png,pdf}`，
  服务器 `<输出根>/gen/figures_afformat/`，5 个文件校验和一致。数值与 13.2 相同（17 / 18 格）。13.2 的版本保留。

### 13.4 误差范围 0–0.15，层面和放大框选在与 GS-single 差距最大处（2026-12-06 06:46 PST）

- **来由：** 用户："Change the colorbar here to [0,0.15], and then use the zoom-in view to highlight the areas or slices on the
  error map where the differences are most significant. Pay particular attention to the gap between this and gs-single."
- **做法：** `fig_knee_af_record_format.py --err_vmax 0.15 --plane_order pe_first --slice_rule gap --box_rule gap`。
  - 放大框：框内 |GS-single 误差| − |MC-GS 误差|（T1 + T2 相加）的均值最大的 48 体素框，整个框在组织轮廓内至少 8 个体素。
  - 层面：每个切面取上述框值最大的那一层，只在组织面积不小于该切面最大面积一半的层里找。
  - 这是对着参考图挑的展示位置，按构造就偏向 MC-GS；图注文字里写明了，整体指标不受影响。
- **选出的层面（框值；质心层的框值；各层中位数）：** 矢状 38（0.0053；0.0033；0.0034），冠状 110（0.0065；0.0045；0.0030），
  横断 121（0.0044；0.0033；0.0030）。
- **框内平均误差 MC-GS / GS-single：** 矢状 T1 0.0306 / 0.0332，T2 0.0300 / 0.0328；冠状 T1 0.0322 / 0.0345，T2 0.0270 / 0.0312；
  横断 T1 0.0239 / 0.0256，T2 0.0236 / 0.0263。框内误差最低的方法：4 行是 MC-GS，冠状 T1 和横断 T2 是 ZS-SSDU。
- **层面指标：** 18 格 MC-GS 全部第一；层面 PSNR 比 GS-single 高 0.41–0.59 dB。
- **文件：** `../results/fetched/uih_knee_knee4_20261206/afformat/knee_s15_t1t2_af12_three_planes_38_110_121_afformat_knee4_pefirst_slgap_boxgap_err0.15_arrow_own_in28_nocap.{png,pdf}`，
  服务器 `<输出根>/gen/figures_afformat/`，5 个文件校验和一致。之前各版保留。

### 13.5 八列版本，重建数据存到服务器（2026-12-06 06:59 PST）

- **重建数据（用户："Store the reconstructed rawdata and the 600 dpi pdf on the GPU server."）：**
  `uih_knee_generalize_20261130/save_recon_data_knee.py` 把 S15 knee4 各列的原始重建体数据原样拷到
  `<输出根>/gen/figures_afformat/recon_data_s15_knee4/`：25 个文件 1.82 GiB（9 个对比方法 × 2 的复数 npy、两个 GS-single npz、
  MC-GS + 两个参考的 npz、掩膜和两个采集范围图），逐个与源文件核对 SHA-256；`MANIFEST.json` 写明每一列对应的文件、成员、
  图里的缩放方式，以及所属图的 PNG / 600 dpi PDF 的 SHA-256。600 dpi PDF 在 `<输出根>/gen/figures_afformat/`。
- **八列版本（用户："Render a new image containing gt, zf, cs-sense, j-sense, ssdu, 3d-inr, mc-inr, and ours."）：**
  `fig_knee_af_record_format.py --columns ZF CS-SENSE "Joint SENSE" ZS-SSDU 3D-INR MC-INR MC-GS`，其余参数同 13.4；
  不画 CG-SENSE、L1-SPIRiT、3D-DIP、GS-single。层面和放大框与 13.4 相同（仍按与 GS-single 的差距选，图注文字里写明），
  加粗和名次只在画出的列里比。18 格 MC-GS 全部第一，层面 PSNR 领先画出的次优方法 1.04–2.00 dB。
  文件 `..._38_110_121_afformat_knee4_pefirst_cols7_slgap_boxgap_err0.15_arrow_own_in28_nocap.{png,pdf}`，已登记进同一个数据清单。
- **并行成像补全 Reference 的实验：** 见 `uih_knee_ref_fill_20261206/README.md`（结论：补不出来，参考图基本不变）。

### 13.6 矢状行与横断行的掩膜格对调（2026-12-06 07:04 PST）

- **来由：** 用户："Swap the mask in the first row with the mask in the fifth row of the subfigure."
- **做法：** `fig_knee_af_record_format.py --mask_swap Sagittal Transverse`（其余同 13.5 的八列版本）。T1 和 T2 共用一个掩膜，
  所以两个对比度的行一起换：矢状行（第 1–2 行）旁边画直线图案，横断行（第 5–6 行）旁边画二维泊松图案。
- **需要说明：** 对调后掩膜格画的不是所在行那个切面上的采样。二维图案是相位编码平面（本数据是矢状面）上的采样；
  图注文字和记录 JSON（`mask_panel_shows_plane`）里写明了。
- **文件：** `..._38_110_121_afformat_knee4_pefirst_cols7_maskswap_slgap_boxgap_err0.15_arrow_own_in28_nocap.{png,pdf}`，
  服务器 `<输出根>/gen/figures_afformat/`，校验和一致，已登记进 `recon_data_s15_knee4/MANIFEST.json`（共 3 张图）。

### 13.7 前四行的掩膜格旋转 90°（2026-12-06 07:13 PST）

- **来由：** 用户："Rotate the mask in the first 4 lines by 90°."
- **做法：** 在 13.6 的基础上加 `--mask_rot90 Sagittal Coronal`：矢状行和冠状行（第 1–4 行）的掩膜格逆时针转 90°，直线由横变竖；
  横断行（第 5–6 行）的二维图案不动。图注文字和记录 JSON（`mask_panel_rotated_90_ccw_in_rows`）里写明。
- **文件：** `..._38_110_121_afformat_knee4_pefirst_cols7_maskswap_maskrot_slgap_boxgap_err0.15_arrow_own_in28_nocap.{png,pdf}`，
  服务器 `<输出根>/gen/figures_afformat/`，校验和一致，已登记进 `recon_data_s15_knee4/MANIFEST.json`（共 4 张图）。

### 13.8 误差范围 0–0.2（2026-12-06 07:19 PST）

- **来由：** 用户："Change the colorbar range to [0, 0.2]"。
- **做法：** 13.7 的命令把 `--err_vmax 0.15` 换成 `0.2`，其余不变。
- **文件：** `..._38_110_121_afformat_knee4_pefirst_cols7_maskswap_maskrot_slgap_boxgap_err0.2_arrow_own_in28_nocap.{png,pdf}`，
  服务器 `<输出根>/gen/figures_afformat/`，校验和一致，已登记进 `recon_data_s15_knee4/MANIFEST.json`（共 5 张图）。

### 13.9 提交和推送到 GitHub，以及两点附注（2026-12-06 16:46 PST）

- **来由：** 用户："push and commit to mcgs github online"，随后："Also include your PS notes in the branch."
- **提交：** `701cb7f`，标题以 `[multi-part]` 开头，194 个文件（190 个新增，4 个修改），全部在六个 `autoresearch/uih_knee_*` 文件夹内
  （`uih_knee_generalize_20261130`、`uih_knee_tune2_20261202`、`uih_knee_kspace_audit_20261125`、`uih_knee_ref_fill_20261206`、
  `uih_knee_t1t2_20261125`、`uih_knee_tune_20261126`）。
- **分支：** `sober235/mcgs` 的 `multi-part`（本会话自己的分支），远端从 `311d609` 前进到 `701cb7f`。
- **没有进 Git 的：** PNG 大图和重建数据，只在服务器上（路径见 13.5 和各文件夹的 README）。
- **提交前的检查：** 要提交的文件里没有源数据文件夹或文件的名字（只计数，不显示），也没有密钥。
- **附注 1（提交的位置）：** 提交是在单独的工作树 `.claude/worktrees/multi-part` 里做的，做法是把共享检出里未被忽略的膝关节文件复制过去。
  共享检出所在的分支 `exp/ablation-coupling-tune-20261111` 属于其他会话，没有改动，所以这六个文件夹在那里仍显示为未跟踪。
  以后膝关节的提交照此办理：复制到该工作树，提交，推送 `multi-part`。
- **附注 2（没有包含的内容）：** 这次只提交了膝关节的六个文件夹。`autoresearch/` 下其他未提交的文件夹
  （如 `supervisor_report_20261203`、`testsets_signif_20261203`、`recon_time_20261205`、`knee_skmtea_af16_figs`）没有包含在内，
  是否推送、推到哪个分支由用户决定。
