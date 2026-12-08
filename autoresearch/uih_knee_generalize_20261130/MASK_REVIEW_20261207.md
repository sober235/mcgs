# 膝关节 T1 + T2 AF12：掩膜位置、掩膜使用和加速倍数的复核

Ablation 会话，2026-12-07 至 2026-12-08（本机时间 PST）。全部只读、纯 CPU，没有启动任何重建；原始数据目录没有写入。
膝关节研究由 multi-part 会话负责，它在 `uih_knee_t1t2_20261125/PROGRESS.md` 的 13.14 至 13.17 节据通知作了记录；本文件是 Ablation 会话自己的汇总，数字由脚本从下列结果文件生成。

用户的原话（按时间）：

- "OK, so place the two masks with the undersampling directions in the sagittal plane. Do you understand?"
- "Add the mask placement to this figure."
- "This shows the correct mask positions and the different axial planes. Using the correspondences shown here, can we review whether the earlier knee reconstruction was correct?"
- "So, are you using a unified mask during the reconstruction?"
- "Alternatively, you could provide two masks used in the early reconstruction for this knee data."
- "What I mean is to use the mask that comes with the prospective data for undersampling, which not only retains the forward-looking data points, but also increases the sampling speed."
- "What is the acceleration multiple of your retrospective undersampling?"

轴的约定（膝关节研究原有）：X = 读出（左右），Y = 头足，Z = 前后。掩膜 `data/mask_af12_pe.npy` 在 (Y, Z) 上，即 k_y × k_z（矢状面），沿 X 重复。

## 1. 带掩膜位置的参考图（S15）

脚本 `fig_knee_reference_image_kspace_mask.py`（在 multi-part 的 `fig_knee_reference_image_kspace.py` 上每个对比度加一列掩膜）。三行（矢状、冠状、横断）× 六列（T1 图像、k 空间、掩膜；T2 同）。
图中核对并写入记录的三项：三维掩膜等于二维掩膜沿读出重复；采集区域图等于 k 空间的非零线；中心校准块全在掩膜内。
用户确认这张图的掩膜位置和各平面对应关系正确，并以它为准复核重建。`_v1` 有版式问题（图例压住坐标轴文字），留在服务器上，不使用。

## 2. 掩膜使用的复核（`mask_axes_check_all.py`，S07 / S14 / S15）

| 受试者 | 掩膜平面 (Y, Z) | 采样点 | k 空间中心 (y, z) |
|---|---|---|---|
| S07 | 210 × 211 | 3692 | (105, 105) |
| S14 | 210 × 181 | 3168 | (105, 90) |
| S15 | 210 × 176 | 3080 | (105, 88) |

**核对 A，零填充图逐点比对。** 每条流程存有它出发时的零填充图（对比方法脚本、GS-single 训练、MC-GS knee4 训练）。用图中的掩膜和对照掩膜（上下镜像、前后镜像、两者都镜像、各错开一个点）从全采样 k 空间重算，取一个复数比例后的相对差：

| 受试者 | 对比度 | 图中掩膜（三条流程中最大） | 对照掩膜（最小 至 最大） |
|---|---|---|---|
| S07 | T1 | 2.7e-07 | 0.068 至 0.085 |
| S07 | T2 | 2.8e-07 | 0.091 至 0.107 |
| S14 | T1 | 3.1e-07 | 0.054 至 0.068 |
| S14 | T2 | 3.1e-07 | 0.064 至 0.083 |
| S15 | T1 | 2.1e-07 | 0.056 至 0.071 |
| S15 | T2 | 2.1e-07 | 0.066 至 0.086 |

全部情况：图中掩膜最大 3.1e-07，对照掩膜最小 0.054。即各流程出发时用的欠采样数据逐点就是图中掩膜留下的数据。

**核对 B，重建与实测 k 空间的一致性。** 每个相位编码点上，重建预测的 k 空间与实测的相对残差；区分度 = P(掩膜点残差 < 对照点残差)，1.0 为完全分开，0.5 为无关。校准块（中心 |dy|, |dz| ≤ 16）不参与，只用已采集的点。下表为 3 名受试者 × 2 个对比度中的最小值，残差为中位数的范围：

| 方法 | 对未采样点 | 对镜像掩膜（三种中最小） | 掩膜点残差 | 未采样点残差 |
|---|---|---|---|---|
| ZF | 1.000 | 1.000 | 0.50 至 0.53 | 0.96 至 0.97 |
| CG-SENSE | 0.997 | 0.994 | 0.12 至 0.16 | 1.02 至 1.06 |
| CS-SENSE | 0.945 | 0.919 | 0.18 至 0.25 | 0.76 至 0.84 |
| Joint SENSE | 0.951 | 0.929 | 0.19 至 0.25 | 0.77 至 0.83 |
| L1-SPIRiT | 0.936 | 0.905 | 0.18 至 0.30 | 0.84 至 0.92 |
| ZS-SSDU | 0.967 | 0.938 | 0.17 至 0.22 | 0.83 至 0.97 |
| 3D-DIP | 0.582 | 0.514 | 0.92 至 0.95 | 0.97 至 0.99 |
| 3D-INR | 0.878 | 0.856 | 0.22 至 0.48 | 1.31 至 1.42 |
| MC-INR | 0.981 | 0.964 | 0.13 至 0.19 | 1.04 至 1.13 |
| GS-single | 0.939 | 0.908 | 0.17 至 0.21 | 0.74 至 0.84 |
| MC-GS | 0.930 | 0.898 | 0.17 至 0.22 | 0.75 至 0.83 |

按 k 空间半径分环（对镜像掩膜的区分度；六种情况的范围）：

| 方法 | 半径 0–30 | 30–50 | 50–75 | 75 以上 |
|---|---|---|---|---|
| 3D-DIP | 0.59 至 0.66 | 0.55 至 0.62 | 0.53 至 0.61 | 0.52 至 0.61 |
| GS-single | 0.92 至 1.00 | 0.96 至 0.99 | 0.98 至 1.00 | 0.99 至 1.00 |
| MC-GS | 0.91 至 0.99 | 0.95 至 0.99 | 0.98 至 1.00 | 0.98 至 1.00 |

- 九种对比方法中的八种、GS-single 和 MC-GS 都在掩膜点上贴合实测数据。两种高斯方法是这次新核对的（它们的结果文件里有复数体数据）。
- 3D-DIP 的输出在掩膜点上的残差也有 0.92 至 0.95，几乎没有贴合实测数据。这说的是该基线的拟合，不是掩膜位置；原因没有查。
- 对 13.10 节的两处更正（multi-part 已在 13.15 节记录）：那次核对把校准块中心取成密度滤波的第一个极大点 (97, 80)，k 空间中心是 (105, 88)；它对 3D-DIP 的内环结果（区分度 0.79）是被没有排除干净的校准点抬高的。
- 没有覆盖：S06；MC-GS 的 knee / knee2 / knee3 三版；图像切面的方向文字（只看了解剖形态）；分数本身。

## 3. 重建实际用到的掩膜（`fig_knee_masks_used.py`，S15）

采样掩膜对 T1、T2 和全部十一种方法是同一个文件。两种高斯方法的训练器另外读每个对比度的采集区域图（`known_zero_support`），把区域以外的线按零一起拟合：拟合的线 = 掩膜 ∪ 未采集区域。九种对比方法没有被告知这一区域（`run_knee_arms.py` 的说明）。

| 对比度 | 掩膜点 | 有数据 | 无数据（值为 0） | 未采集区域的线 | 高斯方法拟合的线 |
|---|---|---|---|---|---|
| T1 | 3080 | 2802 | 278 | 6800 | 9602 |
| T2 | 3080 | 2654 | 426 | 9291 | 11945 |

有数据的掩膜点：两个对比度共有 2650，只有 T1 有 152，只有 T2 有 4。
右两格不是按假设画的：未采集区域和拟合掩膜由训练器自己的函数（`known_zero_from_support`、`build_fit_tensors`；两份训练器副本里的 `known_zero.py` 逐字节相同）在同一份数据上算出，与“掩膜 ∪ 非采集区域”逐点相同，采样线数、零线数、未采集区域占比、k 空间中心与 MC-GS knee4 和两次 GS-single 运行的 score 文件所记相同。
**未测：** 这一额外信息对分数的影响。multi-part 确认膝关节记录里没有任何测量（13.17 节）。

## 4. 用户提出的做法：前瞻采集自带的掩膜用于欠采样（`fig_knee_prospective_masks.py`）

Ablation 会话的理解：每个对比度的掩膜 = 扫描仪前瞻采集的掩膜（`support_<c>.npy`）∩ AF12 图案，T1 和 T2 各一个；加速倍数 = 相位编码平面的矩阵点数 / 采样点数，含校准块。

| 受试者 | 对比度 | 矩阵点 | 前瞻采集的线 | 图案点 | 合成掩膜点 | 前瞻 | 图案本身 | 回顾这一步 | 合计 |
|---|---|---|---|---|---|---|---|---|---|
| S06 | T1 | 36960 | 30129 | 3080 | 2801 | 1.23× | 12.00× | 10.76× | 13.20× |
| S06 | T2 | 36960 | 27742 | 3080 | 2655 | 1.33× | 12.00× | 10.45× | 13.92× |
| S07 | T1 | 44310 | 35892 | 3692 | 3366 | 1.23× | 12.00× | 10.66× | 13.16× |
| S07 | T2 | 44310 | 34275 | 3692 | 3280 | 1.29× | 12.00× | 10.45× | 13.51× |
| S14 | T1 | 38010 | 30966 | 3168 | 2875 | 1.23× | 12.00× | 10.77× | 13.22× |
| S14 | T2 | 38010 | 29229 | 3168 | 2774 | 1.30× | 12.00× | 10.54× | 13.70× |
| S15 | T1 | 36960 | 30160 | 3080 | 2802 | 1.23× | 12.00× | 10.76× | 13.19× |
| S15 | T2 | 36960 | 27669 | 3080 | 2654 | 1.34× | 12.00× | 10.43× | 13.93× |

- “回顾这一步” = 前瞻采集的线 / 合成掩膜点；“合计” = 矩阵点 / 合成掩膜点 = 前瞻 × 回顾这一步。
- 按用户 2026-11-21 的净加速定义（总矩阵点数 / 采集的 k 空间点数，含校准块），膝关节数据的净加速是“合计”一列，不是 12。
- 各方法拿到的实测数据本来就只有合成掩膜上的点，所以改写加速倍数不需要重跑。
- 若把合成掩膜直接作为输入（读代码所得，没有运行）：对比方法把那些无数据的图案点从“测到的零”变为“未采样”；高斯训练器拟合的线不变，但数据项的归一化分母是 `mask.sum()`（`joint_trainer.py` 179–180 行），S15 上由 3080 变为 2802 / 2654。两者对分数的影响都没有测。

## 5. 待用户决定

1. 是否按合成掩膜重跑十一种方法（需要 GPU；属于 multi-part 的研究）。
2. 重跑时高斯方法是否继续把未采集区域按零拟合；Ablation 会话的建议是所有方法给同样的信息。
3. 膝关节结果图的二维掩膜放在横断行（用户 2026-12-06）还是矢状行（用户 2026-12-07 的话）；multi-part 也在等这一条。

## 6. 文件

脚本（本目录）：`fig_knee_reference_image_kspace_mask.py`、`mask_axes_check_all.py`、`fig_knee_masks_used.py`、`fig_knee_prospective_masks.py`。
表：`tables/mask_axes_check_all_s07.json`、`_s14.json`、`_s15.json`。
图的 PDF、记录和校验和：`figures/mask_review/`。PNG 和两个合成掩膜的 `.npy` 只在服务器上，目录 `<膝关节输出目录>/gen/figures_kspace/`，同名。

| 文件 | sha256 |
|---|---|
| `knee_s15_t1t2_af12_masks_used_in_reconstruction_v1.png` | `43f268fb40ed73fea9fec587c4164f69012bb35026d16889757258897f1a06cb` |
| `knee_s15_t1t2_af12_masks_used_in_reconstruction_v1.pdf` | `35b6f494a6b0e9d0abd157e716fe73ef6c38141f2f6e619b38ee952cd8f5dd41` |
| `knee_s15_t1t2_af12_masks_used_in_reconstruction_v1_record.json` | `ef61d3283a3dc790cf279b058f9ed9a7a219df7ae0cf617ca5f066de917cea0d` |
| `knee_s15_t1t2_prospective_x_af12_masks_v1.png` | `729649d46dd0d431926a1d4a07cc412b980870aa0217e364964b1dffba581ebb` |
| `knee_s15_t1t2_prospective_x_af12_masks_v1.pdf` | `72fb986bf875d89d507ac236e5123e93183671835f23288817ce21d6e208e01a` |
| `knee_s15_t1t2_prospective_x_af12_masks_v1_combined_mask_T1.npy` | `5f591e3dff52086e6a77ee7a1e530e82d6d769346dd4df32899a73f3a6acfb8e` |
| `knee_s15_t1t2_prospective_x_af12_masks_v1_combined_mask_T2.npy` | `e79b73c5744e707f0402cc83eaa98b7467d106787e4cd88293454742931bf279` |
| `knee_s15_t1t2_prospective_x_af12_masks_v1_record.json` | `a39152c13b978eb85c21c6a6c9b04cd5c20f6dbf4a3efa958e3c2e1e5036d47b` |
| `knee_s15_t1t2_reference_image_kspace_mask_three_planes_38_110_121_v2.png` | `7230553d6741c6fc58b9a46917bc5f152c9d94dfda3cabfd6d4a5cc47796d803` |
| `knee_s15_t1t2_reference_image_kspace_mask_three_planes_38_110_121_v2.pdf` | `bb89f8f76daf1ea83fb488bc9c0065cd8f718b622564e3e132dace6512cba550` |
| `knee_s15_t1t2_reference_image_kspace_mask_three_planes_38_110_121_v2_record.json` | `3dad3654b53331315fa1449f4a63c95ca2debaae2193b17ee8a9240cf1cc6e77` |
