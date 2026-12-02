# 下游分割方向 1：全自动脑肿瘤分割（MONAI BraTS SegResNet）— PDGM AF16

用户 2026-12-01：选方向 1（`../downstream_seg_sammed3d_20261130/README.md`「下一步」的第 1 个方向），先做 gate。
前两次（9 月 MedSAM、11-30 SAM-Med3D-turbo）都是要提示的通用模型，在真值上都分不准（最好的肿瘤核心 Dice 均值 0.69），
退化图也不扣分，所以没有给方法打分。这次换成在 BraTS 上训练的全自动肿瘤模型，不需要提示。

## 模型与环境

| | |
|---|---|
| 模型 | MONAI bundle `brats_mri_segmentation`（SegResNet，Myronenko 2018 的方法，BraTS 2018 训练，285 例中 200 例训练），Hugging Face `MONAI/brats_mri_segmentation`，经 hf-mirror 下载，按固定 revision 取文件 |
| 它自己报告的验证 Dice | TC 0.856、WT 0.903、ET 0.791（BraTS 2018 内部划分的 42 例） |
| 权重 | `/home/congcongliu/models/monai-brats-segresnet/models/model.pt`（18840620 字节），sha256 与 revision 由 `setup_bundle.sh` 记录 |
| 环境 | 沿用 SAM-Med3D 那次的私有 venv `/home/congcongliu/.venvs/sammed3d`（nvgen 的 python + system-site-packages，monai 1.5.2、torch 2.5.1、nibabel 5.4.2），**不安装任何东西**，不动共享环境 |
| 运行 | CPU（`gpu.py run --cpu`），不占卡 |

## 流程（`brats_seg_pdgm.py`，与 bundle 自己的推理一致）

- 输入 4 个通道，顺序 T1c、T1、T2、FLAIR（bundle 的 `metadata.json` 规定），1 mm 各向同性。
  PDGM 已经是 BraTS 格式（240×240×155、1 mm、去颅骨、仿射 diag(−1, −1, 1)，与 BraTS 相同），不重采样、不转方位。
- 逐通道非零区 z-score（`NormalizeIntensity(nonzero, channel_wise)`）→ `SlidingWindowInferer(240×240×160, overlap 0.5)`
  → sigmoid > 0.5 → 三个输出通道 TC / WT / ET。不做后处理。
- **T1、T1c = 被测图像的模**（真值、退化的真值，或某个方法的平扫 / 增强重建）；**T2、FLAIR = UCSF-PDGM 原图**，
  所有图像都一样（这两个序列没有模拟欠采样）。
- 每个方法的重建先乘上真值的非零区域（与 SAM-Med3D 那次相同），使非零归一化看到的区域一致；真值乘上去不变。
- **不用标注、不裁剪、不点击**：专家标注不进入模型的任何输入，只用来算 Dice。
- 已核对（2026-12-01，只读）：`sim/<case>/gt.npz` 的 |pre| 与 PDGM 的 T1 NIfTI 相关系数 1.000000（只差白质归一化的常数），
  肿瘤标注逐体素相同，四个病例都是 240×240×155、1 mm。

## 事先定下的判定（写于运行任何东西之前）

**第一步 gate，只用真值，不读任何方法**：4 个病例 × 三个目标（tc = 1|4 肿瘤核心，wt = 1|2|4 全肿瘤，et = 4 强化）
× 四张图（真值；高斯模糊 σ = 1、2 体素；复噪声 σ = 0.1 白质单位）。退化只加在 T1 和 T1c 上，T2 / FLAIR 不变，
因为方法之间的差别也只在这两个序列上。随机数与 SAM-Med3D 那次相同（`default_rng(0)`）。

**选目标**：优先 tc，不达标再看 wt，再看 et（与前两次的顺序相同）。

**达标条件**（三条都要满足，才给方法打分）：
1. 真值对专家标注的 Dice，四个病例的均值 ≥ 0.85，且最低的病例 ≥ 0.75；
2. 退化必须扣分：四个病例的均值满足 真值 > 模糊 σ1 > 模糊 σ2，且 真值 > 噪声；
3. （打分时检查）每个病例上真值的 Dice 都高于零填充（ZF）。不满足就宣布这个指标不成立。

条件 1、2 不满足就停，不打分，转方向 3（把阴性结果写定）。

**打分**（只在 gate 通过后）：11 个方法，每个方法用自己的平扫重建作 T1、增强重建作 T1c。主指标 = gate 选定的目标对专家标注的 Dice；
同时记录对「真值上的模型分割」的 Dice（一致性）、HD95，其他两个目标作为次要结果。另记录每个方法的模与真值的相关系数，
用来排查方位错误（只记录，不作判定）。

## 已知限制

- 只有 4 个病例、1 个掩膜、1 个种子；不做显著性检验。
- WT 主要由 FLAIR 上的高信号决定，而 FLAIR 是原图，所以 WT 在方法之间的差别会很小；TC、ET 主要看 T1c，才是这次真正有区分力的目标。
- 训练数据是 BraTS 2018。UCSF-PDGM 的一部分病例是 2021 年才收入 BraTS 的，所以模型应该没见过这 4 例（未逐例核实）。
- BraTS 2018 的图像也是 1 mm、去颅骨、同一模板空间，但来自其他医院和扫描仪；在 UCSF 数据上的准确度没有公开数字，gate 就是在测这个。
- 9 月 PDGM 快速打分里 MC-GS 增强扫描本身不如 GS-single（24.40 对 25.17 dB），分割结果可能只是反映这一点。

## 文件

| 文件 | 内容 |
|---|---|
| `setup_bundle.sh` | 从 hf-mirror 按固定 revision 下载 bundle（权重和配置），核对 sha256；不安装任何包 |
| `brats_seg_pdgm.py` | 两种模式：`gate`（只用真值）、`score`（给方法打分，只在 gate 通过后运行，目标由 gate 定） |
