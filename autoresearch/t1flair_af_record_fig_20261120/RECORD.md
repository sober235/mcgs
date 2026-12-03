# 本阶段最优结果的记录：T1+FLAIR 不同加速倍数（用户指定，2026-11-21）

用户在 2026-11-21 说："the result here is recorded as the optimal result at this stage"。本文件记下这些结果，时间按本机时钟（PST）。

## 记录的两张图

| 作用 | 图 | 文件 |
|---|---|---|
| 可行性（AF12 主图） | 平扫 / 增强记录格式的三平面图，T1 与 FLAIR 各三个平面，12 列方法 | `figures/af12_record.png`（200 dpi，6523 × 6006 像素，sha256 `85eb5b8a…`）；`figures/af12_record.pdf`（600 dpi，sha256 `b3f089c8…`） |
| 各加速倍数下的优越性 | 概览图：(a)(b) T1 / FLAIR 热图（PSNR、SSIM、NMSE × AF12 / 16 / 20 / 24），(c) 逐层面配对小提琴图 | `figures/af_overview.png`（sha256 `9bf992e4…`）；`figures/af_overview.pdf`（矢量，sha256 `97c3a465…`） |

- **随附的图：** AF16、AF20、AF24 也各有一张同格式的三平面图，见 `figures/af{16,20,24}_record.{png,pdf}`。
- **服务器上的原件：** `/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_t1flair_af_record_fig_20261120/`。
- **git 里的文件：** 大 PNG 和 PDF 不进 git，只提交预览 JPEG、记录 JSON，以及概览图本身（PNG 1.1 MB，PDF 0.15 MB）。

## 记录的结果

所用配方是已发表的登记臂：AF12 为 P14（`gs_joint_p14` / `gs_single_p14`），AF16、AF20、AF24 为 AF16 第三期配方（`gs_*_p3`）。
数字是头部掩膜内的指标，PSNR 单位为 dB。

| AF（实际） | MC-GS PSNR T1 / FLAIR | SSIM T1 / FLAIR | NMSE T1 / FLAIR | 对 GS-single 的 PSNR 差 | 对最强非 GS 方法的 PSNR 差 |
|---|---|---|---|---|---|
| 12（11.71×） | 37.015 / 36.360 | 0.9516 / 0.9415 | 0.0096 / 0.0099 | +0.150 / +0.036 | +0.853 / +0.735 |
| 16（15.19×） | 35.706 / 34.928 | 0.9396 / 0.9261 | 0.0130 / 0.0137 | +0.148 / +0.042 | +0.761 / +0.573 |
| 20（18.56×） | 34.832 / 34.179 | 0.9289 / 0.9142 | 0.0158 / 0.0163 | +0.165 / +0.052 | +0.829 / +0.634 |
| 24（24.00×） | 33.767 / 33.182 | 0.9131 / 0.8966 | 0.0202 / 0.0205 | +0.179 / +0.071 | +0.947 / +0.577 |

- **整体指标：** 4 个加速倍数 × PSNR / SSIM / NMSE × T1 / FLAIR 共 24 项，MC-GS 在 11 个方法里全部第一。
- **三平面图：** 四张图各 18 个层面数字，MC-GS 全部第一。
- **逐层面：** 每个对比度、每个加速倍数取 597 个层面。MC-GS 在 96–100% 的层面上好于最强非 GS 方法，在 85–100% 的层面上好于 GS-single。
  所有配对比较的 Wilcoxon 符号秩检验 p 都小于 1e-60。
- **领先随加速倍数的变化：** 对 GS-single 的层面中位数领先随加速倍数增大，T1 从 +0.14 增到 +0.17 dB，FLAIR 从 +0.03 增到 +0.07 dB。
- **最强非 GS 方法：** T1 上是 CS-SENSE 收敛版，FLAIR 上是 Joint SENSE。

## 与 `STAGES.md` 的关系

`STAGES.md` 列出了每个测试阶段的最优值。头部 PSNR 最高的是 widen 统一配方，比上表高 0.004 至 0.144 dB。但它的 SSIM 和 NMSE 没有登记在课题的 summary.json 里；
它的体积在各课题的 `recon/gs_joint_wd_*` 下，这次出图没有用到。按用户这次的指定，本阶段的记录结果是上面这一套：已发表配方，加上两张图。

## 限定（引用时一并说明）

- **样本：** 一个受试者（jiangyizhou）、一个种子；旋钮和对比方法的 λ 都在这个受试者的真值上选。
- **GS-single：** 它是登记版，即把同一扫描送进联合模型的两个通道，不是独立的单对比模型。对它的领先很小，FLAIR 为 0.036 至 0.071 dB。
- **ZS-SSDU：** 用的是 5 个残差块，原文是 15 块。CE 数据上按 15 块重跑后，ZS-SSDU 超过了 MC-GS。
- **AF24 的 FLAIR 标注：** 用户 2026-11-21 定为 24（即 24.00×），不用 25.51×。现有图注本来就标 24.00×，图不用改。
- **重建速度：** 两张图都不涉及重建耗时。

## 补充：GS-single 换成独立版（用户 2026-11-21 要求）

用户要求做一个独立的 GS-single，并把结果同步到 AF12 记录图上。运行脚本和结果表在 `autoresearch/t1flair_af_indep_single_20261121/`。

- **独立版的做法：** 每个对比度单独用单对比训练器（`SingleContrastTrainer`）训练一个模型，自己的几何，不加载另一个对比度，跨对比项全部为 0。
  其余沿用该加速倍数的登记配方（AF12 为 P14，其余为 p3），小波权重取该对比度自己的值（T1 0.12、FLAIR 0.10），高斯数同为 360 万，种子 42。
- **代码：** 服务器工作树 `mcgs_sg2x2_wt`（54f8a2a）的逐文件核对副本。AF12 的联合模型在同一份代码里重放，得 37.015 / 36.359，与登记值相差不到 0.001 dB。
  AF16 的独立版是 2026-11-10 框架消融里已有的 `fw_t1flair_nojoint_*`。
- **新图：** `figures/af{12,16,20,24}_record_indep_single.{png,pdf}`，格式、层面、其余十列都不变，只有 GS-single 一列换成独立版。
  AF12 的 PNG sha256 为 `b68fc90e…`。服务器副本在 `codex_artifacts/mcgs_t1flair_af_indep_single_20261121/figures/`。原来的四张图没有改动。

头部指标（训练器的评分器，PSNR 单位 dB）：

| AF | 对比度 | MC-GS | GS-single 登记版 | GS-single 独立版 | 独立版 − 登记版 | MC-GS − 独立版（PSNR / SSIM） |
|---|---|---|---|---|---|---|
| 12 | T1 | 37.015 | 36.865 | 36.927 | +0.062 | +0.088 / +0.0009 |
| 12 | FLAIR | 36.360 | 36.324 | 36.319 | −0.005 | +0.041 / +0.0007 |
| 16 | T1 | 35.706 | 35.558 | 35.615 | +0.057 | +0.091 / +0.0013 |
| 16 | FLAIR | 34.928 | 34.886 | 34.883 | −0.003 | +0.045 / +0.0013 |
| 20 | T1 | 34.832 | 34.667 | 34.733 | +0.066 | +0.099 / +0.0016 |
| 20 | FLAIR | 34.179 | 34.127 | 34.125 | −0.001 | +0.053 / +0.0014 |
| 24 | T1 | 33.767 | 33.588 | 33.659 | +0.071 | +0.108 / +0.0021 |
| 24 | FLAIR | 33.182 | 33.110 | 33.107 | −0.003 | +0.075 / +0.0020 |

- **读法：** 独立版在 T1 上比登记版强约 0.06 至 0.07 dB，在 FLAIR 上基本相同。MC-GS 对独立版的头部 PSNR、SSIM、NMSE 在 8 格里全部领先，
  领先 T1 +0.09 至 +0.11 dB，FLAIR +0.04 至 +0.08 dB，随加速倍数增大。
- **三平面图：** 换成独立版后，四张图各 18 个层面数字仍是 MC-GS 全部第一。最小的领先在 AF12 矢状 76 的 FLAIR，PSNR 只高 0.011 dB。
- **限定：** 一个受试者、一个种子；差距没有量过种子间波动，0.01 至 0.05 dB 的格子不能当作确定的胜负。
  独立版没有单独调参（没有按规则 A 为单对比一侧另扫参数）。概览图 `af_overview` 还是用登记版画的，没有更新。
- **用户的决定（2026-11-21）：** 记录图仍用登记版（`af12_record` 和 `af_overview` 不变）。独立版的四张图和上表只作为补充核对保留，不替换记录图。

## 补充：放大框与误差画法的展示版（用户 2026-11-21 逐步确定）

记录图（登记版、交点处的框、jet [0, 0.1]）不变。下面是另出的一套展示版，四个净加速倍数各一张。
净加速倍数按用户的定义：矩阵总点数 ÷ k 空间实际采集的点数（含 ACS 区）。

- **画法：** 误差图用 inferno 色图、逐像素原始差值、范围 0–0.05；每个平面一个 48 体素的放大框（T1 与 FLAIR 共用）；红色箭头画在整幅层面图上。
- **框的选法：** `find_zoom_box.py`，取 MC-GS 框内平均误差比最强对手低得最多的位置（GS-single 用登记版）。
- **箭头的选法：** 除 ZF 和 MC-GS 外九个重建的误差中位数（7×7 局部平均）超出 MC-GS 最多的那一点。
- **框和箭头都是对照 GT 挑的，只用于展示。** 层面仍是 180 / 124 / 76，每格数字与记录图相同。

| 净加速 | 名义 AF | 横断框中心 | 冠状框中心 | 矢状框中心 | 图 |
|---|---|---|---|---|---|
| 11.71× | 12 | (75, 70) | (191, 104) | (178, 156) | `figures/af12_final_inferno_arrowmain_red.{png,pdf}` |
| 15.19× | 16 | (186, 90) | (181, 104) | (146, 179) | `figures/af16_final_inferno_arrowmain_red.{png,pdf}` |
| 18.56× | 20 | (181, 85) | (162, 33) | (198, 175) | `figures/af20_final_inferno_arrowmain_red.{png,pdf}` |
| 24.00× | 24 | (169, 99) | (175, 146) | (209, 170) | `figures/af24_final_inferno_arrowmain_red.{png,pdf}` |

- **服务器：** `codex_artifacts/mcgs_t1flair_af_zoomsel_20261121/final_inferno_arrowmain_red/net*_af*/`，每个子目录有 PNG、600 dpi PDF、预览、记录 JSON、
  画出的全部层面数据（`_data.npz`）和出图脚本副本。
- **读法：** 四张图 MC-GS 都是 18 项全部第一。误差图上 MC-GS 明显暗于非 GS 方法；与 GS-single 的差别（框内平均误差低 1–6%）在任何画法下都看不出来。
- **画法的比较：** `zoom_presentation_test.py` 和 `figures/zoom_presentation_af20.png`。中间试过的几版（jet 0–0.03 局部平均、hot、箭头在放大格内）的记录也在 `figures/`。

## 补充：文章用图（用户 2026-11-21 / 22 指定）

用户指定文章里放两张图：AF 16 作可行性验证，AF 20 作加速性能测试；统一用上面的 inferno 展示画法，箭头标在组织边界上。

**加速因子的写法（用户 2026-11-22）：** 记录里继续用名义值 AF 12 / 16 / 20 / 24，不再补跑别的倍数。文章用图上只写「acceleration factor」，
不出现「净加速」之类的字样，也不带采样点数那一行图注。

| 作用 | 加速因子 | 图 |
|---|---|---|
| 可行性验证 | 16 | `figures/article_af16_feasibility.{png,pdf}`（PNG sha256 `47a828ca…`） |
| 加速性能测试 | 20 | `figures/article_af20_acceleration.{png,pdf}`（PNG sha256 `335a3907…`） |

- **误差范围（用户 2026-11-22）：** 这两张图的误差色条改为 0–0.1（展示版是 0–0.05），色图仍是 inferno。
- **与展示版的差别：** 框、层面、每格数字都不变。标题写作用和加速因子；箭头选点限制在框内 GT 梯度最陡的五分之一像素上（`--arrow_mode edge`），所以落在组织边界。
- **命令：** 展示版的参数把 `--err_vmax` 改为 0.1，再加 `--arrow_mode edge --role "<作用>"`。
- **服务器：** `codex_artifacts/mcgs_t1flair_af_zoomsel_20261121/article_nature_edge_af_err0.1/{af16_feasibility,af20_acceleration}/`（PNG、600 dpi PDF、预览、记录 JSON、数据 npz、脚本副本）。
  同级的 `article_nature_edge/`、`article_nature_edge_nominal/`（标题带净加速字样）和 `article_nature_edge_af/`（误差范围 0–0.05）是旧版，已被取代。
- **结果：** 两张图 MC-GS 都是 18 项全部第一。箭头和框是对照 GT 挑的，只用于展示。
- **阶段最优（用户 2026-12-02 22:17 PST）：** "Yes, af = 16 is recorded as the phased optimal value for feasibility verification. af = 20 is recorded as the optimal value for the current stage for performance verification. The corresponding result image is saved as a PDF file at 600 dpi on the GPU server."
  AF16 图记为可行性验证的阶段最优，AF20 图记为性能验证的阶段最优；两张图都没有重画，就是上表的文件。
  服务器记录文件夹 `codex_artifacts/mcgs_t1flair_af_article_record_20261202/`（`af16_feasibility/`、`af20_acceleration/`，各含 600 dpi PDF、PNG、预览、数据 npz、记录 JSON、脚本副本；另有 `README.txt` 和 `SHA256SUMS`，13 个文件，81 MB）。
  PDF 里 218 个图像面板全部是 600 ppi（`pdfimages -list`），sha256 与上表和原文件夹一致（PDF：AF16 `cf51d414…`，AF20 `7353aa06…`）。
  统计结果另记：测试集的统计指标（5 次扫描）见 `autoresearch/t1flair_af_testset_20261121/STATUS.md` 第 5c 节。
- **第 2 版 = 现在的记录（用户 2026-12-02 当晚逐步要求，23:12 "approve, save the 600 dpi PDF to the server"）：** 两张图只改展示，
  框、层面、重建和每格数字都与第 1 版相同（对照第 1 版的记录 JSON 核过），MC-GS 仍是 18 项全部第一。
  1. 图顶只留粗体标题行，下面的小字说明不再画进图里，另存为 `*_caption.txt`（`--no_caption`）。
  2. 误差色条改为 0–0.09，刻度 0、0.03、0.06、0.09（`--err_vmax 0.09`；刻度按"4、3、5、2 等分中第一个步长不超过三位小数的"选取，0.1 仍是 0.025 一格）。
  3. 箭头按"不同掩膜"图 2026-11-26 的规则：只画在放大的加权图像框里，每一格指向它自己误差框里误差最大处（7×7 局部平均；GT 格指十个重建误差中位数最大处），
     离头部轮廓至少 28 个体素、离框边至少 8 个像素（`--arrow_mode own --arrow_inner 28 --arrow_margin 8 --arrow_on zoom`，选点代码移植自
     `diffmask_af16_masks_20261111/fig_masks_record_format.py`）。在箭头所指处 MC-GS 与 GS-single 的局部误差相差不超过 0.001。
  - **命令：** `fig_t1flair_af_record_format.py --af 16 --box_centres 186 90 181 104 146 179 --err_vmax 0.09 --err_cmap inferno --arrow --arrow_on zoom --arrow_color "#FF1A1A" --arrow_mode own --arrow_inner 28 --arrow_margin 8 --role "Feasibility verification" --pdf --no_caption`；
    AF20 用 `--af 20 --box_centres 181 85 162 33 198 175 --role "Acceleration performance test"`，其余相同。CPU 作业 …ca98c884（AF16）、…98a3d6c8（AF20）。
  - **在论文中的位置（用户 2026-12-02）：** "Performance testing, feasibility verification and tests for different acceleration factors (classified as generalization tests)."
    三部分各自独立：可行性验证 = AF16 图，性能测试 = AF20 图，不同加速倍数的测试 = 泛化测试，用测试集的统计图（`autoresearch/t1flair_af_testset_20261121/STATUS.md` 第 5c 节）。
  - **服务器：** 同一记录文件夹下的 `v2_nocap_err0.09_arrow_own/{af16_feasibility,af20_acceleration}/`（600 dpi PDF、200 dpi PNG、预览、记录 JSON、图注文字、脚本副本）；
    PDF sha256：AF16 `4de6ba99…`，AF20 `18c3b07e…`，各 218 个图像面板全部 600 ppi。第 1 版留在文件夹顶层的两个子文件夹里；`README.txt` 和 `SHA256SUMS`（25 个文件）已更新。
- **没有采用的一步：** 曾为「净 20×」新抽了一张 2253 点的掩膜（`autoresearch/t1flair_net20_20261121/`，服务器课题 `T1FLAIR_AF20net_v3_jiangyizhou`），
  用户看过后决定不补跑，没有在它上面做任何重建。

### 文章版概览图（用户 2026-11-22 同意）

- **图：** `figures/af_overview_article.{png,pdf}`（PNG sha256 `7d05d529…`），`fig_af_overview.py --article`。
- **与记录图 `af_overview` 的差别：** 只有两处文字。标题去掉受试者姓名；热图下方的说明去掉「AF = 平面点数 ÷ 采样点数（11.71 / 15.19 / 18.56 / 24.00×）」一句。
  所有数字、热图和小提琴图都不变；副标题里的限定（单受试者、种子 42、GS-single 为登记版、ZS-SSDU 5 块）保留。
- **服务器：** `codex_artifacts/mcgs_t1flair_af_record_fig_20261120/article/`。记录图 `af_overview` 没有改动。

### Nature 版式的概览图（用户 2026-11-22：此后所有图都用 Nature 版式）

- **图：** `figures/af_overview_nature.{png,pdf}`（PNG 600 dpi，sha256 `671023ab…`；2026-11-22 按用户要求改为紧凑排版，183 × 156 mm，面板之间不留空白），图例文字在 `figures/af_overview_nature_legend.txt`；`fig_af_overview.py --nature`。
- **版式：** 宽 183 mm（双栏）；无衬线字体 5–7 pt；面板字母为小写粗体 a、b、c；白底，无网格线，坐标轴线 0.5 pt；
  图内不放标题和说明（都移到图例文字里）；配色用 NPG 色板（红 `#E64B35`、蓝 `#3C5488`），热图为白到蓝的单色渐变；只写 acceleration factor。
- **数字：** 与 `af_overview` 完全相同，MC-GS 24 列全部第一。记录图 `af_overview` 和 `af_overview_article` 没有改动。
- **服务器：** `codex_artifacts/mcgs_t1flair_af_record_fig_20261120/nature_compact/`（同级的 `nature/` 是排版较松的第一版）。

### 用 nature-figure 技能重画的概览图（用户 2026-11-22）

- **图：** `figures/af_overview_nfig/af_overview_nfig.{png,pdf,svg,tiff}`（PNG sha256 `fa2ee4d4…`），`fig_af_overview.py --nfig`；图例文字 `af_overview_nfig_legend.txt`。
- **图的论点（技能要求先写）：** 在 AF 12–24 的每一档、两个对比度上，MC-GS 的误差是 11 种方法里最低的（面板 a、b），而且这一优势在逐层面的配对差值上成立（面板 c）。类型为定量网格图。
- **相对 `af_overview_nature` 的改动：**
  - 热图只在 GS-single 和 MC-GS 两行印数值（论点所依赖的两行），其余行只留颜色，每块下面加色标；全部数值在源数据 CSV 里。
  - NMSE 改用百分数显示（原值 × 100），避免四位小数挤在一格里。
  - MC-GS 最优的四格用一个外框围住，不再每格一个框。
  - 小提琴图上方的 48 个百分数去掉，改在图例文字里写范围（85–100%），逐项数值在源数据里。
  - 配色换成该技能的色板（蓝 `#0F4D92`、红 `#B64342`），最小字号 5.5 pt。
- **技能要求的检查：** 源码预检 19 项通过、2 项提示、0 项失败；渲染时面板对齐检查通过（容差 1.5 pt）；PDF 最小字号 5.5 pt（下限 5 pt）；碰撞检查 0 项失败、8 项提示。
  8 项提示都是「数值文字跨过相邻色块的边」，即数值印在色块里，属有意为之。预检的 2 项提示：脚本里的 `log(` 是打印函数不是对数；「没有误差条」指热图，热图是单次运行的整卷指标，没有可画的离散度。
- **源数据：** `af_overview_nfig_source_ab.csv`（热图全部数值）、`_source_c_summary.csv`（每个小提琴的中位数、四分位、胜出比例、P 值）、`_source_c_slices.csv`（逐层面差值）。
- **数字：** 与 `af_overview` 完全相同，MC-GS 24 列全部第一。此前各版都没有改动。
- **服务器：** `codex_artifacts/mcgs_t1flair_af_record_fig_20261120/nature_figure_skill/`。对齐检查脚本的副本在 `nature_qa/`。

### 概览图（nature-figure 技能版）改为每格印数（用户 2026-11-22："Each table is printed."）

- `figures/af_overview_nfig/af_overview_nfig.*` 已替换为每格都印数值的版本（PNG sha256 `44726152…`），这是 `--nfig` 的默认；色块下的色标随之去掉。
- 只印 GS-single / MC-GS 两行的上一版仍可用 `--nfig --key_rows_only` 重画（文件名后缀 `_nfig_keyrows`），服务器上保留在 `nature_figure_skill/`。
- 这一点偏离该技能"不在每格印数"的规定，按用户要求执行。其余不变：NMSE 用百分数、MC-GS 整行一个外框、小提琴图上方不印百分数、技能色板。
- 检查：面板对齐通过；PDF 最小字号 5.5 pt；碰撞检查 0 项失败、45 项提示（全部是数值印在色块内）。数字不变，MC-GS 24 列全部第一。
- 服务器：`codex_artifacts/mcgs_t1flair_af_record_fig_20261120/nature_figure_skill_allvalues/`。
