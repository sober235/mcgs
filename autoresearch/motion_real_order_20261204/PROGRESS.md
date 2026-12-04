# 过程记录（真实顺序检验）

时间一律是本机时钟（PST）。服务器根目录 `codex_artifacts/mcgs_motion_real_order_20261204`。

## 2026-12-04

- 00:09 真实顺序读出并提交（5202238，见 README）。
- 用户选「先补检测（推荐）」；00:26 写定 PLAN.md（653f10e）。代码：`rorder.py`（顺序 `rl`）、`r2common.py` / `r3common.py`
  （把第二、三版的工具指到本根目录，两版文件不改）、`r2.py` / `r3.py`（调用入口），测试 8 项在 amax 上通过。
- 顺序表改存 `t2_order_hyw.csv.gz`：gpu.py 的代码快照按扩展名跳过 `.npz`。内容与原表逐项相同，`order_summary.json` 不变。
- 排队工具（第一版 `tools/queue.py`，所有运动研究共用）加了：`--project-cap`（启动前在 amax 上数 mcgs 项目已占的卡，
  加上本机各队列已认领的卡，在认领文件锁内判断）、`--share-need-mb`（没有空卡时，与只跑 mcgs 作业、空余显存足够的卡共用，
  两次检查相隔 ≥ 70 秒；有空卡时先用空卡）。`.claude/gpu/avoid.json` 原来列着全部 8 张卡（旧约定），清空。
- 00:26–00:33 数据（CPU）：rl/C0、rl/Ta、rl/Tc（第二版 msim）、rl/Nc（第三版 nsim）。112 条回波链，参考链第 55 条；
  受影响的链 Ta 5、Tc 45、Nc 45（交错顺序时 Ta 6、Tc 44、Nc 44）。
- 00:34 配准（`reg --check-truth`，C0 Ta Tc；`nreg`，C0 Nc）和原始数据两次重复的一致性探针（`pairs_probe.py --inject`）开始，CPU。
- 卡：00:35 项目已占 4 张（0–2 膝关节 multi-part，3 消融 Ablation），4–7 号与 0 号卡上有其他用户的进程。按规则不能占新卡，
  只能与只跑 mcgs 作业、显存够的卡共用（此刻 1、2 号符合 55 GB 空余的门槛）；共用后通知该会话。
