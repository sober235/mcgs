#!/usr/bin/env python3
"""The Markdown tables of RESULTS.md, printed from summary.json (the committed copy of the server's
eval/summary.json). No number in those tables is typed by hand. Standard library only: runs on this Mac.

    ntables.py [summary.json] > tables.md
"""
import json
import pathlib
import sys

M = pathlib.Path(__file__).resolve().parent
ARMS = ("B0", "B2", "Ow", "B123", "N4", "On")
CONDS = ("C0", "Na", "Nc", "Ncs", "NcL")
NAME = {"B0": "B0 未改动的 MC-GS", "B2": "B2 回波链权重", "Ow": "Ow 真值权重", "B123": "B123 权重 + 刚体状态位姿",
        "N4": "N4 权重 + 状态 + 形变场（本轮）", "On": "On 真值状态、权重和形变场"}


def f(x, n=3, sign=False):
    return "—" if x is None else (f"{x:+.{n}f}" if sign else f"{x:.{n}f}")


def ok(p):
    return "未判" if p is None else ("通过" if p else "**不通过**")


def line(out, crit, where, what, it, n=3, sign=False):
    if it is None:
        return
    out.append(f"| {crit} | {where} | {what} | {f(it['value'], n, sign)} | {it['sense']} {it['threshold']} | {ok(it['pass'])} |")


def rows_of(S):
    return {(r["cond"], r["arm"]): r for r in S["table"]}


def criteria_table(S):
    c = S["criteria"]
    out = ["| 判据 | 条件 / 组 | 项目 | 数值 | 阈值 | 结论 |", "|---|---|---|---|---|---|"]
    line(out, "N1", "C0 / N4", "T1 相对无运动参照的差，dB", c["N1"]["dT1"], sign=True)
    line(out, "N1", "C0 / N4", "T2 相对无运动参照的差，dB", c["N1"]["dT2"], sign=True)
    line(out, "N1", "C0 / N4", "状态数", c["N1"]["n_states"], 0)
    for cond in ("Na", "Nc"):
        it = c["N2"][cond]
        if it.get("judged") is False:
            out.append(f"| N2 | {cond} / N4 | B0 的损失 {f(it['loss'])} dB，低于 {S['thresholds']['min_loss_db']} dB | — | — | 不判 |")
        else:
            line(out, "N2", f"{cond} / N4", f"收回的 T2 损失比例（B0 的损失 {f(it.get('loss'))} dB）", it, sign=True)
    line(out, "N3", "Nc / N4", "状态形变场的脑内平均误差，mm", c["N3"]["field_mm"])
    it = c["N3"]["field_rel"]
    line(out, "N3", "Nc / N4", f"上一项与真值脑内平均位移（{f(it.get('truth_mean_mm'))} mm）之比", it)
    line(out, "N4", "NcL / N4", "病灶对比度恢复与 B0 之差（最差的一个）", c["N4"]["recovery_vs_B0"], sign=True)
    for cond in ("Na", "Nc", "Ncs", "NcL"):
        line(out, "N5", f"{cond} / N4", "T1 相对同条件 B0 的差，dB", c["N5"][cond], sign=True)
    out += ["", "| 判据 | 总结论 |", "|---|---|"]
    for k, name in (("N1", "N1 无运动不变差"), ("N2", "N2 收回"), ("N3", "N3 形变场"), ("N4", "N4 病灶"), ("N5", "N5 T1W")):
        out.append(f"| {name} | {ok(c[k]['pass'])} |")
    return "\n".join(out)


def image_table(S):
    t, rec = rows_of(S), S["recovered"]
    out = ["| 条件 | 组 | T1 PSNR | T2 PSNR（评估用） | T2 PSNR（插回全部采样线） | ΔT1（对 B0） | ΔT2（对 B0） | 收回比例 | "
           "收回比例（都插回全部采样线，只报告） |", "|---|---|---|---|---|---|---|---|---|"]
    for cond in CONDS:
        for arm in ARMS:
            r = t.get((cond, arm))
            if r is None:
                continue
            if not r["done"]:
                out.append(f"| {cond} | {NAME[arm]} | 未完成 | | | | | | |")
                continue
            x = (rec.get(cond) or {}).get(arm) or {}
            b = t.get((cond, "B0"))
            judged = arm != "B0" and x and x.get("value") is not None
            share = f(x["value"], sign=True) if judged else "—"
            same = f((r["T2_all"] - b["T2_all"]) / x["loss"], sign=True) if judged and b and b["done"] else "—"
            out.append(f"| {cond} | {NAME[arm]} | {f(r['T1'])} | {f(r['T2'])} | {f(r['T2_all'])} | {f(x.get('dT1'), sign=True)} | "
                       f"{f(x.get('dT2'), sign=True)} | {share} | {same} |")
    out += ["", "最后一列：该组与 B0 都用插回全部采样线的 T2 图像时的收回比例（同一口径，只报告，不参与判定）。",
            "", f"无运动参照（第二版交错顺序 C0 / B0）：T1 {f(S['no_motion']['T1'])}，T2 {f(S['no_motion']['T2'])} dB。",
            "", "| 条件 | 无运动参照的 T2 − B0 的 T2（损失），dB |", "|---|---|"]
    for cond in CONDS[1:]:
        b = (rec.get(cond) or {}).get("B0")
        if b:
            out.append(f"| {cond} | {f(b['loss'])} |")
    return "\n".join(out)


def weights_table(S):
    w, t = S["weights"], rows_of(S)
    out = ["| 条件 | 组 | 真值：有形变的回波链 | 真值：标为受污染（> 0.2 mm） | 被降权（权重 < 1） | 权重 < 0.5 | 放进另一个状态 | "
           "受污染链的检出率 | 干净链的误处理率 | 其中没有移动的干净链 | 状态数 | 状态边界（真值） |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cond in CONDS:
        for arm in ARMS:
            d = w.get(f"{cond}:{arm}")
            if d is None:
                continue
            r = t[(cond, arm)]
            st = "—" if "n_states" not in r else str(r["n_states"])
            bd = "—" if "n_states" not in r else f"{r['boundaries']}（{r['true_boundaries']}）"
            out.append(f"| {cond} | {arm} | {d['n_deformed']} | {d['n_contaminated']} | {d['n_down']} | {d['n_weight_below_half']} | "
                       f"{d['n_in_other_state']} | {f(d['recall'])} | {f(d['false_rate'])} | {f(d['false_rate_unmoved'])} | "
                       f"{st} | {bd} |")
    out += ["", "「处理」= 权重低于 0.5，或被放进参照状态以外的状态。「没有移动」= 真值的脑内平均位移不超过 0.05 mm（第二版的只报告项）。"]
    return "\n".join(out)


def field_table(S):
    out = ["| 条件 | 组 | 状态 | 回波链数 | 完整估计：平均 / 最大，mm | 只用刚体位姿：平均 / 最大，mm | 不校正（真值位移）：平均 / 最大，mm | "
           "估计的形变场在脑内的最大值，mm |", "|---|---|---|---|---|---|---|---|"]
    t = rows_of(S)
    pair = lambda v: "—" if v is None else f"{f(v[0])} / {f(v[1])}"
    for cond in CONDS:
        for arm in ARMS:
            r = t.get((cond, arm))
            for k, s in ((r or {}).get("states") or {}).items():
                out.append(f"| {cond} | {arm} | {k} | {s['n_trains']} | {pair(s.get('full'))} | {pair(s.get('rigid_only'))} | "
                           f"{pair(s.get('nothing'))} | {f(s.get('field_peak_mm'))} |")
    return "\n".join(out)


def lesion_table(S):
    les = S.get("lesions") or {}
    if not les.get("B0") or not les.get("N4"):
        return "（病灶条件没有跑完。）"
    alt = S.get("lesions_alt") or {}
    ref = lambda d, arm: {x["label"]: x for x in (d or {}).get(arm) or []}
    b0, n4 = ref(les, "B0"), ref(les, "N4")
    out = ["| 病灶 | 对比度 | 直径，mm | 增益 | 对比度恢复 B0 | 对比度恢复 N4 | 差（N4 − B0） | 质心偏移 B0 / N4，mm | "
           "另一对比度上的串扰 N4（容差） | 同口径的差：都插回全部 / 都用原始渲染 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(n4):
        a, b = b0.get(k) or {}, n4[k]
        d = None if a.get("contrast_recovery") is None or b.get("contrast_recovery") is None else \
            b["contrast_recovery"] - a["contrast_recovery"]
        same = []
        for key in ("all", "raw"):
            x, y = ref(alt.get(key), "B0").get(k) or {}, ref(alt.get(key), "N4").get(k) or {}
            same.append(None if x.get("contrast_recovery") is None or y.get("contrast_recovery") is None
                        else y["contrast_recovery"] - x["contrast_recovery"])
        ct = "—" if b.get("crosstalk") is None else f"{f(b['crosstalk'], sign=True)}（±{f(b.get('crosstalk_tol'))}）"
        out.append(f"| L{k} | {b['contrast']} | {f(b['diameter_mm'], 0)} | {f(b['gain'], 2)} | {f(a.get('contrast_recovery'))} | "
                   f"{f(b.get('contrast_recovery'))} | {f(d, sign=True)} | {f(a.get('centroid_shift_mm'), 2)} / "
                   f"{f(b.get('centroid_shift_mm'), 2)} | {ct} | {f(same[0], sign=True)} / {f(same[1], sign=True)} |")
    return "\n".join(out)


def main():
    path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else M / "summary.json"
    S = json.loads(path.read_text())
    missing = [f"{r['cond']}/{r['arm']}" for r in S["table"] if not r["done"]]
    print(f"<!-- {S['n_done']} of {S['n_rows']} runs; missing: {', '.join(missing) or 'none'} -->\n")
    for title, table in (("判据", criteria_table), ("图像指标", image_table), ("回波链权重与状态", weights_table),
                         ("状态的变换误差（脑内，相对真值）", field_table), ("病灶（NcL）", lesion_table)):
        print(f"#### {title}\n\n{table(S)}\n")


if __name__ == "__main__":
    main()
