"""依据观察选择可证伪的解释。无审计输入的策略侧不读取隐藏胜负。"""

import math
from statistics import mean

from .version_store import require

TESTS = {
    "F1": (
        "外层",
        "固定预测，向使用者核对行动窗口及错判代价",
        "重立问题分支",
        "检查评价实现",
    ),
    "F2": (
        "外层",
        "相同片段在声明范围内开关，另测越界窗口",
        "收窄机理主张",
        "检查其他片段",
    ),
    "F3": (
        "中层",
        "同设备同时窗增测，匹配原始观测强参照",
        "评估增测成本",
        "保留现有观测",
    ),
    "F4": ("中层", "锁算法换表征并检查独立设备", "重建表征", "检查算法与交互"),
    "F5": (
        "内层",
        "固定表征和预算，对换算法并复核训练稳定性",
        "切换算法",
        "复核信息边界",
    ),
    "F6": (
        "验证",
        "同池同名额拆分提名、批准与真实收益",
        "冻结替换并复核选拔",
        "复查候选稀疏性",
    ),
    "F7": ("补证", "补齐缺失类别和未见独立实体后复核", "重做独立验证", "保持结论待证"),
}


def factorial(matrix, delta):
    """四列为同一对象损失 L00、L01、L10、L11。敏感性范围仅用于描述。"""
    require(delta > 0 and len(matrix) >= 2, "独立对象或判别阈值不足")
    values = []
    for row in matrix.values():
        require(len(row) == 4 and all(math.isfinite(x) and x >= 0 for x in row), "无效损失")
        a, b, c, d = row
        values.append((a - c, b - d, a - b, c - d, a - d, b + c - a - d))
    out = {}
    for name, column in zip(("D_A0", "D_A1", "A_D0", "A_D1", "joint", "interaction"), zip(*values)):
        mu = mean(column)
        dropped = [(sum(column) - x) / (len(column) - 1) for x in column]
        out[name] = {
            "mean": mu,
            "low": min(dropped),
            "high": max(dropped),
            "wins": sum(x >= delta for x in column),
        }
    out["delta"] = delta
    return out


def diagnose(obs, *, audit=False):
    """只形成候选原因和后续判别方法，不签发执行或模型替换命令。"""
    require(obs.get("source"), "缺少来源")
    if obs.get("visibility") == "audit" and not audit:
        raise PermissionError("审计证据不得作为在线输入")
    if obs.get("invalid"):
        return {
            "status": "隔离无效运行",
            "causes": [],
            "issues": obs["invalid"],
            "next": "修复后重验",
            "source": obs["source"],
        }
    causes = []

    def add(code, why, grade="待区分"):
        layer, test, positive, negative = TESTS[code]
        causes.append(
            {
                "code": code,
                "level": grade,
                "evidence": why,
                "layer": layer,
                "test": test,
                "if_supported": positive,
                "if_refuted": negative,
            }
        )

    if obs.get("ranking_flip") or obs.get("event_mismatch"):
        add("F1", "口径排序反转或事件定义未对齐，业务优劣未定")
    if obs.get("outside"):
        add("F2", "实际触发超出声明范围，尚不能定为伤害来源")
    elif obs.get("triggered", 0) and obs.get("ablation_harm", 0) > 0:
        add("F2", "单因素开关出现反向效应", "局部支持")
    if (
        obs.get("new_signal_paired")
        and obs.get("strong_raw_control")
        and obs.get("gain_lower", 0) > 0
    ):
        add("F3", "增测相对既有强参照有配对净增益", "局部支持")
    grid = obs.get("factorial")
    interaction = False
    if grid:
        d = grid["delta"]
        representation = min(grid["D_A0"]["low"], grid["D_A1"]["low"]) >= d
        algorithm = min(grid["A_D0"]["low"], grid["A_D1"]["low"]) >= d
        if representation:
            add("F4", "两种算法下更换表征收益均通过删一敏感性检查", "局部支持")
        if algorithm:
            add("F5", "两种表征下更换算法收益均通过删一敏感性检查", "局部支持")
        interaction = (
            not representation
            and not algorithm
            and grid["joint"]["low"] >= d
            and grid["interaction"]["low"] >= d
            and max(grid["D_A0"]["high"], grid["A_D0"]["high"]) < d
        )
        if interaction:
            add("F4", "仅组合有效，无法单独归功于表征")
            add("F5", "仅组合有效，无法单独归功于算法")
    if obs.get("reduced_failures", 0) > 0:
        add("F5", "对照中数值失败减少，只支持训练稳定性差异", "局部支持")
    if (
        obs.get("missed", 0) > 0
        or obs.get("wrong", 0) > 0
        or obs.get("recall_drop", 0) > 0
        or obs.get("selection_regret", 0) > 0
    ):
        add("F6", "存在漏选、误删、误替换或筛选召回损失，因果关系待核")
    if obs.get("support_gaps") or obs.get("exposed") or obs.get("insufficient"):
        add("F7", "独立样本、类别覆盖或真实标签不足", "局部支持")
    status = "交互待区分" if interaction else ("候选归因" if causes else "无法判断")
    if obs.get("triggered") == 0 and not causes:
        status = "未触发"
    return {
        "source": obs["source"],
        "status": status,
        "causes": causes,
        "next": "仅人工复核" if audit else "提交研究决策",
        "alternative": "随机波动或单一设备主导，须按独立来源复核",
    }
