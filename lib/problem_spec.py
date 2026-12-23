"""可审核的问题定义、可行性和训练门槛，不隐式修改业务目标。"""

from __future__ import annotations

from .version_store import require


def assess(problem, data, *, paused, exposed, field=False):
    """产生审查记录。通过数据门槛本身不签发训练票据。"""
    core = (
        "object",
        "event",
        "as_of",
        "unit",
        "inputs",
        "output",
        "metric",
        "scope",
        "mechanisms",
        "counterexamples",
        "censoring",
        "baseline",
        "constraints",
        "expression",
    )
    required = list(core)
    if field:
        required.extend(
            ["actor", "actions", "lead_time", "costs", "minimum_gain", "owner_approval"]
        )
    if problem.get("output") == "risk":
        required.append("horizon")
    missing = [k for k in required if problem.get(k) in (None, "", [], {}, False)]
    issues = list(data.get("gaps", []))
    if problem.get("event") != data.get("event"):
        issues.append("目标事件与可测事件不一致")
    if problem.get("output") == "risk" and (
        type(problem.get("horizon")) is not int
        or problem["horizon"] <= 0
        or problem.get("horizon") != data.get("horizon")
        or not data.get("support")
        or min(data["support"].get("positive", 0), data["support"].get("negative", 0)) < 2
    ):
        issues.append("预测时域或类别证据不完整")
    if field and problem.get("owner_approval") is not True:
        issues.append("现场用途未经确认")
    if not data.get("validated"):
        issues.append("数据契约未通过")
    if data.get("units", 0) < 2:
        issues.append("独立来源不足")
    if exposed:
        issues.append("数据已揭晓，不能作为新终评")
    if missing:
        decision = "目标待确认"
    elif data.get("gaps") or not data.get("validated") or data.get("units", 0) < 2:
        decision = "需补充信息"
    elif issues:
        decision = "只可诊断"
    else:
        decision = "允许研究"
    return {
        "scope": decision,
        "unresolved": missing,
        "gaps": issues,
        "action": "保持用户暂停" if paused else decision,
        "train_eligible": not paused and decision == "允许研究",
        "field_eligible": bool(field and not paused and not missing and not issues),
    }


def preflight_inputs(columns, at, *, allowed):
    """键为输入名称，值为事件时点、到达时点。未知字段与未来数据一律拒绝。"""
    require(columns and set(columns) <= set(allowed), "超出已登记观测边界")
    for name, (happened, arrived) in columns.items():
        require(happened <= arrived <= at, f"时点穿越 {name}")
