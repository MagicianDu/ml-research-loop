"""跨期冠军裁决。筛选、预审、确认依次进行，裁决失败时保留前任。"""

import numpy as np

from .version_store import require


def rank_temporal(view, prev, lo):
    # 只接收提名期六个时间块的误差和各对象误差。
    cur = view[prev]
    loss = np.array([r["periods"] for r in view[lo:]])
    gain = 1 - loss / np.asarray(cur["periods"])
    territory = 1 - np.array([r["by"] for r in view[lo:]]) / np.asarray(cur["by"])
    wins = (gain > 0).sum(1)
    score = (
        0.45 * gain.mean(1)
        + 0.2 * np.median(gain, 1)
        + 0.2 * gain[:, -2:].mean(1)
        + 0.1 * np.sort(gain, 1)[:, :2].mean(1)
        + 0.05 * territory.min(1)
    )
    better = np.array([r["a"] < cur["a"] and r["effect"] > 0 for r in view[lo:]])
    valid = better & (wins >= 4)
    candidates = valid if valid.any() else better if better.any() else np.ones(len(gain), bool)
    return int(lo + np.argmax(np.where(candidates, score, -np.inf))), score.tolist()


def nomination_view(rows):
    return [{k: r[k] for k in ("periods", "by", "a", "effect")} for r in rows]


def shortlist(view, prev, lo, rule):
    # 仅 A 窗。第一个名额与单人策略一致，后两人按增补覆盖选取。
    first, score = rank_temporal(view, prev, lo)
    base = view[prev]
    period = 1 - np.array([r["periods"] for r in view[lo:]]) / base["periods"]
    area = 1 - np.array([r["by"] for r in view[lo:]]) / base["by"]
    profile = np.clip(np.column_stack((period, area)), 0, 0.03)
    selected = [first]
    if rule == "qualified":
        available = [
            j
            for j in range(lo, len(view))
            if j != first
            and score[j - lo] > 0
            and view[j]["effect"]
            and view[j]["a"] < base["a"]
            and (period[j - lo] > 0).sum() >= 4
        ]
    else:
        # 首名照旧。补位按独立预测去重，先保留局部能弥补首名不足的候选。
        available = []
        for j in range(lo, len(view)):
            if (
                j != first
                and view[j]["effect"]
                and np.any(profile[j - lo] > 0)
                and view[j]["prediction"] != view[first]["prediction"]
                and all(view[j]["prediction"] != view[k]["prediction"] for k in available)
            ):
                available.append(j)
    if rule == "one":
        return selected, score
    if rule == "rank3":
        return selected + sorted(available, key=lambda j: -score[j - lo])[:2], score
    while available and len(selected) < 3:
        mask = np.maximum.reduce(profile[np.array(selected) - lo], axis=0)
        gain = np.maximum(profile - mask, 0).mean(1)
        best = max(available, key=lambda j: (0.45 * score[j - lo] + 0.55 * gain[j - lo], -j))
        selected.append(best)
        available.remove(best)
    return selected, score


def screen(candidates, score, lo, reference, earlier, rule):
    # 只读锁定名单中的批准窗前两个季度。后两个季度不进入排序。
    qualified = []
    for j in candidates:
        g = 1 - np.asarray(earlier[j]) / reference
        u = 0.50 * score[j - lo] + 0.30 * g.mean() + 0.20 * g.min()
        if rule != "qualified":
            # 首窗允许轻微回撤，不能以首窗未胜否定后来持续改进的可能。
            u = 0.25 * score[j - lo] + 0.5 * g.mean() + 0.25 * g.min()
        if (
            g.mean() > 0
            and u > 0
            and (score[j - lo] > 0 if rule == "qualified" else score[j - lo] >= -0.01)
        ):
            qualified.append((u, -j))
    return -max(qualified)[1] if qualified else None


def portfolio(rows, prev, init, lo, cfg, rule="diverse"):
    """规则可选互补补位、直接前三、单选和严格准入。只传入本代末尾之前的开发记录。"""
    require(rule in {"diverse", "rank3", "one", "qualified"}, "未知裁决规则")
    require(
        0 <= prev < lo < len(rows) and 0 <= init < lo and 0 <= cfg["risk"] < 1, "索引或容忍度越界"
    )
    view = nomination_view(rows)
    base = rows[prev]
    require(
        len(base["by"]) > 0
        and len(base["periods"]) == 6
        and np.all(np.asarray(base["by"]) > 0)
        and np.all(np.asarray(base["periods"]) > 0),
        "前任提名误差必须为正",
    )
    for item in [view[prev], *view[lo:]]:
        require(
            len(item["periods"]) == 6
            and len(item["by"]) == len(base["by"])
            and np.isfinite([item["a"], *item["periods"], *item["by"]]).all(),
            "提名数据缺失或不完整",
        )
    for v, r in zip(view, rows, strict=True):
        v["prediction"] = r["prediction"]
    short, post = shortlist(view, prev, lo, rule)
    old = rows[prev]
    earlier = {j: rows[j]["audit_blocks"][:2] for j in short}
    reference = old["audit_blocks"][:2]
    require(
        np.shape(reference) == (2,)
        and np.isfinite(reference).all()
        and np.all(np.asarray(reference) > 0)
        and all(np.shape(v) == (2,) and np.isfinite(v).all() for v in earlier.values()),
        "预审数据不完整",
    )
    chosen = screen(
        short,
        post,
        lo,
        reference,
        earlier,
        rule,
    )
    # 无人成为决赛者时用第一名记录提名，但不允许替换。复核失败不再换人。
    j = short[0] if chosen is None else chosen
    r = rows[j]
    a = 1 - np.array(r["periods"]) / old["periods"]
    if chosen is not None:
        require(
            all(
                len(x["audit_blocks"]) == 4 and np.isfinite(x["audit_blocks"]).all()
                for x in (r, old)
            )
            and np.all(np.asarray(old["audit_blocks"]) > 0)
            and np.isfinite([r["b"], old["b"]]).all()
            and all(
                len(x["risk"]) == len(base["by"]) and np.isfinite(x["risk"]).all()
                for x in (r, rows[init])
            ),
            "确认数据不完整",
        )
        b = 1 - np.array(r["audit_blocks"]) / old["audit_blocks"]
    reason = "替换"
    if chosen is None:
        reason = "预审未过"
    elif (
        r["effect"] == 0
        or (rule == "qualified" and (r["a"] >= old["a"] or (a > 0).sum() < 4))
        or (rule != "qualified" and r["a"] > 1.01 * old["a"])
    ):
        reason = "提名窗不稳"
    elif b[2:].mean() <= 0.0005:
        reason = "独立确认未过"
    elif r["b"] >= old["b"] or np.median(b) <= 0 or (b > 0).sum() < 2:
        reason = "季度不稳"
    elif any(x > y * (1 + cfg["risk"]) for x, y in zip(r["risk"], rows[init]["risk"], strict=True)):
        reason = "对象受损"
    return {
        "previous": prev,
        "nominee": j,
        "short": short,
        "screened": chosen,
        "post": post,
        "reason": reason,
        "inc": j if reason == "替换" else prev,
    }
