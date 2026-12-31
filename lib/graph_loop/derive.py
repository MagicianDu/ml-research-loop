"""表里没有现成的结果列时，从别的列算出一列。

例如想提前安排检修：表里只有“当天是否故障”，或只有坏过的设备才有“剩余天数”。
算成“未来 30 天会不会坏”以后，还没坏过的设备也能拿来学。算法只有三种，由大模型选、用户确认，不执行任何代码。
"""

from __future__ import annotations

import numpy as np

from .table import TableError, as_time, numeric

WAYS = {"within": "往后 {n} {step}里，“{column}”会不会出现“{value}”", "atmost": "“{column}”是不是不超过 {n}", "sum": "往后 {n} {step}“{column}”的合计"}


def clean(plan, frame):
    """只收合规矩的算法，否则返回空的。"""
    if not isinstance(plan, dict) or plan.get("how") not in WAYS or plan.get("column") not in frame.columns:
        return None
    name, n = str(plan.get("name") or "").strip()[:20], plan.get("periods")
    if not name or name in frame.columns or type(n) not in (int, float) or not 1 <= n <= 400:
        return None
    column = frame[plan["column"]]
    if plan["how"] in ("atmost", "sum") and not numeric(column):
        return None
    if plan["how"] == "within" and str(plan.get("value")) not in set(column.dropna().astype(str)):
        return None
    return {"how": plan["how"], "column": plan["column"], "periods": int(n), "name": name, "value": str(plan.get("value")) if plan["how"] == "within" else None}


def explain(plan, step="天"):
    step = {"月": "个月", "小时": "个小时"}.get(step or "月", step)  # 间隔认不出来时，表是按月记的
    return WAYS[plan["how"]].format(step=step, n=plan["periods"], column=plan["column"], value=plan["value"])


def add(frame, plan, time, keys, seconds):
    """算出新的一列。往后的日子还没过完的，一律留空。seconds 是一期有多长。

    已经发生了的也留空：要是只填发生了的，最近这段就全是“会”，成绩会虚高，交付的办法也会学偏。
    """
    if not time:
        raise TableError("要算往后一段时间的结果，表里得有日期。")
    out, n = frame.copy(), plan["periods"]
    stamps = as_time(frame[time])
    t = np.round((stamps - stamps.min()).dt.total_seconds().to_numpy(float) / seconds)
    who = frame.groupby(list(keys), dropna=False, sort=False).ngroup().to_numpy() if keys else np.zeros(len(frame), int)
    made = np.full(len(frame), None, object) if plan["how"] != "sum" else np.full(len(frame), np.nan)
    column = frame[plan["column"]]
    hit = (column.astype(str) == plan["value"]).to_numpy() if plan["how"] == "within" else None
    value = column.to_numpy(float) if plan["how"] != "within" else None
    ripe = t + n <= np.nanmax(t)  # 按整张表算：设备坏了就不再有记录的，它坏之前那段照样算数
    if plan["how"] == "atmost" and np.isfinite(value).all():
        ripe[:] = True  # 每一行都有数，没有“还不知道”的
    for g in np.unique(who):
        rows = np.flatnonzero((who == g) & np.isfinite(t))
        rows = rows[np.argsort(t[rows], kind="stable")]
        if not len(rows):
            continue
        at, last = t[rows], t[rows].max()
        if plan["how"] == "within":
            events = np.unique(at[hit[rows]])
            after = np.searchsorted(events, at, side="right")
            gap = np.where(after < len(events), events[np.minimum(after, len(events) - 1)] - at, np.inf) if len(events) else np.full(len(at), np.inf)
            made[rows] = np.select([~ripe[rows], gap <= n, at + n <= last], np.array([None, "会", "不会"], object), None)
        elif plan["how"] == "atmost":
            made[rows] = np.select([~ripe[rows], value[rows] <= n, (value[rows] > n) | ~np.isfinite(value[rows]) & (at + n <= last)], np.array([None, "会", "不会"], object), None)
        else:
            total = np.concatenate([[0.0], np.cumsum(np.nan_to_num(value[rows]))])
            left, right = np.searchsorted(at, at, side="right"), np.searchsorted(at, at + n, side="right")
            full = (at + n <= last) & (right - left >= 0.8 * n)
            made[rows] = np.where(full, total[right] - total[left], np.nan)
    out[plan["name"]] = made
    return out
