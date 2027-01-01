"""分析数据：用业务人员看得懂的话说明表里有什么规律、缺什么。"""

from __future__ import annotations

import re

import numpy as np

from .table import as_time, finite


def segments(board):
    """决定时已知、可以用来分情况的列。"""
    out = []
    if board.t is not None and board.vocab["step"] in ("天", "小时"):
        out += ["星期几", "周末"]
    n = board.n
    for c in board.cats:
        if 2 <= len(board.vocab["columns"][c]) <= 30:
            out.append(c)
    for c in board.nums:
        col = board.value(c)
        col = col[np.isfinite(col)]
        if 2 <= len(np.unique(col)) <= 6 and len(col) > 0.5 * n:
            out.append(c)
    return out


def analyze(judge, original=None):
    """只看开发数据。返回结论列表和供选型用的数字。"""
    b, p = judge.dev, judge.problem
    y = b.y[np.isfinite(b.y)]
    facts, info = [], {"rows": int(b.n), "columns": len(b.nums) + len(b.cats), "kind": p.kind, "time": bool(p.time)}
    kept = f"另留 {judge.hidden} 条：一部分定稿时用来从几个候选里挑一个，其余的到最后验收才打开。" if judge.layers == 3 else f"另留 {int(judge.final_mask.sum())} 条只在最后验收时打开。"
    facts.append({"title": "数据量", "text": f"用来学习的有 {b.n} 条记录，{kept}"})
    if p.time:
        word = b.vocab["step"]
        info.update(step=word, periods=int(b.t.max() + 1), series=len(b.series_names))
        facts.append({"title": "时间", "text": f"从 {b.stamps.min():%Y-%m-%d} 到 {b.stamps.max():%Y-%m-%d}，每{word}一期，共 {info['series']} 条时间线。"})
        filled = len(np.unique(b.series * (info["periods"] + 1) + b.t)) / max(1, sum(
            int(b.t[b.series == s].max() - b.t[b.series == s].min() + 1) for s in range(info["series"])))
        info["filled"] = float(filled)
        if filled < 0.9:
            facts.append({"title": "有缺口", "text": f"大约 {1 - filled:.0%} 的日期没有记录。没有记录不当作 0。"})
        grid = b._main()
        if grid is not None:
            cell = grid["cell"]
            means = np.nanmean(cell, 1, keepdims=True)
            rel = cell / np.where(np.abs(means) > 1e-9, means, 1)
            for season, name in ((b.seasons[0], {"天": "一周", "小时": "一天", "周": "一年", "月": "一年"}[word]),) if b.seasons else ():
                span = rel.shape[1]
                if span >= 3 * season:
                    phase = np.arange(span) % season
                    inside = [rel[:, phase == k] for k in range(season)]
                    level = np.array([np.nanmean(v) if np.isfinite(v).any() else np.nan for v in inside])
                    total = np.nanvar(rel)
                    share = float(np.nanvar(level) / total) if total > 0 else 0.0
                    info["season"] = share
                    if share > 0.03:
                        facts.append({"title": "有周期", "text": f"每{name}有固定的高低起伏，高的时候约是低的 {np.nanmax(level) / max(np.nanmin(level), 1e-9):.1f} 倍。"})
            half = rel.shape[1] // 2
            if half >= 4:
                a, z = np.nanmean(rel[:, :half]), np.nanmean(rel[:, half:])
                info["drift"] = float(z / a - 1) if abs(a) > 1e-9 else 0.0
                if abs(info["drift"]) > 0.08:
                    facts.append({"title": "水平在变", "text": f"后半段比前半段平均{'高' if info['drift'] > 0 else '低'} {abs(info['drift']):.0%}，太久以前的记录参考价值较小。"})
    if p.kind in ("number", "stock"):
        info["zeros"] = float((y == 0).mean())
        spread = float(np.std(y))
        info["skew"] = float(((y - y.mean()) ** 3).mean() / spread**3) if spread > 0 else 0.0
        info["positive"] = bool(y.min() >= 0)
        facts.append({"title": f"“{p.target}”的大小", "text": f"一般在 {np.quantile(y, .1):.4g} 到 {np.quantile(y, .9):.4g} 之间，平均 {y.mean():.4g}。"})
        if info["zeros"] > 0.3:
            facts.append({"title": "经常是 0", "text": f"{info['zeros']:.0%} 的记录是 0，属于零星发生的情况，本来就不容易猜准。"})
        if info["skew"] > 2 and info["zeros"] <= 0.3:
            facts.append({"title": "少数特别大", "text": "少数记录远高于平时，会单独试能应付这种情况的办法。"})
    elif p.kind == "class":
        counts = np.bincount(y.astype(int), minlength=len(b.vocab["classes"]))
        info["rare"] = float(counts.min() / counts.sum())
        names = "，".join(f"{c} 占 {k / counts.sum():.0%}" for c, k in list(zip(b.vocab["classes"], counts))[:6])
        facts.append({"title": "各类的比例", "text": names + "。"})
    else:
        info["hit"] = float((y > 0).mean())
        facts.append({"title": "有价值的比例", "text": f"{info['hit']:.0%} 的记录有收获，其余是 0。"})
    empty = [(c, float((~np.isfinite(b.value(c))).mean())) for c in b.nums] + [
        (c, float((b.code(c) < 0).mean())) for c in b.cats]
    holes = [f"“{c}”缺 {v:.0%}" for c, v in empty if v > 0.05]
    if holes:
        facts.append({"title": "有空格", "text": "，".join(holes[:5]) + "。系统会把“缺了”本身也当作信息。"})
    mended, units = [], []
    for c, rule in b.vocab.get("unit", {}).items():
        side, cut, times = rule
        raw = finite(b.frame[c])
        many = int(((raw > cut) if side > 0 else (raw < cut) & (raw > 0)).sum())
        if many:
            mended.append(f"“{c}”有 {many} 个数像是差了 {max(times, 1 / times):.0f} 倍")
            units.append(c)
    for c, rule in ((b._tidy() or {}).get("unit", {}) if "tidy" in b.available() else {}).items():
        how = "像是把摄氏度写成了华氏度" if rule["kind"] == "heat" else f"和同一行的其他数对不上，像是差了 {10 ** abs(rule['step']):.0f} 倍"
        mended.append(f"“{c}”有几个数{how}")
        units.append(c)
    if mended:
        facts.append({"title": "单位像是写错了", "text": "；".join(mended[:4]) + "。计算时已经按改正后的数来用，原表没有动。如果本来就没写错，请按“改问题定义”，把那一列勾上。", "warn": True})
    # 三层时只看练习的部分：没公开的行里日期写乱了，不能在这里说出来
    frame = b.frame if judge.layers == 3 else original if original is not None else judge._all
    for c in frame.columns:
        if judge.layers == 3 and frame[c].isna().all():  # 最近才开始填的，练习里还没有，不是格式乱
            continue
        if re.search(r"日期|时间|date", str(c), re.I) and c != p.time and as_time(frame[c]) is None:
            facts.append({"title": "日期没认出来", "text": f"“{c}”像是日期，但格式不统一，这次没有用上。", "warn": True})
    info["units"] = list(dict.fromkeys(units))
    leaks = judge.suspicious()
    info["leaks"] = leaks
    if leaks:
        facts.append({"title": "可能混进了答案", "warn": True,
                      "text": "只靠" + "和".join(f"“{c}”" for c in leaks) + "就几乎能猜中。请确认做决定时真的已经知道它；如果不知道，请回到“定义问题”把它勾掉。"})
    for note in judge.notes:
        facts.append({"title": "请留意", "text": note, "warn": "断" in note})
    if p.time and p.kind in ("number", "stock") and not b.nums and not b.cats:
        facts.append({"title": "还缺什么", "text": "除了日期没有别的线索。如果有促销、节假日或价格的计划，加进来通常会更准。"})
    return facts, info
