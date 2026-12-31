"""写给大模型的数据说明：只有汇总后的数字，没有原始记录。

大模型反复翻原始数据既慢又费。这里把图上已经算出来的规律整理成几页摘要：每条线索怎么影响结果、哪两条互相配合、
误差有多大、隔多久还有关联、水平什么时候变过。有了它，大模型一次就能写出针对这个问题的办法。
"""

from __future__ import annotations

import warnings

import numpy as np

from .parts import fit, make

FEW, WIDE = 12, 9


def _n(v):
    return "空" if not np.isfinite(v) else f"{v:.0f}" if abs(v) >= 100 else f"{v:.3g}"


def _columns(board):
    out = []
    for c in [*board.nums, *[c for c in board.problem.late if c in board.frame]]:
        late = c in board.problem.late
        v = board.frame[c]
        try:
            v = v.astype(float).to_numpy()
        except (TypeError, ValueError):
            out.append(f"- {c}：{'事后才知道，' if late else ''}类别或文字，{v.nunique()} 种")
            continue
        ok = v[np.isfinite(v)]
        kinds = np.unique(ok)
        shown = "取值 " + "、".join(_n(k) for k in kinds) if len(kinds) <= FEW else "由低到高（1%、10%、50%、90%、99%）" + "、".join(
            _n(q) for q in np.quantile(ok, [0.01, 0.1, 0.5, 0.9, 0.99]))
        out.append(f"- {c}：{'事后才知道，' if late else ''}数字，{shown}" + (f"，空缺 {np.mean(~np.isfinite(v)):.1%}" if len(ok) < len(v) else ""))
    for c in board.cats:
        got = board.frame[c].astype(str).value_counts()
        out.append(f"- {c}：类别，{len(got)} 种" + ("：" + "、".join(f"{k}（{n / board.n:.0%}）" for k, n in got.items()) if len(got) <= FEW else ""))
    return out


def _grid(board, X, cats, names, i):
    """一条线索取哪几个代表值，以及怎么称呼。"""
    col = X[:, i]
    ok = col[np.isfinite(col)]
    kinds, count = np.unique(ok, return_counts=True)
    if cats[i] or len(kinds) <= WIDE:
        order = np.sort(np.argsort(-count, kind="stable")[:FEW])
        values = kinds[order]
        words = board.vocab["columns"].get(names[i]) if names[i] in board.vocab["columns"] else None
        labels = [words[int(v)] if words and 0 <= v < len(words) else _n(v) for v in values]
    else:
        values = np.unique(np.quantile(ok, [0.02, 0.1, 0.25, 0.4, 0.6, 0.75, 0.9, 0.98]))
        labels = [_n(v) for v in values]
    return values, labels


def _effects(judge, lines):
    """平滑拼合学到的形状：其他线索取常见值时，结果随这一条怎么变。"""
    board, p = judge.dev, judge.problem
    have = board.available()
    use = [b for b in ("raw", "cal", "past") if b in have]
    skip = ["时间推移", "已有多少期记录", "年内位置1", "年内位置2", "提前了几期"] if board.t is not None else []
    train = np.flatnonzero(np.isfinite(board.y))
    if len(train) > 20000:
        train = np.sort(np.random.default_rng(3).choice(train, 20000, replace=False))
    names, X, cats = board.matrix(use, skip)
    X = np.asarray(X, float)
    model = fit(make("smooth", use, without=skip), board, train)
    inner = model.models[0]
    design = inner.best["design"] if hasattr(inner, "best") else inner.design
    if hasattr(inner, "best"):
        lines.append(f"线索的作用更像{'按倍数叠加（对数可加）' if inner.best['form'] == '倍数' else '按差额叠加（直接相加）'}"
                     + ("，并且要先判断有没有、再估多少。" if "chance" in inner.best else "。"))
    typical = np.array([np.nanmedian(X[train, i]) if np.isfinite(X[train, i]).any() else np.nan for i in range(len(names))])
    for i in np.flatnonzero(cats):
        kinds, count = np.unique(X[train, i][np.isfinite(X[train, i])], return_counts=True)
        typical[i] = kinds[count.argmax()] if len(kinds) else np.nan
    known = X[train]

    def ask(rows):
        if hasattr(inner, "predict_proba"):
            return inner.predict_proba(rows)
        return inner.predict(rows)

    def show(v):
        if np.ndim(v) == 0:
            return _n(max(v, 0) if model.low is not None and model.low >= 0 else v)
        return "/".join(f"{x:.2f}" for x in (v[1:] if len(v) == 2 else v))
    singles, pairs = [], []
    for k in design.keep:
        (pairs if isinstance(k[0], tuple) else singles).append(k[0])
    swing = {}
    for i in dict.fromkeys(singles + [i for pair in pairs for i in pair]):
        values, labels = _grid(board, known, cats, names, i)
        rows = np.tile(typical, (len(values), 1))
        rows[:, i] = values
        got = ask(rows)
        swing[i] = (float(np.max(np.ptp(got, axis=0))), "；".join(f"{a}→{show(v)}" for a, v in zip(labels, got)))
    if swing:
        word = "每一类的把握" if judge.problem.kind == "class" else "结果"
        if board.vocab.get("classes") and p.kind == "class":
            word += "（依次是 " + "/".join(board.vocab["classes"][1:] if len(board.vocab["classes"]) == 2 else board.vocab["classes"]) + "）"
        lines.append(f"单条线索的作用（其他线索取常见值，箭头后是{word}）：")
        lines += [f"- {names[i]}：{text}" for i, (_, text) in sorted(swing.items(), key=lambda kv: -kv[1][0])[:14]]
    if pairs:
        lines.append("互相配合的线索（按强弱排列；表里是其他线索取常见值时的结果）：")
        lines.append("- " + "、".join(f"{names[a]}×{names[b]}" for a, b in pairs[:14]))
        for a, b in pairs[:4] if p.kind != "class" or len(board.vocab["classes"]) == 2 else []:
            (va, la), (vb, lb) = _grid(board, known, cats, names, a), _grid(board, known, cats, names, b)
            ka, kb = (np.unique(np.linspace(0, len(v) - 1, 6).astype(int)) for v in (va, vb))
            rows = np.array([np.where(np.arange(len(names)) == a, va[x], np.where(np.arange(len(names)) == b, vb[y], typical)) for x in ka for y in kb])
            got = ask(rows).reshape(len(ka), len(kb), -1)
            lines.append(f"- {names[a]}（行）×{names[b]}（列：{'、'.join(lb[y] for y in kb)}）：" + "；".join(
                f"{la[x]}：" + "、".join(show(got[r, s] if got.shape[2] > 1 else got[r, s, 0]) for s in range(len(kb))) for r, x in enumerate(ka)))


def _classes(board, lines):
    """每一类的典型样子。"""
    names = board.vocab["classes"]
    if not names or len(names) > 8:
        return
    lines.append("每一类里数字线索的低、中、高（25%、50%、75%）：")
    for c in board.nums[:14]:
        v = board.value(c)
        cell = []
        for k, name in enumerate(names):
            own = v[(board.y == k) & np.isfinite(v)]
            cell.append(f"{name} " + ("空" if not len(own) else "/".join(_n(q) for q in np.quantile(own, [0.25, 0.5, 0.75]))))
        lines.append(f"- {c}：" + "；".join(cell))


def _rest(judge, trial, lines):
    """剩下的误差长什么样。这些预测都来自没见过这一行的模型。"""
    board, idx = judge.dev, trial["idx"]
    if trial["pred"].ndim > 1 or judge.problem.kind == "rank":
        return
    real, guess = board.y[idx], trial["pred"]
    ok = np.isfinite(real) & ~board.capped[idx] & ~board.odd[idx]
    gap, idx, guess = (real - guess)[ok], idx[ok], guess[ok]
    if len(gap) < 50:
        return
    lines.append("剩下的误差（实际减预测）由低到高（1%、10%、50%、90%、99%）：" + "、".join(_n(q) for q in np.quantile(gap, [0.01, 0.1, 0.5, 0.9, 0.99])))
    parts = np.array_split(np.argsort(guess), 5)
    lines.append("误差随大小怎么变（预测值→平均差多少）：" + "；".join(f"{_n(guess[q].mean())}→{_n(np.abs(gap[q]).mean())}" for q in parts))
    if board.t is None:
        return
    table = np.full((len(board.series_names), int(board.t.max() - board.t.min()) + 1), np.nan)
    table[board.series[idx], board.t[idx] - board.t.min()] = gap / np.maximum(np.abs(guess), 0.1 * np.abs(guess).mean() + 1e-9)
    words = []
    season = board.seasons[0] if board.seasons else 5
    for lag in sorted({1, 2, 3, 7, season, 2 * season, 4 * season}):
        if lag >= table.shape[1]:
            continue
        a, b = table[:, lag:], table[:, :-lag]
        both = np.isfinite(a) & np.isfinite(b)
        if both.sum() > 50:
            words.append(f"隔 {lag} 期 {np.corrcoef(a[both], b[both])[0, 1]:.2f}")
    if words:
        lines.append("误差前后关联（相关系数）：" + "，".join(words))
    if len(board.series_names) > 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            common = np.nanmean(table, axis=0)
        many = np.isfinite(table).sum(0) >= 3
        if many.sum() > 20:
            lines.append(f"同一期里所有对象一起偏的部分，占误差波动的 {min(1.0, float(np.nanvar(common[many]) / np.nanvar(table[:, many]))):.0%}")


def _levels(judge, lines):
    """各对象的水平随时间怎么变。"""
    board = judge.dev
    if board.t is None or judge.problem.kind not in ("number", "stock"):
        return
    chunks = np.minimum(((board.t - board.t.min()) * 8 // (board.t.max() - board.t.min() + 1)), 7)
    ok = np.isfinite(board.y) & ~board.odd
    size = np.bincount(board.series[ok], minlength=len(board.series_names))
    keep = np.argsort(-size, kind="stable")[:10]
    lines.append(f"共 {len(board.series_names)} 个对象，每个约 {int(np.median(size))} 条。把整段时间切成 8 份，每份的中位数" + (
        "（只列记录最多的 10 个）：" if len(board.series_names) > 10 else "："))
    for s in keep:
        cell = [board.y[ok & (board.series == s) & (chunks == k)] for k in range(8)]
        lines.append(f"- {str(board.series_names[s]).replace(chr(31), '·')}：" + "、".join(_n(np.median(c)) if len(c) else "无" for c in cell))


def _own(judge, lines):
    """每个对象各自的规律：不同条件下的中位数，相对它自己平时的水平。"""
    board = judge.dev
    if board.t is None or judge.problem.kind not in ("number", "stock"):
        return
    ok = np.isfinite(board.y) & ~board.odd
    size = np.bincount(board.series[ok], minlength=len(board.series_names))
    keep = np.argsort(-size, kind="stable")[:8]
    clues = []
    for n, v, *_ in board._b_cal():
        if n in ("星期几", "几点", "月份"):
            clues.append((n, np.asarray(v, float), None))
    for c in board.cats:
        words = board.vocab["columns"][c]
        if c not in judge.problem.keys and 2 <= len(words) <= 10:
            clues.append((c, board.frame[c].astype(str).map({w: i for i, w in enumerate(words)}).to_numpy(float), words))
    for c in board.nums:
        kinds = np.unique(board.value(c)[np.isfinite(board.value(c))])
        if 2 <= len(kinds) <= 6:
            clues.append((c, board.value(c), None))
    usual = np.array([np.median(board.y[ok & (board.series == s) & (board.y != 0)]) if (ok & (board.series == s) & (board.y != 0)).any() else np.nan for s in range(len(size))])
    if not len(clues) or not np.isfinite(usual[keep]).any() or np.nanmedian(usual) < 1:
        return
    lines.append("每个对象各自的规律（该条件下的中位数 ÷ 它自己非零记录的中位数）：")
    for name, v, words in clues[:9]:
        kinds = np.unique(v[ok & np.isfinite(v)])
        if len(kinds) > 24:
            continue
        lines.append(f"- {name}（{'、'.join(words[int(k)] if words else _n(k) for k in kinds)}）：" + "；".join(
            f"{str(board.series_names[s]).replace(chr(31), '·')} " + "/".join(
                f"{np.median(board.y[pick]) / usual[s]:.2f}" if (pick := ok & (board.series == s) & (v == k)).sum() >= 3 else "-" for k in kinds) for s in keep if usual[s] > 0))
    begin = [(board.stamps[board.series == s].min(), str(board.series_names[s]).replace(chr(31), "·")) for s in range(min(len(size), 400))]
    late = [f"{name} 从 {when:%Y-%m-%d}" for when, name in sorted(begin) if (when - board.stamps.min()).days > 45]
    if late:
        lines.append(f"中途才出现的对象（{len(late)} 个）：" + "、".join(late[:8]))


def _link(table, lag):
    """隔 lag 格的两个数有多大关联，每行是一个对象。"""
    if lag >= table.shape[1]:
        return None
    a, b = table[:, lag:], table[:, :-lag]
    both = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[both], b[both])[0, 1]) if both.sum() > 50 else None


def _jumps(r, least=14, most=4):
    """一串每天的偏差里，从哪天起整体高了或低了一截。返回 [(第几天, 变化)]。"""
    found, todo = [], [(0, len(r))]
    while todo and len(found) < most:
        a, b = todo.pop(0)
        v = r[a:b]
        ok = np.isfinite(v)
        if ok.sum() < 3 * least:
            continue
        n, total = np.cumsum(ok), np.cumsum(np.where(ok, v, 0))
        k = np.flatnonzero((n >= least) & (n[-1] - n >= least))
        if not len(k):
            continue
        shift = (total[-1] - total[k]) / (n[-1] - n[k]) - total[k] / n[k]
        size = np.abs(shift) * np.sqrt(n[k] * (n[-1] - n[k]) / n[-1])
        best = int(np.argmax(size))
        cut = int(k[best]) + 1
        rest = v - np.where(np.arange(len(v)) >= cut, total[-1] - total[cut - 1], total[cut - 1]) / np.where(np.arange(len(v)) >= cut, n[-1] - n[cut - 1], n[cut - 1])
        rho = np.clip(_link(rest[None, :], 1) or 0.0, 0, 0.95)  # 前后关联越强，越容易看起来像突变，门槛随之提高
        if abs(shift[best]) > 0.04 and size[best] > 4 * np.nanstd(rest) * np.sqrt((1 + rho) / (1 - rho)):
            found.append((a + cut, float(shift[best])))
            todo += [(a, a + cut), (a + cut, b)]
    return sorted(found)


def _over_time(judge, lines):
    """只看条件、不看近况时，误差怎么随时间延续：水平突变、同一天一起偏、隔几期还有关联。"""
    board = judge.dev
    if board.t is None or judge.problem.kind not in ("number", "stock"):
        return
    ok = np.isfinite(board.y) & ~board.odd & ~board.capped
    names = {n for b in ("raw", "cal") for n, *_ in getattr(board, "_b_" + b)()}
    plain = make("smooth", ["raw", "cal"], decide="direct", without=sorted(names & {"时间推移", "月份", "年内位置1", "年内位置2"}))
    guess = fit(plain, board, np.flatnonzero(ok)).predict(board, np.arange(board.n))
    gap = np.where(ok, (board.y - guess) / np.maximum(np.abs(guess), 0.1 * np.abs(guess).mean() + 1e-9), np.nan)
    gap = np.clip(gap, -1, 1)
    table = np.full((len(board.series_names), int(board.t.max() - board.t.min()) + 1), np.nan)
    table[board.series, board.t - board.t.min()] = gap
    season = board.seasons[0] if board.seasons else 7
    words = [f"隔 {lag} 期 {got:.2f}" for lag in sorted({1, 2, 3, 7, season, 2 * season, 4 * season}) if (got := _link(table, lag)) is not None]
    lines.append("只看条件（不看最近几期、也不看季节）来算，误差的前后关联：" + "，".join(words))
    day = (board.stamps.dt.normalize() - board.stamps.min().normalize()).dt.days.to_numpy()
    daily = np.full((len(table), day.max() + 1), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        total, count = np.zeros(daily.shape), np.zeros(daily.shape)
        good = np.isfinite(gap)
        np.add.at(total, (board.series[good], day[good]), gap[good])
        np.add.at(count, (board.series[good], day[good]), 1)
        daily = np.where(count > 0, total / count, np.nan)
        if np.median(count[count > 0]) >= 4:
            within = np.nanvar(gap[good] - daily[board.series[good], day[good]])
            lines.append(f"一天有多期。同一天里误差一起偏的部分占 {1 - within / np.nanvar(gap[good]):.0%}；每天平均误差和前一天的关联 {_link(daily, 1) or 0:.2f}，和前两天 {_link(daily, 2) or 0:.2f}")
    begin, said = board.stamps.min().normalize(), []
    for s in np.argsort(-np.bincount(board.series[ok], minlength=len(table)), kind="stable")[:12]:
        for when, size in _jumps(daily[s]):
            said.append((abs(size), f"{str(board.series_names[s]).replace(chr(31), '·')} 从 {begin + np.timedelta64(when, 'D'):%Y-%m-%d} 起约 {size:+.0%}"))
    if said:
        lines.append("条件相同，水平却从某天起整体变了（日期是估计的；之前和之后不要混在一起学）：" + "；".join(w for _, w in sorted(said, reverse=True)[:10]))


def _forecasts(judge, lines):
    """有些列是预报、计划，事后有对应的实际值。两者的差如果有惯性，最近的差就能用来修正下一次的预报。"""
    board = judge.dev
    if board.t is None:
        return
    for late in judge.problem.late:
        if board.vocab["columns"].get(late, "") is not None:
            continue
        real = np.asarray(board.value(late), float)
        for c in board.nums:
            plan = np.asarray(board.value(c), float)
            both = np.isfinite(real) & np.isfinite(plan)
            if both.sum() < 100 or np.std(plan[both]) == 0 or np.std(real[both]) == 0:
                continue
            gap = real - plan
            if np.corrcoef(real[both], plan[both])[0, 1] < 0.8 or np.std(gap[both]) > 0.6 * np.std(plan[both]):
                continue
            table = np.full((len(board.series_names), int(board.t.max() - board.t.min()) + 1), np.nan)
            table[board.series, board.t - board.t.min()] = np.where(both, gap, np.nan)
            season = board.seasons[0] if board.seasons else 7
            words = "，".join(f"隔 {lag} 期 {got:.2f}" for lag in sorted({1, 3, season}) if (got := _link(table, lag)) is not None)
            lines.append(f"“{late}”像是“{c}”的实际值：两者之差平均 {_n(np.mean(gap[both]))}，波动 {_n(np.std(gap[both]))}，差的前后关联 {words}。"
                         "可以用实际值来学规律，作答时用预报值加上最近差值的延续")


def _after(judge, trial, lines):
    """事后才知道的列能解释多少误差。作答时用不上，但可以拿来把过去的水平估得更准。"""
    board, idx = judge.dev, trial["idx"]
    if not judge.problem.late or trial["pred"].ndim > 1 or judge.problem.kind == "rank":
        return
    guess = np.maximum(np.abs(trial["pred"]), 0.1 * np.abs(trial["pred"]).mean() + 1e-9)
    gap = np.clip((board.y[idx] - trial["pred"]) / guess, -2, 2)
    said = []
    for c in judge.problem.late:
        v = np.asarray(board.value(c), float)[idx] if c in board.vocab["columns"] and board.vocab["columns"][c] is None else None
        ok = None if v is None else np.isfinite(v) & np.isfinite(gap) & ~board.odd[idx]
        if v is None or ok.sum() < 100 or len(np.unique(v[ok])) < 3:
            continue
        edges = np.unique(np.quantile(v[ok], [0, 0.2, 0.4, 0.6, 0.8, 0.95, 1]))
        slot = np.clip(np.searchsorted(edges, v[ok], side="right") - 1, 0, len(edges) - 2)
        said.append(f"- {c}：" + "；".join(f"{_n(np.median(v[ok][slot == k]))}→{np.mean(gap[ok][slot == k]):+.0%}" for k in range(len(edges) - 1) if (slot == k).sum() >= 10))
    if said:
        lines.append("事后才知道的列和误差的关系（取值→实际比预测多或少几成）。作答时不知道它们，但 history 里有，可以用来扣掉过去的偶然影响，也可以按它们平时的分布取平均：")
        lines += said


def brief(judge, info, trial=None, others=()):
    """汇总成一段文字。trial 是目前最好的自动版本；不给就不提现成算法的成绩和误差，只说数据本身的规律。"""
    from .diagnose import describe

    board, p = judge.dev, judge.problem
    y = board.y[np.isfinite(board.y)]
    lines = [f"共 {board.n} 行。列："]
    if p.time:
        lines.append(f"- {p.time}：时间，每期一{board.vocab.get('step')}，从 {board.stamps.min():%Y-%m-%d %H:%M} 到 {board.stamps.max():%Y-%m-%d %H:%M}")
    lines += _columns(board)
    if board.vocab["classes"] and p.kind == "class":
        lines.append("结果列各类占比：" + "、".join(f"{c}（{np.mean(y == k):.1%}）" for k, c in enumerate(board.vocab["classes"])))
    else:
        lines.append(f"结果列“{p.target}”由低到高（1%、10%、25%、50%、75%、90%、99%、最大）：" + "、".join(_n(q) for q in np.quantile(y, [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1])) + f"；等于 0 的占 {np.mean(y == 0):.1%}")
    if board.odd.any():
        lines.append(f"有 {int(board.odd.sum())} 行的结果疑似多打或少打了一个零。这些行不该拿来学。")
    if board.capped.any():
        lines.append(f"有 {board.capped.mean():.1%} 的行卖断了货，记录的数只是“至少这么多”。打分按真实需求算。")
    if board.ceiling is not None:
        lines.append(f"结果从不超过“{board.vocab['top']}”，并且有时正好顶到。顶到时真实值可能更高，但打分按记录的数算。")
    lines.append("")
    try:
        _effects(judge, lines)
    except (ValueError, KeyError, IndexError, np.linalg.LinAlgError):
        pass
    if p.kind == "class":
        _classes(board, lines)
    _levels(judge, lines)
    _own(judge, lines)
    _over_time(judge, lines)
    _forecasts(judge, lines)
    if trial is None:
        return "\n".join(lines)
    lines.append("")
    lines.append(f"目前最好的自动版本：{describe(trial['recipe'])}，成绩 {_n(trial['loss'])}（越小越好）。" + "".join(f"{name} {_n(loss)}；" for name, loss in others))
    _rest(judge, trial, lines)
    _after(judge, trial, lines)
    return "\n".join(lines)
