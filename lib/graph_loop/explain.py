"""把结果说成业务人员看得懂的话。先给结论，再给依据，并说明什么时候不可靠。"""

from __future__ import annotations

import re

import numpy as np

from .diagnose import describe, drivers, label, name_of
from .parts import digest, leaves, segment
from .profile import segments

NAMES = {"control": "Claude 自己做的那一版", "evolved": "演化出来的那一版", "half": "两边各出一半", "spare": "备用的办法"}  # 定稿时的几个候选
SIMPLE = {"same": "照上周（或去年）同期推算", "roll": "照最近的平均推算", "level": "每个都按平均情况估", "last": "照抄最近一期"}


def percent(v):
    return f"{abs(v):.0%}" if abs(v) >= 0.095 else f"{abs(v):.1%}"


def much(gain):
    """差了多少。拿来比的那一个一点没错时，除出来的几成没有意义，只说很多。"""
    return f" {abs(gain):.1%}" if gain > -1e6 else "了很多"


def span_text(c):
    if not np.isfinite([c["low"], c["high"]]).all():
        return ""
    low, high = sorted((c["low"], c["high"]))
    if low >= 0:
        return f"大致在 {percent(low)} 到 {percent(high)} 之间"
    return f"大致在差 {percent(low)} 到好 {percent(high)} 之间"


def measure(problem, loss):
    """把损失换成业务说法。"""
    if problem.kind == "number":
        return f"平均差 {loss:.3g}"
    if problem.kind == "stock":
        return f"每次平均损失 {loss:.3g}（多一件算 {problem.over:g}，少一件算 {problem.under:g}）"
    if problem.kind == "rank":
        got = f"{max(0, 1 - loss):.0%}"
        return f"“{problem.target}”是“{problem.positive}”的，名单抓到 {got}" if problem.positive else f"名单占到全部“{problem.target}”的 {got}"
    return f"判断的把握得分 {loss:.3f}（越小越好）"


def against(problem, versus, chosen, why, cost, old=False):
    """结果页的第二句：比同一个 Claude 自己做好多少，多花了多少钱。switch 为真时，页面给出改用它那一版的按钮。

    versus 是验收时和对照版比的结果，没有对照就是 None，why 写着为什么没有。交付的就是对照版时，why 写着为什么没有比过。拿不到花费就不写钱。old 为真时，对照版是上一次做的，请回来用的。"""
    less, more = {"stock": "损失少", "rank": "漏掉的少"}.get(problem.kind, "少错"), cost.get("all", 0) - cost.get("control", 0)
    paid = f"约 ${more:.1f}" if cost.get("known") and more >= 0.05 else ""
    since = "对照用的是上一次做的那一版。" if old else ""
    if chosen == "control":
        said = f"交付的就是 Claude 自己做的那一版（{why}）。" if why else "这次多试几条路线没有更好，交付的就是 Claude 自己做的那一版。"
        return {"text": said + (f"这次多试的部分花了{paid}。" if paid else "") + since, "switch": False}
    if versus is None:
        return {"text": "没有可用的对照" + (f"（{why}）" if why else "") + "，所以说不出比 Claude 自己做好多少。", "switch": False}
    gain, span = versus["gain"], span_text(versus).replace("大致在", "约八成把握在")  # 两头各留一成，见 judge.py 的 ALPHA
    spotless = versus.get("loss") == 0 and gain < 0  # 它那一版一点没错，算不出差几成
    if spotless or versus["high"] < 0 and gain <= -5e-4:  # gain 是以它那一版为底算的，这里换成以演化版为底
        text = "这次是 Claude 自己做的那一版更好，" + ("验收时它一点没错。" if spotless else f"{less} {percent(1 - 1 / (1 - gain))}。") + (f"这次多试的几条路线花了{paid}。" if paid else "")
    else:
        text = f"比 Claude 自己做的{less} {percent(gain)}" if versus["low"] > 0 and gain >= 5e-4 else "和 Claude 自己做的比，看不出差别"
        text += (f"（{span}）" if span else "") + (f"，这次多花{paid}" if paid else "") + "。"
    return {"text": text + since, "switch": bool(gain < 0)}


def ballot(problem, settled):
    """定稿时每个候选在没人看过的记录上得多少分，一个一行。"""
    def got(name):
        loss = settled["scores"].get(name)
        return "没跑成" if name in settled["failed"] else "没有打分" if loss is None else measure(problem, loss)
    return [f"{NAMES[name]}：{got(name)}" + ("（选中）" if name == settled["chosen"] else "") for name in settled["versions"]]


def picked(judge, accepted, who=None):
    """挑名单的成绩用数得清的话说：会不会发生的事，数每次说中几个；数量类的，算占到全部的几成。随便挑就是真的随便挑。"""
    p, board, idx = judge.problem, accepted["board"], accepted["idx"]
    y, share = board.y[idx], judge.share()
    pred = accepted["pred"] if who is None else accepted["guess"][who]
    unit = None if board.t is None else np.unique(board.t[idx], return_inverse=True)[1]
    if unit is None or np.median(np.bincount(unit)) * share < 1:
        unit = judge._units(idx, board, None)
    jitter = np.random.default_rng(3).random(len(y)) * 1e-9
    counts = p.positive is not None and set(np.unique(y)) <= {0.0, 1.0}
    hit = seats = plain = whole = top = 0.0
    for u in np.unique(unit):
        rows = np.flatnonzero(unit == u)
        size = min(len(rows), max(1, round(share * len(rows))))
        hit += y[rows][np.argsort(-(pred[rows] + jitter[rows]), kind="stable")[:size]].sum()
        seats, plain, whole, top = seats + size, plain + size * y[rows].mean(), whole + y[rows].sum(), top + np.sort(y[rows])[::-1][:size].sum()
    if counts:
        return {"mine": hit / seats * p.capacity, "dull": plain / seats * p.capacity, "caught": hit / max(whole, 1e-9), "most": top / max(whole, 1e-9)}
    return {"mine": hit / max(whole, 1e-9), "dull": plain / max(whole, 1e-9), "caught": None}


def told_list(judge, accepted):
    """挑名单的标题、短标题和说明。"""
    p, got = judge.problem, picked(judge, accepted)
    old = picked(judge, accepted, "rule")["mine"] if "rule" in accepted.get("guess", {}) else None
    one = picked(judge, accepted, "one")["mine"] if "one" in accepted else None
    near = one is not None and not accepted["versus"]["one"]["better"]
    if one is not None:
        name, way = accepted["one"]
        name = name if "“" in name else f"“{name}”"
        tail = "两者还分不出高下，想省事，先照这一条挑也行。" if near else ""
    simple = SIMPLE.get(judge.simple().get("form"), "最简单的办法")
    if got["caught"] is None:
        head = f"名单能占到全部“{p.target}”的 {got['mine']:.0%}，随便挑只有约 {got['dull']:.0%}"
        lines = [f"用“{simple}”的办法来挑，能占到 {old:.0%}。"] if old is not None else []
        lines += [f"只看一列的话，最好用的是{name}：{way}挑，能占到 {one:.0%}。{tail}"] if one is not None else []
        return head, f"占到 {got['mine']:.0%}，随便挑 {got['dull']:.0%}", lines

    def few(v):
        return f"{v:.1f}" if v < 10 else f"{v:.0f}"
    head = f"名单上每 {p.capacity} 个，平均说中 {few(got['mine'])} 个，随便挑只有 {few(got['dull'])} 个"
    lines = [f"“说中”是指“{p.target}”后来真的是“{p.positive}”。所有真的是“{p.positive}”的里面，名单抓到了 {got['caught']:.0%}；名额就这么多，全说中也只有 {got['most']:.0%}。"
             + (f"用“{simple}”的办法来挑，平均说中 {few(old)} 个。" if old is not None else "")]
    lines += [f"只看一列的话，最好用的是{name}：{way}挑，平均说中 {few(one)} 个。{tail}"] if one is not None else []
    return head, f"每 {p.capacity} 个说中 {few(got['mine'])} 个", lines


def outcome(judge, accepted):
    """判断类别时，用次数说明，不用专业指标。"""
    p, board, idx, pred = judge.problem, accepted["board"], accepted["idx"], accepted["pred"]
    if p.kind != "class":
        return []
    y, names = board.y[idx].astype(int), judge.vocab["classes"]
    if len(names) == 2 and p.positive in names:
        one = names.index(p.positive)
        line = p.over / (p.over + p.under)
        said, real = pred[:, one] >= line, y == one
        caught, total = int((said & real).sum()), int(real.sum())
        out = [f"验收的 {len(y)} 条里，真正是“{p.positive}”的有 {total} 条。系统提醒了 {int(said.sum())} 条，抓到其中 {caught} 条，漏掉 {total - caught} 条。",
               f"按“漏掉一个相当于误报 {p.under / p.over:g} 个”，可能性超过 {line:.0%} 就提醒。想多抓一些，就把这个倍数调大。"]
        few = max(1, round(0.1 * len(y)))
        hit = int(real[np.argsort(-pred[:, one], kind="stable")[:few]].sum())
        if total >= 5:
            out.insert(1, f"如果只看可能性最高的 {few} 条，里面有 {hit} 条是“{p.positive}”；随便挑 {few} 条，大约只有 {total * few / len(y):.0f} 条。")
        return out
    right = int((pred.argmax(1) == y).sum())
    return [f"验收的 {len(y)} 条里，判断对了 {right} 条（{right / len(y):.0%}）。"]


def every_time(judge, accepted):
    """是不是每一期都记了全部对象：都记了，就没有“只记了挑中的”这个问题。"""
    p, board = judge.problem, accepted["board"]
    if board.t is None or not p.keys:
        return False
    return board.n >= 0.9 * len(board.series_names) * len(np.unique(board.t))


def weak_spots(judge, accepted, top=3):
    """在哪些情况下错得明显更多。"""
    board, idx = accepted["board"], accepted["idx"]
    loss = judge.rows(accepted["pred"], board, idx)
    if len(loss) != len(idx):
        return []
    y = np.abs(board.y[idx]) if judge.problem.kind in ("number", "stock") else np.ones(len(idx))
    whole, out = loss.sum() / max(y.sum(), 1e-9), []
    for name in segments(board):
        code = segment(board, name)[idx]
        for value in np.unique(code):
            own = code == value
            if own.sum() >= max(15, 0.02 * len(idx)):
                rate = loss[own].sum() / max(y[own].sum(), 1e-9)
                extra = loss[own].std() / np.sqrt(own.sum()) / max(y[own].mean(), 1e-9)
                if rate > 1.25 * whole and rate - 2 * extra > whole:
                    out.append((rate / whole, f"“{name}”是{label(board, name, value)}时，错误约是平时的 {rate / whole:.1f} 倍"))
    return [t for _, t in sorted(out, reverse=True)[:top]]


def checked(judge, accepted, columns, most=12):
    """验收前就定好要单独看的情况：每种情况下比最简单的办法好多少。"""
    board, idx, theirs = accepted["board"], accepted["idx"], accepted["lost"].get("rule")
    mine = judge.rows(accepted["pred"], board, idx)
    if theirs is None or len(mine) != len(idx):
        return []
    out = []
    for name in columns:
        code = segment(board, name)[idx]
        for value in np.unique(code):
            own = code == value
            if own.sum() >= 15 and theirs[own].mean() > 0:
                out.append({"where": f"“{name}”是{label(board, name, value)}", "rows": int(own.sum()), "gain": float(1 - mine[own].mean() / theirs[own].mean())})
    return out[:most]


def facts(found, card, sentence):
    """讲给用户听的话只能从这些事实里来。"""
    return {"问题": card or sentence, "验收结论": found["headline"], "说明": found["lines"], "要注意": found["warnings"], "用的办法": found["how"],
            "最起作用的线索": [f"{d['name']}（{d['share']:.0%}）" for d in found["drivers"][:6]], "容易出错的情况": found["weak"], "平均错多少": found["measure"],
            "分情况的验收": [f"{c['where']}（{c['rows']} 条）：比最简单的办法{'少' if c['gain'] >= 0 else '多'}错 {abs(c['gain']):.0%}" for c in found.get("checked", [])],
            **({"和 Claude 自己做比": found["against"]["text"]} if found.get("against") else {})}


def path_of(graph, ref):
    """沿图往回走：最终版本是怎么一步步来的。"""
    steps = []
    for r in graph.ancestry(ref):
        node = graph.nodes[r]
        verdict = graph.verdict(r)
        steps.append({"id": r, "name": node["data"].get("name"), "gen": node["data"].get("gen"), "title": node["title"], "why": node["why"],
                      "result": verdict.get("reason", ""), "status": verdict.get("status", "")})
    return steps


def _apart(recipe, share=1.0):
    """组合里还套着组合的，拆到底，返回 [(各占多少, 单个版本)]。按情况分工的，几个成员平分那一份。"""
    if "members" not in recipe:
        return [(share, recipe)]
    members = recipe["members"]
    return [x for w, m in zip(recipe["weights"] if recipe["model"] == "mix" else [1 / len(members)] * len(members), members) for x in _apart(m, share * w)]


def ideas(recipe, top=3):
    """最终办法由哪几个思路组成，各占多少。只有一个思路时不写比例。"""
    if recipe["model"] == "mix":
        parts = sorted(_apart(recipe), key=lambda p: -p[0])
    else:
        parts = [(1.0, r) for r in leaves(recipe)]
    out = []
    for share, r in parts:
        if share >= 0.05:
            name = r.get("title") or name_of(r)
            out.append({"title": name, "text": r.get("why") or describe(r), "share": float(share) if recipe["model"] == "mix" else None})
    return out[:top]


def gave_up(graph, branch, ref, loss, top=5):
    """放弃了哪些路线、差多少；小改动只报个数，不逐条列。

    定过稿的，先写没选中的候选，理由是复核里差多少。候选用到的路线都不再拿练习成绩说它们差；别的路线当初输给的是演化版，就和它比。
    对照线不是一条路线，不列；和候选一模一样的办法（从对照版接着改时就有）也不算放弃。"""
    final = next((graph.nodes[r] for r in reversed(graph.order) if graph.nodes[r]["step"] == "定稿" and graph.nodes[r]["branch"] == branch), None)
    tried = dict(zip(final["data"]["scores"], final["data"]["refs"])) if final else {}
    used = {graph.nodes[r]["data"].get("line") for x in (ref, *tried.values()) if x in graph.nodes for r in graph.ancestry(x)}
    same, than = {digest(graph.nodes[r]["data"]["recipe"]) for r in tried.values()}, "最终结果"
    used |= {n["data"]["line"] for n in graph.nodes.values() if n["step"] == "版本" and n["branch"] == branch and digest(n["data"]["recipe"]) in same} if same else set()
    if final and tried["evolved"] != final["uses"]["A"]:
        loss, than = graph.verdict(tried["evolved"])["loss"], "演化出来的那一版"
    lost = [{"id": r, "title": NAMES[name], "reason": graph.verdict(r).get("reason", "")} for name, r in tried.items() if name != "control" and r != final["uses"]["A"]]
    best, small = {}, 0
    for r in graph.order:
        node = graph.nodes[r]
        if node["step"] != "版本" or node["branch"] != branch or node["data"]["line"] == "control":
            continue
        verdict, line = graph.verdict(r), node["data"]["line"]
        small += verdict.get("status") == "停" and node["data"]["gen"] > 1
        got = verdict.get("loss")
        if line not in used and line != "合并" and got is not None and np.isfinite(got) and got < best.get(line, (np.inf,))[0]:
            best[line] = (got, r, name_of(node["data"]["recipe"]) if node["data"]["recipe"]["model"] != "program" else node["data"]["recipe"].get("title", "专用办法"))
    out = lost + [{"id": r, "title": name, "reason": f"它最好的版本也比{than}差，后者练习时一点没错" if got > loss == 0 else
            f"它最好的版本也比{than}多错 {percent(got / loss - 1)}" + ("（练习成绩）" if than != "最终结果" else "") if got > loss * 1.002 else "成绩差不多，但单独用没有更好"}
                  for got, r, name in sorted(best.values())[:top - len(lost)]]
    if small:
        out.append({"id": None, "title": f"另外 {small} 处小改动", "reason": "试过，没有变好。都留在图上，点开能看到每一处差多少"})
    return out


def dropped(graph, branch, top=6):
    """停掉的单个版本，按成绩排。"""
    out, seen = [], set()
    for r in graph.order:
        node = graph.nodes[r]
        if node["step"] != "版本" or node["branch"] != branch or node["data"]["line"] == "control":
            continue
        verdict = graph.verdict(r)
        if verdict.get("status") == "停" and node["title"] not in seen:
            seen.add(node["title"])
            out.append({"id": r, "title": node["title"], "reason": verdict["reason"], "loss": verdict.get("loss") or np.inf})
    return [{k: v for k, v in o.items() if k != "loss"} for o in sorted(out, key=lambda o: o["loss"])[:top]]


def report(judge, evolution, accepted, graph, champion_ref, branch, info):
    """结果页的全部内容。"""
    p, champion = judge.problem, evolution.champion
    versus = accepted["versus"]
    rule = versus.get("rule")
    simple = SIMPLE.get(judge.simple().get("form"), "最简单的办法")
    lines, level, broken = [], "good", accepted.get("failed", ())  # broken 是验收时没跑成、比不了的几项
    chance = versus.get("chance")
    if chance and not chance["better"]:
        level, head = "weak", "还不能证明比随便挑更好"
        lines.append(f"在没见过的记录上，这份名单和随便挑的差别{span_text(chance)}，分不清是真的还是碰巧。先不要照它安排，等记录更多或补充线索后再试。")
    elif "rule" in broken:
        level, head = "weak", "没能和最简单的办法比出高下"
        lines.append(f"“{simple}”在验收的记录上没跑成，所以说不出比它好多少。")
    elif rule is None:
        level, head = "weak", "最简单的办法就是目前最好的办法"
        lines.append(f"试过的其他版本都没有明显超过“{simple}”。直接用它就可以，不必上更复杂的东西。")
    elif rule["better"]:
        head = f"比“{simple}”的错误少 {percent(rule['gain'])}"
        if p.kind == "stock":
            head = f"比“{simple}”的损失少 {percent(rule['gain'])}"
        elif p.kind == "rank":
            head, brief, more = told_list(judge, accepted)
        if p.kind != "rank":
            lines.append(f"这个数字{span_text(rule)}，是用 {accepted['rows']} 条从没参与过学习的记录测出来的。")
        else:
            lines += [f"用 {accepted['rows']} 条从没参与过学习的记录测出来的。", *more]
    elif rule["loss"] == 0 < accepted["loss"]:
        level, head = "weak", f"还不能证明比“{simple}”更好"
        lines.append(f"“{simple}”在没见过的记录上一点没错，没法比它更准。直接用它就可以。")
    else:
        level, head = "weak", f"还不能证明比“{simple}”更好"
        lines.append(f"在没见过的记录上，两者的差别{span_text(rule)}，分不清是真的还是碰巧。建议先用简单办法，等记录更多或补充线索后再试。")
    now = versus.get("current")
    if now:
        if now["better"]:
            lines.append(f"和你们现在的做法（“{p.current[4:]}”这一列）比，错误少 {percent(now['gain'])}，{span_text(now)}。")
        elif now["high"] < 0:
            level = "weak"
            lines.append(f"你们现在的做法（“{p.current[4:]}”这一列）更好，" + (f"错误少 {percent(now['gain'])}" if now["loss"] > 0 else "在验收的记录上一点没错") + "。建议继续用现在的做法。")
        else:
            lines.append(f"和你们现在的做法（“{p.current[4:]}”这一列）相比，还分不出高下。")
    elif "current" in broken:
        lines.append(f"你们现在的做法（“{p.current[4:]}”这一列）在验收的记录上没有能用的数，比不了。")
    elif p.kind in ("number", "stock", "rank"):
        lines.append("表里没有记录你们现在的做法，所以这里不能说比现在好多少，只和简单办法比。")
    first = versus.get("first")
    if first and first["gain"] > 0:
        lines.append(f"和第一代最好的版本比，演化后又少错了 {percent(first['gain'])}。" if first["better"] else "演化后的版本和第一代最好的版本在验收中差别不大。")
    lines += outcome(judge, accepted)
    warn = []
    if accepted["seen"]["times"]:
        warn.append(f"这批验收记录之前已经看过约 {accepted['seen']['times']} 次。看得越多，成绩越容易偏好，最好用新产生的记录再验证一次。")
    if evolution.settled and (evolution.settled["seen"] or {}).get("times"):
        warn.append(f"这批复核记录之前已经看过约 {evolution.settled['seen']['times']} 次。看得越多，成绩越容易偏好，最好用新产生的记录再验证一次。")
    if judge.thin:
        warn.append("数据少，成绩的把握小一些。")
    if info.get("leaks"):
        warn.append("只靠" + "和".join(f"“{c}”" for c in info["leaks"]) + "就几乎能猜中。如果做决定时还不知道它，这个成绩不算数。")
    warn += [n for n in judge.notes if "断" in n]
    if p.kind == "rank" and not every_time(judge, accepted):
        warn.append("如果表里只记了以前挑中过的对象，这个成绩对从没挑中过的不一定算数。")
    if accepted["rows"] < 150:
        warn.append(f"验收记录只有 {accepted['rows']} 条，数字会有较大起伏。")
    try:
        key = [{"name": re.sub("^新线索：", "", d["name"]), "share": d["share"]} for d in drivers(judge, champion.recipe)]
    except (ValueError, KeyError):
        key = []
    short = "和随便挑差不多" if chance and not chance["better"] else "没能和简单办法比" if "rule" in broken else "和简单办法差不多" if rule is None or not rule["better"] else brief if p.kind == "rank" else f"比简单办法少错 {percent(rule['gain'])}"
    return {"level": level, "headline": head, "short": short, "lines": lines, "warnings": warn, "how": describe(champion.recipe),
            "measure": measure(p, accepted["loss"]), "drivers": key, "weak": weak_spots(judge, accepted),
            "ideas": ideas(champion.recipe), "path": path_of(graph, champion_ref), "dropped": gave_up(graph, branch, champion_ref, champion.loss) or dropped(graph, branch),
            "versus": {k: {n: float(v[n]) for n in ("gain", "low", "high", "loss")} | {"better": v["better"]} for k, v in versus.items()},
            "loss": accepted["loss"], "rows": accepted["rows"], "seen": accepted["seen"],
            "effort": {"versions": len(evolution.versions) + len(evolution.alone), "generations": evolution.gen, "fits": judge.fits}}


def renewed(found, evolution, judge, graph, champion_ref, rows):
    """验收以后又用最新数据改进过：验收的成绩原样保留，只更新“用的是什么办法”，并写清楚多了什么、没验证什么。"""
    champion, more = evolution.champion, evolution.champion.over_base
    same = more is None
    word = "验收之后，系统把验收用的" + f" {rows} 条最新记录也学了进去，"
    line = word + ("办法不变，交付的就是验收过的版本。" if same else
                   f"又改进了一轮。在反复测试里，新版本比验收过的版本再少错 {percent(more['gain'])}。上面的成绩是改进之前测的，没有算上这一部分。")
    if evolution.before:  # 只重学过：办法没动，最多换了专用办法留出来的开关
        turned = sum(repr(was) != repr(b["params"][k]) for a, b in zip(leaves(evolution.before[1].recipe), leaves(champion.recipe)) if a["model"] == "program" for k, was in a["params"].items())
        line = (f"验收之后，系统把练习时没用过的 {rows} 条记录也学了进去：办法不变，用全部记录重新学了一遍" + (f"，有 {turned} 个开关换了更合适的值" if turned else "")
                + "。上面的成绩是重学之前测的，没有算上这一部分。")
    try:
        key = [{"name": re.sub("^新线索：", "", d["name"]), "share": d["share"]} for d in drivers(judge, champion.recipe)]
    except (ValueError, KeyError):
        key = found["drivers"]
    used = {graph.nodes[r]["data"].get("line") for r in graph.ancestry(champion_ref)}  # 现在采用的路线不能再列在“放弃了什么”里
    gone = [d if same else {**d, "reason": d["reason"].replace("比最终结果", "比验收过的版本")} for d in found["dropped"]
            if d.get("id") not in graph.nodes or graph.nodes[d["id"]]["data"].get("line") not in used]
    if evolution.before:
        gone = found["dropped"]  # 没有换路线，放弃的还是那些
    return {**found, "dropped": gone, "lines": [*found["lines"], line], "how": describe(champion.recipe), "drivers": key, "ideas": ideas(champion.recipe),
            "path": path_of(graph, champion_ref), "effort": {**found["effort"], "versions": len(evolution.versions) + len(evolution.alone), "generations": evolution.gen,
                                                              "fits": found["effort"]["fits"] + judge.fits}}
