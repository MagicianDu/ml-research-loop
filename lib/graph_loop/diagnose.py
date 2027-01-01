"""找出一个版本错在哪里，并给出有针对性的改动。"""

from __future__ import annotations

import re

import numpy as np

from .board import BLOCKS
from .parts import MODELS, change, digest, fit, segment
from .profile import segments


def _signed(judge, trial):
    """有正负号的误差。正数表示估低了。"""
    board, idx, pred = judge.dev, trial["idx"], trial["pred"]
    y = board.y[idx]
    if judge.problem.kind == "class":
        if pred.shape[1] == 2:
            return y - pred[:, 1], np.sqrt(np.maximum(pred[:, 1] * (1 - pred[:, 1]), 1e-6))
        top = pred.argmax(1)
        return (y != top).astype(float) - (1 - pred.max(1)), np.full(len(y), 0.4)
    if judge.problem.kind == "stock":
        # 该备的量本来就不等于平均需求。偏不偏，要看备少的次数是否符合损失倍数算出来的比例
        p = judge.problem
        return (y > pred) - p.over / (p.over + p.under), np.ones(len(y))
    err = y - pred
    return err, np.full(len(y), max(float(np.mean(np.abs(err))), 1e-9))


def diagnose(judge, trial, info):
    """返回按严重程度排列的发现。size 大致是这个毛病占总误差的比例。"""
    board, idx, recipe = judge.dev, trial["idx"], trial["recipe"]
    err, unit = _signed(judge, trial)
    scale = max(float(np.mean(np.abs(err))), 1e-9)
    found = []

    words = ("总是备得偏少", "总是备得偏多") if judge.problem.kind == "stock" else ("总是估低", "总是估高")
    lean = float(err.mean()) / scale
    if abs(lean) > 0.12:
        found.append({"key": "lean", "size": abs(lean), "text": "整体" + words[lean < 0][2:]})
    for name in segments(board):
        code = segment(board, name)[idx]
        values, where = np.unique(code, return_inverse=True)
        if len(values) < 2 or len(values) > 40:
            continue
        n = np.bincount(where)
        mean = np.bincount(where, err) / n
        noise = err.std() / np.sqrt(n)
        real = np.where(np.abs(mean) > 2.5 * noise, np.abs(mean), 0)
        size = float((n * real).sum() / len(idx) / scale)
        if size > 0.04:
            worst = int(np.argmax(n * real))
            found.append({"key": "segment", "by": name, "size": size, "value": int(values[worst]),
                          "text": f"“{name}”是{label(board, name, values[worst])}时，{words[int(mean[worst] < 0)]}"})
    if board.t is not None:
        table = {}
        order = np.argsort(board.t[idx], kind="stable")
        follow = []
        back = board.gap[idx]
        for i in order:
            table[board.series[idx[i]], board.t[idx[i]]] = err[i]
        for i in order:
            last = table.get((board.series[idx[i]], board.t[idx[i]] - back[i]))
            if last is not None:
                follow.append((last, err[i]))
        if len(follow) > 40:
            a, z = np.array(follow).T
            tie = float(np.corrcoef(a, z)[0, 1]) if a.std() > 0 and z.std() > 0 else 0.0
            if tie > 0.12:
                found.append({"key": "echo", "size": tie, "text": "上一期估错了，下一期还会朝同一个方向错"})
        age = np.concatenate([(lambda t: (t - t.min()) / max(1, t.max() - t.min()))(board.t[idx[trial["fold"] == f]])
                              for f in np.unique(trial["fold"])])
        size = np.abs(board.y[idx] - trial["pred"]) if judge.problem.kind in ("number", "stock") else np.abs(err)
        if size.std() > 0 and age.std() > 0 and len(idx) > 100:
            slope = float(np.mean((age - age.mean()) * (size - size.mean())) / age.var()) / max(float(size.mean()), 1e-9)
            if slope > 0.25:
                found.append({"key": "stale", "size": slope / 2, "text": "离学习的那段时间越远，错得越多"})
    if recipe.get("model") in ("boost", "forest", "near", "curve", "kernel", "linear", "smooth") and judge.problem.kind != "rank":
        gap = judge.call("overfit", trial["recipe"])
        if gap is not None:
            if gap > 0.45:
                found.append({"key": "memorize", "size": min(1.0, gap) / 2, "text": "旧题几乎全对，新题错得多，有点死记硬背"})
            elif gap < 0.12 and recipe["model"] in ("boost", "forest"):
                found.append({"key": "coarse", "size": 0.12, "text": "旧题也学得不够细，还有余地"})
    if info.get("skew", 0) > 1.5 and info.get("positive"):
        found.append({"key": "skew", "size": min(0.4, info["skew"] / 12), "text": "少数特别大的记录把估计带偏了"})
    return sorted(found, key=lambda f: -f["size"])


def label(board, name, code):
    if name == "星期几":
        return "周" + "一二三四五六日"[int(code)]
    if name == "周末":
        return "周末" if code else "工作日"
    if name in board.cats:
        words = board.vocab["columns"][name]
        return f"“{words[int(code) - 1]}”" if 0 < code <= len(words) else "空白"
    levels = board.vocab.get("levels", {}).get(name, [])
    return f" {levels[int(code) - 1]:g} " if 0 < code <= len(levels) else "空白"


def overfit(judge, recipe):
    train, val = judge.folds[-1]
    pick = train[-1500:] if judge.problem.time else train[:1500]
    try:
        model = fit(recipe, judge.dev, train[-6000:])
        seen = float(judge.rows(model.predict(judge.dev, pick), judge.dev, pick).mean())
    except ValueError:
        return None
    new = float(judge.rows(model.predict(judge.dev, val), judge.dev, val).mean())
    return 1 - seen / new if new > 0 else None


def _choices(board, now):
    """“规律加水平”里可以换的几种选择。只列对这张表有意义的。"""
    days = (board.stamps.max() - board.stamps.min()).days
    day = max(1, round(86400 / board.vocab["seconds"]))
    out = []
    if day > 1:
        out.append(("每个钟点的水平" + ("不再单独记" if now["phase"] else "各自单独记"), "有的变化只发生在某几个钟点", 1.0, {"phase": 1 - now["phase"]}))
    if board.vocab["step"] not in ("月", "周"):
        out.append(("促销、停业过后几天的影响" + ("不看了" if now["after"] else "也算进来"), "过去的活动可能还在影响今天，也可能只是添乱", 0.9, {"after": 1 - now["after"]}))
    if [c for c in board.problem.late if board.vocab["columns"].get(c, 0) is None]:
        out.append(("改用预报来学" if now["pairs"] else "用实际天气学、用预报来估", "预报和实际有出入，哪种学法更准要试了才知道", 0.8, {"pairs": 1 - now["pairs"]}))
    if board.nums and any(board.vocab["columns"].get(c, 0) is not None for c in board.cats):
        out.append(("数字线索在不同情况下的作用" + ("不再分开" if now["mate"] else "分开学"), "同样的产量或降雨，在不同班次、不同日子里影响可能不一样", 0.85, {"mate": 1 - now["mate"]}))
    out.append(("各种影响改为" + ("按倍数叠加" if now["add"] else "按差额叠加"), "有的影响是多出固定的一块，有的是整体放大几成", 0.9 if day > 1 else 0.6, {"add": 1 - now["add"]}))
    out.append(("水平跳一截时" + ("照常慢慢跟" if now["jump"] else "马上跟过去"), "连着几期都朝同一边估错，可能是真的变了，也可能只是碰巧", 0.5, {"jump": 0 if now["jump"] else 4.0}))
    if days >= 455:
        out.append(("一年里的高低" + ("不看了" if now["year"] else "也算进来"), "历史够长，可能看得出季节", 0.8, {"year": 1 - now["year"]}))
    if days >= 300:
        out.append(("所有记录一样看重" if now["half"] else "更看重近期的规律", "规律本身也可能在变", 0.6, {"half": 0 if now["half"] else 240}))
    return out


def moves(judge, trial, found, info):
    """针对发现列出改动。每个改动写明改什么、为什么。weight 越大越先试。"""
    recipe, board = trial["recipe"], judge.dev
    if recipe["model"] in ("rule", "program") or "members" in recipe:
        return []
    if recipe["model"] == "one":
        others = [n for n in dict.fromkeys(n for n, _ in judge.handy()) if n != recipe["form"]][:3]
        return [{"kind": "换数据:换列", "text": f"换成只看{n if '“' in n else f'“{n}”'}", "why": "看看哪一列单独用最准", "weight": 1.0 - 0.2 * i,
                 "recipe": change(recipe, use=[board.home(n)], form=n), "group": f"column:{n}"} for i, n in enumerate(others)]
    have, use = board.available(), recipe["use"]
    size = {f["key"]: f["size"] for f in found}
    word = {f["key"]: f["text"] for f in found}
    out = []

    def add(kind, text, why, weight, new, group):
        if digest(new) != digest(recipe):
            out.append({"kind": kind, "text": text, "why": why, "weight": weight, "recipe": new, "group": group})

    if recipe["model"] == "rhythm":
        for text, why, weight, more in _choices(board, recipe["params"]):
            add("换选择", text, why, weight, change(recipe, params=more), "knob:" + next(iter(more)))
        return out

    history = [b for b in ("level", "lag", "same", "roll") if b in have and b not in use]
    echo, stale = size.get("echo", 0), size.get("stale", 0)
    bias = max([f["size"] for f in found if f["key"] == "segment"], default=0)
    if len(history) > 1:
        add("加数据:历史", "加上过去的结果（最近几期、同期、近期平均）", word.get("echo", "还没用上过去的结果"),
            1.2 + 2 * echo + bias, change(recipe, use=[*use, *history]), "use")
    for b in history:
        extra = {"lag": 2 * echo, "roll": 1.5 * echo + stale, "same": bias, "level": 1.5 * bias}[b]
        add("加数据:" + b, f"加上{BLOCKS[b]}", word.get("echo") or "看看有没有帮助", 0.6 + extra, change(recipe, use=[*use, b]), "use")
    for b, base in (("cal", 0.6 + bias), ("late", 0.5), ("past", 0.6), ("pair", 0.5 if recipe["model"] != "smooth" else 0.1), ("raw", 0.6)):
        if b in have and b not in use and not (b == "raw" and "tidy" in use):
            add("加数据:" + b, f"加上{BLOCKS[b]}", "看看有没有帮助", base, change(recipe, use=[*use, b]), "use")
    if "tidy" in have and "tidy" not in use and "raw" in use:
        add("换数据:整理", f"改用{BLOCKS['tidy']}", "有的列缺数，有的列要比着看才有意义", 0.7, change(recipe, use=["tidy" if b == "raw" else b for b in use]), "use")
    for name in judge.parts:
        if name not in use:
            add("加数据:新部件", f"加上新写的线索“{judge.parts[name]['title']}”", judge.parts[name].get("why", "现有线索不够用"), 1.5,
                change(recipe, use=[*use, name]), "use")
    if judge.problem.kind in ("number", "stock") and board.t is not None and not recipe["track"] and recipe["model"] != "rule" and recipe["decide"] != "direct":
        add("跟踪误差", "跟着最近的误差随时修正", word.get("echo") or word.get("stale", "最近一直估低，接下来可能还会低"), 0.8 + 2 * echo + stale + size.get("lean", 0),
            change(recipe, track=True), "track")
    if judge.problem.kind in ("number", "stock") and info.get("positive"):
        if recipe["y"] == "plain":
            if info.get("skew", 0) > 0.8 and recipe["model"] != "smooth":
                add("变换:log", "改按倍数而不是差额来学", word.get("skew", "大小相差很多"), 0.7 + size.get("skew", 0), change(recipe, y="log"), "y")
            if board.t is not None and (info.get("series", 1) > 1 or abs(info.get("drift", 0)) > 0.05):
                add("变换:ratio", "先看每个对象自己的平时水平，再学高低变化", word.get("stale", "对象之间大小差别大，或水平在变"),
                    0.9 + stale + abs(info.get("drift", 0)), change(recipe, y="ratio"), "y")
    if board.t is not None and not recipe["recent"] and recipe["model"] not in ("near",):
        season = board.seasons[0] if board.seasons else 5
        for mult, text in ((8, "很"), (26, "较")):
            add("近期加权", f"{text}看重最近的记录", word.get("stale", "看看近期的记录是否更有参考价值"),
                0.45 + stale + abs(info.get("drift", 0)), change(recipe, recent=season * mult), "recent")
    empty = info.get("zeros", 0) if judge.problem.kind == "number" else 1 - info.get("hit", 1) if judge.problem.kind == "rank" else 0
    if empty > 0.3 and not recipe["two"] and recipe["y"] == "plain" and recipe["decide"] == "residual" and recipe["model"] in ("linear", "curve", "forest", "boost") and len(
            np.unique(board.y[:5000])) > 2:
        add("分两步", "先猜有没有，再猜有的话是多少", "大多数记录的结果是 0", 0.7 + 0.5 * empty, change(recipe, two=True), "two")
    if judge.problem.kind == "number" and recipe["model"] != "boost" and recipe["decide"] != "median":
        add("决策:median", "按中间水平估，不被少数大数带高", word.get("skew") or word.get("lean", "评分看的是平均差多少"),
            0.6 + size.get("skew", 0) + size.get("lean", 0), change(recipe, decide="median"), "decide")
    if recipe["model"] == "boost":
        if judge.problem.kind == "number" and recipe["loss"] == "mse":
            add("目标:mae", "改为直接减少平均误差，不被个别大数带着走", word.get("skew") or word.get("lean", "评分看的是平均差多少"),
                0.9 + size.get("lean", 0), change(recipe, loss="mae"), "loss")
            if info.get("positive"):
                add("目标:poisson", "改用适合“次数、件数”的学法", "结果是不会小于 0 的数", 0.45, change(recipe, loss="poisson"), "loss")
        if judge.problem.kind == "stock" and recipe["decide"] != "direct":
            add("决策:direct", "直接找出让总损失最小的数量", "多备和少备的损失不一样", 0.9, change(recipe, decide="direct"), "decide")
        if judge.problem.kind in ("number", "stock") and recipe["decide"] != "direct" and not recipe["base"] and board.t is None:
            add("串联:smooth", "先用平滑拼合抓大趋势，再逐层修正剩下的误差", word.get("segment", "两种办法前后接力"), 0.7 + stale, change(recipe, base="smooth"), "base")
            add("串联:linear", "先用加减法抓大趋势，再逐层修正剩下的误差", word.get("stale", "两种办法前后接力"), 0.5 + stale, change(recipe, base="linear"), "base")
    if recipe["model"] in ("linear", "curve") and not recipe["own"] and board.n > 300 and board.cats:
        add("各有规律", "让每个对象有自己的规律，例如各自的星期和促销变化", next((f["text"] for f in found if f["key"] == "segment"), "不同对象的变化方式可能不一样"),
            0.9 + bias, change(recipe, own=True), "own")
    keys = judge.problem.keys
    if recipe["model"] == "smooth" and not recipe["split"] and board.t is not None and len(keys) == 1 and keys[0] in board.cats and (
            2 <= len(board.series_names) <= 60 and board.n >= 150 * len(board.series_names)):
        add("各有规律", f"每个“{keys[0]}”单独学自己的规律", next((f["text"] for f in found if f["key"] == "segment"), "不同对象的变化方式可能不一样"),
            1.0 + bias, change(recipe, split=keys[0]), "split")
    if recipe["model"] == "boost" and recipe["repeat"] == 1 and board.n < 30000:
        add("多学几遍", "在略有不同的数据上学几遍，取平均", word.get("memorize", "减少碰巧学偏的影响"), 0.55 + 0.5 * size.get("memorize", 0),
            change(recipe, repeat=5), "repeat")
    if not recipe["split"] and board.n > 1200:
        for f in [f for f in found if f["key"] == "segment"][:2]:
            add("分情况", f"按“{f['by']}”分开学", f["text"], 0.35 + f["size"], change(recipe, split=f["by"]), "split")
    if board.t is not None:
        names = {n for b in use for n in board.block(b)[0]}
        for word_, group in (("季节", ["月份", "每月第几天", "年内位置1", "年内位置2"]), ("离节日远近", [n for n in names if n.startswith("距")])):
            group = [n for n in group if n in names]
            gone = [n for n in group if n in recipe["without"]]
            if group and len(gone) < len(group):
                add("去掉日历线索", f"不看“{word_}”", "历史不够长时，这类线索容易把碰巧当成规律", 0.55 + 0.5 * stale,
                    change(recipe, without=sorted({*recipe["without"], *group})), "without")
    if recipe["params"]:
        add("调参数", "自动试十几组参数，取最好的", word.get("memorize") or word.get("coarse") or "参数还是默认的",
            0.9 + size.get("memorize", 0) + size.get("coarse", 0), placeholder(recipe), "params")
    if len(board.block("raw")[0] if "raw" in have else []) > 5 or len(use) > 3:
        add("去掉干扰", "去掉帮不上忙的线索", word.get("memorize", "线索多，有些只会添乱"), 0.4 + size.get("memorize", 0),
            placeholder(recipe, "prune"), "without")
    return out


def placeholder(recipe, mark="tune"):
    """占位：真正的配方要先搜索才知道。"""
    return {**recipe, "todo": mark}


def useless(judge, recipe):
    """打乱某一列后成绩没有变差，说明这一列没有帮上忙。"""
    train, val = judge.folds[-1]
    model = fit(recipe, judge.dev, train[-8000:])
    val = val[-3000:]
    base = float(judge.rows(model.predict(judge.dev, val), judge.dev, val).mean())
    if recipe["model"] == "rhythm":
        return model.rhythm.weights(val)
    rng, harm = np.random.default_rng(2), {}
    for b in recipe["use"]:
        for name in judge.dev.block(b)[0]:
            if name in recipe["without"]:
                continue
            worse = []
            for _ in range(2):
                getattr(model, "inner", model).swap = (name, rng.permutation(val))
                now = float(judge.rows(model.predict(judge.dev, val), judge.dev, val).mean())
                worse.append(now / base - 1 if base > 0 else now)  # 原来一点没错，就直接看打乱以后错多少
            harm[name] = float(np.mean(worse))
    return harm


def drivers(judge, recipe, top=8):
    """哪些线索最重要。组合版本按各成员平均。"""
    from .parts import leaves

    total = {}
    parts = [r for r in leaves(recipe) if r["model"] != "rule"]
    for r in parts[:3]:
        for name, value in judge.call("useless", r).items():
            total[name] = total.get(name, 0) + max(0, value) / len(parts[:3])
    best = sorted(total.items(), key=lambda kv: -kv[1])[:top]
    whole = sum(max(0, v) for v in total.values()) or 1
    return [{"name": n, "share": v / whole} for n, v in best if v > 0]


def describe(recipe):
    """一句话说明这个版本是怎么做的。"""
    if "members" in recipe:
        inner = "、".join(dict.fromkeys(name_of(m) for m in recipe["members"]))
        if recipe["model"] == "mix":
            return f"把{inner}的结果按比例合在一起"
        return f"按“{recipe['by']}”分工：不同情况交给最擅长的版本（{inner}）"
    if recipe["model"] == "rule":
        return {"same": "参考最近几个周期同一时段的平均", "roll": "参考最近一段时间的平均", "last": "照抄最近一期", "median": "参考每个对象近期的中间水平",
                "level": "按总体平均水平估"}[recipe.get("form", "level")]
    if recipe["model"] == "one":
        name = recipe["form"]
        return "只看" + (name if "“" in name else f"“{name}”") + "，按高低来挑"
    if recipe["model"] == "program":
        turned = "、".join(f"{k}用 {v}" for k, v in recipe["params"].items() if k in recipe.get("knobs", {}) and v != recipe["knobs"][k][0])
        return f"针对这个问题专门写的办法“{recipe.get('title', '')}”" + (f"（{turned}）" if turned else "")
    if recipe["model"] == "rhythm":
        p = recipe["params"]
        extra = [t for t, on in (("每个钟点单独记水平", p["phase"]), ("用实际天气学、用预报来估", p["pairs"]), ("算上促销过后几天的影响", p["after"]),
                                 ("看一年里的高低", p["year"]), ("更看重近期", p["half"])) if on]
        return f"规律加水平：星期、促销、天气、节日各自的影响按{'差额' if p.get('add') else '倍数'}叠加，再加上慢慢移动的水平" + ("；" + "，".join(extra) if extra else "")
    bits = [name_of(recipe)]
    if recipe["split"]:
        bits.append(f"按“{recipe['split']}”分开学")
    if recipe["y"] == "ratio":
        bits.append("先看平时水平再学变化")
    if recipe["y"] == "log":
        bits.append("按倍数学")
    if recipe["recent"]:
        bits.append("更看重近期")
    if recipe["base"]:
        bits.append("先抓大趋势再修正")
    if recipe["own"]:
        bits.append("每个对象有自己的规律")
    if recipe["two"]:
        bits.append("先猜有没有再猜多少")
    if recipe["decide"] == "median":
        bits.append("按中间水平估")
    if recipe["track"]:
        bits.append("跟着最近的误差修正")
    if recipe["repeat"] > 1:
        bits.append(f"学 {recipe['repeat']} 遍取平均")
    known = [re.sub("（.*", "", BLOCKS[b]) for b in recipe["use"] if b in BLOCKS]
    return "，".join(bits) + "；用到：" + "、".join(known)


def name_of(recipe):
    if recipe["model"] == "boost" and recipe["decide"] == "direct":
        return "直接算该备多少"
    return {"rule": "旧例推算", "one": "只看一列", "linear": "线索加减法", "curve": "带弯的加减法", "near": "找相似的旧例子", "forest": "多个专家投票",
            "boost": "层层提问", "kernel": "平滑拟合", "smooth": "平滑拼合", "rhythm": "规律加水平", "program": "专用办法"}.get(recipe["model"], MODELS.get(recipe["model"], "组合"))
