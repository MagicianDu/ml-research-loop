"""提出候选方案，并为每个方案选定最简单、能跑的第一代版本。"""

from __future__ import annotations

from .parts import make


def quoted(name):
    return name if "“" in name else f"“{name}”"


def candidates(judge, info):
    """每个方案都说明思路、适合什么、为什么选或不选。"""
    b, p = judge.dev, judge.problem
    have = b.available()
    basic = [x for x in ("raw", "cal") if x in have]
    if p.time and "level" in have:
        basic.append("level")
    out, rows = [], info["rows"]

    def add(key, name, idea, suits, recipe=None, skip=None):
        out.append({"key": key, "name": name, "idea": idea, "suits": suits, "recipe": recipe, "skip": skip})

    if p.time and p.kind in ("number", "stock"):
        add("rule", "照旧例推算", "看上周同期或最近平均是多少，就照着估。", "规律稳定、变化少的情况。也是衡量其他方案的尺子。", judge.simple())
    else:
        add("rule", "只看总体比例", "不看任何线索，每个都按平均情况估。", "当作尺子，衡量其他方案有没有用。", make("rule", form="level"))
    if not basic:
        basic = have[:1]
    if not basic:
        return out
    # 结果要等很久才知道、读数却天天有的时候，读数就是最要紧的线索，第一代就用上
    if p.soon and p.wait and "late" in have:
        basic.append("late")
    if p.kind == "rank" and judge.handy():
        name, way = judge.handy()[0]
        add("one", "只看一列", f"只按{quoted(name)}{way}来挑，别的都不看。", "有一列本身就很说明问题的情况。也是人最容易照做的办法。", make("one", [b.home(name)], form=name))
    # 树自己会处理缺的数和悬殊的数，其他办法用整理过的列更合适
    neat = ["tidy" if x == "raw" and "tidy" in have else x for x in basic]
    # 时间一直往前走，曲线容易顺着趋势冲过头；历史不到两年时，也分不清季节和趋势
    trend = ["时间推移", "已有多少期记录", "提前了几期"] if p.time else []
    if p.time and b.seasons and (b.stamps.max() - b.stamps.min()).days < 730:
        trend += ["年内位置1", "年内位置2"]
    word = {"number": "数量", "stock": "需求", "class": "可能性", "rank": "价值"}[p.kind]
    add("linear", "线索加减法", f"给每条线索一个分量，加起来得到{word}。", "线索的作用简单直接、数据不多的情况。", make("linear", neat))
    add("boost", "层层提问", f"像一连串“如果…就…”的提问，逐步修正对{word}的估计。", "线索之间互相影响的情况，例如促销只在周末有效。",
        make("boost", basic, params={"rounds": 150, "leaves": 16} if rows < 3000 else {}))
    if p.kind == "stock":
        add("direct", "直接算该备多少", "不先预测需求，直接找出让总损失最小的数量。", "断货和积压的损失相差较大的情况。",
            make("boost", basic, decide="direct", params={"rounds": 150, "leaves": 16} if rows < 3000 else {}))
    add("forest", "多个专家投票", f"几百棵判断树各自估计{word}，再取平均。", "数据杂、异常多的情况，不容易学偏。", make("forest", basic),
        "记录太多，会很慢，先不用。" if rows > 60000 else None)
    add("curve", "带弯的加减法", "和加减法类似，但允许作用先升后降。", "线索的影响不是直线的情况，例如温度。", make("curve", neat),
        None if b.nums or p.time else "表里没有数字类的线索，用不上。")
    add("smooth", "平滑拼合", "每条线索画一条平滑的曲线，再加上少数两两配合，没用的自动去掉。", "线索的作用有弯有台阶、记录不多或有记错的情况。", make("smooth", [x for x in neat if x != "level"] or neat, without=trend, track=bool(p.time) and p.kind in ("number", "stock")),
        "记录太多，会很慢，先不用。" if rows > 60000 else None)
    if p.time and p.kind in ("number", "stock"):
        from .rhythm import suits

        add("rhythm", "规律加水平", "把星期、促销、天气的规律和慢慢移动的水平分开算，再合起来。", "按时间记录、规律和涨落混在一起的情况。", make("rhythm", [x for x in basic if x != "level"], params={"mate": int(b.vocab["seconds"] < 86400)}), suits(b) or None)
    add("near", "找相似的旧例子", "找出过去最像的几次，看当时的结果。", "历史里有很多相似情况的场合。", make("near", neat),
        "记录太多，会很慢，先不用。" if rows > 60000 else None)
    if p.kind != "stock":
        add("kernel", "平滑拟合", "用平滑的曲面贴合全部旧记录。", "记录少但质量好的情况。", make("kernel", neat),
            "记录超过 2500 条，优势不明显，先不用。" if rows > 2500 else None)
    return out
