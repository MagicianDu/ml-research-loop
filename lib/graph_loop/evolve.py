"""逐代演化。每一代：找错在哪里、有针对性地改、测试、决定留停或合成；最后合并各路长处。"""

from __future__ import annotations

import itertools
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np

from .diagnose import describe, diagnose, label, moves, name_of
from .experience import situation
from .explain import much
from .parts import SPACE, blend, calm, change, digest, half, leaves, recode, segment, soften
from .profile import segments
from .researcher import Quota, Researcher

TURNS = 12  # 只重学时，开关最多一共试几次
FAULTS = {"MemoryError": "内存不够用", "KeyError": "找不到要用的列或取值", "IndexError": "取数时超出了范围", "TypeError": "数据类型不对",
          "ZeroDivisionError": "除以了零", "LinAlgError": "方程解不出来"}


def crew(size):
    return ThreadPoolExecutor(size, initializer=calm)


@dataclass
class Version:
    id: str
    line: str
    gen: int
    recipe: dict
    parents: list
    title: str
    why: str
    move: str = ""
    group: str = ""
    status: str = "测试中"
    reason: str = ""
    trial: dict = field(default=None, repr=False)
    versus: dict = field(default=None)
    source: str = None

    @property
    def loss(self):
        return self.trial["loss"]


@dataclass
class Options:
    seconds: float = 240.0  # 只作保险。正常按代数和进步情况停止，同样的数据每次结果相同
    generations: int = 9
    width: int = 20
    room: int = 6  # 同时保留几条路线
    patience: int = 3  # 连续几代没进步就停
    pool: int = 14  # 合并时最多考虑几个版本
    workers: int = max(2, (os.cpu_count() or 4) - 2)
    diagnose: bool = True
    merge: bool = True
    cross: bool = True
    programs: int = 2  # 第一代里，大模型自己想的办法写几个
    propose: bool = True  # 由大模型提出解法、取舍算法库
    rounds: int = 3  # 育种几轮：大模型改父代的代码
    brood: int = 2  # 每轮生几个孩子
    looks: int = 4  # 写办法以前最多查几次数据；0 就是只凭数据说明直接写
    invent: bool = False  # 请大模型补单条线索。写整个办法更有用，默认不做
    rewrite: bool = False  # 只看错误摘要就反复改写。实测几乎没有进步，默认不做
    reviews: int = 0  # 验收以后，带着样外误差查数据、改进最好的专用办法，最多几轮；一轮下来专用办法自己的进步不到千分之三就停。第四套重放：花掉近一半的钱，误差只少 0.7%，默认不做
    seed: int = 0
    led: bool = False  # 由大模型主持研究：每种解法一位研究员连续做，另有一位独自做一份作对照
    budget: float = 20.0  # led 时，这道题一共最多花多少美元，到了就不再问大模型
    quota: Quota = Quota()  # led 时，每位研究员的次数、花费和时限


def _say(v):
    return {True: "是", False: "否", None: "不用"}.get(v, str(v)) if isinstance(v, (bool, type(None))) else str(v)


def _gap(loss, best):
    """和最好的差多少，说成一句话。差得很小时不写“差 0%”。"""
    if best == 0 < loss:
        return "最好的一点没错，它还有误差"
    behind = loss / best - 1 if best > 0 else 0
    return "和最好的几乎一样" if behind < .005 else f"误差比最好的高 {behind:.0%}"


def _than(gain):
    return "没有差别" if abs(gain) < 5e-4 else f"误差{'少' if gain > 0 else '多'}{much(gain)}"


def _tired(wrong):
    return f"用全部记录彩排时没跑成（{wrong}）。练习时每次只用一部分记录，所以没有发现；实际使用时会报错，不能交付"


def _peeked(odd):
    more = f"误差多出 {odd[1] / odd[0] - 1:.0%}" if odd[0] > 0 else "原来一点没错，这一次却有了误差"
    return f"把最早那段考题重演一遍，只给它截至那天的表，{more}。说明它的好成绩靠的是当时还不可能知道的信息，实际用起来没有这么准"


def _unseen(out):
    """复核的那段记录怎么称呼。同一张表上重来时已经看过，不能再说没人看过。"""
    return "留出来的" if (out["seen"] or {}).get("times") else "没人看过的"


def _fault(said):
    """代码的报错说成大白话，给页面用。办法自己写的中文原因照抄，里面可以夹几个英文列名；别的只说是哪一类，认不出就不猜。原文只告诉研究员。"""
    said = said.removeprefix("运行出错：")
    kind, _, own = said.partition(":")
    kind = kind.rpartition(".")[2]
    if not re.fullmatch(r"\w*(Error|Exception)", kind, re.ASCII):
        kind, own = "", said
    if own.startswith("退出码"):
        return "程序中途退出了"
    written = re.search(r"[\u4e00-\u9fff]", re.sub(r"'[^']*'|\"[^\"]*\"", "", own))  # 引号里的中文多半是表里的取值，不是它写的话
    if kind != "KeyError" and written and not re.search(r"[A-Za-z]\w*\s+[A-Za-z]|\w{31,}|Error|Exception", own, re.ASCII):  # 两个英文词连着就是英文句子；里面还包着一个报错的也不抄
        return own.strip()
    return FAULTS.get(kind, "程序报了错")


def _put(recipe, at, leaf):
    """把组合里第 at 个单个版本换成 leaf，其余不动。次序和 leaves 一样。"""
    if "members" not in recipe:
        return leaf if at == 0 else recipe
    members = []
    for m in recipe["members"]:
        members.append(_put(m, at, leaf))
        at -= len(leaves(m))
    return {**recipe, "members": members}


def _splits(recipe):
    """这个办法按哪些列分开看：组合里的分工，和单个办法自己的分开学。"""
    if "members" not in recipe:
        return {recipe.get("split")} - {None}
    own = {recipe["by"]} if recipe["model"] == "switch" else set()
    return own.union(*map(_splits, recipe["members"]))


class Evolution:
    """演化引擎。只接触开发数据；验收由裁判另行安排。"""

    def __init__(self, judge, info, *, experience=None, project="", options=None, sink=None, advisor=None):
        self.judge, self.info = judge, info
        self.experience, self.project = experience, project
        self.opt = options or Options()
        self.lock = threading.RLock()  # 几条线同时做时，改版本、换领头和向外报信都要先拿到它
        self.sink = self._queue(sink or (lambda event, item: None))
        self.advisor = advisor
        self.versions, self.lines, self.seen, self.past = {}, {}, {}, {}
        self.rng = np.random.default_rng(self.opt.seed)
        self.ids = itertools.count(1)
        self.gen = 0
        self.where = situation(info)
        self.log = []
        self.stop = lambda: False
        self.begin = time.perf_counter()
        self.rule = self.scout = None  # 尺子；探路的版本，给大模型的数据说明从它算出来
        self.advice = None  # 大模型对合并和验收的安排
        self.tested, self.swapped = {}, False  # 交付前彩排的结果；是不是因此换过版本
        self.found = []  # 大模型查到的规律，写给用户看
        self.alone, self.control, self.control_why = {}, None, ""  # 对照线的全部版本、其中领头的、没有对照的原因。都不参与演化
        self.researchers, self.studied = {}, []  # 每条线的研究员；方案路线在研究阶段交的、能跑的各版
        self.fell = ""  # 对照版不是它最好的一版时，写着为什么
        self.settled = None  # 定稿的结果
        self.before = None  # 只重学以后才有：换下来的裁判、重学以前的那一版、那时已有的版本
        if advisor is not None:
            advisor.budget = self.opt.budget if self.opt.led else None  # 查数据、提解法在 run 以前就做，那时也要管住

    # ---- 基础 ----
    def _queue(self, tell):
        """几条线同时报信时，一件一件来。"""
        def one(*said):
            with self.lock:
                tell(*said)
        return one

    def _version(self, line, recipe, parents, title, why, move="", group="", source=None, gen=None, aside=False):
        """登记一个版本。aside 是对照线的：单独存放，别的路线、合并和备用办法都碰不到它。"""
        with self.lock:
            v = Version(f"v{next(self.ids)}", line, self.gen if gen is None else gen, recipe, [p.id for p in parents], title, why, move, group, source=source)
            if aside:
                self.alone[v.id] = v
            else:
                self.versions[v.id] = v
                self.seen[digest(recipe)] = v.id
            self.sink("version", v)
        return v

    def _decide(self, v, status, reason):
        v.status, v.reason = status, reason
        self.sink("decision", v)

    def _try(self, v):
        """试跑一个版本，成绩写在它身上。跑不起来就没有成绩，只留下原因。"""
        try:
            v.trial = self.judge.trial(v.recipe)
            if not np.isfinite(v.loss):
                raise ValueError("结果不是有效的数")
        except (ValueError, ArithmeticError, KeyError, np.linalg.LinAlgError) as exc:
            v.trial, v.reason = None, f"跑不起来：{exc}"
        return v

    def _run(self, items):
        """并行测试。失败的版本停掉并留下原因，不影响其他路线。"""
        with crew(self.opt.workers) as pool:
            for v in pool.map(self._try, items):
                if v.trial is None:
                    self._decide(v, "停", v.reason)
        return [v for v in items if v.trial is not None]

    def best(self):
        return min(self.lines.values(), key=lambda v: v.loss)

    def spent(self):
        return time.perf_counter() - self.begin

    def _over(self, share=1.0):
        return self.spent() > self.opt.seconds * share or self.stop()

    # ---- 第一代 ----
    def first(self, plans):
        self.begin = getattr(self, "begin", time.perf_counter())
        self.gen = 1
        made = [self._version(c["key"], c["recipe"], [], c["name"], c["idea"], "第一代") for c in plans if not c["skip"] and c["recipe"]]
        done = self._run(made)
        if not done:
            raise RuntimeError("没有一个方案能跑起来")
        ranked = sorted(done, key=lambda v: v.loss)
        top = ranked[0]
        self.rule = next((v for v in done if v.recipe["model"] == "rule"), None)
        kept = []
        for v in ranked:
            v.versus = self.judge.versus(top.trial, v.trial)
            behind = v.loss / top.loss - 1 if top.loss > 0 else 0
            if v.recipe["model"] == "rule":
                self._decide(v, "对照", "留作尺子，衡量后面的版本有没有用" if v is not top else "目前最好的就是它，后面的版本要先超过它")
                continue
            room = self.opt.room if behind < 0.35 else 2
            if len(kept) < room:
                kept.append(v)
                self._decide(v, "留", "目前最好" if v is top else f"{_gap(v.loss, top.loss)}，先留着看能不能改好")
            else:
                self._decide(v, "停", f"{_gap(v.loss, top.loss)}，把力气集中到前面几条路线")
        self.lines = {v.line: v for v in kept} or {top.line: top}
        self.history = {name: [v] for name, v in self.lines.items()}
        return ranked

    def _resume(self, seeds):
        self.gen = 1
        made = [self._version(s["line"], s["recipe"], [], s["title"], s["why"], "继续", source=s.get("ref")) for s in seeds]
        rule = self._version("rule", self.judge.simple(), [], "照旧例推算", "留作尺子", "第一代")
        done = self._run([*made, rule])
        self.rule = rule if rule in done else None
        made = [v for v in made if v in done]
        if not made:
            raise RuntimeError("选定的版本在新的条件下跑不起来")
        if self.rule:
            self._decide(rule, "对照", "留作尺子，衡量后面的版本有没有用")
        for v in made:
            self._decide(v, "留", "从你选的版本继续")
        self.lines = {v.line: v for v in made}
        self.history = {v.line: [v] for v in made}
        return min(made, key=lambda v: v.loss)

    # ---- 每一代 ----
    def generation(self):
        self.gen += 1
        budget = self._share()
        pending = []
        heads = list(self.lines.items())
        with crew(self.opt.workers) as pool:
            results = list(pool.map(lambda kv: diagnose(self.judge, kv[1].trial, self.info) if self.opt.diagnose else [], heads))
        for (name, head), found in zip(heads, results):
            head.found = found
            self.sink("diagnosis", head)
            if head.recipe["model"] == "program":
                options = self._turn(head)
                options += [{"kind": "改写", "text": f"{getattr(self.advisor, 'name', '大模型')}按剩下的错误改了一版", "why": found[0]["text"] if found else "看还能不能更好",
                            "weight": 2.0, "recipe": {**head.recipe, "todo": "rewrite"}, "group": "program"}] if self.opt.rewrite and self._can_ask() else []
            else:
                options = moves(self.judge, head.trial, found, self.info)
            options += self._borrow(name, head)
            fresh = [m for m in options if "todo" in m["recipe"] or digest(m["recipe"]) not in self.seen]
            fresh = [m for m in fresh if not ("todo" in m["recipe"] and (name, m["kind"], digest(head.recipe)) in self.log)]
            for m in fresh:
                boost, note = (1.0, None)
                if self.experience is not None:
                    boost, note = self.experience.prior(self.project, self.where, head.recipe["model"], m["kind"])
                m["score"] = (m["weight"] if self.opt.diagnose else 1.0) * boost * (1 + 0.05 * self.rng.random())
                if not self.opt.diagnose:
                    m["score"] = self.rng.random()
                if note:
                    m["why"] += f"。经验：{note}"
            fresh.sort(key=lambda m: -m["score"])
            chosen, groups = [], {}
            for m in fresh:
                if len(chosen) >= budget[name]:
                    break
                if groups.get(m["group"], 0) >= max(2, budget[name] // 2):
                    continue
                groups[m["group"]] = groups.get(m["group"], 0) + 1
                chosen.append(m)
            pending += [(name, head, m) for m in chosen]
        if not pending:
            return False
        made = []

        def ready(item):
            _, head, m = item
            todo = m["recipe"].get("todo")
            return m["recipe"] if todo is None else self._tune(head) if todo == "tune" else self._prune(head) if todo == "prune" else self._ask(last=head)
        with crew(self.opt.workers) as pool:
            recipes = list(pool.map(ready, pending))
        for (name, head, m), recipe in zip(pending, recipes):
            if "todo" in m["recipe"]:
                self.log.append((name, m["kind"], digest(head.recipe)))
                if recipe is None or digest(recipe) in self.seen:
                    continue
            made.append(self._version(name, recipe, [head, *m.get("from", [])], m["text"], m["why"], m["kind"], m["group"]))
        made = self._run(made)
        moved = False
        for name, head in list(self.lines.items()):
            moved |= self._settle(name, head, [v for v in made if v.line == name])
        self._drop()
        return moved

    def _share(self):
        """最近有进步、离最好成绩近的路线多分一些。每条至少试两个改动。"""
        best = self.best().loss
        weight = {}
        for name, head in self.lines.items():
            path = self.history[name]
            gain = max(0.0, 1 - path[-1].loss / path[-2].loss) if len(path) > 1 and path[-2].loss > 0 else 0.05
            weight[name] = np.exp(-12 * (head.loss / best - 1 if best > 0 else 0)) * (0.5 + min(1.0, 10 * gain))
        total = sum(weight.values())
        share = {n: max(2, int(round(self.opt.width * w / total))) for n, w in weight.items()}
        for name, head in self.lines.items():
            if head.recipe["model"] == "program":  # 有的专用办法跑得慢，按剩下的时间决定试几个
                left = self.opt.seconds * 0.85 - self.spent()
                share[name] = min(max(share[name], self.opt.width // 2), max(2, int(left / 3 / max(0.5, head.trial["seconds"]))))
        return share

    def _borrow(self, name, head):
        """把别的路线上已经见效的改动搬过来。"""
        if not self.opt.cross or head.recipe["model"] in ("program", "rhythm", "one"):
            return []
        out = []
        for other, path in self.history.items():
            if other == name:
                continue
            for v in path[1:]:
                if v.group not in ("use", "y", "recent", "without", "own", "track") or v.group == "own" and head.recipe["model"] not in ("linear", "curve") or head.recipe[v.group] == v.recipe[v.group]:
                    continue
                value = v.recipe[v.group]
                if v.group == "use":
                    value = [*head.recipe["use"], *[b for b in value if b not in head.recipe["use"]]]
                new = change(head.recipe, **{v.group: value})
                if digest(new) != digest(head.recipe):
                    out.append({"kind": "借鉴:" + v.move.split(":")[0], "text": f"借用“{name_of(v.recipe)}”那条路线见效的改动：{v.title}",
                                "why": f"在那条路线上让误差少了 {v.versus['gain']:.1%}", "weight": 0.8, "recipe": new,
                                "group": v.group, "from": [v]})
        return out

    def _settle(self, name, head, made):
        """决定留、停或合成。同一代试得越多，门槛越高。"""
        if not made:
            return False
        good = []
        for v in made:
            v.versus = self.judge.versus(head.trial, v.trial, tries=len(made))
            if self.experience is not None:
                self.experience.learn(self.project, self.where, head.recipe["model"], v.move, v.versus["better"], v.versus["gain"])
            # 换选择不会让办法变复杂，两边本来都说得通，选测出来更准的就好；其他改动要有把握才留
            if v.versus["better"] or v.group.startswith("knob:") and head.recipe["model"] == "program" and v.versus["gain"] > 1e-3:
                good.append(v)
            elif v.versus["gain"] > 0:
                self._decide(v, "停", f"看起来好 {v.versus['gain']:.1%}，但差别小到可能是碰巧" if v.versus["gain"] >= 5e-4 else "没有差别")
            else:
                self._decide(v, "停", f"没变好，误差反而多了{much(v.versus['gain'])}" if v.versus["gain"] < -5e-4 else "没有差别")
        if not good:
            return self._pool_hints(name, head, made)
        good.sort(key=lambda v: v.loss)
        winner = good[0]
        helpers, groups = [], {winner.group}
        for v in good[1:]:
            if v.group not in groups and v.group != "params":
                helpers.append(v)
                groups.add(v.group)
        if helpers:
            # 同一代里互不冲突的几个有效改动，合成到一个版本
            sets = [helpers] + ([helpers[:2]] if len(helpers) > 3 else [])
            tries = []
            for some in sets:
                recipe = self._join(winner.recipe, some)
                if digest(recipe) not in self.seen:
                    both = self._version(name, recipe, [winner, *some], "合成这一代有效的改动",
                                         "、".join(v.title for v in [winner, *some]) + "，各自都有用", "合成", "mixed")
                    tries.append((both, some))
            ran = self._run([both for both, _ in tries])
            tries = sorted(((both, some) for both, some in tries if both in ran), key=lambda t: t[0].loss)
            for i, (both, some) in enumerate(tries):
                both.versus = self.judge.versus(winner.trial, both.trial)
                if i or both.loss >= winner.loss:
                    self._decide(both, "停", "合在一起反而没有更好" if both.loss >= winner.loss else "有用，但不如另一种合法")
            if tries and tries[0][0].loss < winner.loss:
                both, some = tries[0]
                for v in [*some, winner]:
                    self._decide(v, "合成", f"误差少了 {v.versus['gain']:.1%}，已并入下一站")
                for v in good[1:]:
                    if v not in some:
                        self._decide(v, "停", f"有用，误差少了 {v.versus['gain']:.1%}，但合在一起时没有用上")
                both.versus = self.judge.versus(head.trial, both.trial, tries=len(made))
                self._decide(both, "留", f"合起来比上一代误差少 {both.versus['gain']:.1%}")
                self.lines[name] = both
                self.history[name] += [winner, both]
                return True
        for v in good[1:]:
            self._decide(v, "停", f"有用，误差少了 {v.versus['gain']:.1%}，但不如“{winner.title}”")
        self._decide(winner, "留", f"误差比上一代少 {winner.versus['gain']:.1%}" + ("" if winner.versus["better"] else "。差别不大，但两种写法一样简单，选更准的"))
        self.lines[name] = winner
        self.history[name].append(winner)
        return True

    def _turn(self, head):
        """专用办法里留出来的选择，逐个换一换。这一步只用本机计算，不再问大模型。"""
        out = []
        for k, values in head.recipe.get("knobs", {}).items():
            now = head.recipe["params"].get(k, values[0])
            out += [{"kind": "换选择", "text": f"把“{k}”从 {_say(now)} 换成 {_say(v)}", "why": "写办法时留出来的选择，由测试来定", "weight": 1.0 - 0.1 * i,
                     "recipe": change(head.recipe, params={k: v}), "group": "knob:" + k} for i, v in enumerate(x for x in values if x != now or type(x) is not type(now))]
        return out

    @staticmethod
    def _join(base, versions):
        """把几个互不冲突的改动合到一个配方里。"""
        fields, params = {}, {}
        for v in versions:
            if v.group.startswith("knob:"):
                params[v.group[5:]] = v.recipe["params"][v.group[5:]]
            elif v.group == "params":
                params.update(v.recipe["params"])
            else:
                fields[v.group] = v.recipe[v.group]
        return change(base, params=params, **fields)

    def _pool_hints(self, name, head, made):
        """单个改动都太小、分不清是不是碰巧时，把方向一致的合在一起再测一次。"""
        hints, groups = [], set()
        for v in sorted(made, key=lambda v: v.loss):
            if v.versus["gain"] > 1e-3 and v.group not in groups:
                hints.append(v)
                groups.add(v.group)
        if len(hints) < 2:
            return False
        recipe = self._join(head.recipe, hints)
        if digest(recipe) in self.seen:
            return False
        both = self._version(name, recipe, hints, "把几个小改动合在一起", "单个看差别太小，合起来再测一次：" + "、".join(v.title for v in hints), "合成", "mixed")
        if not self._run([both]):
            return False
        both.versus = self.judge.versus(head.trial, both.trial, tries=2)
        if not both.versus["better"]:
            self._decide(both, "停", f"合起来误差{'少' if both.versus['gain'] >= 0 else '多'}{much(both.versus['gain'])}，分不清是不是碰巧")
            return False
        for v in hints:
            self._decide(v, "合成", f"单个差别小（{v.versus['gain']:.1%}），已并入下一站")
        self._decide(both, "留", f"合起来比上一代误差少 {both.versus['gain']:.1%}")
        self.lines[name] = both
        self.history[name].append(both)
        return True

    def _drop(self):
        """差得远又没有进步的路线停掉，至少留两条不同的。"""
        if self.gen < 3 or len(self.lines) <= 2:
            return
        best = self.best()
        ranked = sorted(self.lines.items(), key=lambda kv: kv[1].loss)
        for name, head in ranked[2:]:
            behind = head.loss / best.loss - 1 if best.loss > 0 else 0
            if behind > 0.12 and head.recipe["model"] != "program":
                self._decide(head, "停", f"改了几代，{_gap(head.loss, best.loss)}")
                self.lines.pop(name)

    # ---- 参数和清理 ----
    def _tune(self, head, tries=14):
        """便宜的自动调参：先用一小段数据试一批，再把最好的两组完整测试。"""
        space, base = SPACE[head.recipe["model"]], head.recipe["params"]
        small = self.judge.dev.n < 1500
        options = [{}]
        for i in range(tries):
            params = {}
            for k, (low, high, log, whole) in space.items():
                if i % 3 == 0 or self.rng.random() < 0.6:
                    if log:
                        spread = np.log(high / low)
                        near = np.log(base[k]) + self.rng.normal() * spread * 0.18
                        value = np.exp(near if i % 3 else np.log(low) + spread * self.rng.random())
                    else:
                        value = base[k] + self.rng.normal() * (high - low) * 0.25 if i % 3 else low + (high - low) * self.rng.random()
                    value = float(np.clip(value, low, high))
                    params[k] = int(round(value)) if whole else float(f"{value:.4g}")
            options.append(params)
        recipes = {digest(r): r for r in (change(head.recipe, params=o) for o in options)}

        def quick(r):
            try:
                return self.judge.trial(r, fast=not small)["loss"], r
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                return np.inf, r
        with crew(self.opt.workers) as pool:
            scored = sorted(pool.map(quick, recipes.values()), key=lambda p: p[0])
        own = digest(head.recipe)
        top = [r for s, r in scored[:3] if digest(r) != own and np.isfinite(s)][:2]
        if not top:
            return None
        return min(top, key=lambda r: self.judge.trial(r)["loss"])

    def _prune(self, head):
        harm = self.judge.call("useless", head.recipe)
        bad = [n for n, v in harm.items() if v <= 2e-4]
        if not bad or len(bad) == len(harm):
            return None
        return change(head.recipe, without=sorted({*head.recipe["without"], *bad}))

    # ---- 请大模型写专用办法 ----
    def _can_ask(self):
        return self.advisor is not None and self.advisor.calls < self.advisor.limit and (not self.opt.led or self.advisor.cost < self.opt.budget)

    def _ask(self, last=None, others_made=(), plan=None):
        """大模型看的是整理好的说明，不是原始数据。写出来的办法和别的路线一样，由同一个裁判打分。"""
        more = {"plan": plan} if plan else {}
        return self._wait(self.advisor.program, None if last is None else last.trial, getattr(last, "found", ()), [(v.title, v.why, v.loss) for v in others_made], **more)

    def wrong(self, exc):
        """一步没做成，提醒里写的原因。大模型没回应都是 RuntimeError；新做法里别的错带上是哪一类，上页面时才认得出是代码的毛病。"""
        said = str(exc)
        return (f"{type(exc).__name__}: {said}" if said and self.opt.led and not isinstance(exc, RuntimeError) else said or type(exc).__name__)[:300]

    def _wait(self, ask, *more, clock=True, **named):
        with self.lock:
            tried = [v for v in self.versions.values() if v.trial is not None]
        plain = [v for v in tried if v.recipe["model"] not in ("program", "rule")]
        best = self.scout or min(plain or tried, key=lambda v: v.loss).trial
        others = [(v.title, v.loss) for v in ([self.rule] if self.rule and self.rule.trial else [])]
        begin = time.perf_counter()
        self.advisor.stop = lambda: self.stop()
        try:
            return ask(self.judge, self.info, best, others, *more, **named)
        except Exception as exc:  # noqa: BLE001  大模型出什么错都不该拖垮整次演化，其他路线照常走
            if self.stop():
                return None  # 是用户自己按的停，不用再提醒一遍
            self.sink("note", {"title": f"{self.advisor.name} 有一步没做成", "text": self.wrong(exc)})
            return None
        finally:
            if clock:
                self.sink("busy", None)
                self.begin += time.perf_counter() - begin  # 等大模型的时间不占演化的时限

    # ---- 大模型：查数据、提方案、写第一代 ----
    def study(self, plans):
        """先跑一个探路的版本，再由大模型自己写查询，看了结果再决定还要查什么。"""
        rough = next((c["recipe"] for c in plans if c["key"] == "boost" and not c["skip"]), None) or self.judge.simple()
        self.scout = self.judge.trial(rough)
        if self.opt.looks and self._can_ask():
            self.sink("busy", f"正在等 {self.advisor.name} 查数据、找规律")
            self._wait(self.advisor.look, self.opt.looks)

    def propose(self, plans):
        """大模型从算法库里取舍，再加上自己想的解法。至少留三种现成的，免得把路走窄。"""
        ready = [c for c in plans if not c["skip"] and c["key"] != "rule"]
        got = None
        if self.opt.propose and self._can_ask():
            self.sink("busy", f"正在等 {self.advisor.name} 提出解法")
            got = self._wait(lambda judge, info, trial, others: self.advisor.propose(judge, info, trial, ready))
        if not got:
            return plans
        left = len(ready)
        for c in ready:
            use, why = got["library"].get(c["key"], (True, ""))
            if why:
                c["why"] = why
            if not use and left > 3:
                c["skip"], left = f"{self.advisor.name} 判断这次不合适：{why or '和这个问题对不上'}", left - 1
        names = ["program", *(f"program{n}" for n in range(2, 9))]
        plans += [{"key": k, "name": o["name"], "idea": o["idea"], "suits": o["suits"], "recipe": None, "skip": None, "plan": o} for k, o in zip(names, got["own"][: self.opt.programs])]
        self.found = got["found"]
        return plans

    def _special(self, plans=()):
        """第一代里的专用办法：大模型按自己提的解法写代码，几个同时写。没有提解法，就写一个是一个，每个换一个思路。"""
        own = [c for c in plans if c.get("plan")]
        if own:
            self.sink("busy", f"正在等 {self.advisor.name} 写自己想出来的 {len(own)} 个办法")
            begin = time.perf_counter()
            with crew(len(own)) as pool:
                recipes = list(pool.map(lambda c: self._wait(lambda *a: self.advisor.program(*a, plan=c["plan"]), clock=False), own))
            self.begin += time.perf_counter() - begin
            self.sink("busy", None)
            for c, recipe in zip(own, recipes):
                if recipe is not None:
                    self._enter(c["key"], recipe)
            return
        made = []
        if self.opt.programs and self.opt.looks and self._can_ask() and not self.advisor.seen:
            self.sink("busy", f"正在等 {self.advisor.name} 想清楚要先查什么")
            self._wait(self.advisor.look, self.opt.looks)
        for n in range(self.opt.programs):
            if not self._can_ask():
                break
            self.sink("busy", f"正在等 {self.advisor.name} 写" + ("一个专用办法" if n == 0 else "另一个思路不同的办法"))
            recipe = self._ask(others_made=made)
            if recipe is None:
                break
            v = self._enter("program" if n == 0 else f"program{n + 1}", recipe)
            if v is not None:
                made.append(v)

    def _enter(self, line, recipe):
        """专用办法进场：和别的第一代一样测试，另开一条路线。"""
        if digest(recipe) in self.seen:
            return None
        v = self._version(line, recipe, [], recipe["title"], recipe["why"], "第一代")
        if not self._run([v]):
            return None
        top = self.best()
        v.versus = self.judge.versus(top.trial, v.trial)
        behind = v.loss / top.loss - 1 if top.loss > 0 else 0
        self._decide(v, "留", f"比目前最好的误差少 {-behind:.0%}" if behind < 0 else f"{_gap(v.loss, top.loss)}，思路不同，留着合并时用")
        self.lines[line], self.history[line] = v, [v]
        self.root = min(self.root, v, key=lambda x: x.loss)
        return v

    # ---- 由大模型主持研究 ----
    @property
    def control_cost(self):
        """对照线那段对话花了多少美元，包括以后叫它改的那一次。"""
        return self.researchers["control"].cost if "control" in self.researchers else 0.0

    def research(self, plans):
        """每种解法请一位研究员连续研究，同时由同一个大模型独自做一份作对照。几条线一起做，互不相看。

        没提出解法，就开几位不带解法的。已经有对照版、或已经写明为什么没有，就不再做对照线。"""
        own = [c for c in plans if c.get("plan")] or [{"key": f"program{n}" if n > 1 else "program"} for n in range(1, self.opt.programs + 1)]
        lone = self.control is None and not self.control_why
        if not own and not lone:
            return
        self._hire(own, lone)

        def work(line):
            self._speak(line)
            r = self.researchers[line]
            try:
                if r.run() is None and not r.alone:
                    raise RuntimeError(f"“{r.line}”这条路线没有交出能跑的版本：{r.excuse}")
            finally:
                self._jot(line, self._head(line))
        advisor, begin = self.advisor, time.perf_counter()
        self.sink("busy", f"正在等 {advisor.name} " + (f"研究 {len(own)} 种解法" if own else "") + ("，同时" if own and lone else "") + ("独自做一份作对照" if lone else ""))
        heard, advisor.heard = advisor.heard, self._queue(advisor.heard)
        try:
            with crew(len(self.researchers)) as pool:
                list(pool.map(lambda line: self._wait(lambda *_: work(line), clock=False), self.researchers))
        finally:
            advisor.heard = heard
        self.begin += time.perf_counter() - begin
        self.sink("busy", None)
        # 哪条线先交是碰运气的。做完以后按解法的先后重新排好，后面派活、写提示词才不会每次不一样
        place = {c["key"]: n for n, c in enumerate(own)}
        self.versions = dict(sorted(self.versions.items(), key=lambda kv: place.get(kv[1].line, -1)))
        for line in [k for k in place if k in self.lines]:
            self.lines[line], self.history[line] = self.lines.pop(line), self.history.pop(line)
        self.studied = [v for v in self.versions.values() if v.line in place and v.trial is not None]
        self.root = min([self.root, *(self.history[k][0] for k in place if k in self.history)], key=lambda v: v.loss)
        self.gen = max(v.gen for v in (*self.versions.values(), *self.alone.values()))
        if lone and self.control is None:
            r = self.researchers["control"]
            self.control_why = ("你按停的时候" if r.ended == "你按了停" else r.excuse or "中途出了错") + "，还没有交出能跑的版本"

    def _speak(self, line):
        """接下来这个线程里说的话算哪条线的。几条线同时做，工作记录里要看得出“想法”是谁的。"""
        self.advisor._mine.line = line

    def _hire(self, own, lone):
        """每条线一位研究员。整题剩的钱不够每人一份时平分，各条线仍然一样多。"""
        ready = sorted((v for v in self.versions.values() if v.trial is not None), key=lambda v: v.loss)
        each = min(self.opt.quota.budget, round((self.opt.budget - self.advisor.cost) / (len(own) + lone), 2))
        same = {"quota": replace(self.opt.quota, budget=each), "desk": threading.Semaphore(2)}
        if lone:
            self.researchers["control"] = Researcher(self.advisor, self.judge, self.info, alone=True, score=self._scorer("control"), **same)
        for n, c in enumerate(own, 1):
            r = Researcher(self.advisor, self.judge, self.info, alone=False, score=self._scorer(c["key"]), trial=ready[0].trial, plan=c.get("plan"),
                           known="\n".join(f"- {v.title}：{v.loss:.4g}" for v in ready), **same)
            r.line = r.line if r.plan else f"方案{n}"
            self.researchers[c["key"]] = r

    def _head(self, line):
        return self.control if line == "control" else self.lines.get(line)

    def _scorer(self, line):
        """给一条线打分的那一方。返回的 score 交给这条线的研究员：试跑，记到图上，写一份成绩单。

        更好的才换领头，没有更好的也留在图上；instead 为真时不看成绩，直接顶替。同一条线交过的代码不重算，别的线交过一样的各记各的。"""
        alone, mine = line == "control", {}  # 代码编号 → 这条线交过的那一版
        top = None if alone else min((v for v in self.versions.values() if v.trial is not None), key=lambda v: v.loss)  # 现成算法里最好的

        def score(recipe, instead=False):
            head, v = self._head(line), mine.get(recipe["id"])
            fresh = v is None
            if fresh:
                v = self._version(line, recipe, [head] if head else [], recipe["title"], recipe["why"], "自己做" if alone else "研究" if mine else "第一代",
                                  gen=len(mine) + 1, aside=alone)
                mine[recipe["id"]] = v
                if self._run([v]):
                    try:
                        v.found = diagnose(self.judge, v.trial, self.info)
                    except Exception:  # noqa: BLE001  没查成就当作没有发现，不能因此丢掉刚跑通的一版
                        v.found = []
                    self.sink("diagnosis", v)
            if v.trial is None:
                self._jot(line, v)
                return None, v.reason
            if not fresh and not instead:
                return head, f"和之前交过的“{v.title}”代码一模一样，没有重新算，成绩还是 {v.loss:.4g}"
            if head is None and top is not None:
                v.versus = self.judge.versus(top.trial, v.trial)
            elif head is not None and head is not v:
                v.versus = self.judge.versus(head.trial, v.trial)
            lead = instead or head is None or v.loss < head.loss
            with self.lock:
                if lead and alone:
                    self.control = v
                elif lead and v is not head:
                    self.lines[line], self.history[line] = v, [*self.history.get(line, []), v]
                self._decide(v, "留" if lead else "停", self._ruling(v, head, top, instead))
            self._jot(line, v)
            return v if lead else head, self._card(v, head, top)
        return score

    @staticmethod
    def _ruling(v, head, top, instead):
        """这一版留或停的理由，写在图上给用户看。"""
        if instead:
            return "按交付前的检查改的一版，不看成绩，直接顶替原来的"
        if head is None and top is None:
            return "它独自交的第一版，留作对照"
        if head is None:
            behind = v.loss / top.loss - 1 if top.loss > 0 else 0
            return f"比现成算法里最好的误差少 {-behind:.0%}" if behind <= -.005 else f"{_gap(v.loss, top.loss)}，接着改"
        gain = v.versus["gain"]
        if v.loss < head.loss:
            return f"和上一个最好的比，{_than(gain)}" + ("" if v.versus["better"] else "。差别不大，可能是碰巧，先用测出来更准的")
        return f"没变好，误差反而多了{much(gain)}" if gain < -5e-4 else "没有差别"

    def _card(self, v, head, top):
        """给研究员看的成绩单，只写练习数据算出来的话。对照线没有 top，不提现成算法。第一行也会念给用户听。"""
        t, dev = v.trial, self.judge.dev
        first = f"成绩 {v.loss:.4g}（越小越好）"
        if head is not None and head is not v:
            close = abs(v.versus["gain"]) >= 5e-4 and v.versus["low"] <= 0 <= v.versus["high"]
            first += f"，和之前最好的“{head.title}”（{head.loss:.4g}）比，{_than(v.versus['gain'])}" + ("，差别在误差范围内，可能是碰巧" if close else "")
        each = [float(self.judge.rows(t["pred"][here], dev, t["idx"][here], t["fold"][here]).mean()) for here in (t["fold"] == f for f in np.unique(t["fold"]))]
        return "\n".join([first, ("各段成绩（从早到晚）：" if dev.t is not None else "各份成绩：") + "、".join(f"{x:.4g}" for x in each),
                          f"反复练习一共用了 {t['seconds']:.1f} 秒", "主要错误：" + ("；".join(f["text"] for f in v.found[:6]) or "没有明显的集中错误"),
                          *([f"现成算法里最好的是“{top.title}”，成绩 {top.loss:.4g}"] if top else [])])

    def _jot(self, line, v):
        """把这条线眼下的研究笔记、次数和花费记到图上。"""
        r = self.researchers.get(line)
        if r is not None and v is not None:
            self.sink("notes", {"version": v, "notes": dict(r.notes), "looks": r.looks, "tries": r.tries, "cost": r.cost})

    def adopt(self, recipe, title, why, source=None):
        """接着旧分支做时，把原来的对照版请回来，不重做。跑不起来就写明原因，返回 None。"""
        v = self._version("control", recipe, [], title, why, "自己做", source=source, gen=1, aside=True)
        if not self._run([v]):
            self.control_why = "原来的对照版在新的条件下跑不起来"  # 报错的原文留在版本自己的理由里
            return None
        self._decide(v, "留", "原来的对照版，请回来接着作对照")
        self.control, self.control_why = v, ""
        return v

    def breed(self):
        """育种：大模型改父代的代码，进化算法管选择和淘汰。"""
        from .breed import Breeder

        if self.opt.rounds and self._can_ask() and any(v.recipe["model"] == "program" for v in self.lines.values()):
            for _ in range(2):  # 先把第一代留出来的选择调一调，父代的底子好，孩子才好
                if self._over(0.85) or not self.generation():
                    break
            self.breeder = Breeder(self, self.opt.rounds, self.opt.brood, drafts=self.studied, whose="几条路线" if self.opt.led else "")
            self.breeder.run()

    def arrange(self):
        """合并以前，由大模型看各条路线各自强在哪里，定怎样分工、验收时要单独检查什么。只问一次。"""
        from .breed import strengths
        from .profile import segments

        self.advice = {"switch": [], "check": [], "why": ""}
        groups = segments(self.judge.dev)
        if not self.opt.propose or not self._can_ask() or not groups or len(self.lines) < 2:
            return
        ranked = sorted(self.lines.values(), key=lambda v: v.loss)[:5]
        living = "\n".join(f"- “{v.title}”：{describe(v.recipe)}，成绩 {v.loss:.4g}" + (f"。和第一名比：\n{more}" if i and (more := strengths(self.judge, ranked[0], v, 5)) else "") for i, v in enumerate(ranked))
        self.sink("busy", f"正在等 {self.advisor.name} 定怎样合并、验收查什么")
        self.advice = self._wait(lambda judge, info, trial, others: self.advisor.merge(judge, info, trial, living + ("\n（和第一名比时，甲是第一名，乙是这一个）" if len(ranked) > 1 else ""), groups)) or self.advice

    # ---- 合并 ----
    def combine(self):
        """各路线取长补短。权重在一部分数据上学，在另一部分上比，避免自己给自己打分。"""
        if self.advice is None and self.advisor is not None:
            self.arrange()
        pool = list(self.lines.values())
        extra = sorted((v for v in self.versions.values() if v.trial is not None and v not in pool and v is not self.rule and "members" not in v.recipe),
                       key=lambda v: v.loss)
        def sort(v):
            return tuple(v.recipe.get(k) for k in ("model", "decide", "y", "track", "base", "split", "id"))
        kinds = {sort(v) for v in pool}
        for v in extra:
            kind = sort(v)
            if len(pool) >= self.opt.pool:
                break
            if kind not in kinds and v.loss < 1.5 * self.best().loss:
                pool.append(v)
                kinds.add(kind)
        best = self.best()
        # 简单规则有时就是最好的办法，合并时它和别的路线平起平坐
        if self.rule is not None and self.rule.trial is not None and self.rule not in pool and self.rule.loss < 1.1 * best.loss:
            pool.append(self.rule)
            best = min(best, self.rule, key=lambda v: v.loss)
        if len(pool) < 2:
            return best
        self.gen += 1
        trials = [v.trial for v in pool]
        fold = trials[0]["fold"]
        folds = np.unique(fold)
        plans = []
        mix = self._cross(trials, folds, fold, self._mix)
        # 对照也只用同样的旧数据来挑“最好的一个”，两边条件才一样
        solo = self._cross(trials, folds, fold, self._solo)
        plans.append(("mix", "按比例合在一起", "不同办法的错误会互相抵消", mix, None))
        told = (self.advice or {}).get("switch")  # 大模型说了按什么分工，就只试那几种，少试少碰巧
        for by in told or segments(self.judge.dev):
            groups = segment(self.judge.dev, by)[trials[0]["idx"]]
            count = np.unique(groups, return_counts=True)[1]
            if len(count) <= 12 and count.min() >= 30 and self.judge.problem.kind != "rank":
                plans.append(("switch", f"按“{by}”分工", "不同情况下最准的办法不一样", self._cross(trials, folds, fold, lambda t, m, g=groups: self._switch(t, m, g)), by))
        scored = []
        for form, title, why, pred, by in plans:
            keep = np.isfinite(pred if pred.ndim == 1 else pred[:, 0])
            idx = trials[0]["idx"]
            ours = self.judge.rows(pred[keep], self.judge.dev, idx[keep], fold[keep])
            theirs = self.judge.rows(solo[keep], self.judge.dev, idx[keep], fold[keep])
            # “按比例合在一起”是事先定好的主要办法，单独占一半的容错；其余几种分工办法平分另一半
            result = self.judge.compare(theirs, ours, self.judge.blocks(idx[keep], len(ours)),
                                        tries=2 if form == "mix" else 2 * max(1, len(plans) - 1))
            scored.append((result, form, title, why, by))
        scored.sort(key=lambda s: -s[0]["gain"])
        chosen = best
        for result, form, title, why, by in scored[:3]:
            everything = np.ones(len(fold), bool)
            if form == "mix":
                weights = self._mix(trials, everything)
                used = [i for i, w in enumerate(weights) if w > 0]
                recipe = {"model": "mix", "members": [pool[i].recipe for i in used], "weights": [float(weights[i]) for i in used]}
                if self.judge.problem.kind == "class" and self._softer(trials, folds, fold):
                    recipe["soft"] = self._soft(sum(w * t["pred"] for w, t in zip(weights, trials)), trials[0], everything)
            else:
                groups = segment(self.judge.dev, by)[trials[0]["idx"]]
                pick, other = self._switch(trials, everything, groups)
                used = sorted({other, *pick.values()})
                place = {m: i for i, m in enumerate(used)}
                recipe = {"model": "switch", "by": by, "members": [pool[i].recipe for i in used],
                          "pick": {str(g): place[m] for g, m in pick.items()}, "other": place[other]}
            if len(used) < 2:
                continue
            v = self._version("合并", recipe, [pool[i] for i in used], title, why, "合并:" + form, form)
            v.trial = self.judge.trial(recipe)
            v.versus = result
            # 几种办法取平均本来就更稳，估计有好处就用；分工办法容易碰巧，要有把握才用
            if chosen is best and (result["better"] or form == "mix" and result["gain"] > -0.002):
                chosen = v
                self._decide(v, "采用", (f"在没参与配比的数据上，比只挑一个最好的版本误差少 {result['gain']:.1%}" if result["gain"] >= 5e-4 else "和只挑一个最好的版本不相上下") + (
                    "" if result["better"] else "。差别不大，但几种办法取平均更稳"))
            else:
                self._decide(v, "停", "不如已采用的合并办法" if chosen is not best else f"在没参与配比的数据上没有明显更好（{result['gain']:+.1%}）")
        return chosen

    def _cross(self, trials, folds, fold, learn):
        """时间数据只用更早的部分学；没有时间的用其余部分学。"""
        out = np.full(trials[0]["pred"].shape, np.nan)
        for f in folds:
            past = fold < f if self.judge.problem.time else (fold // 5 == f // 5) & (fold != f)
            if not past.any():
                continue
            made = learn(trials, past)
            here = fold == f
            if isinstance(made, tuple):
                pick, other = made
                groups = learn.__defaults__[0][here]
                out[here] = blend({"model": "switch", "pick": pick, "other": other}, [t["pred"][here] for t in trials], groups)
            else:
                out[here] = blend({"model": "mix", "weights": made}, [t["pred"][here] for t in trials])
        return out

    def _soft(self, pred, first, rows):
        """把握说得太满或太虚时整体调一调。只有两个数，用没学过的记录来定。"""
        idx, fold, best = first["idx"][rows], first["fold"][rows], None
        for heat in (0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6):
            for noise in (0.0, 0.01, 0.02, 0.04, 0.07, 0.1):
                loss = float(self.judge.rows(soften(pred[rows], (heat, noise)), self.judge.dev, idx, fold).mean())
                if best is None or loss < best[0]:
                    best = (loss, heat, noise)
        return [best[1], best[2]]

    def _softer(self, trials, folds, fold):
        """换一部分记录来定、换一部分来比，确实更准才调。"""
        plain, tuned = self._cross(trials, folds, fold, self._mix), None
        keep = np.isfinite(plain[:, 0])
        tuned = plain.copy()
        for f in folds:
            here, past = fold == f, keep & ((fold < f) if self.judge.problem.time else (fold // 5 == f // 5) & (fold != f))
            if past.sum() >= 100 and keep[here].all():
                tuned[here] = soften(plain[here], self._soft(plain, trials[0], past))
        idx = trials[0]["idx"][keep]
        old, new = (float(self.judge.rows(p[keep], self.judge.dev, idx, fold[keep]).mean()) for p in (plain, tuned))
        return new < old * 0.999

    def _solo(self, trials, rows):
        idx, fold = trials[0]["idx"][rows], trials[0]["fold"][rows]
        score = [float(self.judge.rows(t["pred"][rows], self.judge.dev, idx, fold).mean()) for t in trials]
        return np.eye(len(trials))[int(np.argmin(score))]

    def _mix(self, trials, rows, steps=20):
        """一步步加入能让误差继续下降的版本，再和“好版本平均分”各取一半。单靠学来的比例容易跟着噪声走。"""
        idx, fold = trials[0]["idx"][rows], trials[0]["fold"][rows]
        preds = [t["pred"][rows] for t in trials]
        def score(p):
            return float(self.judge.rows(p, self.judge.dev, idx, fold).mean())
        votes, total = np.zeros(len(preds)), 0
        start = min(range(len(preds)), key=lambda i: score(preds[i]))
        votes[start], total = 1, preds[start].copy()
        now = score(total)
        for n in range(1, steps):
            tries = [score((total + p) / (n + 1)) for p in preds]
            i = int(np.argmin(tries))
            if tries[i] >= now * (1 - 1e-5) and n > 4:
                break
            votes[i] += 1
            total, now = total + preds[i], tries[i]
        alone = np.array([score(p) for p in preds])
        near = alone <= alone.min() * 1.03
        return 0.5 * votes / votes.sum() + 0.5 * near / near.sum()

    def _switch(self, trials, rows, groups):
        losses = np.column_stack([t["rows"][rows] for t in trials])
        other = int(losses.mean(0).argmin())
        pick = {}
        for g in np.unique(groups[rows]):
            own = losses[groups[rows] == g]
            i = int(own.mean(0).argmin())
            if len(own) >= 25 and own[:, i].mean() < 0.985 * own[:, other].mean():
                pick[int(g)] = i
        return pick, other

    # ---- 全过程 ----
    def run(self, plans, seeds=None):
        """seeds 是用户选定的旧版本。给了就从它们继续，不再重做第一代。"""
        self.begin = time.perf_counter()
        if self.advisor is not None:
            self.advisor.budget = self.opt.budget if self.opt.led else None  # 由它自己管住：到了上限，哪一步都不再问
        if self._can_ask() and self.scout is None and self.opt.propose:
            self.study(plans)
            plans = plans if seeds else self.propose(plans)
        self.root = self._resume(seeds) if seeds else self.first(plans)[0]
        if self.root.recipe["model"] == "rule":
            others = [v for v in self.lines.values() if v.recipe["model"] != "rule"]
            self.root = others[0] if others else self.root
        if self._can_ask() and not seeds:
            self.research(plans) if self.opt.led else self._special(plans)
        elif self.opt.led and not seeds and self.control is None and not self.control_why:
            a = self.advisor
            self.control_why = "这次没有请大模型" if a is None else (a.plainly(a.down) if a.down else "这一次的钱用完了" if a.spent else "提问次数用完了") + "，没有再请它做"
        if self.advisor is not None:
            self.breed()
        self._grow(self.gen + self.opt.generations - 1)
        return self._finish(seeds)

    def _finish(self, seeds=None):
        champion = self._rehearsed(self.combine() if self.opt.merge else self.best())
        if self.rule is not None and self.rule.trial and champion is not self.rule:
            champion.over_rule = self.judge.versus(self.rule.trial, champion.trial)
        if champion.status != "采用":
            self._decide(champion, "采用", self.swapped if self.swapped else "合并没有带来明显好处，直接用最好的单个版本" if self.opt.merge else "你选定的版本" if seeds else "成绩最好的版本")
        self.champion = champion
        return champion

    def _fits(self, v):
        """用全部记录跑不跑得动。只有大模型写的办法才需要试，现成算法都试过了。"""
        if not any(x["model"] == "program" for x in leaves(v.recipe)):
            return ""
        key = (id(self.judge), digest(v.recipe))
        if key not in self.tested:
            try:
                self.judge.rehearse(v.recipe)
                self.tested[key] = ""
            except (ValueError, ArithmeticError, KeyError, np.linalg.LinAlgError) as exc:
                self.tested[key] = str(exc) or type(exc).__name__
        return self.tested[key]

    def _peeks(self, v):
        """好成绩是不是靠偷看以后的信息得来的：只给截至那天的表重演一次，误差应当几乎不变，多出一成以上就是。"""
        key = ("重演", id(self.judge), digest(v.recipe))
        if key not in self.tested:
            try:
                got = self.judge.replay(v.recipe)
            except (ValueError, ArithmeticError, KeyError, np.linalg.LinAlgError):
                got = None  # 只有早期那一段记录就跑不成，看不出来，不冤枉它
            self.tested[key] = got if got and got[1] > 1.1 * got[0] and got[1] - got[0] > 1e-9 else None
        return self.tested[key]

    def _rehearsed(self, champion):
        """交付前彩排和重演。跑不动的、偷看的，换成没毛病的里面最准的，并在图上写明原因。"""
        self.swapped, bad, peeked = "", set(), 0
        def written(v):
            return {digest(x) for x in leaves(v.recipe) if x["model"] == "program"}
        rest = sorted((v for v in self.versions.values() if v.trial and v is not champion), key=lambda v: v.loss)
        for v in (champion, *rest):
            if written(v) & bad:
                continue
            wrong = self._fits(v)
            if not wrong:
                odd = self._peeks(v) if peeked < 12 else None
                if odd is None:
                    self.swapped = "" if v is champion else self.swapped or "原来最准的版本用全部记录就跑不动，换成跑得动的里面最准的"
                    return v
                peeked += 1
                self.swapped = "原来成绩最好的版本重演时露了馅，换成经得起重演的里面最准的"
                self._decide(v, "停", _peeked(odd))
                continue
            # 合并版跑不动时，找出是哪个成员的错，别连累跑得动的
            alone = [x for x in leaves(v.recipe) if x["model"] == "program"]
            bad |= {digest(x) for x in alone if len(alone) == 1 or self._fits(replace(v, recipe=x))}
            self._decide(v, "停", _tired(wrong))
        return champion

    # ---- 定稿 ----
    def _flaw(self, v):
        """交付前的两项检查，只用练习数据。都过了返回 None；没过返回（写在图上的理由, 告诉研究员的话, 没有对照时怎么说）。"""
        wrong = self._fits(v)
        if wrong:
            why, every, most = _fault(wrong), int(np.isfinite(self.judge.dev.y).sum()), max(len(train) for train, _ in self.judge.folds)
            # 报错的原文只告诉研究员，好让它改得准；彩排只用练习记录，原文里没有它不该知道的
            return (_tired(why), f"用全部 {every} 条练习记录学一遍时没跑成：{wrong}。反复测试时每次最多用 {most} 条，所以没有发现。以后记录还会更多，办法要照样跑得动。",
                    f"记录一多就跑不成，原因是{why}")
        odd = self._peeks(v)
        return odd and (_peeked(odd), _peeked(odd) + "。请找出代码里哪一步用到了以后才有的记录。", "的好成绩靠的是当时还不可能知道的信息")

    def check_control(self):
        """对照版也要过交付前的检查。没过就告诉它原因，让它改一次；还不行，退到它自己交过的、过得了检查的里面练习成绩最好的一版；都不行，这道题就没有对照。原因都写明。"""
        flaw = self._flaw(self.control) if self.control is not None else None
        if flaw is None:
            return
        self._decide(self.control, "停", flaw[0])
        r = self.researchers.get("control")
        if r is None:  # 从旧分支请回来的，没有研究员可以叫来改，也没有别的版本
            self.control_why = f"原来的对照版{flaw[2]}"
            self.control = None
        else:
            self.sink("busy", f"正在等 {self.advisor.name} 照检查结果改对照版")
            self._speak("control")
            fixed = self._wait(lambda *_: r.repair(flaw[1]))
            self._speak(None)
            if fixed is None:
                said = f"{flaw[2]}，" + (f"请它改时{r.excuse}" if r.excuse else "请它改过一次，没有交出能跑的版本")
            else:
                flaw = self._flaw(self.control)
                if flaw is None:
                    return
                self._decide(self.control, "停", flaw[0])
                said = f"{flaw[2]}，改过一次还是没通过检查"
            self._fall_back(said)

    def _fall_back(self, said):
        """对照版改不成：换成对照线早先交过的一版。said 是最好的那一版为什么不能用。"""
        for v in sorted((v for v in self.alone.values() if v.trial is not None), key=lambda v: v.loss):
            flaw = self._flaw(v)
            if flaw is None:
                self.control = v
                self.fell = f"对照用的不是{self._called('control')}里成绩最好的那一版，因为那一版{said}。换成了过得了检查的里面最准的“{v.title}”"
                self._decide(v, "留", self.fell)
                return
            self._decide(v, "停", flaw[0])
        self.control, self.control_why = None, f"它那一版{said}"

    def settle(self, look):
        """定稿：对照版、演化版、两个各出一半，三个锁定以后，拿留出来的复核数据只打一次分，选误差最小的。look 是哪一次定稿。

        没有对照就没得选。分不出复核数据就不挑，直接交付各出一半的；它的练习成绩不如对照版时，交付对照版。
        复核的成绩和报错只给用户看，从这里往后都不再问大模型。"""
        if self.settled:
            return self.settled["versions"][self.settled["chosen"]]
        self.check_control()
        self.sink("busy", "正在定稿")
        versions, out, blind = {"evolved": self.champion}, {"scores": {}, "failed": {}, "seen": None}, ""
        if self.control is None:
            chosen, why = "evolved", "没有可用的对照" + (f"（{self.control_why}）" if self.control_why else "") + "，没得选，交付演化出来的最好办法"
        else:
            versions = {"control": self.control, **versions, **self._both()}
            if self.judge.layers == 3:
                out = self.judge.settle([(name, v.recipe) for name, v in versions.items()], look)
                chosen = out["chosen"]
                if chosen is None:
                    chosen, versions["spare"] = "spare", self._instead(versions)
                why = self._because(chosen, versions, out)
            else:
                chosen, why = "control", f"各出一半的没跑成，交付{self._called('control')}"
                if "half" in versions and versions["half"].loss <= self.control.loss:
                    chosen, why = "half", "让两边各出一半"
                elif "half" in versions:
                    why = f"各出一半的练习成绩不如{self._called('control')}，交付它"
                else:
                    blind = "数据少，没法先比出哪一版更好"
                why = f"数据少，留不出一段记录来挑：{why}"
            if self.fell:
                why += f"。{self.fell}"
        for name, v in versions.items():
            if name == chosen:
                self._decide(v, "采用", why)
            elif name in out["failed"]:
                self._decide(v, "停", f"在{_unseen(out)}记录上没跑成，不能交付")
            else:
                behind = self._behind(name, chosen, out)
                self._decide(v, "让位", f"{behind}。{self.fell}" if behind and self.fell and name == "control" else behind or why)
        if "control" in out["failed"]:  # 复核跑不成的，验收多半也跑不成，不能让它拖垮整道题
            self.control, self.control_why = None, f"它那一版在{_unseen(out)}记录上没跑成"
        self.champion = versions[chosen]
        self.settled = {"chosen": chosen, "versions": versions, "scores": dict(out["scores"]), "failed": dict(out["failed"]), "why": why, "layers": self.judge.layers, "seen": out["seen"], "blind": blind}  # blind 有字，就是没比过就交付了对照版
        self.gen = 1 + max(self.gen, *(v.gen for v in (*self.versions.values(), *self.alone.values())))  # 图上给“定稿”留一列
        self.sink("busy", None)
        return self.champion

    def _both(self):
        """对照版和演化版各出一半，作为新版本上图，和“合并”放在同一列；没有那一列就另起一列。"""
        pair, spread = (self.control, self.champion), (1.0, 1.0)
        if self.judge.problem.kind == "rank":
            spread = [float(np.std(v.trial["pred"])) or 1.0 for v in pair]
        self.gen = max(self.gen, *(v.gen + 1 for v in (*self.versions.values(), *self.alone.values()) if v.line != "合并"))
        v = self._version("合并", half(*(v.recipe for v in pair), spread), pair, "各出一半", f"{self._called('control').strip()}和演化出来的各占一半。比例固定，不按成绩去学，所以不会因为多试而占便宜", "各出一半", "half")
        return {"half": v} if self._run([v]) else {}

    def _called(self, name):
        return {"control": f" {getattr(self.advisor, 'name', 'Claude')} 自己做的", "evolved": "演化出来的", "half": "各出一半的"}[name]

    def _because(self, chosen, versions, out):
        """为什么选它，说成一句话。"""
        where, rest = f"在{_unseen(out)} {out['rows']} 条记录上，", {n: x for n, x in out["scores"].items() if n not in out["failed"] and n != chosen}
        if chosen == "spare":
            return where + f"几个候选都没跑成，换成“{versions['spare'].title}”"
        if not rest:
            return where + "只有它跑得成"
        mine, near = out["scores"][chosen], min(rest, key=rest.get)
        if mine > rest[near]:
            return where + "它和误差最小的相差不到 0.2%，选更简单的"
        near = "control" if "control" in rest else near
        gain = 1 - mine / rest[near] if rest[near] > 0 else 0.0
        return where + "它的误差最小" + (f"：比{self._called(near)}少 {gain:.1%}" if gain >= 5e-4 else f"，和{self._called(near)}几乎一样")

    @staticmethod
    def _behind(name, chosen, out):
        """没选上的，在复核里差多少。没打分就是空的。"""
        if name not in out["scores"]:
            return ""
        mine, best = out["scores"][name], out["scores"][chosen]
        more = mine / best - 1 if best > 0 else 0.0
        return f"在{_unseen(out)} {out['rows']} 条记录上，" + ("选中的一点没错，它还有误差" if mine > best == 0 else f"误差比选中的多 {more:.1%}" if more >= 5e-4 else "误差和选中的相差不到 0.2%，选了更简单的")

    def _instead(self, tried):
        """候选都没跑成，一个也不能交。换现成算法里练习成绩最好的，照旧例推算也算在内；演化版本来就全是现成算法时，别的多半也跑不成，先换照旧例推算。"""
        gone, plain = {digest(v.recipe) for v in tried.values()}, lambda recipe: all(x["model"] != "program" for x in leaves(recipe))
        rest = sorted((v for v in self.versions.values() if v.trial and plain(v.recipe) and digest(v.recipe) not in gone),
                      key=lambda v: (plain(tried["evolved"].recipe) and v is not self.rule, v.loss))
        if not rest and digest(self.judge.simple()) not in gone:
            rest = self._run([self._version("rule", self.judge.simple(), [], "照旧例推算", "几个候选都没跑成，拿它顶上", "第一代")])
        if not rest:
            raise RuntimeError("几个候选在留出来的记录上都没跑成，也没有别的办法可以换")
        return rest[0]

    # ---- 只重学 ----
    def refit(self, judge, info):
        """验收以后把全部记录都用上，只重学，不再研究：办法不动，只把专用办法留出来的选择逐个换一换，一共最多试 TURNS 次。

        不问大模型，不开别的路线，不合并。整张表里的列认得和练习时不一样的，照练习时的来。学不成就原样退回并报错。"""
        old, first, ago = self.champion, self.judge, (self.judge, self.info, self.begin, self.gen)
        before, aside = (first, old, set(self.versions)), old.id in self.alone
        for name in set().union(*(_splits(v.recipe) for v in (old, *self.versions.values()) if v is old or v.trial)):
            segment(first.dev, name)  # 数字列分几档，用到才记。交给计算进程算的、程序重开过的，这里都还没记
        self.judge, self.info, self.begin = judge.alike(first), info, time.perf_counter()
        self.gen += 2  # 空出一格，图上给“验收”
        base = self._version(old.line, recode(old.recipe, first.vocab, self.judge.vocab), [old], old.title, "验收已经做完，把全部记录都用上，重新学一遍", "加入最新数据", "renew", aside=aside)
        wrong = self._fits(base) if self._try(base).trial else base.reason.removeprefix("跑不起来：")  # 不用 _run：它会把报错原文记到图上
        if wrong or not base.trial:  # 报错可能一个字也没说
            self._decide(base, "停", _tired(_fault(wrong)) if base.trial else f"跑不起来：{_fault(wrong)}")
            self.judge, self.info, self.begin, self.gen = ago
            raise RuntimeError("选中的办法用上全部记录以后，没能重新学成")
        self.before, now = before, base
        turns = [(-m["weight"], at, m["group"][5:], m["recipe"]["params"][m["group"][5:]]) for at, leaf in enumerate(leaves(base.recipe)) if leaf["model"] == "program"
                 for m in self._turn(replace(base, recipe=leaf))]
        for _, at, knob, value in sorted(turns, key=lambda t: t[:2])[:TURNS]:  # 每个选择先都试一个别的值，再试第二个
            if self._over(0.85):
                break
            v = self._try(replace(now, recipe=_put(now.recipe, at, change(leaves(now.recipe)[at], params={knob: value}))))
            if v.trial is None:
                continue
            got = self.judge.versus(now.trial, v.trial, tries=min(TURNS, len(turns)))
            if (got["better"] or got["gain"] > 1e-3) and not self._fits(v) and self._peeks(v) is None:
                now = v
        turned = [f"把“{k}”从 {_say(was)} 换成 {_say(b['params'][k])}" for a, b in zip(leaves(base.recipe), leaves(now.recipe)) if a["model"] == "program"
                  for k, was in a["params"].items() if repr(was) != repr(b["params"][k])]
        base.over_base, self.champion = None, base
        if not turned:
            self._decide(base, "采用", "办法不变，用全部记录重新学过")
            return base
        late = self._version(old.line, now.recipe, [base], turned[0] if len(turned) == 1 else f"换了 {len(turned)} 个选择", "写办法时留出来的选择，用全部记录重新定：" + "；".join(turned),
                             "加入最新数据", "renew", aside=aside)
        late.trial = now.trial
        late.versus = late.over_base = self.judge.versus(base.trial, late.trial)
        self._decide(base, "让位", "换了选择以后更准")
        self._decide(late, "采用", f"办法不变，只换选择，{_than(late.versus['gain'])}")
        self.champion = late
        return late

    def spares(self):
        """备用办法：选定的办法以后万一在新表上跑不动，依次换用这些。都是现成算法，不含大模型写的代码。"""
        skip = [self.champion, self.rule, *(self.settled["versions"][name] for name in (self.settled or {}).get("failed", ()))]
        first, old, past = self.before or (None, None, ())
        plain = [v for v in self.versions.values() if v.trial and not any(v is x for x in (*skip, old)) and all(x["model"] != "program" for x in leaves(v.recipe))]
        best = sorted(plain, key=lambda v: v.loss)[:1]  # 从某一站接着改时，可能一个现成的都没有
        return [*(recode(v.recipe, first.vocab, self.judge.vocab) if v.id in past else v.recipe for v in best), self.judge.simple()]

    def renew(self, judge, info):
        """验收以后，把验收用过的最新一段数据也放进来，从各条路线继续改进。

        验收成绩是之前那个版本的，不再改动；这里只决定最后交付哪个版本。新版本要在包含最新数据的反复测试里更准，才会换掉原来的。
        """
        old, heads, first = self.champion, dict(self.lines), self.judge
        if judge.problem.time:
            stamps = first._all.loc[first.final_mask, judge.problem.time]
            new = f"其中 {str(stamps.iloc[0])[:16]} 到 {str(stamps.iloc[-1])[:16]} 的 {len(stamps)} 条，是写办法的时候还没见过的最新数据。先看这一段是不是错得更多，规律、水平或条件的取值有没有变。"
        else:
            new = f"其中有 {int(first.final_mask.sum())} 条是写办法的时候还没见过的。"
        if self.advisor is not None:
            self.advisor.news = new
        self.judge, self.info, self.begin = judge, info, time.perf_counter()
        self.past, self.versions, self.seen = self.versions, {}, {}
        self.gen += 2  # 空出一格，图上给“验收”
        why = "验收已经做完，把最新一段记录也放进来，重新测一遍"
        made = [self._version(name, v.recipe, [v], v.title, why, "加入最新数据", "renew") for name, v in heads.items()]
        base = next((v for v, h in zip(made, heads.values()) if h is old), None)
        if base is None and old.recipe["model"] != "rule":
            base = self._version("合并", old.recipe, [old], old.title, why, "加入最新数据", "renew")
        self.rule = self._version("rule", judge.simple(), [self.rule] if self.rule is not None else [], "照旧例推算", why, "加入最新数据", "renew")
        done = self._run(list({id(v): v for v in (*made, base, self.rule) if v is not None}.values()))
        self.lines = {v.line: v for v in made if v in done} or {"rule": self.rule}
        self.history = {name: [v] for name, v in self.lines.items()}
        for v in done:
            self._decide(v, "对照" if v is self.rule else "留", "留作尺子，衡量后面的版本有没有用" if v is self.rule else "验收过的版本，后面的要比它更准才会换" if v is base else "从这里接着改")
        begun = self.gen
        def written():
            return min((v.loss for v in self.lines.values() if v.recipe["model"] == "program"), default=np.inf)
        for _ in range(self.opt.reviews):
            now = written()
            if self._over(0.85) or not self._review():
                break
            self._grow(self.gen + 4)
            if not written() <= 0.997 * now:
                break
        if self.gen == begun:
            self._grow(self.gen + 4)
        champion = self._finish()
        if base in done and base.loss <= champion.loss and base is not champion and not self._fits(base):
            self._decide(champion, "停", "没有比验收过的版本更准")
            self._decide(base, "采用", "加入最新数据后，验收过的版本仍然最好")
            champion = self.champion = base
        champion.over_base = self.judge.versus(base.trial, champion.trial) if base in done and champion is not base else None
        self.versions = {**self.past, **self.versions}
        return champion

    def _review(self):
        """让大模型看着最好的专用办法的误差去查数据，再改进它。改出来的另开一条路线，调过再和原来的比。"""
        heads = [v for v in self.lines.values() if v.recipe["model"] == "program" and "source" in v.recipe]
        if not heads or self.advisor is None or self.advisor.limit - self.advisor.calls < 2:
            return False
        head = min(heads, key=lambda v: v.loss)
        name = self.advisor.name
        self.sink("busy", f"正在等 {name} 查剩下的误差里还有什么规律")
        self._wait(self.advisor.dig, head.trial)
        self.sink("busy", f"正在等 {name} 按误差改进办法")
        tests = [f"- {v.title}：误差{'少' if v.versus['gain'] > 0 else '多'}{much(v.versus['gain'])}" for v in (*self.past.values(), *self.versions.values())
                 if v.line == head.line and v.group.startswith("knob:") and v.trial is not None and v.versus]
        recipe = self._wait(self.advisor.program, head.trial, getattr(head, "found", ()), (), tests[:40])
        if recipe is None or digest(recipe) in self.seen:
            return False
        self.gen += 1
        line = next(f"program{n}" for n in range(self.opt.programs + 1, 99) if f"program{n}" not in {v.line for v in (*self.past.values(), *self.versions.values())})
        new = self._version(line, recipe, [head], recipe["title"], recipe["why"], "按误差改进", "review")
        if not self._run([new]):
            return False
        new.versus = self.judge.versus(head.trial, new.trial)
        # 新写的还没有调过，旧的调过好几代。差得不多就留下来，调完再比
        behind = new.loss / head.loss - 1 if head.loss > 0 else 0
        if behind > 0.03 or new.loss > head.loss == 0:
            self._decide(new, "停", f"照着误差改了，反而多错 {behind:.1%}" if behind else "原来一点没错，照着误差改了反而有误差")
            return False
        self._decide(new, "留", f"照着误差改进，又少错 {-behind:.1%}" if behind <= -5e-4 else "照着误差改了，还没调过就和原来差不多，接着调")
        self.lines[line], self.history[line] = new, [new]
        return True

    def _grow(self, last):
        """一代一代往下演化，直到连续几代没有进步。"""
        still = 0
        while self.gen < last and not self._over(0.85):
            before = self.best().loss
            moved = self.generation()
            gained = 1 - self.best().loss / before if before > 0 else 0
            self.sink("generation", {"gen": self.gen, "gain": gained, "best": self.best()})
            still = 0 if gained > 0.002 else still + 1
            if self.opt.invent and still == 1 and self.advisor is not None and self._invent():
                still = 0
            if still >= self.opt.patience or not moved and still >= 2 and self.gen > 3:
                break

    def _invent(self):
        """现有线索用尽时，请大模型写新的线索。只能通过检验后才进入算法库。"""
        head = self.best()
        try:
            part = self.advisor.new_part(self.judge, head, getattr(head, "found", []), self.info)
        except (RuntimeError, ValueError, OSError) as exc:
            self.sink("note", {"title": "没有得到可用的新线索", "text": str(exc)[:300]})
            return False
        if part is None:
            return False
        self.judge.parts[part["id"]] = part
        self.sink("part", part)
        return True


__all__ = ["Evolution", "Options", "Version", "describe", "label"]
