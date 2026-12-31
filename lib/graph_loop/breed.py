"""育种：种群里的个体是算法代码，由大模型直接改父代的代码。

分工：选哪个父代、谁被淘汰，由进化算法决定；代码怎么改，由大模型决定；好不好，由裁判打分。
第一轮就派两种最有用的：看着误差逐处改（改错）、换一种模型结构（换结构）。以后在最好的那份上接着改，有互补的办法就再交叉一次。
一轮几乎没有进步就停：统计过，再改下去多半是白花钱。
改父代时，问一次得来几处互相独立的改动，每一处单独套到父代上考，有用的一层层叠起来，没用的丢掉，结果告诉大模型再改下一轮。
用到的进化算法：定向变异、逐处考试再叠加、换结构的大变异、挑最互补的两个交叉、外来新血、多条路线并行、每一类留一个精英、
先小考再大考。代码里留出来的选择另由 evolve.generation 逐代进化，不花大模型的用量。
"""

from __future__ import annotations

import ast
import re
import threading
import time

import numpy as np

from .diagnose import label
from .explain import much
from .parts import change, digest, segment
from .profile import segments

STORY = {"改错": "看它错在哪里，改父代的代码", "交叉": "把两个父代各自的强项写进一份代码", "换结构": "保留查到的规律，换一种模型结构", "新血": "不看父代，换一个道理重新写"}
PIECES = ("改错", "交叉")  # 一问得来几处改动的手法；另外两种是整份新代码
AFTER = {"换结构": "换了算法结构以后", "新血": "换个道理重写以后"}
_SORT = {"树": r"Boost|Forest|Tree", "找相似": r"Neighbors|KDTree|cdist|GaussianProcess|KernelRidge|SVR|SVC", "加减法": r"Ridge|Lasso|ElasticNet|lstsq|LogisticRegression|PoissonRegressor|np\.linalg\.solve|minimize",
         "追水平": r"ewm|kalman|Kalman|halflife|half_life|衰减|alpha \* .*\(1 - alpha\)"}


def structure(source):
    """这份代码属于哪一类。只看用了什么算法，给精英档案分格子用。"""
    return "、".join(name for name, sign in _SORT.items() if re.search(sign, source)) or "其他"


def strengths(judge, a, b, top=8):
    """两个父代各自在什么情况下更准。只有汇总数字。"""
    if judge.problem.kind == "rank" or len(a.trial["rows"]) != len(a.trial["idx"]):
        return ""
    idx, lost, out = a.trial["idx"], (a.trial["rows"], b.trial["rows"]), []
    whole = float(np.mean(lost[0]) + np.mean(lost[1])) / 2 or 1.0
    for by in segments(judge.dev)[:12]:
        groups = segment(judge.dev, by)[idx]
        for g in np.unique(groups):
            here = groups == g
            if here.sum() < 30:
                continue
            gap = lost[0][here] - lost[1][here]
            mean, noise = float(gap.mean()), float(gap.std() / np.sqrt(here.sum()))
            if abs(mean) > 2 * noise:
                out.append((abs(mean) * here.sum(), f"- {by}＝{label(judge.dev, by, g)}（{int(here.sum())} 行）：{'乙' if mean > 0 else '甲'}更准，平均误差差 {abs(mean) / whole:.1%}"))
    return "\n".join(text for _, text in sorted(out, reverse=True)[:top])


def inherit(child, parent):
    """父代调好的选择带给孩子。大模型改过默认值的那几项，听大模型的。"""
    old, keep = parent["knobs"], {}
    for k, values in child["knobs"].items():
        now = parent["params"].get(k)
        if k in old and old[k][0] == values[0] and any(now == v and type(now) is type(v) for v in values):
            keep[k] = now
    return change(child, params=keep) if keep else child


class Breeder:
    def __init__(self, evolution, rounds=3, brood=2, room=3, drafts=(), whose=""):
        self.e, self.rounds, self.brood, self.room = evolution, rounds, brood, room
        self.drafts = drafts  # 研究阶段交过的各版。没当上领头的也进档案，以后能当父代
        self.whose = whose  # 说停下来时的主语。有对照版时要写明，免得读成在说交付的那一版
        self.elite, self.paired, self.dug = {}, set(), {}
        self.tried, self.look, self.left = [], None, 0  # 逐处试过的改动和结果；下一轮想查的代码；后面还有几轮
        self.lock = threading.Lock()
        self.enough = ""  # 大模型说到头了，这里记它的根据

    # ---- 种群 ----
    def heads(self):
        return [v for v in self.e.lines.values() if v.recipe["model"] == "program" and "source" in v.recipe]

    def best(self):
        return min(self.heads(), key=lambda v: v.loss)

    def like(self, v, other):
        """两个办法是不是错在同样的地方。"""
        a, b = v.trial["rows"], other.trial["rows"]
        if len(a) != len(b) or np.std(a) == 0 or np.std(b) == 0:
            return 1.0
        return float(np.corrcoef(a, b)[0, 1])

    def keep(self, v):
        """精英档案：每一类结构、每种互补程度，各留一个最好的。总成绩不是第一，但思路不同的，以后还能当父代。"""
        cell = (structure(v.recipe["source"]), "错得不一样" if self.like(v, self.best()) < 0.9 else "错得差不多")
        if cell not in self.elite or v.loss < self.elite[cell].loss:
            self.elite[cell] = v

    def pool(self):
        """能当父代的：各条路线的领头，加上档案里差得不远的精英。"""
        top = self.best().loss
        found = {digest(v.recipe): v for v in [*self.elite.values(), *self.heads()] if v.loss <= 1.1 * top}
        return sorted(found.values(), key=lambda v: v.loss)

    # ---- 选择 ----
    def couple(self, pool):
        """挑最互补的两个：各出一半合起来，比单独用好得最多。"""
        best, pair = 5e-4, None
        for i, a in enumerate(pool[:5]):
            for b in pool[i + 1:5]:
                if (a.id, b.id) in self.paired:
                    continue
                both = self.e.judge.trial({"model": "mix", "members": [a.recipe, b.recipe], "weights": [0.5, 0.5]})
                gain = 1 - both["loss"] / a.loss if a.loss > 0 else 0
                if gain > best:
                    best, pair = gain, (a, b)
        return pair

    def jobs(self, turn):
        """这一轮派几份活。每份是（手法，父代）。第一轮小改和大改一起上；以后接着小改，有互补的再交叉。"""
        best = self.best()
        out = [("改错", (best,))]
        if turn == 0:
            out.append(("换结构", (best,)) if len(self.heads()) > 1 else ("新血", ()))  # 只有一条路线时，先添一条不同道理的
        elif pair := self.couple(self.pool()):
            out.append(("交叉", pair))
        return out[: self.brood]

    # ---- 一轮 ----
    def survey(self, jobs):
        """动手以前先看清楚父代错在哪里。刚叠好的新办法，用上次那份查询在本机重查，不再问大模型。"""
        e, advisor = self.e, self.e.advisor
        for head in {p[0].id: p[0] for way, p in jobs if way in ("改错", "换结构")}.values():
            if head.id in self.dug:
                continue
            for code in dict.fromkeys(c for c in (self.look, advisor.query) if c):
                seen = advisor.again(code, e.judge, head.trial)
                if seen:
                    self.dug[head.id], advisor.query = seen, code
                    break
            if head.id not in self.dug and advisor.limit - advisor.calls >= 2:
                e.sink("busy", f"正在等 {advisor.name} 查清楚误差还剩什么规律")
                try:
                    self.dug[head.id] = advisor.dig(e.judge, e.info, e.scout, (), head.trial)
                except Exception as exc:  # noqa: BLE001  没查成，不影响后面动手改
                    self.dug[head.id] = ""
                    e.sink("note", {"title": "这一次没有查成误差", "text": e.wrong(exc)})
            self.look = None

    def _write(self, job):
        """请大模型动手。改错和交叉得来几处改动，换结构和新血得来一份新代码。"""
        from .advisor import Enough

        way, parents = job
        e, advisor = self.e, self.e.advisor
        try:
            seen = self.dug.get(parents[0].id, "") if way in ("改错", "换结构") else ""
            tests = [f"- {v.title}：误差{'少' if v.versus['gain'] > 0 else '多'}{much(v.versus['gain'])}" for v in e.versions.values()
                     if parents and v.line == parents[0].line and v.group.startswith("knob:") and v.trial is not None and v.versus][-30:]
            if way in PIECES:
                good, bad, look = advisor.edits(way, e.judge, e.info, e.scout, parents, seen=seen, tests=tests, tried=self.tried[-24:],
                                                strong=strengths(e.judge, *parents) if way == "交叉" else "", more=way == "改错" and self.left > 0)
                with self.lock:
                    self.look = look or self.look
                    self.tried += [f"- {b['title']}：没能单独跑通（{b['problem']}）" for b in bad]
                return good
            made = [(v.title, v.why, v.loss) for v in e.versions.values() if v.trial is not None and v.recipe["model"] == "program" and v.group in ("", "breed") and v.move in ("第一代", "研究", "换结构", "新血")]
            recipe = advisor.child(way, e.judge, e.info, e.scout, parents, seen=seen, tests=tests, made=made, tried=self.tried[-24:] if way == "换结构" else ())
            return inherit(recipe, parents[0].recipe) if recipe and parents else recipe
        except Enough as exc:
            with self.lock:
                self.enough = str(exc)
            return None
        except Exception as exc:  # noqa: BLE001  一份没写成，不影响其他几份
            e.sink("note", {"title": f"“{way}”这一次没有写成", "text": e.wrong(exc)})
            return None

    def _small(self, v, parent):
        """小考：先用最近一段考一次，差太多就不再花时间。"""
        try:
            mine = self.e.judge.trial(v.recipe, fast=True)["loss"]
        except (ValueError, ArithmeticError, KeyError, np.linalg.LinAlgError) as exc:
            return f"跑不起来：{exc}"
        base = self.e.judge.trial(parent.recipe, fast=True)["loss"]
        return f"小考就多错 {mine / base - 1:.0%}，不再往下试" if base > 0 and mine > 1.15 * base else ""

    def turn(self, n):
        from .evolve import crew

        e, before = self.e, self.best()
        self.left = self.rounds - n - 1
        begin = time.perf_counter()
        jobs = self.jobs(n)
        self.survey(jobs)
        e.sink("busy", f"正在等 {e.advisor.name} " + "、".join(dict.fromkeys(f"{STORY[way]}" for way, _ in jobs)))
        with crew(len(jobs)) as pool:
            written = list(pool.map(self._write, jobs))
        e.begin += time.perf_counter() - begin  # 等大模型的时间不占演化的时限
        e.sink("busy", None)
        e.gen += 1
        born = False
        for (way, parents), got in zip(jobs, written):
            if len(parents) == 2:
                self.paired.add((parents[0].id, parents[1].id))
            v = None
            if got:
                v = self.graft(way, parents, got) if way in PIECES else self.grow(way, parents, got, before)
            born = born or v is not None
        if born:
            e.generation()  # 代码里留出来的选择，由本机逐个试
        for v in self.heads():
            self.keep(v)
        self.cull()
        return 1 - self.best().loss / before.loss if before.loss > 0 else 0.0

    def _line(self):
        return next(name for name in ("program", *(f"program{k}" for k in range(2, 99))) if name not in {v.line for v in self.e.versions.values()})

    def grow(self, way, parents, recipe, before):
        """整份新代码：另开一条路线。新写的还没有调过，差得不多就先留下，调过再比。"""
        e, parent = self.e, parents[0] if parents else before
        if digest(recipe) in e.seen:
            return None
        v = e._version(self._line(), recipe, list(parents), recipe["title"], recipe["why"], way, "breed")
        why = self._small(v, parent)
        if why:
            e._decide(v, "停", why)
            return None
        if not e._run([v]):
            return None
        v.versus = e.judge.versus(parent.trial, v.trial)
        gain, than, after = v.versus["gain"], "父代" if way != "新血" else "目前最好的", AFTER[way]
        if gain < -0.03 and self.like(v, parent) > 0.9:
            e._decide(v, "停", f"{after}比{than}多错{much(gain)}，错的地方又差不多，不留")
            return None
        e._decide(v, "留", f"{after}比{than}少错 {gain:.1%}" if gain >= 5e-4 else f"{after}和{than}差不多，还没调过，先留着接着改" if gain > -0.03 else f"{after}单独看比{than}多错{much(gain)}，但错的地方不一样，留着取长补短")
        e.lines[v.line], e.history[v.line] = v, [v]
        return v

    def graft(self, way, parents, drafts):
        """几处改动逐个套到父代上考，有用的一层层叠起来。返回叠好的版本；一处都没用上就返回 None。"""
        from .evolve import crew

        e, parent = self.e, parents[0]
        own = e.lines.get(parent.line) is parent  # 父代还是这条路线的领头，就在原路线上往下长；是档案里请回来的，另开一条
        line = parent.line if own else self._line()
        made, body = [], {}
        for d in drafts:
            recipe = inherit(d["recipe"], parent.recipe)
            if digest(recipe) not in e.seen:
                v = e._version(line, recipe, list(parents), d["title"], d["why"], way, "breed")
                body[v.id] = d["body"]
                made.append(v)
        with crew(e.opt.workers) as pool:
            why = list(pool.map(lambda v: self._small(v, parent), made))
        for v, bad in zip(made, why):
            if bad:
                e._decide(v, "停", bad)
                self.tried.append(f"- {v.title}：{bad}")
        made = e._run([v for v, bad in zip(made, why) if not bad])
        for v in made:
            v.versus = e.judge.versus(parent.trial, v.trial, tries=len(made))
        ready = self.strength(parent, made, body)
        good = sorted((v for v in ready if v.versus["better"] or v.versus["gain"] > 1e-3), key=lambda v: v.loss)
        top, used, rest = None, [], good
        if good:
            top, used, rest = good[0], [good[0]], good[1:]
        while rest and not e._over(0.85):
            tries = [(u, x) for u in rest if (x := self.stack(line, top, u, parent, body)) is not None]
            ran = e._run([x for _, x in tries])
            tries = sorted(((u, x) for u, x in tries if x in ran), key=lambda t: t[1].loss)
            for _, x in tries:
                x.versus = e.judge.versus(top.trial, x.trial, tries=len(tries))
            if not tries or tries[0][1].versus["gain"] <= 1e-3:
                for _, x in tries:
                    e._decide(x, "停", "再叠上去没有更好")
                break
            (u, x), others = tries[0], tries[1:]
            for _, y in others:
                e._decide(y, "停", "有用，但先叠了更有用的那一处" if y.versus["gain"] > 1e-3 else "再叠上去没有更好")
            body[x.id], top = body[top.id] + "\n" + body[u.id], x
            used.append(u)
            rest = [a for a, y in others if y.versus["gain"] > 0]
        told = {v.id: v for v in used}
        for v in ready:
            gain, name = v.versus["gain"], body.get(("名字", v.id), v.title)
            alone = f"单独套上，误差{'少' if gain >= 0 else '多'}{much(gain)}" if abs(gain) >= 5e-4 else "单独套上，成绩没有变化"
            self.tried.append(f"- {name}：{alone}" + ("，已叠上" if v.id in told else "，叠在一起时没有用上" if v in good else ""))
            if v is not top:
                e._decide(v, "合成" if v.id in told else "停", f"{alone}，已并入下一站" if v.id in told else f"{alone}，但叠在一起时没有用上" if v in good else alone)
        if top is None:
            return None
        top.versus = e.judge.versus(parent.trial, top.trial, tries=len(made))
        e._decide(top, "留", f"{len(used)} 处有用的改动叠在一起，比父代少错 {top.versus['gain']:.1%}" if len(used) > 1 else f"几处改动里这一处最有用，比父代少错 {top.versus['gain']:.1%}")
        e.lines[line] = top
        e.history[line] = [*(e.history[line] if own else []), top]
        return top

    def strength(self, parent, made, body, most=16):
        """大模型给方向，力度由本机试出来：改动里新加的开关，先换几个值再决定这一处有没有用。返回每一处最好的样子。"""
        e, trials, fresh = self.e, [], {}
        for v in sorted(made, key=lambda v: v.loss):
            fresh[v.id] = [m for m in e._turn(v) if m["group"][5:] not in parent.recipe["knobs"]] if v.versus["gain"] > -0.03 else []
        room = most // max(1, sum(bool(x) for x in fresh.values()))
        for v in made:
            for m in fresh[v.id][: max(2, room)]:
                if digest(m["recipe"]) not in e.seen and not e._over(0.85):
                    trials.append((v, e._version(v.line, m["recipe"], [v], m["text"], m["why"], m["kind"], m["group"])))
        ran = e._run([x for _, x in trials])
        out = []
        for v in made:
            mine = sorted((x for a, x in trials if a is v and x in ran), key=lambda x: x.loss)
            for x in mine:
                x.versus = e.judge.versus(v.trial, x.trial, tries=len(mine))
            best = mine[0] if mine and mine[0].versus["gain"] > 1e-3 else v
            for x in mine:
                if x is not best:
                    e._decide(x, "停", f"换了力度，误差{'少' if x.versus['gain'] > 0 else '多'}{much(x.versus['gain'])}" if abs(x.versus["gain"]) >= 5e-4 else "没有差别")
            if best is not v:
                e._decide(v, "让位", f"换个力度更准：{best.title}，误差再少 {best.versus['gain']:.1%}")
                best.versus = e.judge.versus(parent.trial, best.trial, tries=len(made))
                body[best.id], body[("名字", best.id)] = body[v.id], f"{v.title}（{best.title}）"
            out.append(best)
        return out

    def stack(self, line, top, u, parent, body):
        """在已经叠好的代码上再套一处。两处改了同一行就叠不上，返回 None。"""
        from .newpart import PartError, admit_program

        name = body.get(("名字", u.id), u.title).split("（")[0]
        try:
            recipe = admit_program(patch(top.recipe["source"], body[u.id]), f"再加上“{name}”", u.recipe["why"], self.e.judge)
        except PartError:
            return None
        recipe = inherit(recipe, top.recipe)
        new = {k: v for k, v in u.recipe["params"].items() if k in recipe["knobs"] and k not in parent.recipe["knobs"] and k not in top.recipe["knobs"]}
        recipe = change(recipe, params=new) if new else recipe
        if digest(recipe) in self.e.seen:
            return None
        return self.e._version(line, recipe, [top, u], recipe["title"], "两处改动各自都有用，叠在一起再考一次", "合成", "breed")

    def cull(self):
        """淘汰：路线太多时只留最好的几条，其中至少一条错得和冠军不一样。被淘汰的代码还在档案里，可以再当父代。"""
        ranked = sorted(self.heads(), key=lambda v: v.loss)
        if len(ranked) <= self.room:
            return
        top = ranked[0].loss
        stay = ranked[: self.room]
        if all(self.like(v, ranked[0]) > 0.9 for v in stay[1:]):
            other = next((v for v in ranked[self.room:] if self.like(v, ranked[0]) <= 0.9 and v.loss <= 1.1 * ranked[0].loss), None)
            if other is not None:
                stay[-1] = other
        for v in ranked:
            if v not in stay:
                self.e._decide(v, "让位", f"有更好的后代了（{f'比最好的差 {v.loss / top - 1:.1%}' if top > 0 else '最好的一点没错'}）。代码留在档案里，以后还能当父代")
                self.e.lines.pop(v.line)

    def room_left(self):
        """还能少错多少：最准的办法和别的办法各出一半合起来，最多能好多少。错得都一样，剩下的多半是碰运气；没有别的可比，就当作还有空间。"""
        best = self.best()
        others = {digest(v.recipe): v for v in [*self.e.lines.values(), *self.elite.values()] if v.trial is not None and v.id != best.id and v.recipe["model"] != "mix"}
        gains = [1 - self.e.judge.trial({"model": "mix", "members": [best.recipe, v.recipe], "weights": [0.5, 0.5]})["loss"] / best.loss
                 for v in sorted(others.values(), key=lambda v: v.loss)[:6]] if best.loss > 0 else [0.0]
        return max(0.0, *gains) if gains else 1.0

    def settled(self):
        """大模型说到头了，用成绩核对。一致才收手，不一致就告诉它还有空间，接着改。"""
        said, self.enough = self.enough, ""
        room = self.room_left()
        if room < 0.003:
            self.e.sink("note", {"fine": True, "title": f"{self.e.advisor.name} 判断已经到头，提前收手",
                                 "text": f"{said.rstrip('。. ')}。系统核对过：换别的思路来补，{'也几乎不会更准' if room < 5e-4 else f'最多只能再少错 {room:.1%}'}，不值得再花时间。"})
            return True
        self.e.sink("note", {"fine": True, "title": "核对下来还有空间，接着改", "text": f"看误差像是到头了（{said.rstrip('。. ')}），但" + (
            "目前只有这一种思路，没法核对。" if room >= 1 else f"换别的思路来补，还能再少错 {room:.1%}。")})
        return False

    def run(self):
        """一轮一轮育种。有一轮几乎没有进步，或者大模型和成绩都说到头了，或者次数、时间用完，就停。"""
        for v in [*self.heads(), *self.drafts]:
            self.keep(v)
        for n in range(self.rounds):
            if not self.heads() or not self.e._can_ask() or self.e._over(0.85):
                break
            gain = self.turn(n)
            if self.enough and self.settled():
                break
            if gain <= 0.002:
                if n + 1 < self.rounds:
                    self.e.sink("note", {"fine": True, "title": f"{self.whose}这一轮改下来没有更准，不再往下改", "text": f"改过的地方都单独考过，最多只让误差少 {max(0.0, gain):.1%}，再改一轮不值得花时间。"})
                break


EDIT = re.compile(r"<{5,}[^\n]*\n(.*?)\n?^={5,}[^\n]*\n(.*?)\n?^>{5,}", re.S | re.M)


MARK = re.compile(r"^[*#\s]*改动\s*\d+\s*[*]*\s*[：:]\s*(.+?)\s*$", re.M)


def pieces(reply):
    """把一份回答拆成几处互相独立的改动，返回 [(名字, 理由, 那一处的原文)]。代码里碰巧出现的“改动1：”不算。"""
    inside = [m.span() for m in EDIT.finditer(reply)]
    marks = [m for m in MARK.finditer(reply) if not any(a <= m.start() < b for a, b in inside)]
    out = []
    for m, end in zip(marks, [*(m.start() for m in marks[1:]), len(reply)]):
        text = reply[m.end():end]
        why = re.search(r"理由[：:]\s*(.+)", text)
        if EDIT.search(text):
            out.append((m.group(1).strip("*“”\" "), why.group(1).strip("* ") if why else "", text))
    return out


def patch(source, reply):
    """把大模型给的修改套到父代代码上。找不到或找到不止一处，就说清楚是哪一段。返回新代码；没有给修改就返回 None。"""
    from .newpart import PartError

    found = EDIT.findall(reply)
    if not found:
        return None
    for old, new in found:
        times = source.count(old) if old.strip() else 0
        if times != 1:
            raise PartError(f"有一段“原来”的代码在父代里找到 {times} 处，应当恰好 1 处：{old.strip()[:80] or '（空的）'}")
        source = source.replace(old, new)
    try:
        ast.parse(source)
    except SyntaxError as exc:
        raise PartError(f"改完以后有语法错误：第 {exc.lineno} 行，{exc.msg}") from exc
    return source
