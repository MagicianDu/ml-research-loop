"""一位研究员：和大模型的一段连续对话。它自己查数据、写办法、反复改，每做一步马上看到结果。

这里管开场说明、读回复、在本机跑查询、次数和花费、研究笔记；对话断了或太长，凭笔记另开一段接着做。
打分由调用的人给，研究员不能给自己打分。发给它的只有问题本身和练习数据算出来的东西。
"""

from __future__ import annotations

import re
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cached_property
from textwrap import dedent

from .advisor import DEMANDS, EXTRA, INTERFACE, SWITCHES, Spent, heading, metric, words
from .newpart import PartError, admit_program, look

NOTES = ("查实的规律", "试过的改动和结果", "否掉的猜想", "还没弄清的事")
ALONE = "====== 你的任务：独自做完 ======"
ROUTE = "====== 你的任务：沿着这条路线研究 ======"

ROLE = "你是资深数据科学家。请为下面这个问题写一个专门的预测办法：自己查数据、试代码，交上来打分，反复改到你满意为止。"

BY_ONESELF = "从头到尾由你一个人做。拿不准的选择自己比较后定下来，直接写进代码。"

ACTIONS = """

====== 每次回复怎么写 ======
第一行写“想法：”，用一句不超过 40 字的大白话说这次要做什么、为什么，原样给业务人员看。然后做下面一件事，或者两件一起做：
1. 查数据、试代码：给一段 ```python 代码，里面有函数 look(history)，返回一段文字。history 是给你练习用的全部记录（DataFrame，含结果列，时间从早到晚）。可以查规律，也可以在里面拟合模型、把几种写法放在一起比样本外误差（有时间就往后留几段，没有时间就分份轮流考）。
   运行不超过 {minutes} 分钟，文字不超过 {words} 字，只返回汇总数字，不返回单条记录。只能用 numpy、pandas、scipy、sklearn、math、itertools、warnings，不能读写文件或联网。
   交过办法以后，history 里会多出{extra}，来自你目前最好的一版。
2. 交一版办法：先写“名字：”和“理由：”两行，再给一段 ```python 完整代码，要求和上面一样。系统用它没学过的记录打分，把成绩单告诉你。
最后写“笔记：”，下面四行，各以栏名加冒号开头：
查实的规律：
试过的改动和结果：
否掉的猜想：
还没弄清的事：
某一栏没写就保留原来的，每栏最多 1500 字。对话可能中断，中断以后你只看得到笔记、最好一版的代码和剩下的次数，要紧的事都记在笔记里。
觉得再改也不会更准了，回复“交卷：”加一句大白话的根据。
开发记录是有限的，反复挑也会挑中碰巧。改动要有道理，差别在误差范围内就选更简单的。
查数据、试代码最多 {looks} 次，交一版最多 {tries} 次，花费最多 {budget:g} 美元。"""

NOTHING = "这次没有收到能运行的代码。请按格式给出 look，或者 fit 和 predict；做完了就回复“交卷：”。"
EARLY = "你还一版能用的都没交。请先交一版能跑的办法，再交卷。"
NO_MORE = "交一版的次数用完了，再查也交不上去，请交卷。"

IDLE = 3  # 连着几次什么都没做成就停
AGAIN = 2  # 最多另开几段对话
LENGTH = 1500  # 笔记每栏最多多少字

FENCE = re.compile(r"```\w*[ \t]*\n(.*?)```", re.S)


@dataclass(frozen=True)
class Quota:
    looks: int = 30
    tries: int = 12
    budget: float = 5.0  # 美元
    seconds: int = 300  # 一次查询最多运行多久
    words: int = 10000  # 一次查询最多带回多少字


@dataclass
class Turn:
    aim: str
    look: str | None
    program: tuple[str, str, str] | None  # （名字, 理由, 代码）
    notes: dict
    end: str  # 交卷的根据；没交卷就是空的


def _notes(prose):
    """“笔记：”后面按栏名收。一栏可以写好几行；空着的栏不收。"""
    head = re.search(r"^[ \t#*]*笔记[ \t*]*(?:[：:]|$)[ \t*]*", prose, re.M)
    got, now = {}, None
    for line in prose[head.end():].splitlines() if head else ():
        if re.match(r"[ \t#*]*(想法|名字|理由|交卷)[”\"*]*[：:]", line):
            now = None
        elif found := re.match(rf"[ \t\-•#*\d.、]*({'|'.join(NOTES)})[ \t*]*[：:][ \t*]*(.*)", line):
            now = found[1]
            got[now] = found[2]
        elif now:
            got[now] += "\n" + line
    return {k: v.strip()[:LENGTH] for k, v in got.items() if v.strip()}


def read(reply):
    """读一次回复：想法、查询代码、一版办法、笔记、交卷的根据。没有的就是空。"""
    prose = FENCE.sub("\n", reply)
    blocks = [(b.start(), dedent(b[1])) for b in FENCE.finditer(reply)]  # 列表里的代码块整段缩进着
    def has(name, code):
        return re.search(rf"^def (?:{name})\(", code, re.M)
    query = next((code for _, code in blocks if has("look", code)), None)
    whole = next(((at, code) for at, code in blocks if has("fit|predict", code) and not has("look", code)), None)
    program = (*heading(FENCE.sub("\n", reply[:whole[0]])), whole[1]) if whole else None
    aim = re.search(r"想法[ \t*]*[：:][ \t*]*(.+)", prose)
    end = re.search(r"^[ \t#*“\"]*交卷[”\"*]*(?:[：:][ \t*]*(.*)|[ \t。]*)$", prose, re.M)
    return Turn(words(aim[1], 80) if aim else "", query, program, _notes(prose), words(end[1] or "", 200) or "再改也不会更准了" if end else "")


class Researcher:
    """alone 是独自做对照的那一位：不告诉它任何别人做出来的东西。

    score(配方, instead=False) 返回（这条线目前最好的一版, 给研究员看的成绩单）。平时更好的才换掉原来那一版；
    instead 为真时不看成绩，新交的直接顶替，返回的就是它。desk 是信号量，限制同时在本机算的份数。
    """

    def __init__(self, advisor, judge, info, *, alone, score, quota=Quota(), trial=None, others=(), plan=None, known="", desk=None):
        if alone and (trial is not None or others or plan or known):
            raise ValueError("独自做的那一位不能看别人的成绩和解法")
        self.advisor, self.judge, self.info, self.alone, self.score, self.quota = advisor, judge, info, alone, score, quota
        self.trial, self.others, self.plan, self.known = trial, others, plan, known
        self.desk = desk or nullcontext()
        self.best, self.notes, self.looks, self.tries, self.cost = None, {}, 0, 0, 0.0
        self.ended = self.excuse = ""  # 为什么收工。ended 可能是大模型的原话或报错原文；excuse 是说给用户听的大白话
        # 路线名写进留底的文件名，解法的名字是大模型起的，只留文字和数字
        self.line = "对照" if alone else re.sub(r"\W", "", str((plan or {}).get("name", "")))[:16] or "方案"
        self._talk, self._broken, self._spare = None, False, AGAIN

    def run(self):
        news, idle, asked = "", 0, False
        while (reply := self._say(news)) is not None:
            turn = self._read(reply)
            told, done, failed = self._act(turn)
            if turn.end and not (failed and self.tries < self.quota.tries):  # 刚交的跑不通还能再改，先不收工
                if asked or self.best is not None or self.tries >= self.quota.tries:
                    self._end(turn.end, "它自己收了工")
                    self.advisor.heard(f"做完了：{turn.end}")
                    break
                asked, idle, told = True, 0, [*told, EARLY]
            else:
                idle = 0 if done else idle + 1
                if self.looks >= self.quota.looks and self.tries >= self.quota.tries:
                    self._end("次数用完了")
                    break
                if idle >= IDLE:
                    self._end("连着几次没有给出能做的事")
                    break
            news = "\n\n".join([*(told or [NOTHING]), self._left()])
        return self.best

    def repair(self, problem):
        """交付前的检查没过：只多给一次交卷的机会。problem 只能是练习数据算出来的话。返回改好的这一版（练习成绩没更好也是它），没交成返回 None。"""
        self.excuse = ""  # 当初为什么收工，和这一次没有关系
        code = f"\n\n这一版的代码：\n```python\n{self.best.recipe['source']}\n```" if self.best else ""
        reply = self._say(f"你目前最好的一版没有通过交付前的检查：{problem}\n请改正，按原来的格式再交一版完整代码。只多给这一次机会，这次不能再查数据。{code}")
        program = self._read(reply).program if reply is not None else None
        return self._submit(program, instead=True)[0] if program else None

    def _end(self, ended, excuse=""):
        self.ended, self.excuse = ended, excuse or ended

    # ---- 对话 ----
    def _say(self, news):
        """把 news 说给研究员，返回回复。说不下去了返回 None，原因写进 ended。"""
        while not self.advisor.stop():
            if self._talk is not None and (self._broken or self._talk.long()):
                if self._spare:
                    self._talk, self._broken, self._spare = None, False, self._spare - 1
                elif self._broken:  # 出过错的对话不能接着用；只是太长的还能说下去
                    return None
            fresh = self._talk is None
            if fresh:
                self._talk = self.advisor.open(effort="high", budget=self.quota.budget - self.cost)
                self._talk.line = self.line
            talk, before = self._talk, self._talk.cost
            try:
                return talk.say(self._recap(news) if fresh else news)
            except Spent:
                self._end("这一次的钱用完了") if self.advisor.spent else self._end("花费到上限", "这一份钱用完了")
                return None
            except RuntimeError as exc:
                self._broken = True
                if not self.advisor.stop() and (self.advisor.down or not self._spare):  # 按停打断的不算断线
                    self._end(str(exc), self.advisor.plainly(str(exc)))
                    return None
            finally:
                self.cost += talk.cost - before
        self._end("你按了停")
        return None

    @cached_property
    def _opening(self):
        judge = self.judge
        answer, how = metric(judge.problem, judge.vocab["classes"] or ())
        text = f"{ROLE}\n\n{INTERFACE}{DEMANDS.replace('{answer}', answer).replace('{metric}', how)}"
        text += f"\n\n{ALONE}\n{BY_ONESELF}" if self.alone else f"\n{SWITCHES}\n{ROUTE}"
        text += self.advisor._task(judge, self.info, self.trial, self.others)
        if self.plan:
            text += f"\n\n你已经想好了这个解法，请照它写：\n名字：{self.plan['name']}\n道理：{self.plan['idea']}\n写法：{self.plan['plan']}"
        if self.known:
            text += f"\n\n现成算法各得多少分：\n{self.known}"
        if self.advisor.seen and not self.alone:  # 最早那几次查询是看过现成算法的成绩以后写的
            text += f"\n\n你最早查到的结果：\n{self.advisor.seen}"
        q = self.quota
        return text + ACTIONS.format(minutes=q.seconds // 60, words=q.words, extra=EXTRA[2 if judge.problem.kind == "class" else 1],
                                     looks=q.looks, tries=q.tries, budget=q.budget)

    def _recap(self, news):
        """新开一段时要说的话：开场说明，再加上接着做需要知道的。"""
        if not news:
            return self._opening
        parts = [self._opening, "====== 接着做 ======\n上一段对话断了或太长了，现在重新开一段。下面是你留下的笔记、目前最好的一版和刚才的结果。"]
        if self.notes:
            parts.append("笔记：\n" + "\n".join(f"{k}：{self.notes[k]}" for k in NOTES if k in self.notes))
        if self.best:
            parts.append(f"目前最好的一版是“{self.best.title}”：\n```python\n{self.best.recipe['source']}\n```")
        return "\n\n".join([*parts, news])

    def _left(self):
        q = self.quota
        left = f"还可以查数据、试代码 {q.looks - self.looks} 次，交一版 {q.tries - self.tries} 次，约还能花 {max(0.0, q.budget - self.cost):.2f} 美元。"
        return left if self.tries < q.tries else left + NO_MORE

    # ---- 照回复做事 ----
    def _read(self, reply):
        turn = read(reply)
        self.notes.update(turn.notes)
        if turn.aim:
            self.advisor.heard(f"想法：{turn.aim}")
        return turn

    def _act(self, turn):
        """做回复里要做的事。返回要告诉它的话、这一次有没有做成一件事、交的办法是不是没通过。"""
        told, done, failed = [], False, False
        if turn.program:
            if self.tries < self.quota.tries:
                best, said = self._submit(turn.program)
                told.append(said)
                done, failed = True, best is None
            else:
                told.append("交一版的次数用完了，这一版没有收。")
        if turn.look:
            if self.looks < self.quota.looks:
                told.append(self._look(turn.look))
                done = True
            else:
                told.append("查数据、试代码的次数用完了，这一段没有运行。")
        return told, done, failed

    def _submit(self, program, **how):
        """交一版。返回（打分以后这条线最好的一版，要告诉它的话）；没通过检验的话，前一项是 None。"""
        title, why, source = program
        self.tries += 1
        try:
            with self.desk:
                best, told = self.score(admit_program(source, title, why, self.judge), **how)
        except PartError as exc:
            return None, f"交的“{title}”没有通过检验：{exc}"
        self.best = best or self.best
        # 独自做的那一位，途中不把成绩念给用户听（和别的路线比不公平）；没跑起来的照常说原因
        self.advisor.heard(f"交了一版“{title}”" + ("" if self.alone and best else "：" + told.partition("\n")[0]))
        return best, f"交的“{title}”：{told}"

    def _look(self, code):
        try:
            with self.desk:
                if self.advisor.stop():  # 排队的时候用户按了停，就不跑了
                    return "你按了停，这一段没有运行。"
                self.looks += 1
                return "查到的：\n" + look(code, self.judge, self.best.trial if self.best else None, seconds=self.quota.seconds, most=self.quota.words)
        except PartError as exc:
            return f"查询没有运行成功：{exc}"
