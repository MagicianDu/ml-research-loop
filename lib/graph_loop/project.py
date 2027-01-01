"""一个问题从头到尾的过程：描述、确认、分析、选型、演化、验收、回退、使用。"""

from __future__ import annotations

import json
import platform
import re
import secrets
import threading
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from . import derive
from .board import Board
from .diagnose import describe, name_of
from .evolve import _fault, _splits, Evolution, Options
from .experience import Experience
from .explain import against, ballot, checked, facts as telling, measure, NAMES, report, renewed
from .graph import Graph
from .judge import Judge, JudgeError, Register
from .newpart import PartError, roomy, runs_out
from .parts import digest, fit, leaves, segment
from .problem import about, KINDS, Problem, confirm, echo, questions, understand
from .profile import analyze
from .propose import candidates
from .table import TableError, as_time, numeric, read_table, step_of


def plain(value):
    """转成可以存成 JSON 的普通数值。"""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def spoken(text):
    """新做法上页面的话，报错的原文换成大白话。大模型和研究员看的那份仍是原文。"""
    text = re.sub(r"(跑不起来：|用全部记录彩排时没跑成（)(.*?)(?=）。练习时|$)", lambda m: m[1] + _fault(m[2]), text, flags=re.S)
    return re.sub(r"^做完了：.*", "做完了：它自己收了工", text, flags=re.S)  # 交卷时说的是它的原话


def excuse(advisor, said):
    """有一步没做成，原因说成大白话。代码的毛病照代码的毛病说，不赖给大模型；认不出是谁的，只说出了错。"""
    if re.search(r"没有正常回复：(None)?\s*$", said):
        return "这一次没有给出内容"
    head, failed, raw = said.partition("没有通过检验：")
    if failed:
        return head + failed + _fault(raw)
    if _fault(said) == said.strip():
        return said
    if code := re.search(r"运行出错：.*|^[\w.]*(Error|Exception)(:.*)?$", said, re.ASCII | re.S):
        return _fault(code[0])
    return advisor.plainly(said) if "没有正常回复" in said or advisor.down and said == advisor.down[:300] else "这一步出了错"


class Project:
    def __init__(self, root, name, *, advisor=None, workers=None):
        if not re.fullmatch(r"[0-9a-z-]{4,40}", name):
            raise TableError("没有这个项目。")
        self.root, self.name = Path(root), name
        self.home = self.root / "projects" / name
        if not (self.home / "project.json").is_file():
            raise TableError("没有这个项目。")
        self.state = json.loads((self.home / "project.json").read_text(encoding="utf-8"))
        self.table = pd.read_pickle(self.home / "table.pkl")
        self.graph = Graph(self.home / "graph.sqlite3")
        self.register = Register(self.root / "finals.sqlite3")
        self.experience = Experience(self.root / "experience.sqlite3")
        self.advisor, self.workers, self.judges = advisor, workers, {}
        self.live = {}  # 按新做法正在进行的演化，随时看花了多少、谁在说话
        self._lock, self.threads, self.halt = threading.RLock(), {}, set()
        for branch in self.state["branches"].values():
            if branch["status"] in ("进行中", "中断") and branch.get("result") and branch.get("champion"):
                # 验收已经过了，只是后面的更新没做完（合上电脑、关了程序）。结果照样能用，不能让用户白等
                branch.update(status="完成", message="")
                branch["result"]["lines"].append("上次在后台继续更新时程序关掉了。现在用的是已经通过验收的版本，不影响使用。")
            elif branch["status"] == "进行中":
                branch.update(status="中断", message="上次已经选定一版，还没有验收。在图上点“定稿”选中的那一版，选“就用这个版本”，就能接着验收。" if branch.get("settled") else "上次没有跑完，可以从图上任一步重来。")

    @classmethod
    def create(cls, root, sentence, source, filename="", *, advisor=None, workers=None):
        table = read_table(source, filename)
        draft, asks = understand(sentence, table)
        name = time.strftime("%m%d-%H%M-") + secrets.token_hex(2)
        home = Path(root) / "projects" / name
        home.mkdir(parents=True)
        table.to_pickle(home / "table.pkl")
        (home / "project.json").write_text(json.dumps({
            "id": name, "sentence": sentence, "file": Path(filename).name, "rows": len(table), "columns": [str(c) for c in table.columns],
            "created": time.strftime("%Y-%m-%d %H:%M"), "draft": draft.payload(), "branches": {}, "active": None}, ensure_ascii=False), encoding="utf-8")
        made = cls(root, name, advisor=advisor, workers=workers)
        made.graph.put("P", "描述问题", sentence or "没有写描述", why="用户的原话", data={"file": Path(filename).name, "rows": len(table)})
        return made

    def _save(self):
        with self._lock:
            target = self.home / "project.json"
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps(plain(self.state), ensure_ascii=False), encoding="utf-8")
            temp.replace(target)

    # ---- 确认问题 ----
    def _confirm(self, draft, answers):
        """写回用户的回答。算出来的结果列，只在它就是结果时才用，别的时候一律当作没有这一列。"""
        out = confirm(draft, answers, self.table)
        hide = self._ahead(out.target)
        if not hide:
            return replace(out, ahead=())
        return self._mark(replace(out, late=tuple(c for c in out.late if c not in hide), drop=tuple(dict.fromkeys([*out.drop, *(c for c in self.table.columns if c in hide)]))).check(self.table))

    def _ahead(self, target):
        """装着以后的事、又不是这次的结果的列：别的算出来的结果，和算这次的结果用的那一列。"""
        made = self.state.get("made", [])
        return {m["name"] for m in made if m["name"] != target} | {m["column"] for m in made if m["name"] == target and m["how"] == "atmost"}

    def _mark(self, p):
        return replace(p, ahead=tuple(c for c in p.drop if c in self._ahead(p.target)))

    def _load(self, payload):
        return self._mark(Problem.load(payload))

    def interview(self, reply="", answers=None):
        """定义问题：大模型像顾问一样和用户对话，一轮一轮问清楚，每一轮都把定义更新一次。

        没读懂或给的定义用不了，就沿用上一次的定义，绝不带着错的往下走。answers 是用户亲手改过的，以用户的为准。
        """
        talk = self.state.setdefault("talk", [])
        if self.advisor is None or talk and not reply or sum(t["who"] == "claude" for t in talk) >= 4 * (1 + len(self.state["branches"])):
            return
        draft = Problem.load(self.state["draft"])
        if answers:
            draft = self._confirm(draft, answers)
        if reply:
            talk.append({"who": "user", "text": reply.strip()[:1000]})
        self.advisor.keep, wrong, done = self.home / "claude", "", None
        for _ in range(2):
            try:
                got = self.advisor.clarify(self.state["sentence"], self.table, draft, [*talk, *([{"who": "user", "text": f"（系统提示：这样定义用不了，{wrong}）"}] if wrong else [])], about(draft, self.table)["step"])
            except Exception as exc:  # noqa: BLE001  大模型没回话，不影响用户自己填
                got, wrong = {}, str(exc) or type(exc).__name__
            if not got:
                break
            before = self.table, list(self.state.get("made", []))
            try:
                if got["make"]:
                    self.table = derive.add(self.table, got["make"], draft.time, draft.keys, step_of(as_time(self.table[draft.time]))[1] or 30.44 * 86400)
                    self.state["made"] = [*before[1], got["make"]]
                done = self._confirm(draft, {**got["define"], **(answers or {})})
                break
            except TableError as exc:
                (self.table, self.state["made"]), wrong = before, str(exc)
        if done is not None:
            done = self._forget(done)
            if got["make"]:
                self.table.to_pickle(self.home / "table.pkl")
            talk.append({"who": "claude", "text": "\n".join([got["said"], *(q["ask"] for q in got["ask"])]), "said": got["said"], "ask": got["ask"]})
            self.state.update(draft=done.payload(), card=got["card"], risk=got["risk"])
        elif reply:
            talk.append({"who": "claude", "text": "这次没有读懂。", "said": "这一轮没有读懂你的话，下面的定义没有变。你可以换个说法，或直接在下面改。", "ask": []})
        self.state["read"] = done is not None or bool(self.state.get("read"))
        self._save()

    def _forget(self, draft):
        """上一轮谈话算出来、现在不用的列，从表里去掉。那一列装着以后的情况，留着只会让人误会。已经用它跑过的留着，旧结果还要用。"""
        used = {draft.target} | {b["problem"]["target"] for b in self.state["branches"].values()}
        gone = [m["name"] for m in self.state.get("made", []) if m["name"] not in used]
        if not gone:
            return draft
        self.table = self.table.drop(columns=gone)
        self.state["made"] = [m for m in self.state["made"] if m["name"] in used]
        return replace(draft, drop=tuple(c for c in draft.drop if c not in gone))

    def asks(self, answers=None):
        """按目前的回答重新给出问题，例如改了要预测的列以后。"""
        draft = Problem.load(self.state["draft"])
        if answers:
            draft = self._confirm(draft, answers)
        _, first = understand(self.state["sentence"], self.table)
        targets = next(q for q in first if q["id"] == "target")["options"]
        out = questions(draft, self.table, list(dict.fromkeys([draft.target, *(t["value"] for t in targets)])))
        found = [c for b in self.state["branches"].values() for c in (b.get("info") or {}).get("units", [])]
        odd = [c for c in dict.fromkeys([*draft.asis, *found]) if c not in (draft.target, *draft.late, *draft.drop)]
        if odd:
            out.append({"id": "asis", "ask": "这几列有些数像是写错了单位，哪几列其实没写错？", "type": "many", "value": list(draft.asis),
                        "options": [{"value": c, "label": c} for c in odd], "why": "没勾的，计算时用改正后的数。勾上以后就用表里原来的数。"})
        return out

    def about(self, answers=None):
        draft = Problem.load(self.state["draft"])
        draft = self._confirm(draft, answers) if answers else draft
        return {**about(draft, self.table), "warn": echo(draft, self.table), "made": next((derive.explain(m, step_of(as_time(self.table[draft.time]))[0]) for m in self.state.get("made", []) if m["name"] == draft.target), "")}

    def preview(self, rows=5, answers=None):
        draft = Problem.load(self.state["draft"])
        target = (self._confirm(draft, answers) if answers else draft).target
        head = self.table.drop(columns=[m["name"] for m in self.state.get("made", []) if m["name"] != target]).head(rows)
        return {"columns": [str(c) for c in head.columns], "rows": [["" if v is None or v != v else str(v) for v in r] for r in head.to_numpy(object)]}

    # ---- 开始和回退 ----
    def start(self, answers=None, *, options=None, wait=False):
        problem = self._confirm(Problem.load(self.state["draft"]), answers or {})
        origin = next(r for r in self.graph.order if self.graph.nodes[r]["step"] == "描述问题")
        return self._launch("第一次" if not self.state["branches"] else self._name(), problem, {"mode": "all", "parent": origin}, options, wait)

    def back(self, ref, action, *, answers=None, keys=None, options=None, wait=False):
        """回到图上任一步，从那里长出新分支。旧分支原样保留。"""
        if ref not in self.graph.nodes:
            raise TableError("图上没有这一步。")
        node = self.graph.nodes[ref]
        old = self.state["branches"].get(node["branch"]) or self.state["branches"].get(self.state["active"] or "")
        if old is None:
            raise TableError("这一步之前还没有开始过。")
        problem, was = self._load(old["problem"]), {"control": old.get("control"), "led": old.get("led", False)}
        if action == "redefine":
            fresh = self._confirm(problem, answers or {})
            return self._launch(self._name(), fresh, {"mode": "all", "parent": old["refs"]["P"]}, options, wait)
        if action == "plans":
            if not keys:
                raise TableError("至少选一种方案。")
            return self._launch(self._name(), problem, {"mode": "plans", "keys": list(keys), "refs": old["refs"], **was}, options, wait)
        if node["step"] != "版本" or "recipe" not in node["data"]:
            raise TableError("这一步不是一个版本，不能直接使用。")
        if action not in ("continue", "use"):
            raise TableError("不认识的操作。")
        options = options or Options()
        if action == "use":  # 直接用一个旧版本，裁判怎么切也照旧：配方里的编号是照它编的
            options = replace(options, led=was["led"])
        return self._launch(self._name(), problem, {"mode": action, "seed": self._before(ref) if was["led"] or options.led else ref, "refs": old["refs"], **was}, options, wait)

    def _before(self, ref):
        """验收以后才有的版本看过全部记录，编号也重编过，不能再拿来练习和验收：退回它在验收前的样子。"""
        nodes = self.graph.nodes
        passed = next((nodes[r] for r in self.graph.order if nodes[r]["step"] == "验收" and nodes[r]["branch"] == nodes[ref]["branch"]), None)
        while passed and nodes[ref]["seq"] > passed["seq"]:
            ref = nodes[ref]["parents"][0] if len(nodes[ref]["parents"]) == 1 else passed["uses"]["A"]
        return ref

    def switch(self, branch):
        if branch not in self.state["branches"]:
            raise TableError("没有这次尝试。")
        self.state["active"] = branch
        self._save()

    def stop(self, branch=None):
        self.halt.add(branch or self.state["active"])

    def _name(self):
        n = len(self.state["branches"]) + 1
        return f"第{'零一二三四五六七八九十'[n] if n <= 10 else n}次"

    def _launch(self, branch, problem, plan, options, wait):
        with self._lock:
            if any(b["status"] == "进行中" for b in self.state["branches"].values()):
                raise TableError("上一次还在进行，请等它完成或先停止。")
            self.state["branches"][branch] = {"status": "进行中", "stage": "准备", "message": "", "problem": problem.payload(),
                                              "refs": dict(plan.get("refs", {})), "started": time.time(), "result": None, "mode": plan["mode"], "led": bool(options and options.led)}
            if options and options.led:
                self.state["branches"][branch].update(cost={"all": 0.0, "control": 0.0, "known": False}, control=plan["control"] if plan["mode"] == "use" else None)
            self.state["active"] = branch
            self._save()
        if wait:
            self._guard(branch, problem, plan, options)
        else:
            self.threads[branch] = threading.Thread(target=self._guard, args=(branch, problem, plan, options), daemon=True)
            self.threads[branch].start()
        return branch

    def _guard(self, branch, problem, plan, options):
        state = self.state["branches"][branch]
        try:
            self._run(branch, problem, plan, options or Options())
            state.update(status="完成", stage="完成")
        except (TableError, JudgeError) as exc:
            if state["led"] and exc.__cause__ is not None:  # 说给用户的是大白话，原文留底
                (self.home / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
            state.update(status="出错", message=str(exc))
        except Exception as exc:  # noqa: BLE001 后台线程的异常必须让用户看到
            (self.home / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
            state.update(status="出错", message=f"系统内部出错（{type(exc).__name__}）。详情已存入项目文件夹的 error.log。")
        finally:
            state["seconds"] = time.time() - state["started"]
            self.live.pop(branch, None)
            self.halt.discard(branch)
            self._save()

    # ---- 主流程 ----
    def judge(self, problem, reserve=True, layers=2):
        key = json.dumps([problem.payload(), reserve, layers], sort_keys=True, ensure_ascii=False)
        if key not in self.judges:
            parts = self.judge(problem, layers=layers).parts if not reserve else None
            self.judges[key] = Judge(self.table, problem, register=self.register, workers=self.workers, parts=parts, reserve=reserve, layers=layers)
        return self.judges[key]

    def _relearned(self, branch):
        """新做法重学以后的裁判。程序重开过就照样另建一位：用哪些列、数字列分几档，都照练习时的来。"""
        if branch not in self.judges:
            state = self.state["branches"][branch]
            problem = self._load(state["problem"])
            practice = self.judge(problem, layers=3)
            for name in set().union(*map(_splits, (self.graph.nodes[state["champion"]]["data"]["recipe"], *state.get("spares", ())))):
                segment(practice.dev, name)  # 分几档，用到才记
            self.judges[branch] = self.judge(problem, reserve=False, layers=3).alike(practice)
        return self.judges[branch]

    def _spent(self, branch):
        """这一次花了多少。“多花”是总数减去对照线那段对话。"""
        if evolution := self.live.get(branch):
            ask = evolution.advisor
            self.state["branches"][branch]["cost"] = {"all": ask.cost if ask else 0.0, "control": evolution.control_cost, "known": bool(ask and ask.priced)}

    def _stage(self, branch, text):
        self.state["branches"][branch].update(stage=text, since=time.time())
        self._spent(branch)
        self._save()

    def _tell(self, branch, text):
        """大模型在做什么，一句一句记下来，给正在等的用户看。"""
        with self._lock:
            log, more = self.state["branches"][branch].setdefault("log", []), {}
            if evolution := self.live.get(branch):
                text, line = spoken(text), getattr(evolution.advisor._mine, "line", None)
                if line:  # 几条线同时做，写明是谁说的
                    text, more = f"【{evolution.researchers[line].line}】{text}", {"line": line}
                self._spent(branch)
            log.append({"at": time.time(), "text": text[:160], **more})
            del log[:-40]
        self._save()

    def _run(self, branch, problem, plan, options):
        graph, state = self.graph, self.state["branches"][branch]
        refs, made, ask, led, checks = state["refs"], {}, self.advisor, options.led, None
        judge = self.judge(problem, layers=3 if led else 2)
        if led and ask is not None:
            ask.cost, ask.priced = 0.0, False  # 花费上限按每次开工算，前面几次的不加进来
            most = ask.limit
        if ask is not None:
            ask.keep, ask.card, ask.heard = self.home / "claude", self.state.get("card", {}), lambda text: self._tell(branch, text)

        def begin(info):
            evolution = Evolution(judge, info, experience=self.experience, project=self.name, options=options, advisor=ask,
                                  sink=lambda event, item: self._record(branch, refs, made, evolution, event, item))
            evolution.stop = lambda: branch in self.halt
            if led:
                self.live[branch] = evolution
            return evolution
        if plan["mode"] == "all":
            self._stage(branch, "定义问题")
            refs["P"] = graph.put("P", "定义问题", f"{KINDS[problem.kind]}：{problem.target}", why=self._meaning(problem, judge),
                                  data={"problem": problem.payload(), "card": self.state.get("card", {}), "talk": [{"who": t["who"], "text": t["text"]} for t in self.state.get("talk", [])]},
                                  parents=[plan["parent"]], branch=branch)
            self._stage(branch, "分析数据")
            facts, info = analyze(judge, self.table)
            state["info"] = info
            checks = judge.selfcheck()
        info = state.setdefault("info", self._info(branch, judge))
        evolution, plans, found = begin(info), candidates(judge, info), []
        if plan["mode"] == "all" and ask is not None:
            evolution.study(plans)
            plans = evolution.propose(plans)
            found = evolution.found
        if plan["mode"] == "all":
            refs["D"] = graph.put("D", "分析数据", "看懂这张表", why=found[0] if found else facts[0]["text"], data={"found": found, "facts": facts, "info": plain(info)},
                                  uses={"P": refs["P"]}, branch=branch)
            refs["E"] = graph.put("E", "环境", "运行环境", data={"python": platform.python_version(), "numpy": np.__version__,
                                                           "sklearn": sklearn.__version__, "system": platform.system()}, branch="共用")
        way = self._method(problem, judge)
        if plan["mode"] == "all" or plan["led"] != led and graph.nodes[refs["X"]]["why"] != way:
            # 换了做法接着改，记录的切法也变了：测试办法重写一站，后面的都接到这一站，不能沿用原来的话
            refs["X"] = graph.put("X", "测试办法", "先定好怎么算好", why=way, data={"checks": checks or judge.selfcheck()},
                                  uses={k: refs[k] for k in "PDE"}, branch=branch)
        if plan["mode"] == "plans":
            # 大模型自己提的解法记在图上，重来时照样能选
            plans += [{**c, "recipe": None, "skip": None} for c in graph.nodes[refs["K"]]["data"]["plans"] if c.get("plan")] if refs.get("K") else []
            for c in plans:
                if c["key"] not in plan["keys"] and c["key"] != "rule":
                    c["skip"], c["plan"] = "这次你没有选它", None
            if ask is not None:
                evolution.study(plans)
        if plan["mode"] in ("all", "plans"):
            refs["K"] = graph.put("K", "候选方案", f"{sum(not c['skip'] for c in plans)} 种解法", why="先列出可能的解法，再为每种选一个最简单、能跑的第一代版本。",
                                  data={"plans": [{k: c[k] for k in ("key", "name", "idea", "suits", "skip", "why", "plan") if c.get(k) or k in ("key", "name", "idea", "suits", "skip")} for c in plans]},
                                  uses={k: refs[k] for k in "PDX"}, branch=branch)
        graph.mark(branch, {**refs, "A": None}, "准备开始演化")
        self._stage(branch, "第 1 代")
        if led and plan["mode"] in ("continue", "plans"):
            self._bring(evolution, plan)
        if plan["mode"] in ("continue", "use"):
            node = graph.nodes[plan["seed"]]
            line = node["data"]["line"]
            seed = {"line": "program" if line == "control" else line, "recipe": node["data"]["recipe"], "title": f"从“{node['title']}”重新出发", "why": "你选了这个版本", "ref": plan["seed"]}
            if plan["mode"] == "use":
                options = Options(**{**options.__dict__, "generations": 1, "merge": False, "propose": False, "rounds": 0})
                evolution.opt = options
            if "members" in seed["recipe"] and plan["mode"] == "continue":
                seeds = [{**seed, "line": f"{name_of(m)}{i + 1}", "recipe": m} for i, m in enumerate(leaves(seed["recipe"])) if m["model"] != "rule"]
            else:
                seeds = [seed]
            champion = evolution.run(plans, seeds)
        else:
            champion = evolution.run(plans)
        if led and plan["mode"] != "use":
            champion = self._settle(branch, refs, made, evolution)
        if led and ask is not None and branch in self.halt and ask.plainly(ask.down).endswith("中途没有回应"):
            ask.down, ask._missed, ask.limit = "", 0, most  # 按停会打断正在等的那几句，不算叫不应：不用提醒，说明照样请它写
        self._stage(branch, "最后验收")
        others = {}
        if digest(champion.recipe) != digest(judge.simple()):
            others["rule"] = judge.simple()
        settled = evolution.settled
        if evolution.root is not champion and evolution.root.recipe["model"] != "rule" and not (settled and settled["chosen"] in ("control", "spare")):  # 这两种都不是演化出来的
            others["first"] = evolution.root.recipe
        if problem.current and problem.current.startswith("col:"):
            others["current"] = "current"
        if settled and evolution.control is not None and settled["chosen"] != "control":
            others["control"] = evolution.control.recipe
        look = (evolution.advice or {}).get("check", [])
        if look:
            # 验收数据还锁着的时候就写下要查什么，免得看了成绩再挑好听的说
            graph.put("X", "检查单", "验收前定好要单独看的情况", why=evolution.advice["why"], data={"check": look}, uses={k: refs[k] for k in "PDE"}, branch=branch)
        accepted = judge.accept(champion.recipe, others, f"{self.name}/{branch}")
        if "control" in accepted.get("failed", ()):
            state["control"] = evolution.control = None
            evolution.control_why = "它那一版在验收的记录上没跑成"

        def second(why="", cost=None):
            return against(problem, accepted["versus"].get("control"), settled["chosen"], settled["blind"] or why, cost or {}, old=bool(evolution.control and evolution.control.source))
        ref = made[champion.id]
        found = plain(report(judge, evolution, accepted, graph, ref, branch, info))
        if ask is None or not ask.down:
            found["warnings"] = [f"{n.rstrip('。')}。其余路线照常进行。" for n in state.get("notes", [])] + found["warnings"]
        found["lines"] += state.get("told", [])
        found["checked"] = plain(checked(judge, accepted, look))
        if settled:
            found["against"] = second(evolution.control_why, state["cost"])
        passed = graph.put("K", "验收", found["headline"], why=found["lines"][0],
                           data={**{k: found[k] for k in ("level", "lines", "warnings", "loss", "seen", "checked")}, "gen": evolution.gen + 1},
                           uses={"A": ref, "X": refs["X"], **({"K": state["settled"]["step"]} if settled else {})}, branch=branch)
        graph.mark(branch, {**refs, "A": ref}, "完成验收", {"loss": plain(accepted["loss"])})
        state.update(result=found, champion=ref, spares=plain(evolution.spares()), whole=False)
        if plan["mode"] != "use" and branch not in self.halt:
            # 验收成绩已经记下，不会再改。接着把最新一段记录也用上，决定最后交付哪个版本
            self._stage(branch, "加入最新数据")
            try:
                whole = self.judge(problem, reserve=False, layers=3 if led else 2)
                champion = (evolution.refit if led else evolution.renew)(whole, analyze(whole, self.table)[1])
                ref = made[champion.id]
                if led:
                    whole = self.judges[branch] = evolution.judge  # 重学时照练习的编号另建了一位，以后给新表算结果也用它
                found = plain(renewed(found, evolution, whole, graph, ref, judge.hidden if led else int(judge.final_mask.sum())))
                graph.mark(branch, {**refs, "A": ref}, "加入最新数据后定稿")
                state.update(result=found, champion=ref, spares=plain(evolution.spares()), whole=True)
            except Exception:  # noqa: BLE001  这一步只是锦上添花，出错就交付验收过的版本
                (self.home / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
                found["warnings"].append("加入最新数据时出了错，交付的是验收过的版本，不影响使用。")
        if ask is not None:
            # 结果这时已经能用了，不耽误用户；提前按停的，也该知道为什么是这个办法
            ask.stop = lambda: False
            broke = led and ask.spent
            if not broke:
                self._stage(branch, f"正在等 {ask.name} 写说明")
            try:
                # 钱还没花完，也不提为什么没有对照：那里面可能有复核的事
                known = {**found, "against": second()} if settled else found
                found["told"] = {} if broke else ask.tell({**telling(known, self.state.get("card"), self.state["sentence"]), "数据里查到的规律": evolution.found})
            except Exception:  # noqa: BLE001  没写成说明，不影响结果
                found["told"] = {}
            if broke:
                found["warnings"].insert(0, f"这一次的钱用完了，剩下几步没有请它做，结果是用已有的版本收尾的（这一次的上限是 ${ask.budget:g}，可能略超一点）。")
            if ask.down:
                why = "你的 Claude 套餐这一段的额度用完了" if re.search("limit|额度", ask.down, re.I) else f"{ask.name} 中途没有回应"
                why = ask.plainly(ask.down) if led else f"{why}（{ask.down[:120]}）"
                found["warnings"].insert(0, f"{why}。剩下几步没有请它做，结果是用已有的版本收尾的。等它恢复以后，在图上点一站，选“从这里继续改进”，可以接着改。")
            if led:
                self._spent(branch)
            if settled:
                found["against"] = second(evolution.control_why, state["cost"])
            state.update(result=found)
        graph.put("K", "可用的结果", found["short"], why=found["lines"][-1] if state["whole"] else found["lines"][0],
                  data={"lines": found["lines"], "told": found.get("told", {})}, uses={"A": ref, "K": passed}, branch=branch)

    def _bring(self, evolution, plan):
        """接着旧分支做：把它的对照版请回来，不重做。没有就写明原因，也不补做。"""
        if plan["control"]:
            node = self.graph.nodes[plan["control"]]
            evolution.adopt(node["data"]["recipe"], node["title"], "上一次它自己做的那一版，请回来作对照，不重做", source=plan["control"])
        else:
            evolution.control_why = "原来那一次没有留下能用的对照版，接着做时不重做" if plan["led"] else "原来那一次没有请 Claude 单独做一份，接着做时不补做"

    def _settle(self, branch, refs, made, evolution):
        """定稿，写成一站。结果先存盘再验收：程序这时关掉，重开以后直接用选定的那一版，不再打分。"""
        state, problem = self.state["branches"][branch], evolution.judge.problem
        champion, rule = evolution.settle(f"{self.name}/{branch}/复核"), evolution.judge.trial(evolution.judge.simple())
        got = evolution.settled
        ref, scores = made[champion.id], plain({name: got["scores"].get(name) for name in got["versions"]})
        step = self.graph.put("K", "定稿", f"选了“{NAMES[got['chosen']]}”", why=got["why"], uses={"A": ref, "X": refs["X"]}, branch=branch,
                              data={"gen": evolution.gen, "refs": [made[v.id] for v in got["versions"].values()], "scores": scores, "lines": ballot(problem, got)})
        state.update(control=made[evolution.control.id] if evolution.control else None, early={"ref": ref, "gain": float(1 - champion.loss / rule["loss"])} if champion.loss < 0.97 * rule["loss"] else None,
                     settled=plain({"chosen": got["chosen"], "ref": ref, "step": step, "scores": scores, "failed": {name: _fault(said) for name, said in got["failed"].items()}, "why": got["why"], "layers": got["layers"], "seen": got["seen"]}))
        self._save()
        return champion

    def _early(self, branch, made, evolution):
        """还没演化完，也先让用户用得上：记下目前最好的版本。只在练习里赢过最简单的办法才给，还没有验收。"""
        state, lines = self.state["branches"][branch], evolution.lines
        if state.get("champion") or not lines:
            return
        best, rule = evolution.best(), evolution.judge.trial(evolution.judge.simple())
        if best.id in made and best.loss < 0.97 * rule["loss"]:
            state["early"] = {"ref": made[best.id], "gain": float(1 - best.loss / rule["loss"])}

    def _info(self, branch, judge):
        return analyze(judge, self.table)[1]

    def _record(self, branch, refs, made, evolution, event, v):
        """演化中的每件事都登记到图上。"""
        graph, state = self.graph, self.state["branches"][branch]
        if event in ("busy", "decision", "generation"):
            self._early(branch, made, evolution)
            if evolution.alone:
                state["control"] = made[evolution.control.id] if evolution.control else None
        if event == "version":
            parents = [made[p] for p in v.parents] + ([v.source] if v.source else [])
            uses = {k: refs[k] for k in "PDEX"} | ({"K": refs["K"]} if refs.get("K") and v.id not in evolution.alone else {})  # 独自做的那一位没看过候选方案
            made[v.id] = graph.put("A", "版本", v.title, why=v.why, parents=parents, uses=uses, branch=branch,
                                   data={"name": v.id, "gen": v.gen, "line": v.line, "recipe": v.recipe, "how": describe(v.recipe), "move": v.move})
        elif event == "decision":
            why = spoken(v.reason) if evolution.opt.led else v.reason
            data = {"status": v.status, "reason": why, "name": v.id}
            if v.trial is not None:
                data.update(loss=v.loss, text=measure(evolution.judge.problem, v.loss))
            if v.versus:
                data.update({k: v.versus[k] for k in ("gain", "low", "high", "tries")})
            graph.put("K", "决定", v.status, why=why, data=plain(data), uses={"A": made[v.id], "X": refs["X"]}, branch=branch)
        elif event == "diagnosis":
            graph.put("K", "诊断", "错在哪里", data={"found": plain([{k: f[k] for k in ("text", "size")} for f in v.found[:5]])}, uses={"A": made[v.id]}, branch=branch)
        elif event == "generation":
            graph.mark(branch, {**refs, "A": made[v["best"].id]}, f"第 {v['gen']} 代结束")
            self._stage(branch, f"第 {v['gen'] + 1} 代")
        elif event == "busy":
            self._stage(branch, v or "第 1 代")
        elif event == "notes":
            graph.put("K", "研究笔记", "研究笔记", data=plain({k: v[k] for k in ("notes", "looks", "tries", "cost")}), uses={"A": made[v["version"].id]}, branch=branch)
        elif event == "note":
            if evolution.opt.led and not v.get("fine"):
                if branch in self.halt and "不再等" in v["text"]:
                    return  # 是用户自己按的停，不用再提醒一遍
                v = {**v, "text": excuse(evolution.advisor, v["text"])}
            # fine 是正常的判断，不是出了问题，只写进工作记录和说明，不当警告
            state.setdefault("told" if v.get("fine") else "notes", []).append(f"{v['title']}：{v['text']}")
            if v.get("fine"):
                self._tell(branch, f"{v['title']}：{v['text']}")
        elif event == "part":
            graph.put("K", "候选方案", f"新线索：{v['title']}", why=v["why"], data={"source": v["source"], "part": v["id"]}, uses={"D": refs["D"]}, branch=branch)

    # ---- 说明 ----
    def _meaning(self, p, judge):
        word = judge.vocab.get("step") or "期"
        who = "、".join(p.keys)
        text = {"number": f"提前算出“{p.target}”是多少", "stock": f"按“{p.target}”决定该安排多少，让多备和少备的总损失最小",
                "class": f"判断“{p.target}”是哪一种", "rank": f"从 {p.pool} 个里挑出 {p.capacity} 个，" + (f"“{p.target}”最可能是“{p.positive}”的排在前面" if about(p, self.table)["yes"] else f"让“{p.target}”合计最多")}[p.kind]
        if who:
            text = f"对每个{who}，" + text
        if p.time:
            text += f"；提前 {p.lead - p.wait} {word}，一次定 {p.span} {word}"
        if p.wait:
            text += f"；这个结果要过 {p.wait} {word}才知道，所以最近 {p.wait} {word}的记录不能当答案学"
        if p.late:
            text += "；决定时还不知道" + "、".join(f"“{c}”" for c in p.late)
        if p.wait and p.soon:
            text += f"，但能用到前 {p.lead - p.wait} {word}为止的记录" + (f"（{'、'.join(f'“{c}”' for c in p.slow)}要和结果一样等）" if p.slow else "")
        return text + "。"

    def _method(self, p, judge):
        share = f"最后留出的 {int(judge.final_mask.sum())} 条只在验收时打开。"
        if judge.layers == 3:
            share = f"另留 {judge.hidden} 条：一部分定稿时打开一次，从几个候选里挑一个，其余的到验收才打开。"
        if p.time:
            return f"像真实使用那样，只用过去的记录猜后面的结果，这样反复测试 {len(judge.folds)} 次。{share}"
        return f"轮流留一部分当考题，用其余的学习，这样反复测试 {len(judge.folds)} 次。{share}"

    # ---- 使用结果 ----
    def answers(self, table):
        """结果表里最该先看的列：是谁、什么时候、答案是什么。"""
        p = Problem.load(self.state["branches"][self.state["active"]]["problem"])
        mine = ("建议数量", "预测" + p.target, "可能最低", "可能最高", f"“{p.positive}”的可能性", "是否提醒", "判断", "把握", "名次", "进名单", "突出的线索", "备注")
        return [c for c in (*([p.time] if p.time else []), *p.keys, *mine) if c in table.columns]

    def asked(self, table):
        """结果表里哪些行是要算的。已经有结果的行、和算不了又没有说明的行不算。"""
        answer = next((c for c in self.answers(table) if c.startswith(("建议数量", "预测", "“", "判断", "名次"))), None)
        if answer is None:
            return pd.Series(True, index=table.index)
        return table[answer].notna() | (table["备注"].fillna("").astype(str) != "" if "备注" in table else False)

    def _final(self, branch):
        state = self.state["branches"].get(branch or self.state["active"] or "")
        if not state or not (state.get("champion") or state.get("early") and state["status"] in ("进行中", "中断")):
            raise TableError("还没有可用的结果。")
        problem = self._load(state["problem"])
        if state.get("led"):
            return state, problem, self._relearned(branch or self.state["active"]) if state.get("whole") else self.judge(problem, layers=3)
        return state, problem, self.judge(problem, reserve=not state.get("whole"))

    def ahead(self, branch=None):
        """直接算下一期：替用户把新表列好，马上算。返回 (结果, 说明, 列好的新表)。"""
        _, problem, judge = self._final(branch)
        table, blank = next_sheet(judge)
        if not len(table):
            raise TableError("这类问题的下一批是谁，表里看不出来。请把想知道结果的那些行放进一张新表。")
        out, notes = self.score(table, branch=branch)
        if "名次" in out:
            out = out.sort_values([c for c in (problem.time, "名次") if c], kind="stable", ignore_index=True)
        if blank:
            notes.insert(0, "、".join(f"“{c}”" for c in blank) + "事先不知道，这次空着算。想更准，就下载列好的新表，填上以后再传上来。")
        return out, notes, table

    def score(self, source, filename="", branch=None):
        """用选定的版本处理一张新表。交付前用全部已知记录重新学一遍。"""
        state, problem, judge = self._final(branch)
        final = state.get("champion")
        recipe = self.graph.nodes[final or state["early"]["ref"]]["data"]["recipe"]
        out, notes = score(judge, recipe, source if isinstance(source, pd.DataFrame) else read_table(source, filename), state.get("spares", ()),
                           made=next((m for m in self.state.get("made", []) if m["name"] == problem.target), None))
        return out, notes if final else ["这是演化途中的版本算的，还没有用没见过的记录验收。演化完以后请重算一次。", *notes]


def _written(days):
    """日期照用户写的样子交还。Excel 里的日期没有原文，只有整天的就不带钟点。"""
    if pd.api.types.is_datetime64_any_dtype(days):
        return days.dt.strftime("%Y-%m-%d" if (days == days.dt.normalize()).all() else "%Y-%m-%d %H:%M")
    if pd.api.types.is_numeric_dtype(days) and (days % 1 == 0).all():
        return days.astype(int)
    return days


def next_sheet(judge):
    """列好下一期要填的表：最近还在的每个对象一行。不会变的列照抄，每期加一的列往下数，跟着星期走的按星期填，其余留空。"""
    p, known = judge.problem, judge.context
    ready = [c for c in known.columns if c in (p.time, *p.keys, *judge.dev.nums, *judge.dev.cats)]
    if not p.time or not p.keys:
        return pd.DataFrame(columns=ready), []
    times, seconds = as_time(known[p.time]), judge.vocab.get("seconds")
    move = (lambda n: pd.DateOffset(months=n)) if not seconds or judge.vocab["step"] == "月" else (lambda n: pd.Timedelta(seconds=n * seconds))
    first, start = p.lead - p.wait, times.max()
    recent = known[times > start - move(60)].assign(**{"\0t": times[times > start - move(60)]})
    alive = recent[recent["\0t"] > start - move(7)].drop_duplicates(list(p.keys))[list(p.keys)]
    days = [start + move(first + i) for i in range(p.span)]
    out = pd.concat([alive.assign(**{"\0t": d}) for d in days], ignore_index=True)
    blank, by, week = [], recent.groupby(list(p.keys), dropna=False), judge.vocab["step"] == "天"
    for c in [c for c in ready if c not in (p.time, *p.keys)]:
        if (by[c].nunique(dropna=False) <= 1).mean() > 0.95:
            out = out.merge(by[c].last().rename(c).reset_index(), on=list(p.keys), how="left")
        elif numeric(known[c]) and (by[c].diff().dropna() == 1).mean() > 0.6:
            last = out[list(p.keys)].merge(by.agg(**{"v": (c, "last"), "d": ("\0t", "max")}).reset_index(), on=list(p.keys), how="left")
            out[c] = last["v"].to_numpy() + np.round((out["\0t"] - last["d"]).dt.total_seconds().to_numpy() / (seconds or 30.44 * 86400))
            if (out[c] % 1 == 0).all():
                out[c] = out[c].astype(int)
        elif week and (recent.groupby(recent["\0t"].dt.dayofweek)[c].nunique(dropna=False) <= 1).all():
            out[c] = out["\0t"].dt.dayofweek.map(recent.groupby(recent["\0t"].dt.dayofweek)[c].last())
        else:
            out[c] = None
            blank.append(c)
    out[p.time] = _written(out["\0t"])
    return out[ready], blank


def score(judge, recipe, new, spares=(), made=None):
    """spares 是备用办法。选定的办法在新表上跑不动时依次换用，并告诉用户，不能只扔给他一个报错。made 是结果列的算法（从别的列算出来时才有）。"""
    p = judge.problem
    need = [c for c in (*p.keys, p.time, *judge.dev.nums, *judge.dev.cats) if c]
    missing = [c for c in dict.fromkeys(need) if c not in new.columns]
    if missing:
        raise TableError("新表缺少这些列：" + "、".join(f"“{c}”" for c in missing) + "。")
    new = new.copy()
    if p.target not in new:
        new[p.target] = np.nan
    if new[p.target].notna().all():
        raise TableError(f"新表里每一行都已经有“{p.target}”了。请把想知道的那些行留空。")
    known, notes = judge.context, []
    new["\0row"] = np.arange(len(new))
    if p.time:
        from .table import as_time

        stamps = as_time(new[p.time])
        if stamps is None or stamps.isna().any():
            raise TableError(f"新表里“{p.time}”有些日期看不懂。")
        written = _written(new[p.time])
        new[p.time] = stamps
        known = known.assign(**{p.time: as_time(known[p.time])})
        # 同一对象同一天以新表为准
        both = [p.time, *p.keys]
        old = pd.MultiIndex.from_frame(known[both].astype(str))
        fresh = pd.MultiIndex.from_frame(new[both].astype(str))
        known = known[~old.isin(fresh)]
        whole = pd.concat([known, new], ignore_index=True)
        unit = judge.vocab.get("seconds") or 30.44 * 86400
        if made and made["column"] in new and (stamps.min() - known[p.time].max()).total_seconds() <= 2.5 * unit:
            # 新表接得上旧表，以前还不知道的结果现在可能知道了，重新算一遍
            whole[p.target] = derive.add(whole.drop(columns=p.target), made, p.time, p.keys, unit)[p.target]
    else:
        whole = pd.concat([known, new], ignore_index=True)
    led = judge._made["layers"] == 3
    # 新做法里数字列的分档也记在 vocab 里，要多抄一层，不然这张表学到的会写回去
    board = judge._open(whole) if led else Board(whole, p, vocab={**judge.vocab}, parts=judge.parts)
    row = board.frame["\0row"].to_numpy(float)
    todo = np.flatnonzero(np.isfinite(row) & ~np.isfinite(board.y))
    known = np.flatnonzero(np.isfinite(board.y))
    for turn, way in enumerate((recipe, *spares)):
        try:
            with roomy():
                pred = fit(way, board, known).predict(board, todo)
        except PartError as exc:
            said = _fault(str(exc)) if led else str(exc)
            if turn == len(spares):
                raise TableError(f"选定的办法在这张表上没跑成（{said}）。请回到图上换一个版本。") from exc
            if not turn:
                wrong = said
            continue
        if turn:
            notes.append(f"选定的办法在这张表上没跑成（{wrong}），这次改用备用的办法“{describe(way)}”。它通常会差一些，建议回到图上选“从这里继续改进”。")
        recipe = way
        break
    if p.time:
        ends = [d for x in leaves(recipe) if x["model"] == "program" for d in [runs_out(x["source"], judge.dev.stamps.max())] if d is not None]
        if ends and (over := int((board.stamps.iloc[todo] > min(ends)).sum())):
            notes.append(f"这个办法里的节假日这类日期清单只写到 {min(ends):%Y-%m-%d}，新表里有 {over} 行在那以后，遇到节假日可能不准。请回到图上选“从这里继续改进”，把清单续上。")
    out = new.drop(columns=["\0row"]).copy()
    if p.time:
        out[p.time] = written
    place = row[todo].astype(int)
    far = np.zeros(len(todo), bool)
    if p.time:
        far = board.gap[todo] > p.lead + p.span - 1
        if far.any():
            word = judge.vocab.get("step") or "期"
            notes.append(f"有 {int(far.sum())} 行超出测试过的范围（最多往后 {p.lead + p.span - 1} {word}），没有给出结果。请补上最近的实际记录，或回到“定义问题”改大范围。")

    def fill(name, values):
        full = np.full(len(out), None, object)
        full[place[~far]] = np.asarray(values, object)[~far]
        out[name] = full
    whole_number = p.kind in ("number", "stock") and np.allclose(judge.dev.y[~judge.dev.capped] % 1, 0)
    if p.kind == "stock":
        fill("建议数量", [int(round(v)) if whole_number else round(float(v), 2) for v in pred])
    elif p.kind == "number":
        trial = judge.trial(recipe)
        size = np.sqrt(np.maximum(np.abs(trial["pred"]), 1))
        low, high = np.quantile((judge.dev.y[trial["idx"]] - trial["pred"]) / size, [0.1, 0.9])
        own, floor = np.sqrt(np.maximum(np.abs(pred), 1)), 0 if judge.dev.y.min() >= 0 else -np.inf
        fill("预测" + p.target, [round(float(v), 1 if whole_number else 2) for v in pred])
        fill("可能最低", [round(float(v), 1) for v in np.maximum(pred + low * own, floor)])
        fill("可能最高", [round(float(v), 1) for v in pred + high * own])
        notes.append("“可能最低”和“可能最高”之间，大约有八成的把握。")
    elif p.kind == "class":
        names = judge.vocab["classes"]
        if len(names) == 2 and p.positive in names:
            one, line = names.index(p.positive), p.over / (p.over + p.under)
            fill(f"“{p.positive}”的可能性", [round(float(v), 3) for v in pred[:, one]])
            fill("是否提醒", ["是" if v >= line else "" for v in pred[:, one]])
        else:
            fill("判断", [names[i] for i in pred.argmax(1)])
            fill("把握", [round(float(v), 3) for v in pred.max(1)])
    else:
        # 一次交来几天的，每天各排各的；一天里只有零星几个，才放在一起排
        batch = board.t[todo] if board.t is not None and np.median(np.unique(board.t[todo], return_counts=True)[1]) > p.capacity else np.zeros(len(pred), int)
        rank = pd.Series(-pred).groupby(batch).rank(method="first").astype(int).to_numpy()
        fill("名次", rank)
        fill("进名单", ["是" if r <= p.capacity else "" for r in rank])
        fill("突出的线索", stand_out(judge, board, todo, batch, rank <= p.capacity))
    if far.any():
        note = np.full(len(out), "", object)
        note[place[far]] = "超出测试过的范围"
        out["备注"] = note
    return out, notes


def stand_out(judge, board, todo, batch, listed, most=3):
    """名单上的每一个，哪几条线索特别突出，让人能去现场核对。只看单独拿来挑也管用的线索，不说成是算法的全部理由。"""
    keys, seen = [], set()
    for name, way in judge.handy(useful=True):
        base = (re.search("“(.+?)”", name) or [None, name])[1]  # 同一列的几种算法只留最管用的一种
        if base not in seen:
            seen.add(base)
            keys.append((name, way))
    table, said = judge.alone(board), [[] for _ in todo]
    for name, way in [k for k in keys[:6] if k in table]:
        value = table[name, way][todo]
        place = pd.Series(-value).groupby(batch).rank(method="max").to_numpy()  # 大家都一样的，不算突出
        size = pd.Series(value).groupby(batch).transform("size").to_numpy()
        for i in np.flatnonzero(listed & (place <= np.maximum(judge.problem.capacity, 0.1 * size)) & (size > 1)):
            shown = abs(value[i]) if value[i] == 0 else value[i] if way == "从高到低" else -value[i]
            if len(said[i]) < most:
                said[i].append(_plain(name, shown) + f"（{size[i]:.0f} 个里第 {place[i]:.0f} {'高' if way == '从高到低' else '低'}）")
    return ["；".join(s) or "没有哪一条特别突出，几条合起来看才靠前" if on else "" for s, on in zip(said, listed)]


def _plain(name, value):
    """一条线索和它的数，说成一句话：“振动”最近在升 0.39，“温度”近期比平时低 2.9。"""
    number = f"{abs(value):.0f}" if abs(value) >= 1000 else f"{abs(value):.3g}"
    for tail, up, down in (("近期比平时高多少", "近期比平时高", "近期比平时低"), ("最近在升还是在降", "最近在升", "最近在降")):
        if name.endswith(tail):
            return f"{name[:-len(tail)]}{up if value >= 0 else down} {number}"
    return f"{name} {'-' if value < 0 else ''}{number}"


def listing(root):
    """已有的项目，新的在前。"""
    out = []
    for path in sorted(Path(root).glob("projects/*/project.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            s = json.loads(path.read_text(encoding="utf-8"))
            live = s["branches"].get(s["active"] or "", {})
            out.append({"id": s["id"], "sentence": s["sentence"], "created": s["created"], "status": live.get("status", "待确认"),
                        "headline": (live.get("result") or {}).get("headline", "")})
        except (json.JSONDecodeError, KeyError):
            continue
    return out
