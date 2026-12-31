"""整张演进图。内容存在版本账本里，这里负责登记、追溯来由、回到任一步。"""

from __future__ import annotations

import time
from pathlib import Path
from threading import RLock

from lib.version_store import KINDS, Ledger, require

STEPS = ["描述问题", "定义问题", "分析数据", "测试办法", "候选方案", "版本", "定稿", "验收", "可用的结果"]


class Graph:
    """节点存成不可改的版本；决定、诊断等结论另存为知识节点，指向它评价的对象。"""

    def __init__(self, path):
        self.path, self._lock = Path(path), RLock()
        self.ledger = Ledger(self.path) if self.path.is_file() else Ledger.create(self.path)
        self.nodes, self.order = {}, []
        for ref, body in self.ledger.listing():
            self._index(ref, body)

    def _index(self, ref, body):
        if ref not in self.nodes:
            self.order.append(ref)
        self.nodes[ref] = {"id": ref, "kind": body["kind"], "parents": body["parents"], "uses": body["uses"], **body["payload"]}

    def put(self, kind, step, title, *, why="", data=None, parents=(), uses=None, branch="主线"):
        with self._lock:
            payload = {"step": step, "title": title, "why": why, "data": data or {}, "branch": branch,
                       "seq": len(self.order), "at": time.strftime("%Y-%m-%d %H:%M:%S")}
            ref = self.ledger.put(kind, payload, parents=parents, uses=uses or {})
            self._index(ref, self.ledger.version(ref))
            return ref

    # ---- 主线上的步骤 ----
    def mark(self, branch, refs, reason, state=None):
        """登记当前走到哪里。以后可以回到这里。"""
        with self._lock:
            full = {k: refs.get(k) for k in KINDS}
            state = {**(state or {}), "missing": {k: "还没走到这一步" for k, v in full.items() if v is None}}
            tip = self.ledger.status()["heads"].get(branch)
            return self.ledger.record(branch, tip, full, state, reason)

    def branches(self):
        return self.ledger.status()["heads"]

    # ---- 追溯 ----
    def verdict(self, ref):
        """一个版本最近的决定。只认明确指向这个版本的结论。"""
        with self._lock:
            for r in reversed(self.order):
                node = self.nodes[r]
                if node["step"] == "决定" and node["uses"].get("A") == ref:
                    return node["data"]
        return {}

    def ancestry(self, ref):
        """沿全部来源往回走，包括合成时的每一个来源。由远到近。"""
        seen, out = set(), []

        def visit(r):
            if r in seen:
                return
            seen.add(r)
            for p in self.nodes[r]["parents"]:
                visit(p)
            out.append(r)
        visit(ref)
        return out

    def affected(self, ref):
        """改动某个节点后需要重算的全部下游。"""
        hit = {ref}
        for r in self.order:
            node = self.nodes[r]
            if hit & {*node["parents"], *node["uses"].values(), *node["data"].get("refs", ())}:
                hit.add(r)
        return [r for r in self.order if r in hit and r != ref]

    def view(self):
        """给界面用：节点、连线、当前状态。"""
        with self._lock:
            nodes, edges, verdicts, notes, jots = [], [], {}, {}, {}
            for r in self.order:
                node = self.nodes[r]
                if node["step"] == "决定":
                    verdicts[node["uses"]["A"]] = node["data"]
                elif node["step"] == "诊断":
                    notes[node["uses"]["A"]] = node["data"].get("found", [])
                elif node["step"] == "研究笔记":  # 每条线只看最新的一份，放进这条线的各个版本
                    jots[node["branch"], self.nodes[node["uses"]["A"]]["data"]["line"]] = node["data"]["notes"]
            for r in self.order:
                node = self.nodes[r]
                if node["step"] in ("决定", "诊断", "环境", "研究笔记"):
                    continue
                item = {k: node[k] for k in ("id", "step", "title", "why", "branch", "seq", "at")}
                item["data"] = {k: v for k, v in node["data"].items() if k != "recipe"}
                if node["step"] == "版本":
                    item["verdict"], item["found"] = verdicts.get(r, {}), notes.get(r, [])
                    if jot := jots.get((node["branch"], node["data"]["line"])):
                        item["notes"] = jot
                nodes.append(item)
                links = list(node["parents"]) or list(node["data"].get("refs", ()))  # 定稿从几个候选汇进来
                if node["step"] == "版本" and links and (way := node["uses"].get("X")) and way != self.nodes[links[0]]["uses"].get("X"):
                    links.append(way)  # 换了做法接着改，测试办法重写过一站：这一版是照新的那一站考的
                if not links:
                    links = [node["uses"][k] for k in ("K", "A", "X", "D", "P") if k in node["uses"]][:1]
                    if node["step"] == "可用的结果" and self.nodes[links[0]]["uses"].get("A") != node["uses"].get("A"):
                        links = [node["uses"]["A"]]  # 验收后又改进过：连到真正交付的那个版本
                edges += [{"from": p, "to": r} for p in links if self.nodes[p]["step"] != "环境"]
            return {"nodes": nodes, "edges": edges, "branches": list(self.branches())}

    def check(self):
        """核对账本完整，并确认结论没有指向别的版本。"""
        self.ledger.verify()
        for r in self.order:
            node = self.nodes[r]
            if node["step"] == "决定":
                require("A" in node["uses"], "决定没有指明版本")
        return True
