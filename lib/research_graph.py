"""从不可变记录派生研究图。只返回证据与共享建议，不创建任务或签发经费。"""

import json
import sqlite3
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path

from .version_store import encode, key, require


@dataclass(frozen=True)
class Point:
    kind: str
    at: int
    data: dict
    scope: str = "audit"


@dataclass(frozen=True, order=True)
class Link:
    start: str
    rel: str
    end: str
    at: int
    source: str
    scope: str = "audit"


class Graph:
    def __init__(self):
        self.nodes = {}
        self.links = set()
        self.forward = defaultdict(list)
        self.backward = defaultdict(list)

    def add(self, ref, kind, at, data=None, scope="audit"):
        require(
            bool(ref and kind and scope) and type(at) is int and at >= 0, "缺节点身份"
        )
        pt = Point(kind, at, json.loads(encode(data or {})), scope)
        require(ref not in self.nodes or self.nodes[ref] == pt, "节点冲突，需另立版本")
        self.nodes[ref] = pt
        return ref

    def connect(self, start, rel, end, source, *, at=None, scope="audit"):
        require(
            start in self.nodes
            and end in self.nodes
            and bool(source and scope and rel),
            "关系缺少依据",
        )
        lower = max(self.nodes[start].at, self.nodes[end].at)
        stamp = lower if at is None else at
        require(type(stamp) is int and stamp >= lower, "关系早于证据")
        e = Link(start, rel, end, stamp, source, scope)
        if e not in self.links:
            self.links.add(e)
            self.forward[start].append(e)
            self.backward[end].append(e)

    def project(self, at, grants):
        """先过滤，再构造双向邻接表。空权限不可读取任何对象。"""
        out = Graph()
        for name, n in self.nodes.items():
            if n.scope in grants and n.at <= at:
                out.nodes[name] = Point(
                    n.kind, n.at, json.loads(encode(n.data)), n.scope
                )
        for e in self.links:
            if (
                e.scope in grants
                and e.at <= at
                and e.start in out.nodes
                and e.end in out.nodes
            ):
                out.connect(e.start, e.rel, e.end, e.source, at=e.at, scope=e.scope)
        return out

    def paths(self, ref, *, reverse=False, relations=None):
        require(ref in self.nodes, "不可见或不存在")
        adj = self.backward if reverse else self.forward
        queue = deque([ref])
        result = {ref: []}
        while queue:
            cur = queue.popleft()
            for edge in sorted(adj.get(cur, ())):
                if relations is not None and edge.rel not in relations:
                    continue
                nxt = edge.start if reverse else edge.end
                if nxt not in result:
                    result[nxt] = result[cur] + [edge]
                    queue.append(nxt)
        return result

    def impact(self, ref):
        return self.paths(
            ref,
            relations={
                "派生",
                "使用",
                "支持",
                "依赖",
                "父本",
                "供体",
                "采用",
                "产出",
                "检验",
                "输入",
            },
        )

    def explain(self, ref):
        """只返回可追溯至独立观测的直接证据或支持链，反向证据并列。"""
        require(ref in self.nodes, "不可见或不存在")
        sides = {"支持": {}, "反驳": {}}
        for edge in sorted(self.backward.get(ref, ())):
            if edge.rel not in sides:
                continue
            for src, path in self.paths(
                edge.start, reverse=True, relations={"支持", "产出", "依赖"}
            ).items():
                n = self.nodes[src]
                if n.kind != "观测" or not n.data.get("unit"):
                    continue
                chain = [asdict(e) for e in reversed(path)] + [asdict(edge)]
                unit = n.data["unit"]
                old = sides[edge.rel].get(unit)
                if old is None or len(chain) < len(old):
                    sides[edge.rel][unit] = chain
        return sides

    def premises(self, ref, proven):
        """前提未全部可见时拒判，不能把隐藏的前提当成已满足。"""
        n = self.nodes[ref]
        required = {e.start for e in self.backward.get(ref, ()) if e.rel == "前提"}
        if not required or n.data.get("arity") != len(required):
            return None
        mode = n.data.get("mode")
        require(mode in ("all", "any"), "未定义的前提逻辑")
        return (
            required <= set(proven) if mode == "all" else bool(required & set(proven))
        )

    def alternatives(self, ref):
        require(ref in self.nodes, "不可见或不存在")
        return sorted(
            {
                e.end if e.start == ref else e.start
                for e in [*self.forward.get(ref, ()), *self.backward.get(ref, ())]
                if e.rel == "互斥"
            }
        )

    def shared_tests(self, left, right):
        def tests(k):
            require(k in self.nodes, "不可见或不存在")
            return {e.end for e in self.forward.get(k, ()) if e.rel == "检验"}

        return sorted(tests(left) & tests(right))

    def common(self, left, right):
        a = self.paths(left, reverse=True)
        b = self.paths(right, reverse=True)
        return {k: (a[k], b[k]) for k in sorted(a.keys() & b.keys())}

    def digest(self):
        return key(
            [
                [(k, asdict(v)) for k, v in sorted(self.nodes.items())],
                [asdict(e) for e in sorted(self.links)],
            ]
        )

    def save(self, path):
        Path(path).touch(exist_ok=False, mode=0o600)
        con = sqlite3.connect(path)
        try:
            with con:
                con.executescript("""
                CREATE TABLE points(id TEXT PRIMARY KEY,kind TEXT,at INTEGER,data TEXT,scope TEXT);
                CREATE TABLE links(start TEXT,rel TEXT,end TEXT,at INTEGER,source TEXT,scope TEXT);
                CREATE INDEX src ON links(start);
                CREATE INDEX dst ON links(end);
                """)
                con.executemany(
                    "INSERT INTO points VALUES(?,?,?,?,?)",
                    (
                        (k, n.kind, n.at, encode(n.data), n.scope)
                        for k, n in sorted(self.nodes.items())
                    ),
                )
                con.executemany(
                    "INSERT INTO links VALUES(?,?,?,?,?,?)",
                    (
                        (e.start, e.rel, e.end, e.at, e.source, e.scope)
                        for e in sorted(self.links)
                    ),
                )
        finally:
            con.close()

    @classmethod
    def read(cls, path, *, at, grants):
        g = cls()
        con = sqlite3.connect(
            Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True
        )
        try:
            for ident, kind, t, raw, scope in con.execute(
                "SELECT * FROM points WHERE at<=?", (at,)
            ):
                if scope in grants:
                    g.add(ident, kind, t, json.loads(raw), scope)
            for i, r, j, t, source, scope in con.execute(
                "SELECT * FROM links WHERE at<=?", (at,)
            ):
                if scope in grants and i in g.nodes and j in g.nodes:
                    g.connect(i, r, j, source, at=t, scope=scope)
        finally:
            con.close()
        return g


# 完全相同的预测能共享产物。共用检验、合并执行各有更严格的条件。
CONTEXT = ("problem", "scope", "permission", "exposure")
CALC = (
    "algorithm",
    "dataset",
    "rows",
    "window",
    "judge",
    "runtime",
    "baseline",
    "rng_eval",
)
FUTURE = (
    "versions",
    "evidence",
    "memory",
    "pool",
    "actions",
    "policy",
    "random_stream",
    "budget",
    "owner",
    "pending",
    "risk",
    "generation",
)


def compare(left, right):
    keys = CONTEXT + CALC + FUTURE
    missing = [
        k
        for k in keys
        if any(k not in v or v[k] is None or v[k] == "" for v in (left, right))
    ]
    diff = [k for k in keys if k in missing or left.get(k) != right.get(k)]

    def result(level, why):
        return {
            "level": level,
            "reason": why,
            "differences": diff,
            "missing": missing,
            "delete": False,
            "execute": False,
        }

    if any(
        v.get("blocked") is not False
        or v.get("independent") is not False
        or v.get("paused") is not False
        for v in (left, right)
    ):
        return result("禁止合并", "权限受限或必须独立重复")
    if any(k in diff for k in CONTEXT):
        return result("禁止合并", "目标、权限或暴露范围不兼容")
    if "algorithm" in diff:
        return result("仅相似", "算法身份未证实相同")
    if any(k in diff for k in CALC) or not all(
        x.get("deterministic") is True for x in (left, right)
    ):
        return result("共用产物", "只引用算法，不复用评分")
    if diff or any(v["pending"] for v in (left, right)):
        return result("共用检验", "不得删除搜索状态")
    return result("可共用执行", "仅同一确定性动作，仍保留各分支指针")


def revisit(before, after):
    """同一旧问题能否申请新判别。资源变化只重算可行动作。"""
    change = compare(before, after)
    if change["level"] == "禁止合并" or after.get("paused", True):
        return "保持隔离"
    if change["missing"] or not before.get("test") or not after.get("test"):
        return "缺证待核"
    decisive = set(change["differences"]) - {"budget", "generation", "owner", "pending"}
    if before["test"] != after["test"] or decisive:
        return "增量复审"
    if change["level"] == "共用产物":
        return "缺证待核"
    return "引用旧回执" if before.get("receipt") else "等待原请求"


def classify_paths(left, right):
    """两路带共同根的不可变算法编号。忽略原地等待，区分赶上、异路合流、再分开和单路回访。"""
    require(
        len(left) == len(right) and len(left) > 1 and left[0] == right[0],
        "配对起点不一致",
    )
    eq = [x == y for x, y in zip(left, right)]
    split = next((i for i, v in enumerate(eq) if not v), None)
    join = next(
        (i for i, v in enumerate(eq) if v and split is not None and i > split), None
    )

    def shrink(p):
        return [v for i, v in enumerate(p) if i == 0 or v != p[i - 1]]

    distinct = join is not None and shrink(left[: join + 1]) != shrink(
        right[: join + 1]
    )
    return {
        "split": split,
        "join": join,
        "distinct": distinct,
        "again": join is not None and not all(eq[join:]),
        "revisit": any(len(set(p)) != len(p) for p in (shrink(left), shrink(right))),
    }
