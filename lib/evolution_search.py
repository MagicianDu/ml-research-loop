"""无网络、无外部搜索器的代际提案。提案只读提名窗，批准窗只向在位者选择开放。"""

import math
import random
from collections import defaultdict

from .evolution_ops import Recipe
from .research_graph import Graph
from .version_store import key, require


def seed_recipe(space, rng):
    return Recipe(
        tuple(sorted(rng.sample(range(space.size), space.width))), rng.randrange(1, 5)
    )


def _breeders(rows):
    # 在每种实际表现下先保护一条谱系。后代对父本的贡献按同次机会归一，少样本向零收缩。
    history = defaultdict(list)
    for j, r in enumerate(rows):
        for i in r["parents"]:
            gain = (rows[i]["a"] - r["a"]) / max(rows[i]["a"], 1e-10)
            history[i].append(max(-0.03, min(0.03, gain)))

    def rank(i):
        r = rows[i]
        h = history.get(i, ())
        return (r["a"] * (1 - 0.5 * sum(h) / (4 + len(h))), i)

    ranked = sorted(range(len(rows)), key=rank)
    niches = {}
    for i in ranked:
        niches.setdefault(rows[i]["niche"], i)
    return ranked[: max(2, min(len(rows), 8))], list(niches.values())


class Search:
    def __init__(self, space, mode, seed, width, initial, *, paused=True):
        require(
            mode in ("evolve", "random", "blind") and type(width) is int and width >= 4,
            "未知搜索方式或宽度",
        )
        require(not paused, "暂停时不得生成候选")
        self.space, self.mode, self.seed, self.width = space, mode, seed, width
        self.initial = initial
        self.rows = []
        self.generations = []
        self.seen = set()
        self.expected = None
        self.paused = False

    def _draw(self, slot, rng, top, leaders):
        sp = self.space
        n = len(self.rows)
        if self.mode == "random" or not n or slot % 8 == 7:
            return seed_recipe(sp, rng), [], {"op": "draw"}
        if self.mode == "blind":
            idx = rng.randrange(n)
        elif slot % 4 == 2:
            idx = rng.choice(leaders)
        else:
            idx = min(rng.choices(top, k=3), key=top.index)
        src = Recipe.read(self.rows[idx]["program"])
        parents = [idx]
        op = ("replace", "gate", "splice", "replace", "gate", "shrink", "splice")[
            slot % 8
        ]
        if op == "replace":
            args = (rng.randrange(sp.width), rng.randrange(sp.size))
        elif op == "gate":
            args = (rng.randrange(sp.width), rng.randrange(sp.gates))
        elif op == "shrink":
            args = (rng.randrange(1, 5),)
        else:
            if self.mode == "blind":
                j = rng.randrange(n)
            else:
                other = [
                    o
                    for o in leaders + top
                    if self.rows[o]["niche"] != self.rows[idx]["niche"]
                ]
                j = rng.choice(other or top)
            donor = Recipe.read(self.rows[j]["program"])
            extra = sorted(set(donor.terms) - set(src.terms))
            if not extra or j == idx:
                return None
            take = tuple(
                rng.sample(extra, rng.randint(1, min(len(extra), sp.width // 2)))
            )
            parents.append(j)
            result, log = sp.apply(src, op, take, donor)
            if result == donor:
                return None
            return result, parents, log
        p, log, status = sp.match(src, op, args)
        return (p, parents, log) if status == "生成" else None

    def ask(self):
        require(not self.paused, "当前暂停")
        if self.expected is not None:
            return self.expected
        g = len(self.generations) + 1
        rng = random.Random(self.seed * 100003 + g)
        top, leaders = (
            _breeders(self.rows) if self.mode == "evolve" and self.rows else ([], [])
        )
        batch = []
        used = set()
        for slot in range(self.width):
            for attempt in range(1, 129):
                # 仅某个变换的邻域被用尽时，回到相同定义域均匀重采。费用不忽略。
                r = self._draw(slot if attempt < 65 else 7, rng, top, leaders)
                if r and r[0] not in self.seen and r[0] not in used:
                    program, parents, log = r
                    used.add(program)
                    batch.append(
                        {
                            "program": program.row(),
                            "parents": parents,
                            "edit": log,
                            "attempt": attempt,
                        }
                    )
                    break
            else:
                raise ValueError("有限尝试后找不到新候选，不能宣称空间穷尽")
        ticket = key([self.seed, self.mode, g, batch])
        self.expected = (ticket, batch)
        return self.expected

    def tell(self, ticket, evidence):
        """每行是开发侧测量，绝不接受外层答案字段。重复回执幂等。"""
        require(not self.paused, "当前暂停")
        digest = key([ticket, evidence])
        for g in self.generations:
            if ticket == g["ticket"]:
                require(digest == g["receipt"], "重复回执冲突")
                return g
        require(
            self.expected is not None
            and self.expected[0] == ticket
            and len(evidence) == self.width,
            "票据错误",
        )
        _, batch = self.expected
        generation = len(self.generations) + 1
        require(key([self.seed, self.mode, generation, batch]) == ticket, "提议被篡改")
        for m in evidence:
            require(
                set(m) == {"a", "b", "safe", "niche", "effect", "prediction"}
                and all(math.isfinite(m[k]) and m[k] >= 0 for k in ("a", "b"))
                and type(m["safe"]) is bool
                and type(m["niche"]) is int
                and type(m["effect"]) is int
                and m["effect"] >= 0
                and m["prediction"],
                "开发测量不合规",
            )
        off = len(self.rows)
        for proposal, m in zip(batch, evidence):
            self.rows.append(dict(**proposal, **m, g=generation))
            self.seen.add(Recipe.read(proposal["program"]))
        # 先提名，再由独立批准条件裁决，不因被拒而回头找第二名。
        nominee = min(range(off, len(self.rows)), key=lambda j: self.rows[j]["a"])
        old = self.generations[-1]["inc"] if self.generations else -1
        prev = self.initial if old < 0 else self.rows[old]
        c = self.rows[nominee]
        accepted = (
            c["safe"] and c["effect"] > 0 and c["a"] < prev["a"] and c["b"] < prev["b"]
        )
        result = {
            "g": generation,
            "ticket": ticket,
            "receipt": digest,
            "previous": old,
            "nominee": nominee,
            "accepted": accepted,
            "inc": nominee if accepted else old,
        }
        self.generations.append(result)
        self.expected = None
        return result

    def export(self):
        require(self.expected is None, "先核对在途票据")
        return {
            "mode": self.mode,
            "seed": self.seed,
            "width": self.width,
            "initial": self.initial,
            "rows": self.rows,
            "generations": self.generations,
            "space": vars(self.space),
        }

    @classmethod
    def restore(cls, snapshot, space, *, paused=True):
        require(snapshot["space"] == vars(space), "空间发生变化")
        x = cls(
            space,
            snapshot["mode"],
            snapshot["seed"],
            snapshot["width"],
            snapshot["initial"],
            paused=paused,
        )
        for gen in snapshot["generations"]:
            offset = len(x.rows)
            t, _items = x.ask()
            require(t == gen["ticket"], "谱系票据不一致")
            ev = [
                {k: r[k] for k in ("a", "b", "safe", "niche", "effect", "prediction")}
                for r in snapshot["rows"][offset : offset + x.width]
            ]
            require(x.tell(t, ev) == gen, "恢复裁决不一致")
        require(x.export() == snapshot, "候选回放不一致")
        return x


def lineage(archive):
    graph = Graph()
    birth = {}
    for view in archive:
        for r in view["rows"]:
            ident = Recipe.read(r["program"]).identity()
            birth[ident] = min(birth.get(ident, r["g"]), r["g"])
    for view in archive:
        tag = str(view["seed"]) + "/" + view["mode"] + "/"

        def point(i, tag=tag):
            return tag + str(i)

        root = "起点/" + str(view["seed"])
        graph.add(root, "研究问题", 0, {"initial": view["initial"]}, "dev")
        for i, r in enumerate(view["rows"]):
            cur = point(i)
            ref = "程序/" + Recipe.read(r["program"]).identity()
            if ref not in graph.nodes:
                graph.add(ref, "算法", birth[ref.split("/")[-1]], r["program"], "audit")
            graph.add(
                cur,
                "提议",
                r["g"],
                {
                    "a": r["a"],
                    "niche": r["niche"],
                    "op": r["edit"]["op"],
                    "prediction": r["prediction"],
                },
                "dev",
            )
            graph.connect(cur, "产出", ref, tag)
            if not r["parents"]:
                graph.connect(root, "探索", cur, tag, scope="dev")
            for pos, j in enumerate(r["parents"]):
                require(0 <= j < i and view["rows"][j]["g"] < r["g"], "父本时序错误")
                graph.connect(
                    point(j), "父本" if not pos else "供体", cur, tag, scope="dev"
                )
        for d in view["generations"]:
            check = tag + "决定" + str(d["g"])
            graph.add(check, "决定", d["g"], {"accepted": d["accepted"]}, "dev")
            graph.connect(point(d["nominee"]), "提名", check, d["receipt"], scope="dev")
            graph.connect(
                point(d["inc"]) if d["inc"] >= 0 else root,
                "采用",
                check,
                d["receipt"],
                scope="dev",
            )
    return graph
