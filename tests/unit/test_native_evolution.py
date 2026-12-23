"""图的可见性、四种确定变换与从零代际反馈。"""

import copy

import numpy as np
import pytest
from lib.evolution_ops import (
    Recipe,
    Space,
    compile_bank,
    outcome,
    screen_donors,
    shrink,
)
from lib.evolution_search import Search, lineage
from lib.research_graph import (
    CALC,
    CONTEXT,
    FUTURE,
    Graph,
    classify_paths,
    compare,
    revisit,
)


def test_views(tmp_path):
    a = Graph()
    for k in "abc":
        a.add(k, "观测", 1, {"unit": k}, "dev")
    a.add("ab", "前提", 1, {"arity": 2, "mode": "all"}, "dev")
    for k in "ab":
        a.connect(k, "前提", "ab", "表", scope="dev")
    for k in "xyz":
        a.add(k, "解释", 2, scope="dev")
    a.connect("x", "互斥", "y", "规则", scope="dev")
    for k in "xy":
        a.connect("ab", "使用", k, "表", scope="dev")
        a.connect(k, "检验", "z", "表", scope="dev")
    for k in "xy":
        a.connect(k, "支持", "y" if k == "x" else "x", "表", scope="dev")
    assert not a.explain("y")["支持"]
    a.connect("a", "支持", "x", "表", scope="dev")
    a.connect("c", "反驳", "y", "表", scope="dev")
    assert a.premises("ab", "a") is False and a.premises("ab", "ab")
    assert a.shared_tests("x", "y") == ["z"] and a.alternatives("y") == ["x"]
    assert "ab" in a.common("x", "y") and len(a.explain("y")["支持"]["a"]) == 2
    view = a.project(2, {"dev"})
    a.add("secret", "观测", 1, {"unit": "bad"}, "audit")
    a.connect("secret", "反驳", "y", "隐藏", scope="dev")
    a.add("future", "观测", 3, {"unit": "bad2"}, "dev")
    a.connect("future", "支持", "x", "未来", scope="dev")
    db = tmp_path / "v.db"
    a.save(db)
    assert (
        Graph.read(db, at=2, grants={"dev"}).digest()
        == view.digest()
        == a.project(2, {"dev"}).digest()
    )
    assert set(view.explain("y")["反驳"]) == {"c"}
    assert not Graph.read(db, at=100, grants=set()).nodes
    with pytest.raises(ValueError):
        a.connect("x", "支持", "y", "")
    with pytest.raises(ValueError):
        a.connect("x", "支持", "y", "错", at=1)


def test_identity():
    s = dict.fromkeys(CONTEXT + CALC + FUTURE, 1)
    s.update(
        pending=False,
        blocked=False,
        independent=False,
        paused=False,
        deterministic=True,
        test="old",
        receipt="r",
    )
    assert compare(s, s)["level"] == "可共用执行"
    for k in CONTEXT + ("paused", "independent", "blocked"):
        assert (
            compare(s, dict(s, **{k: True if k not in CONTEXT else 2}))["level"]
            == "禁止合并"
        )
    for k in FUTURE:
        assert compare(s, dict(s, **{k: 3}))["level"] == "共用检验"
    for k in CALC:
        assert compare(s, dict(s, **{k: 3}))["level"] == (
            "仅相似" if k == "algorithm" else "共用产物"
        )
    assert revisit(s, dict(s, budget=10)) == "引用旧回执"
    assert revisit(s, dict(s, memory=None)) == "缺证待核"
    assert revisit(s, dict(s, test="new")) == "增量复审"
    assert revisit(s, dict(s, paused=True)) == "保持隔离"
    assert classify_paths("aaba", "abba")["revisit"]
    assert classify_paths("abcd", "axcy") == {
        "split": 1,
        "join": 2,
        "distinct": True,
        "again": True,
        "revisit": False,
    }


@pytest.mark.parametrize(
    "op,args,expected",
    [
        ("replace", (1, 10), ([0, 8, 10], 4)),
        ("gate", (1, 2), ([0, 5, 8], 4)),
        ("splice", (3, 7), ([3, 7, 8], 4)),
        ("shrink", (2,), ([0, 4, 8], 2)),
    ],
)
def test_ops(op, args, expected):
    s = Space(4, 3, 3)
    p = Recipe((0, 4, 8))
    donor = Recipe((3, 7, 8)) if op == "splice" else None
    c, receipt = s.apply(p, op, args, donor)
    assert (list(c.terms), c.quarter) == expected
    assert s.rollback(c, receipt).identity() == p.identity()
    assert s.match(p, op, args, donor, disabled=[op])[0] == p
    with pytest.raises(ValueError):
        s.rollback(c, dict(receipt, added=[200]))
    assert s.match(p, "replace", (0, 12))[0] == p
    assert s.match(p, "bad", ())[0] == p


def test_effects():
    p = np.array([120, 120])
    assert shrink(p, [100, 100], [True, False], 2).tolist() == [110, 120]
    assert np.array_equal(shrink(p, [100, 100], [True, True], 4), p)
    assert compile_bank([[2, 3]], [[True, False]]).tolist() == [[2, 0, 3, 0]]
    with pytest.raises(ValueError):
        shrink(p, [np.nan, 2], [True, False], 2)
    for i, want in enumerate(
        ("输入缺失", "无法证明", "实现故障", "未触发", "实测受损")
    ):
        q = {
            "available": True,
            "proven": True,
            "ran": True,
            "changed": True,
            "delta": -1,
        }
        if i < 4:
            q[list(q)[i]] = False
        assert outcome(**q) == want


def test_bound():
    rng = np.random.default_rng(0)
    u, y = rng.normal(size=(2, 120, 24))
    v = rng.normal(size=(120, 14, 24))
    y[0] = u[0]
    out, n = screen_donors(u, v, y)

    def err(x):
        return np.abs(x - y[:, None]).reshape(120, -1, 2, 12).mean(-1)

    old = err(u[:, None])
    brute = np.stack(
        [
            (
                (old - err((1 - r) * u[:, None] + r * v))
                >= 0.01 * np.maximum(1e-10, old)
            ).all(-1)
            for r in [0.25, 0.5, 0.75, 1]
        ],
        -1,
    )
    assert n < brute.size and np.array_equal(out, brute)
    with pytest.raises(ValueError):
        screen_donors(u, v, y, window=10)


def exercise(mode, reverse=False, alter_b=False):
    sp = Space(8, 6, 6)
    s = Search(sp, mode, 10, 16, {"a": 9, "b": 9}, paused=False)
    for g in range(3):
        tick, batch = s.ask()
        assert s.ask() == (tick, batch)
        ev = [
            {
                "a": float(8 - g + (15 - j if reverse and g == 1 else j) / 20),
                "b": 10 if alter_b else 8 - g,
                "safe": True,
                "niche": j % 4,
                "effect": 1,
                "prediction": str(j),
            }
            for j in range(16)
        ]
        with pytest.raises(ValueError):
            s.tell(tick, [dict(v, terminal=7) for v in ev])
        q = s.tell(tick, ev)
        assert q == s.tell(tick, ev)
        with pytest.raises(ValueError):
            s.tell(tick, ev[::-1])
    exported = copy.deepcopy(s.export())
    assert Search.restore(exported, sp, paused=False).export() == exported
    assert len(s.seen) == len(s.rows) == 48
    exported["rows"][0]["effect"] = 17
    with pytest.raises(ValueError):
        Search.restore(exported, sp, paused=False)
    with pytest.raises(ValueError):
        Search.restore(s.export(), sp)
    return s


@pytest.mark.parametrize("mode", ["evolve", "random", "blind"])
def test_feedback(mode):
    a, b, c = exercise(mode), exercise(mode, True), exercise(mode, alter_b=True)
    assert a.generations[1]["ticket"] == b.generations[1]["ticket"]
    assert (a.generations[2]["ticket"] != b.generations[2]["ticket"]) == (
        mode == "evolve"
    )
    assert a.generations[2]["ticket"] == c.generations[2]["ticket"]
    assert a.generations[0]["accepted"] and not c.generations[0]["accepted"]
    graph = lineage([a.export()])
    if mode != "random":
        assert any(len(set(x["parents"])) == 2 for x in a.rows[16:32])
        assert any(e.rel == "供体" for e in graph.links)
    assert not any(t.kind == "算法" for t in graph.project(0, {"audit"}).nodes)
