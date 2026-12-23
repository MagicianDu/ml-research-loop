"""十种决策优先级、分支总额、证伪与撤销。只使用临时账本。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
import subprocess
import sys

import pytest

from lib.research_decision import Route, State, decide
from lib.research_knowledge import (
    Knowledge,
    falsify,
    grade,
    proposal,
    scope_check,
    transfer,
)
from lib.research_shadow import Simulation, dual_review, review
from lib.version_store import Ledger


def create(tmp_path):
    db = Ledger.create(tmp_path / "topic", 100, paused=False, archive=False)
    refs = {}
    for kind, deps in zip("PDEXAK", ["", "P", "", "PDE", "PDEX", "X"], strict=True):
        refs[kind] = db.put(
            kind,
            {"name": kind, "terminal_units": ["新设备"]},
            uses={k: refs[k] for k in deps},
        )
    tip = db.record(
        "主", None, refs, dict(complete=True, tick=0, runtime="fixture"), "演练"
    )
    other = db.fork(tip, "另一路", "试验")
    return db, tip, other


def case(*routes, **changes):
    return replace(
        State(
            "a",
            routes or (Route("a"),),
            1,
            paused=False,
            authorized=True,
            remaining=100,
            final=20,
        ),
        **changes,
    )


strong = Route("a", (2, 3), True)
low = Route("a", (0.1, 0.6), True)
target = Route("b", (1.1, 1.8), True, new=True, switch_fee=2, cost=3)
closed = {"explore": 0, "extend": 1, "test": 1}
tests = [
    (case(strong, paused=True, pending=True), "保持暂停", 0),
    (case(unsafe=True, submit=True, eligible=True), "隔离并暂停", 0),
    (case(defined=False, submit=True, eligible=True), "返回外层澄清", 0),
    (case(submit=True, eligible=True, remaining=20, checks=0), "冻结提交", 20),
    (case(remaining=0, final=0), "预算结题", 0),
    (case(Route("a", (1.2, 2.1), True), Route("b", (0, 0.3), True)), "继续一份", 15),
    (case(Route("a", (0.4, 1.6), True, probe="独立计时")), "补证一次", 10),
    (case(low, target), "切换方向", 5),
    (case(low, Route("b", (0, 0.7), True), slots=closed), "范围内停止", 0),
    (case(), "暂停待证", 0),
]


@pytest.mark.parametrize(
    "state,action,cost", tests, ids=[f"T{i:02}" for i in range(1, 11)]
)
def test_control_all_entries(tmp_path, state, action, cost):
    db, tip, branch = create(tmp_path)
    answer = decide(state)
    assert (answer["action"], answer["cost"], answer["execute"]) == (
        action,
        cost,
        False,
    )
    for name, t in [("主", tip), ("另一路", branch)]:
        db.resume(name, t, runtime="fixture", required=["tick"])
        assert review(Ledger(db.path), name, state, expected=t) == answer
    result = subprocess.run(
        [sys.executable, "-B", "-m", "lib.research_shadow", str(db.path), "主"],
        input=json.dumps(asdict(state)),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout) == answer
    a = dual_review(db, "主", state, case=({}, dict(max_rounds=1), {}))
    b = dual_review(
        db,
        "主",
        state,
        tournament=dict(
            config=dict(
                budgets=dict(max_total_rounds=3, max_wall_seconds=5), direction="max"
            ),
            arms=[],
            created_at=0,
            ledger=dict(total_rounds_used=2),
        ),
        now=1,
    )
    assert a["shadow"] == b["shadow"] == answer
    if action == "补证一次":
        assert "失败则关闭" in answer["reason"]
        assert decide(replace(state, used=(answer["trial"],)))["priority"] == 10
    if action == "范围内停止":
        assert answer["release_unused"] and "重审" in answer["reason"]
    if action == "切换方向":
        assert answer["bucket"] == "explore" and answer["retain"]
    assert db.status()["account"]["spent"] == 0 and not db.status()["pending"]


def test_no_trust_no_autoapproval(tmp_path):
    db, tip, _ = create(tmp_path)
    assert decide(case(Route("a", (5, 6))))["priority"] == 10
    assert decide(case(strong, remaining=34))["priority"] == 5
    assert decide(case(strong, authorized=False))["priority"] == 1
    assert decide(case(strong, pending=True))["priority"] == 2
    assert (
        decide(
            case(
                low,
                Route("b", new=True, probe_cost=4, switch_fee=1, fallback="独立验证"),
            )
        )["priority"]
        == 8
    )
    assert decide(case(strong, Route("b", (4, 5), True, switch_fee=90)))["route"] == "a"
    assert (
        decide(case(Route("a", probe="贵"), Route("b", probe="便宜", probe_cost=2)))[
            "trial"
        ]
        == "便宜"
    )
    assert review(db, "主", case(strong), expected="失效")["priority"] == 2
    db.mark("exposed", "新设备", "提前揭晓")
    assert review(db, "主", case(strong))["priority"] == 2
    db.mark("pause", "课题", "手动暂停")
    assert review(db, "另一路", case(strong))["priority"] == 1
    with pytest.raises(ValueError):
        Route("a", (1, float("nan")), True)


def test_shared_budget_and_duplicate(tmp_path):
    db, tip, _ = create(tmp_path)
    sim = Simulation(db)

    def pay(_):
        return sim.allocate(
            "主", "0", case(Route("a", probe="探索0", new=True, probe_cost=5))
        )

    with ThreadPoolExecutor(3) as e:
        assert len({json.dumps(r, sort_keys=True) for r in e.map(pay, range(3))}) == 1
    assert (
        sim.allocate(
            "另一路", "重复", case(Route("a", probe="探索0", new=True, probe_cost=5))
        )["cost"]
        == 0
    )
    with pytest.raises(ValueError):
        sim.allocate("主", "0", case(strong))
    paid = 5
    for i in range(1, 8):
        state = (
            case(Route("a", probe="探索" + str(i), new=True, probe_cost=5))
            if i < 3
            else (case(strong) if i < 6 else case(Route("a", probe="补证" + str(i))))
        )
        paid += Simulation(Ledger(db.path)).allocate(
            "另一路" if i % 2 else "主", str(i), state
        )["cost"]
    assert paid == 80
    db.fork(tip, "复刻", "再次从起点出发")
    assert (
        sim.allocate("复刻", "终评", case(submit=True, eligible=True))["bucket"]
        == "final"
    )
    with pytest.raises(ValueError):
        sim.allocate("主", "重开", case(strong))
    assert db.status()["account"]["spent"] == 0
    db.mark("pause", "课题", "暂停")
    assert pay(1)["priority"] == 1


def test_independence_and_counterevidence():
    item = dict(
        entity="设备1",
        family="寿命",
        origin="原始采集",
        effect=1,
        independent=True,
        within_scope=True,
        observed=True,
        negative_control=True,
    )
    assert grade([item] * 3)["units"] == 1
    pair = [item, dict(item, entity="设备2")]
    assert grade(pair)["status"] == "任务内独立复现"
    assert (
        grade(pair + [dict(r, family="需求", origin="独立") for r in pair])["status"]
        == "跨任务支持"
    )
    assert (
        grade([dict(r, negative_control=False) for r in pair])["status"] == "本地观察"
    )
    assert grade(pair + [dict(item, effect=-1)])["status"] == "收窄或复核"


def test_transfer_withdrawal_and_cutoff(tmp_path):
    db, _, _ = create(tmp_path)
    k = Knowledge(db)
    method = dict(
        method="检查",
        requires=["时点"],
        origins=["采集一"],
        tasks=[],
        tags=["范围"],
        allowed=True,
        supports="支持",
        counters="反例",
    )
    a = k.add("方法", dict(method, name="K02"), 1)
    b = k.add("方法", dict(method, name="K03"), 2)
    c = k.add("方法", dict(method, name="K04", allowed=False), 1)
    snap = k.frozen([a, b, c], 1)
    target = dict(
        task="预测", features=["时点"], tags=["范围"], origins=["新采集"], start=1
    )
    assert [x["ref"] for x in k.retrieve(snap, target)["hits"]] == [a]
    assert not k.retrieve(snap, dict(target, origins=["采集一"]))["hits"]
    assert not k.retrieve(snap, dict(target, features=[]))["hits"]
    with pytest.raises(ValueError):
        k.retrieve(snap, dict(target, start=0))
    with pytest.raises(ValueError):
        transfer(k.retrieve(snap, target), {"审计胜负": 1})
    h = k.add("假设", {"rule": "目标"}, 3, [a])
    k.use([h], "计划", 4)
    k.use([h], "已使用", 5, applied=True)
    assert len(k.revoke(a, "反证")) == 2
    assert not k.retrieve(snap, target)["hits"] and k.get(snap)
    assert review(db, "另一路", case(strong), dependencies=[h])["priority"] == 2
    with pytest.raises(ValueError):
        k.use([h], "重试", 6)
    assert scope_check([{"峰": False}], [5], [8], {"峰": True})["guarded"] == [5]


def test_proposal_contract_and_limits():
    code = "def predict(x,mode): return x['base']"
    rule = dict(
        hypothesis="降低误差",
        risk="伤害",
        signal="age",
        side="high",
        cut=1,
        gain=0.05,
        max_harm=0.02,
    )

    def make(model):
        return proposal(model, code, rule, "回执", 0, "原算法库", [1])

    with pytest.raises(ValueError):
        make("其他")
    with pytest.raises(ValueError):
        proposal("gpt-6.3-astra", code, dict(rule, held=1), "回执", 0, "对照", [1])
    p = make("gpt-6.3-astra")
    a = dict(devices=2, points=10, gain=0.1)
    item = dict(
        target=a,
        counter=a,
        covered=True,
        passed=True,
        accepted=True,
        protected=True,
        phase=0,
        changed=20,
    )
    assert falsify(p, item, True)["verdict"] == "局部支持"
    assert falsify(p, dict(item, phase=1), True)["verdict"] == "越出声明"
    assert falsify(p, dict(item, changed=0), True)["verdict"] == "未生效"
    missing = dict(
        item, target=dict(a, devices=1), passed=False, accepted=False, covered=False
    )
    assert falsify(p, missing, False)["verdict"] == "缺少观测"
    bad = dict(item, counter=dict(a, gain=-0.03), passed=False, accepted=False)
    assert falsify(p, bad, False)["verdict"] == "局部反例"
    with pytest.raises(ValueError):
        falsify(p, bad, True)
