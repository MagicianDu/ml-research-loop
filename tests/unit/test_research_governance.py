"""版本、诊断和可恢复性验收，只用临时库与确定性测试任务。"""

import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from lib.data_contract import check_splits, support, verify_fit
from lib.failure_attribution import diagnose, factorial
from lib.problem_spec import assess, preflight_inputs
from lib.program_evolution import evolve
from lib.version_store import Ledger, checksum


def start(path, cap=10, terminal=None, state=None, archive=False):
    ledger = Ledger.create(path, cap, paused=archive, archive=archive)
    refs = {}
    for k, deps in zip("PDEXAK", ["", "P", "", "PDE", "PDEX", "X"]):
        payload = {"description": k}
        if k == "X":
            payload.update(terminal_units=terminal or [], required_state=["tick"])
        refs[k] = ledger.put(k, payload, uses={d: refs[d] for d in deps})
    tip = ledger.record(
        "origin",
        None,
        refs,
        state or {"tick": 0, "complete": True, "runtime": "fixture"},
        "初始",
    )
    return ledger, refs, tip


def test_global_facts_and_idempotence(tmp_path):
    v, r, h = start(tmp_path / "state")
    v.fork(h, "other", "对照")
    v.reserve("q", "origin", h, 8)
    v = Ledger(v.path)
    assert v.status()["pending"] == ["q"]
    with pytest.raises(ValueError):
        v.reserve("q", "origin", h, 8)
    with pytest.raises(ValueError):
        v.record("origin", h, r, {}, "越过待对账")
    tip = v.settle("q", 6, "r1", r, {"tick": 1})
    assert Ledger(v.path).settle("q", 6, "r1", r, {"tick": 1}) == tip
    with pytest.raises(ValueError):
        v.settle("q", 7, "r1", r, {"tick": 1})
    v.mark("exposed", "unit-1", "已读")
    v.mark("pause", "user", "暂停")
    old = v.rollback("origin", tip, h, "隔离回退")
    assert not v.eligible(["unit-1"]) and v.eligible(["unit-2"])
    assert v.status()["account"]["remaining"] == 4
    assert v.replay(old)["refs"] == r and len(v.history("origin")) == 3
    assert v.replay(tip)["state"]["tick"] == 1
    with pytest.raises(ValueError):
        v.reserve("new", "origin", old, 1)
    assert set(v.verify()) == set("PDEXAK")


def test_concurrent_last_slot(tmp_path):
    v, _r, h = start(tmp_path / "state", cap=1)
    heads = [v.fork(h, f"b{i}", "预算竞争") for i in range(2)]

    def run(i):
        try:
            v.reserve(str(i), f"b{i}", heads[i], 1)
            return 1
        except ValueError:
            return 0

    with ThreadPoolExecutor(2) as workers:
        assert sum(workers.map(run, [0, 1])) == 1
    assert v.status()["account"]["remaining"] == 0


def test_fail_between_object_and_pointer(tmp_path):
    v, r, h = start(tmp_path / "state")
    v.reserve("q", "origin", h, 5)
    with sqlite3.connect(v.path) as db:
        db.execute(
            "CREATE TRIGGER fail BEFORE UPDATE OF tip ON heads BEGIN SELECT raise(ABORT,'crash'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        v.settle("q", 3, "rec", r, {"tick": 1})
    assert v.status()["heads"]["origin"] == h and v.status()["account"]["reserved"] == 5
    with sqlite3.connect(v.path) as db:
        assert db.execute("select count(*) from steps").fetchone() == (1,)
        db.execute("DROP TRIGGER fail")
    v.settle("q", 3, "rec", r, {"tick": 1})
    assert v.status()["account"]["spent"] == 3


def test_invalid_versions_and_stale_writes(tmp_path):
    v, r, h = start(tmp_path / "state")
    with pytest.raises(ValueError):
        v.record("origin", h, dict(r, P=v.put("P", {"goal": 2})), {}, "旧依赖")
    alt = v.fork(h, "new", "并行")
    with pytest.raises(ValueError):
        v.rollback("origin", h, alt, "非祖先")
    v.record("origin", h, r, {}, "推进")
    with pytest.raises(ValueError):
        v.record("origin", h, r, {}, "冲突")
    v.mark("ban", r["D"], "泄漏")
    with pytest.raises(ValueError):
        v.reserve("q", "new", alt, 1)
    assert v.replay(h)["refs"] == r
    with sqlite3.connect(v.path) as db:
        db.execute("UPDATE versions SET body='{}' WHERE id=?", (r["E"],))
    with pytest.raises(ValueError, match="摘要"):
        v.verify()


def test_revealed_unit_and_incomplete_resume(tmp_path):
    v, _, h = start(tmp_path / "state", terminal=["abc"])
    v.mark("exposed", "abc", "已参与调参")
    with pytest.raises(ValueError, match="揭晓"):
        v.reserve("q", "origin", h, 1)
    v, _r, h = start(tmp_path / "archive", archive=True, state={"complete": False})
    with pytest.raises(ValueError, match="不全"):
        v.resume("origin", h, runtime="fixture", required=["tick"])
    with pytest.raises(ValueError):
        v.reserve("q", "origin", h, 1)
    with pytest.raises(FileExistsError):
        Ledger.create(v.path)


def test_state_validation(tmp_path):
    file = tmp_path / "weights"
    file.write_bytes(b"ok")
    s = {
        "runtime": "fixture",
        "complete": True,
        "tick": 4,
        "artifacts": {"weights": checksum(file)},
    }
    v, _r, h = start(tmp_path / "state", state=s)
    assert v.resume("origin", h, runtime="fixture", required=[], artifacts={"weights": file}) == s
    file.write_bytes(b"bad")
    with pytest.raises(ValueError):
        v.resume("origin", h, runtime="fixture", required=[], artifacts={"weights": file})
    with pytest.raises(ValueError):
        v.resume("origin", h, runtime="other", required=[])


class Fixture:
    name = "tiny"
    fingerprint = "test-v1"
    instructions = "无训练"
    seed_source = "x=0"

    def evaluate(self, source):
        return {"loss": 1 / (int(source[-1]) + 1)}

    def final_evaluation(self, source):
        raise AssertionError("不可开启终评")


def test_real_engine_checkpoint(tmp_path):
    task = Fixture()

    def step(root, stage, **args):
        return evolve(root, "tiny", stage, task=task, **args)

    a, b = tmp_path / "a", tmp_path / "b"
    step(a, "start", generations=3, width=1)

    def submit(root, n):
        proposal = step(root, "ask")
        step(
            root,
            "tell",
            ticket=proposal["ticket"],
            proposer="fixture",
            candidates=[{"slot": 1, "source": f"x={n}", "reason": "确定性回归"}],
        )
        return proposal

    submit(a, 1)
    state = {
        "complete": True,
        "tick": 1,
        "runtime": task.fingerprint,
        "program_archive": step(a, "report"),
    }
    v, _r, h = start(tmp_path / "state", state=state)
    Ledger(v.path).restore_program("origin", h, b, task)
    assert submit(a, 2) == submit(b, 2) and submit(a, 3) == submit(b, 3)
    assert step(a, "report") == step(b, "report")
    with pytest.raises(FileExistsError):
        v.restore_program("origin", h, b, task)


def test_problem_and_alias_guards():
    p = {"event": "失效", "output": "risk", "horizon": 1440}
    d = {"event": "试验终点", "validated": True, "units": 15}
    x = assess(p, d, paused=True, exposed=True, field=True)
    assert "costs" in x["unresolved"] and not x["train_eligible"] and not x["field_eligible"]
    with pytest.raises(ValueError):
        preflight_inputs({"rpm": (29, 31)}, 30, allowed=["rpm"])
    with pytest.raises(ValueError):
        preflight_inputs({"y": (30, 30)}, 30, allowed=["rpm"])
    with pytest.raises(ValueError):
        verify_fit(["a", "b"], ["b", "c"])
    folds = [{"fold": 0, "train": ["x"], "calibration": ["y"], "test": ["z"]}]
    with pytest.raises(ValueError):
        check_splits(folds, {"x": "a", "y": "b", "z": "a"})
    with pytest.raises(ValueError):
        check_splits(folds, {"x": "a", "y": "b", "z": "c"})
    s = support({"x": [1, 0], "y": [3, 2, 1, 0], "z": [0]}, {"x": 1, "y": 1, "z": 2}, folds, 2)
    assert s["negative_units"] == ["y"] and s["constant"] == pytest.approx(11 / 12)
    assert s["gaps"]


@pytest.mark.parametrize(
    "e,expected",
    [
        ({"ranking_flip": True}, ["F1"]),
        ({"triggered": 4, "ablation_harm": 10}, ["F2"]),
        (
            {"new_signal_paired": True, "strong_raw_control": True, "gain_lower": 0.2},
            ["F3"],
        ),
        ({"grid": [9, 9, 2, 2]}, ["F4"]),
        ({"grid": [9, 2, 9, 2]}, ["F5"]),
        ({"missed": 2}, ["F6"]),
        ({"support_gaps": ["c"]}, ["F7"]),
        ({"grid": [9, 9, 9, 2]}, ["F4", "F5"]),
        ({"grid": [8, 8, 8, 8]}, []),
        ({"wrong": 1, "outside": True}, ["F2", "F6"]),
        ({"gain_lower": 1, "strong_raw_control": True}, []),
        ({"triggered": 0, "ablation_harm": 1}, []),
        ({"invalid": ["未来标签"], "wrong": 3}, []),
    ],
)
def test_distinguish(e, expected):
    x = {"source": "fixture", **e}
    if "grid" in x:
        x["factorial"] = factorial(dict.fromkeys("abc", x["grid"]), 0.5)
    d = diagnose(x)
    assert [r["code"] for r in d["causes"]] == expected
    if "invalid" in x:
        assert d["status"] == "隔离无效运行"
    with pytest.raises(PermissionError):
        diagnose(dict(x, visibility="audit"))


def test_pause_during_request(tmp_path):
    v, r, h = start(tmp_path / "state")
    v.reserve("q", "origin", h, 2)
    v.mark("pause", "user", "停止")
    end = v.settle("q", 2, "receipt", r, {"tick": 1})
    assert v.status()["account"]["spent"] == 2
    with pytest.raises(ValueError):
        v.reserve("another", "origin", end, 1)


def test_missing_and_changed_protocol(tmp_path):
    v, r, h = start(tmp_path / "state")
    v.reserve("q", "origin", h, 1)
    changed = {**r}
    changed["X"] = v.put("X", {"policy": "changed"}, uses={k: r[k] for k in "PDE"})
    with pytest.raises(ValueError, match="协议"):
        v.settle("q", 1, "receipt", changed, {})
    assert v.status()["pending"] == ["q"]
    with pytest.raises(ValueError):
        v.settle("q", 2, "receipt", r, {})
    assert v.status()["account"]["reserved"] == 1
