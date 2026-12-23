"""复发、结构迁移和多候选裁决只使用构造数据，不需要原始实验包。"""

import numpy as np
import pytest

from lib.champion_selection import portfolio
from lib.residual_operators import calibrate, evaluate_tree, project, recurring, topology, variables


def test_recurrence_requires_support_and_rechecks_direction():
    blocks = np.repeat(np.arange(6), 20)
    groups = [np.zeros(120, dtype=int)]
    weights, evidence = recurring(np.full(120, -2.0), (blocks, groups))
    assert len(evidence) == 1 and evidence[0][2] == -1
    assert (weights == 4).all()
    for v in ([50, 0, 0, 0, 0, 0], [2, -2, 2, -2, 2, -2], [2, 2, 2, 2, 2, -2]):
        w, e = recurring(np.repeat(np.array(v, float), 20), (blocks, groups))
        assert not e and (w == 1).all()
    with pytest.raises(ValueError):
        recurring(np.ones(120), (blocks // 2, groups))


def test_structure_moves_but_not_source_values():
    rng = np.random.default_rng(919)
    h = rng.normal(100, 15, size=(28, 365))
    t = np.arange(365)
    q = np.zeros(365, dtype=int)
    target = 110 + h[0] - h[1]
    base = np.full(365, 100.0)
    x = variables(h, t, q)[0]
    rows = [
        {"seed": 4, "j": i, "coef": {"tree": [[0, 0, 5], i, i + 1.0, i + 2.0]}, "loss": i}
        for i in (11, 12)
    ]
    donors = project(rows)
    assert len(donors) == 1 and donors[0]["tree"] == [[0, 0, 5], None, None]
    assert set(donors[0]) == {"tree", "origins", "id"}
    args = (t, q, target, base, [1, 2, 3])
    first = calibrate(h, *args, donor=donors[0])
    second = calibrate(h, t, q, target + 12, base, [1, 2, 3], donor=donors[0])
    assert topology(first["tree"]) == topology(second["tree"]) == donors[0]["tree"]
    assert first["id"] != second["id"]
    for kw in ({}, {"donor": donors[0]}, {"donor": donors[0], "permute": True}):
        fitted = calibrate(h, *args, **kw)
        assert np.isfinite(evaluate_tree(fitted["tree"], x)).all()
    with pytest.raises(ValueError):
        calibrate(h, *args, donor=dict(donors[0], id="wrong"))
    with pytest.raises(ValueError):
        calibrate(h[:27], *args)


def records():
    return [
        dict(
            a=val,
            b=val,
            periods=[val] * 6,
            by=[val] * 3,
            risk=[val] * 3,
            audit_blocks=[val] * 4,
            prediction=str(i),
            effect=1,
        )
        for i, val in enumerate((100.0, 90.0, 91.0, 92.0))
    ]


def choose(rows, rule="diverse"):
    return portfolio(rows, 0, 0, 1, {"risk": 0.05}, rule)


def test_confirmation_cannot_change_preselection_or_call_up_a_backup():
    rows = records()
    first = choose(rows)
    assert first["inc"] == 1 and len(first["short"]) == 3
    rows[1].update(b=97.0, audit_blocks=[89.0, 89.0, 105.0, 105.0])
    after = choose(rows)
    assert after["short"] == first["short"] and after["screened"] == 1
    assert after["inc"] == 0 and after["reason"] == "独立确认未过"
    rows[1].update(audit_blocks=[111.0, 110.0, 70.0, 70.0])
    assert choose(rows)["inc"] == 2
    rows[2]["risk"][0] = 106.0
    assert choose(rows)["inc"] == 0


def test_complementary_slots_and_duplicate_predictions():
    rows = records()
    for i, rec in enumerate(rows[1:]):
        rec.update(a=100.2, periods=[100.2] * 6, by=[100.0] * 3, b=100.0, audit_blocks=[100.0] * 4)
        rec["by"][i] = 97.0
    rows[2].update(b=99.0, audit_blocks=[99.0] * 4)
    assert choose(rows, "qualified")["inc"] == 0
    assert choose(rows, "one")["inc"] == 0
    assert choose(rows)["inc"] == 2
    rows[2]["prediction"] = rows[1]["prediction"]
    assert len(choose(rows)["short"]) == 2
    assert choose(rows)["screened"] is None
    with pytest.raises(ValueError):
        choose(rows, "unknown")
