"""固定供体研究的回归边界，均使用合成数据。"""

import numpy as np
import pytest

from lib.transfer_guard import batched, refine
from lib.transfer_programs import certificate, compose, describe, run, scope
from lib.transfer_value import calibrate, decide_paths, fit, upper

CFG = dict(approval=0.01, mutations=[0.25, 0.5, 0.75, 1.0], at=4)


def inputs(n=80):
    rng = np.random.default_rng(882)
    y = rng.normal(3, 0.5, size=(n, 24))
    p = rng.normal(3, 0.6, size=(n, 14, 24))
    p[:10, 0] = y[:10]
    return p, y, rng.choice([2, 3], n)


def test_no_abstention_as_a_pass():
    assert upper(0, 0) is None and upper(0, 1) > 0.05 and upper(0, 60) < 0.05


def test_scope():
    p, y, methods = inputs()
    mask = p > y[:, None]
    out = scope(p, mask, methods)
    assert np.array_equal(p[methods == 3], out[methods == 3])
    assert np.array_equal(out[mask], p[mask])
    assert np.array_equal(out, np.where(mask | (methods != 2)[:, None, None], p, p[:, :1]))


@pytest.mark.parametrize("sw", [False, True])
def test_resume_and_full(sw):
    p, y, m = inputs()
    full, _ = run(p, y, m, 8, "conditional", 8, full=True, switch=sw)
    inc, _ = run(p, y, m, 8, "conditional", 8, switch=sw)
    for k in ("w", "accepted", "order", "donor"):
        np.testing.assert_array_equal(full[k], inc[k])
    idx = np.array([5, 19, 23, 46, 73])
    pre = {k: v[idx, :4] for k, v in inc.items()}
    tail, _ = run(p[idx], y[idx], m[idx], 8, "conditional", 8, switch=sw, resume=pre, positions=idx)
    for k in ("w", "accepted", "order", "donor"):
        np.testing.assert_array_equal(tail[k], inc[k][idx, 4:])


def test_proof_agrees_with_all_first_moves():
    p, y, m = inputs(200)
    pre, _ = run(p, y, m, 4, "conditional", 8, stop=4)
    weights = pre["w"]
    old, closed, checks = refine(p, y, weights, protocol=CFG)
    np.testing.assert_array_equal(old, certificate(p, y, weights[:, -1], 0.01)[0])
    assert np.all(~old | closed) and checks.sum() > 0 and closed[:10].all()
    start = compose(weights[:, -1], p)[:, None]

    def errors(q):
        return abs(q - y[:, None]).reshape(len(y), -1, 2, 12).mean(-1)

    cur = errors(start)
    any_pass = np.zeros(len(y), bool)
    for a in CFG["mutations"]:
        c = errors((1 - a) * start + a * p)
        any_pass |= (((cur - c) / np.maximum(cur, 1e-10) >= 0.01).all(-1)).any(1)
    assert np.array_equal(closed, ~any_pass)
    assert (~closed).any()


def test_no_unsafe_stop_on_protocol_mismatch_or_nan():
    p, y, m = inputs()
    pre, _ = run(p, y, m, 4, "conditional", 8, stop=4)
    for change in [dict(approval=0.02), dict(mutations=[0.1, 0.2]), dict(at=5)]:
        with pytest.raises(ValueError):
            refine(p, y, pre["w"], protocol=CFG | change)
    y[0, 0] = np.nan
    with pytest.raises(ValueError):
        refine(p, y, pre["w"], protocol=CFG)
    with pytest.raises(ValueError):
        run(p, y[:, :23], m, 9, "conditional", 8)


def test_calibration_and_pause():
    p, y, m = inputs()
    pre, _ = run(p, y, m, 23, "conditional", 8, stop=4)
    x, c = describe(pre, p, y, np.ones(len(y)))

    def sample(s):
        return dict(
            x=x[s], outcome=np.random.default_rng(25).normal(0, 0.05, (len(x[s]), 2)), cert=c[s]
        )

    model = fit([sample(slice(40))])
    a = sample(slice(40, 60))
    with pytest.raises(ValueError):
        calibrate(model, {"a": a})
    model = calibrate(model, {"a": a, "b": sample(slice(60, 80))})
    assert not model["allow_learned_stop"] and model["radius"] > 0
    choice = decide_paths(x, c, model)["choice"]
    assert np.array_equal(choice == 0, c)
    np.testing.assert_array_equal(choice, batched(x, c, model))
    assert (batched(x, c, model, paused=True) == -1).all()
    with pytest.raises(ValueError):
        batched(x, c, dict(model, allow_learned_stop=True))
