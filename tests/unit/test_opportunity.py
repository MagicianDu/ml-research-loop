"""独立覆盖 P7 的四代决策、反例、概率范围和停止保护。"""

import numpy as np
import pytest

from lib.opportunity import (
    calibration,
    decide,
    features,
    forecast,
    rank_probability,
    train,
)
from lib.transfer_programs import compose, run


def data(n=180):
    rng = np.random.default_rng(9982)
    y = rng.normal(size=(n, 24))
    p = rng.normal(size=(n, 14, 24))
    p[:8, 0] = y[:8]
    pre = run(p, y, np.zeros(n, int), 9, "conditional", 8, stop=4)[0]
    return p, y, pre, np.ones(n)


def test_mass_matches_exact_best_of_twelve():
    valid = np.zeros((2, 56), bool)
    valid[0, 0] = True
    valid[1] = True
    pr, pos = rank_probability(valid, -np.tile(np.arange(56), (2, 1)), np.ones_like(valid))
    np.testing.assert_allclose(pr, [12 / 56, 1])
    np.testing.assert_array_equal(pos, [0, 0])


def test_guard_by_exhaustion():
    p, y, pre, scale = data()
    f = features(p, y, pre, scale)
    start = compose(pre["w"][:, -1], p)[:, None]

    def mae(x):
        return abs(x - y[:, None]).reshape(len(y), -1, 2, 12).mean(-1)

    base = mae(start)
    total = np.zeros(len(y), int)
    for t in [0.25, 0.5, 0.75, 1.0]:
        change = (base - mae(start * (1 - t) + t * p)) / np.maximum(base, 1e-10)
        total += (change >= 0.01).all(-1).sum(1)
    assert total.sum() > 0 and f["proof"][:8].all()
    np.testing.assert_array_equal(total, f["possible"])
    assert (f["proof"] == (total == 0)).all()
    assert (f["proof"] >= f["coarse"]).all()
    assert np.all((f["windows"] >= 28) & (f["windows"] <= 112))


def test_refuse_future_and_bad_fit():
    p, y, pre, scale = data()
    pre["w"] = np.repeat(pre["w"][:, :1], 5, axis=1)
    with pytest.raises(ValueError):
        features(p, y, pre, scale)
    p, y, pre, scale = data()
    p[3, 1, 0] = np.nan
    with pytest.raises(ValueError):
        features(p, y, pre, scale)
    with pytest.raises(ValueError):
        train(np.zeros((188, 5)), np.zeros(188, bool), np.zeros((188, 2), bool), np.ones((188, 2)))


def test_conditional_rates_and_pause():
    p, y, pre, scale = data()
    f = features(p, y, pre, scale)
    rng = np.random.default_rng(99)
    changed = (rng.random((len(p), 2)) > 0.2) & (~f["proof"][:, None])
    pay = np.where(changed, rng.normal(0, 0.02, changed.shape), 0.0)
    model = train(f["x"], f["proof"], changed, pay)
    z = forecast(f, model)
    assert np.all(z["prob"] <= z["rate"])
    assert np.all(z["chance"] >= z["prob"].max(1))
    assert np.all(z["chance"] <= z["prob"].sum(1) + 1e-14)
    assert (decide(f, z, paused=True) == -1).all()
    separate = decide(f, z)
    assert np.array_equal(separate == 0, f["proof"])
    z["chance"][0] = np.nan
    with pytest.raises(ValueError):
        decide(f, z)


def test_certified_cannot_dilute_uncertain():
    closed = np.arange(300) < 290
    a = np.zeros(300)
    actual = np.zeros(300, bool)
    groups = {"A": (a, closed, actual), "B": (a, closed, actual)}
    assert not calibration(groups)["learned"]
    assert calibration(groups)["groups"]["A"]["n"] == 10
    with pytest.raises(ValueError):
        calibration({"A": groups["A"]})
    closed[:] = False
    assert calibration(groups)["learned"]
    actual[:30] = True
    assert not calibration(groups)["learned"]
