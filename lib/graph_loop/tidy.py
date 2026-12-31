"""整理表里的数字列：改正单位写错的数，把悬殊的数取对数，按其他列补上缺的，算出相关两列的差比。

全部只看已知条件，不看结果，所以不会泄露答案。规则在开发用的表上定好，新表照用。
"""

from __future__ import annotations

import re

import numpy as np

HOT = re.compile("温|temp|℃", re.I)


def wrong_unit(x, top=0.03):
    """最外面一小撮数和其余的断开，除以 10、100……之后又正好落回中间，多半是单位写错了。

    返回 (哪一侧, 分界, 该乘多少)，没有就返回 None。
    """
    seen = x[np.isfinite(x)]
    good = seen[seen > 0]
    if len(good) < 200 or len(good) < 0.8 * len(seen):
        return None
    z = np.sort(np.log10(good))
    n = len(z)
    if len(np.unique(z)) < 15:
        return None
    # 气温这类会跨过 0 的数，接近 0 很正常，不能当成写小了
    for side in (1,) if (seen <= 0).any() else (1, -1):
        v = z if side > 0 else -z[::-1]
        k = max(5, int(np.ceil(top * n)))
        tail = v[-k - 1:]
        gap = np.diff(tail)
        i = int(np.argmax(gap))
        count, far, body = k - i, tail[i + 1:], v[:n - (k - i)]
        if count < 3 or gap[i] < 0.32:
            continue
        low, high = np.quantile(body, [0.005, 0.995])
        best = None
        for p in (1, 2, 3, 4):
            back = far - p
            inside = ((back >= low - 0.05) & (back <= high + 0.05)).mean()
            off = abs(np.median(back) - np.median(body))
            if inside > 0.9 and (best is None or off < best[1]):
                best = (p, off)
        if best:
            return side, float(10.0 ** (side * (tail[i] + tail[i + 1]) / 2)), float(10.0 ** (-side * best[0]))
    return None


def mend(x, rule):
    side, cut, times = rule
    with np.errstate(invalid="ignore"):
        hit = x > cut if side > 0 else (x < cut) & (x > 0)
    return np.where(hit, x * times, x)


def _lopsided(z):
    s = z.std()
    return abs(float(((z - z.mean()) ** 3).mean())) / s**3 if s > 1e-12 else 0.0


def _expect(X, i, cats, z, rows):
    """按同一行的其他列，这一列大概该是多少。用没见过这一行的模型来估。"""
    rest = [k for k in range(X.shape[1]) if k != i]
    part, out, whole = np.random.default_rng(3).integers(0, 4, len(rows)), np.zeros(len(rows)), []
    for f in range(4):
        a, b = part != f, part == f
        whole.append(_tree(cats[rest], "absolute_error").fit(X[rows[a]][:, rest], z[a]))
        if b.any():
            out[b] = whole[-1].predict(X[rows[b]][:, rest])
    return out, whole


def odd_unit(name, X, i, cats):
    """有的数单看不离谱，和同一行的其他列一比就差了整整 60 倍或 10 倍。多半是把小时写成了分钟之类。"""
    x = X[:, i]
    ok = np.isfinite(x)
    if ok.sum() < 300 or len(np.unique(x[ok])) < 25:
        return None
    if HOT.search(name):
        rows = np.flatnonzero(ok)
        usual, models = _expect(X, i, cats, x[rows], rows)
        off = x[rows] - usual
        spread = max(1.4826 * float(np.median(np.abs(off - np.median(off)))), 1e-6)
        hit = (off > 5 * spread) & (np.abs((x[rows] - 32) / 1.8 - usual) < 3 * spread)
        if 4 <= hit.sum() <= 0.03 * len(rows) and hit.sum() >= 0.6 * (off > 5 * spread).sum():
            return {"kind": "heat", "spread": spread, "models": models}
    rows = np.flatnonzero(ok & (x > 0))
    if len(rows) < 0.9 * ok.sum():
        return None
    z = np.log10(x[rows])
    usual, models = _expect(X, i, cats, z, rows)
    off = z - usual
    spread = max(1.4826 * float(np.median(np.abs(off - np.median(off)))), 0.01)
    best = None
    for times in (10, 12, 60, 100, 1000, 10000):
        for side in (1, -1):
            step = np.log10(times)
            r = off * side
            wide = min(3 * spread, 0.25)
            hit = np.abs(r - step) < wide
            between = (r > max(4 * spread, 0.4 * step)) & (r < step - wide)
            if step > 5 * spread and 4 <= hit.sum() <= 0.02 * len(rows) and between.sum() <= 0.25 * hit.sum():
                miss = float(np.abs(r[hit] - step).mean())
                if best is None or (hit.sum() > 1.3 * best[0]) or (hit.sum() > 0.77 * best[0] and miss < best[1]):
                    best = (int(hit.sum()), miss, side * step)
    return None if best is None else {"kind": "times", "step": best[2], "spread": spread, "models": models}


def right_unit(rule, X, i):
    """返回改好的列，和哪些行改过。"""
    x = X[:, i].copy()
    rest = [k for k in range(X.shape[1]) if k != i]
    ok = np.isfinite(x) & ((x > 0) | (rule["kind"] == "heat"))
    hit = np.zeros(len(x), bool)
    if not ok.any():
        return x, hit
    usual = np.mean([m.predict(X[ok][:, rest]) for m in rule["models"]], 0)
    if rule["kind"] == "heat":
        back = (x[ok] - 32) / 1.8
        hit[ok] = (x[ok] - usual > 5 * rule["spread"]) & (np.abs(back - usual) < 3 * rule["spread"])
        return np.where(hit, (x - 32) / 1.8, x), hit
    hit[ok] = np.abs(np.log10(x[ok]) - usual - rule["step"]) < min(3 * rule["spread"], 0.25)
    return np.where(hit, x * 10.0 ** -rule["step"], x), hit


def _tree(cats, loss="squared_error"):
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(loss=loss, max_iter=100, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=10, early_stopping=False,
                                         categorical_features=np.flatnonzero(cats) if cats.any() else None, random_state=0)


def learn(names, X, cats, limit=20000, asis=()):
    """定下每一列怎么整理。X 是原来的数字表，asis 是用户说单位没错的列。"""
    cats = np.asarray(cats, bool)
    if len(X) > limit:
        X = X[np.sort(np.random.default_rng(4).choice(len(X), limit, replace=False))]
    X = X.astype(float).copy()
    out = {"unit": {}, "log": [], "fill": {}, "gap": []}
    nums = [i for i in range(X.shape[1]) if not cats[i]]
    if X.shape[1] > 1:
        raw = X.copy()
        for i in nums:
            rule = None if names[i] in asis else odd_unit(names[i], raw, i, cats)
            if rule:
                out["unit"][names[i]] = rule
                X[:, i] = right_unit(rule, raw, i)[0]
    plain = X.copy()
    for i in nums:
        v = X[np.isfinite(X[:, i]), i]
        if len(v) >= 50 and v.min() > 0 and len(np.unique(v)) >= 12 and _lopsided(np.log(v)) < _lopsided(v):
            out["log"].append(names[i])
            X[:, i] = np.log(X[:, i])
    part = np.random.default_rng(0).integers(0, 3, len(X))
    for i in nums:
        gone = ~np.isfinite(X[:, i])
        if gone.sum() < 5 or gone.mean() > 0.5 or X.shape[1] < 2 or len(X) < 100:
            continue
        rest, ok, guess = [k for k in range(X.shape[1]) if k != i], ~gone, np.zeros(len(X))
        for f in range(3):
            a, b = ok & (part != f), ok & (part == f)
            if b.any():
                guess[b] = _tree(cats[rest]).fit(X[a][:, rest], X[a, i]).predict(X[b][:, rest])
        spread = X[ok, i].var()
        fit = 1 - float(((X[ok, i] - guess[ok]) ** 2).mean()) / spread if spread > 1e-12 else 0.0
        # 推得出来才补，推不出来就照旧
        out["fill"][names[i]] = _tree(cats[rest]).fit(X[ok][:, rest], X[ok, i]) if fit > 0.15 else None
    wide = [i for i in nums if len(np.unique(plain[np.isfinite(plain[:, i]), i])) >= 5]
    pairs = []
    from scipy.stats import rankdata

    for a, i in enumerate(wide):
        for k in wide[a + 1:]:
            ok = np.isfinite(plain[:, i]) & np.isfinite(plain[:, k])
            if ok.sum() < 200:
                continue
            tie = np.corrcoef(rankdata(plain[ok, i]), rankdata(plain[ok, k]))[0, 1]
            up = [plain[ok, c].min() > 0 for c in (i, k)]
            if 0.45 < abs(tie) < 0.9999 and up[0] == up[1]:
                pairs.append((abs(float(tie)), names[i], names[k], bool(up[0])))
    out["gap"] = [p[1:] for p in sorted(pairs, reverse=True)[:8]]
    return out


def apply(plan, names, X, cats):
    """返回 [(列名, 数值[, True])]，和数据块的写法一致。"""
    X, cats, extra = X.astype(float).copy(), np.asarray(cats, bool), []
    where, raw = {n: i for i, n in enumerate(names)}, X.copy()
    for n, rule in plan["unit"].items():
        if n in where:
            X[:, where[n]], hit = right_unit(rule, raw, where[n])
            extra.append((f"“{n}”像是单位写错", hit.astype(float)))
    plain = X.copy()
    for n in plan["log"]:
        if n in where:
            X[:, where[n]] = np.log(np.maximum(X[:, where[n]], 1e-9))
    full = X.copy()
    for n, model in plan["fill"].items():
        if n not in where:
            continue
        i = where[n]
        gone = ~np.isfinite(X[:, i])
        extra.append((f"“{n}”是空的", gone.astype(float)))
        if model is not None and gone.any():
            rest = [k for k in range(X.shape[1]) if k != i]
            full[gone, i] = model.predict(X[gone][:, rest])
    out = [(n, full[:, i], True) if cats[i] else (n, full[:, i]) for i, n in enumerate(names)]
    for a, b, times in plan["gap"]:
        if a in where and b in where:
            x, z = plain[:, where[a]], plain[:, where[b]]
            if times:
                x, z = np.log(np.maximum(x, 1e-9)), np.log(np.maximum(z, 1e-9))
            extra.append((f"“{a}”和“{b}”{'的倍数' if times else '的差'}", x - z))
    return out + extra
