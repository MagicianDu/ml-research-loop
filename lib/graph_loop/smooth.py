"""平滑拼合：每条线索一条曲线，加上少数两两配合，没用的自动缩到零。

每条线索拆成几组积木（直线、折线、台阶、个别值），每组有自己的“可信度”。可信度由数据自己定：
和结果没关系的组会被压到零，有关系的才放开。所以线索再多也不容易学偏，记录少时比树模型稳。
做法是分组的经验贝叶斯岭回归（MacKay 迭代），不需要另外留数据调参数。
"""

from __future__ import annotations

import numpy as np
from scipy.linalg.lapack import dpotrf, dpotri
from scipy.stats import chi2

ROOM = 600  # 积木总数上限
ENOUGH = 4000  # 定结构时最多看多少条记录，系数仍用全部记录算
MOST = 20000  # 结果很少出现时，看得更多，保证见到足够多次
KNOTS = 8


class Blocks:
    """把一张数字表变成一组组积木。只用训练记录决定节点和取值。"""

    def __init__(self, X, cats):
        self.cats, self.info = np.asarray(cats, bool), []
        for i in range(X.shape[1]):
            col = X[:, i]
            seen = col[np.isfinite(col)]
            if not len(seen):
                self.info.append(None)
                continue
            values, count = np.unique(seen, return_counts=True)
            one = {"few": values[count >= 2][:400] if self.cats[i] or len(values) <= 31 else None}
            if not self.cats[i]:
                mid = float(np.median(seen))
                spread = float(np.std(np.clip(seen, *np.quantile(seen, [0.01, 0.99])))) or float(np.std(seen))
                if spread < 1e-12:
                    self.info.append(None)
                    continue
                knots = np.unique(np.quantile(seen, np.linspace(0, 1, KNOTS + 2)[1:-1])) if len(values) > 2 else np.empty(0)
                one.update(mid=mid, spread=spread, low=float(seen.min()), high=float(seen.max()), knots=knots, hole=bool(len(seen) < len(col)))
            self.info.append(one)

    def _num(self, col, one):
        # 超出见过的范围只放宽一点，避免直线冲得太远
        room = 0.25 * (one["high"] - one["low"])
        x = np.where(np.isfinite(col), np.clip(col, one["low"] - room, one["high"] + room), one["mid"])
        return (x - one["mid"]) / one["spread"]

    def _one_hot(self, col, values):
        at = np.searchsorted(values, np.nan_to_num(col, nan=values[0] - 1)).clip(0, len(values) - 1)
        out = np.zeros((len(col), len(values)))
        hit = values[at] == col
        out[np.flatnonzero(hit), at[hit]] = 1
        return out

    def singles(self, X):
        """{(列, 类型): 积木矩阵}"""
        out = {}
        for i, one in enumerate(self.info):
            if one is None:
                continue
            col = X[:, i]
            if self.cats[i]:
                if len(one["few"]) > 1:
                    out[i, "值"] = self._one_hot(col, one["few"])
                continue
            x = self._num(col, one)
            out[i, "线"] = x[:, None]
            k = (one["knots"] - one["mid"]) / one["spread"]
            if len(k) > 1:
                out[i, "折"] = np.maximum(x[:, None] - k[None, :], 0)
                out[i, "阶"] = (x[:, None] > k[None, :]).astype(float)
            if one["hole"]:
                out[i, "缺"] = (~np.isfinite(col)).astype(float)[:, None]
            if one["few"] is not None and 2 < len(one["few"]):
                out[i, "值"] = self._one_hot(col, one["few"])
        return out

    def factor(self, X, i):
        """两两配合时每一边用什么：类别或取值很少的用个别值，数字用直线和一个弯。"""
        one = self.info[i]
        if one is None:
            return None
        if one["few"] is not None and 2 <= len(one["few"]) <= 60 and (self.cats[i] or len(one["few"]) <= 31):
            return self._one_hot(X[:, i], one["few"])
        if self.cats[i]:
            return None
        x = self._num(X[:, i], one)
        return np.column_stack([x, np.maximum(x, 0)])

    def pair(self, X, i, j):
        a, b = self.factor(X, i), self.factor(X, j)
        if a is None or b is None or a.shape[1] * b.shape[1] > 400:
            return None
        return (a[:, :, None] * b[:, None, :]).reshape(len(X), -1)


def _inverse(a):
    low, bad = dpotrf(a, lower=1, clean=0)
    if bad:
        return np.linalg.pinv(a)
    out, bad = dpotri(low, lower=1)
    if bad:
        return np.linalg.pinv(a)
    side = np.tril(out, -1)
    return np.tril(out) + side.T


def _solve(gram, right, total, n, groups, steps=30, noise=None, alpha=None, least=1e-8):
    """分组经验贝叶斯。gram = Φ'WΦ，right = Φ'Wy，total = y'Wy。noise 给定时不估计噪声（分类用）。

    least 是收缩的下限。分类时几乎分得开的线索会让系数一路变大，必须有个底。
    """
    m = len(right)
    if not m:
        s2 = noise or max(total / n, 1e-12)
        return np.zeros(0), np.zeros(0), s2, 0.0, np.zeros((0, 0)), np.zeros(0)
    label = np.concatenate([np.full(g, k) for k, g in enumerate(groups)])
    size = np.asarray(groups, float)
    scale = np.bincount(label, np.diag(gram), len(groups)) / size / max(n, 1)
    alpha = np.maximum(scale, 1e-9) if alpha is None else alpha.copy()
    s2 = noise or max(total / n, 1e-12) * 0.5
    beta = cov = None
    for _ in range(steps):
        a = gram / s2
        a[np.diag_indices(m)] += alpha[label] + 1e-9
        cov = _inverse(a)
        beta = cov @ right / s2
        used = size - alpha * np.bincount(label, np.diag(cov), len(groups))
        used = np.clip(used, 1e-6, size)
        power = np.bincount(label, beta**2, len(groups))
        new = np.clip(used / np.maximum(power, 1e-14), least, 1e10)
        if noise is None:
            rss = max(total - 2 * beta @ right + beta @ gram @ beta, 1e-12 * max(total, 1e-12))
            s2 = max(rss / max(n - used.sum(), 0.1 * n), 1e-12)
        move = float(np.max(np.abs(np.log(new / alpha)) * (used > 0.05)))
        alpha = new
        if move < 0.02:
            break
    a = gram / s2
    a[np.diag_indices(m)] += alpha[label] + 1e-9
    low = np.linalg.cholesky(a)
    beta = np.linalg.solve(a, right / s2)
    rss = max(total - 2 * beta @ right + beta @ gram @ beta, 1e-12)
    evidence = 0.5 * (float((size * np.log(alpha)).sum()) - 2 * np.log(np.diag(low)).sum() - n * np.log(s2) - rss / s2 - beta @ (alpha[label] * beta))
    return beta, alpha, s2, evidence, cov, used


class _Design:
    """选出要用的积木：先放单条线索，再从剩下的误差里挑两两配合。"""

    def __init__(self, X, cats, pairs, strict=0.3):
        self.blocks, self.pairs, self.strict, self.keep, self.power = Blocks(X, cats), pairs, strict, None, {}

    def start(self, X):
        singles = self.blocks.singles(X)
        self.keep = list(singles)
        while sum(singles[k].shape[1] for k in self.keep) > ROOM:
            self.keep.remove(max(self.keep, key=lambda k: singles[k].shape[1]))
        parts = [singles[k] for k in self.keep]
        self.centre = [p.mean(0) for p in parts]
        return [p - c for p, c in zip(parts, self.centre)]

    def prune(self, used, floor=0.05):
        """完全没用的组直接去掉，后面更快。"""
        self.power = dict(zip(self.keep, used))
        good = [k for k, u in enumerate(used) if u > floor]
        self.keep, self.centre = [self.keep[k] for k in good], [self.centre[k] for k in good]
        return good

    def scan(self, X, left, weight, parts):
        """看剩下的误差里还有哪些两两配合。left 是标准化后的误差。"""
        weigh = {}
        for k, p in zip(self.keep, parts):
            if not isinstance(k[0], tuple):
                weigh[k[0]] = weigh.get(k[0], 0) + self.power.get(k, 0)
        useful = sorted(weigh, key=lambda i: -weigh[i])
        rest = [i for i, one in enumerate(self.blocks.info) if one is not None and i not in weigh]
        order = [*useful[:14], *rest][:20]
        found, taken = [], {k[0] for k in self.keep if isinstance(k[0], tuple)}
        for x, i in enumerate(order):
            for j in order[x + 1:]:
                pick = (min(i, j), max(i, j))
                if pick in taken:
                    continue
                block = self.blocks.pair(X, *pick)
                if block is None:
                    continue
                block = block - block.mean(0)
                norm = (weight[:, None] * block**2).sum(0)
                ok = norm > 1e-9
                if not ok.any():
                    continue
                gain = (block[:, ok].T @ (weight * left)) ** 2 / norm[ok]
                luck = float(chi2.logsf(gain.sum(), ok.sum()))
                found.append((luck, pick, block.shape[1]))
        found.sort()
        # 试的组合越多，越容易碰上看起来有用的，门槛随之提高
        limit = np.log(self.strict / max(len(found), 1))
        room, out = ROOM - sum(p.shape[1] for p in parts), []
        for luck, pick, size in found:
            if luck > limit or len(out) >= self.pairs:
                break
            if size <= room:
                block = self.blocks.pair(X, *pick)
                self.keep.append((pick, "配"))
                self.centre.append(block.mean(0))
                out.append(block - self.centre[-1])
                room -= size
        return out

    def width(self, k):
        return self.sizes[k]

    def matrix(self, X):
        singles, out = self.blocks.singles(X), []
        for k, c in zip(self.keep, self.centre):
            block = self.blocks.pair(X, *k[0]) if isinstance(k[0], tuple) else singles[k]
            out.append(block - c)
        self.sizes = {k: o.shape[1] for k, o in zip(self.keep, out)}
        return np.hstack(out) if out else np.zeros((len(X), 0))


class SmoothRegressor:
    """数量。自己决定按差额学还是按倍数学，也自己决定要不要防记错的数。"""

    def __init__(self, pairs=14, strict=0.3, cats=None, form="auto"):
        self.pairs, self.strict, self.cats, self.form = int(pairs), strict, cats, form

    def _go(self, X, z, weight, pairs):
        """选积木、定可信度。返回的结构可以再用全部记录重算系数。"""
        design = _Design(X, self.cats, pairs, self.strict)
        parts, w, heavy, trust = design.start(X), weight.copy(), False, None
        for turn in range(4 if pairs else 2):
            whole = np.hstack(parts) if parts else np.zeros((len(z), 0))
            got, w, heavy, gap = self._level(whole, z, weight, w, heavy, [p.shape[1] for p in parts], trust)
            good = design.prune(got[5])
            parts, trust = [parts[k] for k in good], got[1][good]
            if turn >= 2 or not pairs:
                break
            more = design.scan(X, gap / np.sqrt(got[2]), w, parts)
            if not more:
                break
            parts += more
            trust = np.concatenate([trust, np.full(len(more), float(np.median(trust)) if len(trust) else 1.0)])
        return design, trust, heavy

    def _level(self, whole, z, weight, w, heavy, sizes, trust, steps=30):
        """在固定的积木上求系数。发现有离谱的记录就按 t 分布降权，不让它们左右结果。"""
        for _ in range(4):
            mean = float(np.average(z, weights=w))
            shift = np.average(whole, axis=0, weights=w) if whole.shape[1] else np.zeros(0)
            side, left = whole - shift, z - mean
            got = _solve(side.T @ (w[:, None] * side), side.T @ (w * left), float((w * left**2).sum()), len(z), sizes, steps, alpha=trust)
            trust = got[1]
            gap = left - side @ got[0]
            spread = np.sqrt(got[2])
            if not heavy and float(np.mean((gap / spread) ** 4)) < 5:
                break
            heavy = True
            core = max(1.4826 * float(np.median(np.abs(gap - np.median(gap)))), 1e-6)
            fresh = weight * 5 / (4 + (gap / core) ** 2)
            fresh /= fresh.mean()
            still = np.max(np.abs(fresh - w)) < 0.1
            w = fresh
            if still:
                break
        self.mean = mean - float(shift @ got[0])
        return got, w, heavy, gap

    def _make(self, X, y, weight, form, pairs, some):
        add = max(0.0, 0.05 * float(np.median(y[y > 0]))) if form == "倍数" and (y == 0).any() else 0.0
        z = np.log(y + add + 1e-9) if form == "倍数" else y
        unit = float(np.std(z)) or 1.0
        design, trust, heavy = self._go(X[some], z[some] / unit, weight[some], pairs)
        whole = design.matrix(X)
        sizes = [design.width(k) for k in design.keep]
        got, w, _, gap = self._level(whole, z / unit, weight, weight, heavy, sizes, trust, steps=30 if len(some) == len(z) else 8)
        g = {"design": design, "beta": got[0] * unit, "mean": self.mean * unit, "form": form, "add": add, "top": float(z.max()) + 0.7,
             "trust": np.repeat(got[1], sizes) if sizes else np.zeros(0), "noise": got[2], "weight": w, "unit": unit}
        back = z - gap * unit
        back = np.exp(np.minimum(back, g["top"])) - add if form == "倍数" else back
        g["free"] = max(1 - got[5].sum() / len(y), 0.1)
        g["miss"] = float(np.average(np.abs(y - back), weights=weight)) / g["free"]
        return g

    def fit(self, X, y, sample_weight=None):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.cats = np.zeros(X.shape[1], bool) if self.cats is None else self.cats
        weight = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float) / np.mean(sample_weight)

        def some(rows):
            return np.arange(rows) if rows <= ENOUGH else np.sort(np.random.default_rng(6).choice(rows, ENOUGH, replace=False))
        hit = y > 0
        forms = ["差额"] if y.min() < 0 or self.form == "差额" or (~hit).mean() > 0.3 else ["倍数"] if self.form == "倍数" else ["差额", "倍数"]
        if self.form == "两步" and min(hit.sum(), (~hit).sum()) >= 25:
            self.best = self._two(X, y, weight, hit, self.pairs, some)
            return self
        # 先不看两两配合，比出该按差额还是按倍数，再细做
        tried = {f: self._make(X, y, weight, f, 0, some(len(y))) for f in forms}
        if y.min() >= 0 and len(np.unique(y)) > 2 and min(hit.sum(), (~hit).sum()) >= 25:
            tried["分两步"] = self._two(X, y, weight, hit, 0, some)
        form = min(tried, key=lambda f: tried[f]["miss"])
        if self.pairs:
            more = self._two(X, y, weight, hit, self.pairs, some) if form == "分两步" else self._make(X, y, weight, form, self.pairs, some(len(y)))
            self.best = min(more, tried[form], key=lambda g: g["miss"])
        else:
            self.best = tried[form]
        return self

    def _two(self, X, y, weight, hit, pairs, some):
        """有时根本没有，有时有多少：先判断有没有，再估有的话是多少。"""
        g = self._make(X[hit], y[hit], weight[hit], "倍数", pairs, some(int(hit.sum())))
        g["chance"] = SmoothClassifier(pairs, self.strict, self.cats).fit(X, hit.astype(int))
        g["miss"] = float(np.average(np.abs(y - self._value(g, X)), weights=weight)) / g["free"]
        return g

    def apart(self, X, y, part):
        """每一份记录都由没见过它的系数来估。用哪些积木、各自多可信沿用已定好的，所以很快。"""
        g, X, y = self.best, np.asarray(X, float), np.asarray(y, float)
        hit = y > 0 if "chance" in g else np.ones(len(y), bool)
        whole, w, out = g["design"].matrix(X), np.zeros(len(y)), np.zeros(len(y))
        w[hit] = g["weight"]
        z = np.log(np.maximum(y, 0) + g["add"] + 1e-9) / g["unit"] if g["form"] == "倍数" else y / g["unit"]
        for k in np.unique(part):
            rest, put = (part != k) & hit, part == k
            if w[rest].sum() <= 0:
                continue
            mean, shift = np.average(z[rest], weights=w[rest]), np.average(whole[rest], axis=0, weights=w[rest])
            side = whole[rest] - shift
            a = side.T @ (w[rest][:, None] * side) / g["noise"]
            a[np.diag_indices(len(a))] += g["trust"] + 1e-9
            beta = np.linalg.solve(a, side.T @ (w[rest] * (z[rest] - mean)) / g["noise"])
            out[put] = (whole[put] - shift) @ beta + mean
        out *= g["unit"]
        out = np.exp(np.minimum(out, g["top"])) - g["add"] if g["form"] == "倍数" else out
        return out * g["chance"].predict_proba(X)[:, 1] if "chance" in g else out

    @staticmethod
    def _value(g, X):
        out = g["design"].matrix(X) @ g["beta"] + g["mean"]
        out = np.exp(np.minimum(out, g["top"])) - g["add"] if g["form"] == "倍数" else out
        return out * g["chance"].predict_proba(X)[:, 1] if "chance" in g else out

    def predict(self, X):
        return self._value(self.best, np.asarray(X, float))


class SmoothClassifier:
    """类别。先逐类找出有用的积木和各自的可信度，再合成一个多类判断。"""

    def __init__(self, pairs=14, strict=0.3, cats=None):
        self.pairs, self.strict, self.cats = int(pairs), strict, cats

    def _binary(self, X, y, design):
        n, parts = len(y), design.start(X)
        for turn in range(3 if self.pairs else 1):
            whole, sizes = np.hstack(parts), [p.shape[1] for p in parts]
            rate = np.clip(y.mean(), 1e-3, 1 - 1e-3)
            mean, beta = float(np.log(rate / (1 - rate))), np.zeros(whole.shape[1])
            for _ in range(8):
                eta = np.clip(whole @ beta + mean, -12, 12)
                p = 1 / (1 + np.exp(-eta))
                w = np.maximum(p * (1 - p), 1e-4)
                z = eta + (y - p) / w
                mean = float(np.average(z - whole @ beta, weights=w))
                right = whole.T @ (w * (z - mean))
                fresh, alpha, _, _, cov, used = _solve(whole.T @ (w[:, None] * whole), right, 0.0, n, sizes, steps=12, noise=1.0, least=1.0)
                done = np.max(np.abs(whole @ (fresh - beta))) < 0.05
                beta = fresh
                if done:
                    break
            good = design.prune(used)
            begin = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
            parts, alpha = [parts[k] for k in good], alpha[good]
            if turn >= 2 or not self.pairs:
                break
            p = 1 / (1 + np.exp(-np.clip(whole @ beta + mean, -12, 12)))
            more = design.scan(X, (y - p) / np.maximum(p * (1 - p), 1e-4), np.maximum(p * (1 - p), 1e-4), parts)
            if not more:
                break
            parts += more
        del begin
        return {k: 1 / a for k, a in zip(design.keep, alpha)}

    def fit(self, X, y, sample_weight=None):
        from sklearn.linear_model import LogisticRegression

        X, y = np.asarray(X, float), np.asarray(y, int)
        cats = np.zeros(X.shape[1], bool) if self.cats is None else self.cats
        self.classes_ = np.unique(y)
        rare = max(float(np.unique(y, return_counts=True)[1].min()) / len(y), 1e-6)
        room = int(min(MOST, ENOUGH * max(1.0, 0.25 / rare))) if len(self.classes_) == 2 else ENOUGH
        some = np.arange(len(y)) if len(y) <= room else np.sort(np.random.default_rng(5).choice(len(y), room, replace=False))
        trust, designs = {}, []
        for c in self.classes_ if len(self.classes_) > 2 else self.classes_[1:]:
            design = _Design(X[some], cats, self.pairs, self.strict)
            for k, v in self._binary(X[some], (y[some] == c).astype(float), design).items():
                trust.setdefault(k, []).append(v)
            designs.append(design)
        many = len(designs)
        self.design = designs[0]
        self.design.keep = [k for k in trust if sum(trust[k]) / many > 1e-6]
        singles = self.design.blocks.singles(X)
        raw = [self.design.blocks.pair(X, *k[0]) if isinstance(k[0], tuple) else singles[k] for k in self.design.keep]
        self.design.centre = [r.mean(0) for r in raw]
        self.scale = np.concatenate([np.full(r.shape[1], np.sqrt(sum(trust[k]) / many)) for k, r in zip(self.design.keep, raw)]) if raw else np.zeros(0)
        whole = np.hstack([r - c for r, c in zip(raw, self.design.centre)]) * self.scale if raw else np.zeros((len(y), 1))
        self.each = None
        if many > 2 and raw:
            self._apart(whole, y, np.repeat(np.arange(len(raw)), [r.shape[1] for r in raw]), sample_weight)
            return self
        self.last = LogisticRegression(C=1.0, max_iter=600).fit(whole, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        whole = self.design.matrix(np.asarray(X, float)) * self.scale if len(self.scale) else np.zeros((len(X), 1))
        if self.each is not None:
            score = whole @ self.each[1:] + self.each[0]
            score = np.exp(score - score.max(1, keepdims=True))
            return score / score.sum(1, keepdims=True)
        return self.last.predict_proba(whole)

    def _apart(self, whole, y, label, weight, rounds=6, trust=1.0, small=0.005):
        """多个类别时，每组积木对每一类各有自己的可信度。否则一类很好分，就会把其他类也带得过分自信。"""
        from scipy.optimize import minimize

        whole = whole / self.scale
        n, m = whole.shape
        many, size = len(self.classes_), np.bincount(label).astype(float)
        code = np.searchsorted(self.classes_, y)
        w = np.ones(n) if weight is None else np.asarray(weight, float) / np.mean(weight)
        first = np.array([self.scale[label == g][0] ** 2 for g in range(len(size))])
        room = np.repeat(np.clip(first, 1e-6, 1.0)[:, None], many, 1)
        Z, beta = np.hstack([np.ones((n, 1)), whole]), np.zeros((m + 1, many))
        want = np.zeros((n, many))
        want[np.arange(n), code] = w
        beta[0] = np.log(np.maximum(want.mean(0), 1e-6))
        for turn in range(rounds):
            hold = np.vstack([np.full((1, many), 1e-3), 1 / room[label]])

            def lost(b):
                b = b.reshape(m + 1, many)
                score = Z @ b
                top = score.max(1, keepdims=True)
                total = top[:, 0] + np.log(np.exp(score - top).sum(1))
                p = np.exp(score - total[:, None]) * w[:, None]
                return float((w * total).sum() - (want * score).sum() + 0.5 * (hold * b * b).sum()), (Z.T @ (p - want) + hold * b).ravel()
            beta = minimize(lost, beta.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 150}).x.reshape(m + 1, many)
            if turn == rounds - 1:
                break
            score = Z @ beta
            p = np.exp(score - score.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            for k in range(many):
                h = w * p[:, k] * (1 - p[:, k])
                a = whole.T @ (h[:, None] * whole)
                a[np.diag_indices(m)] += 1 / room[label, k]
                power = np.bincount(label, beta[1:, k] ** 2 + np.diag(_inverse(a)), len(size))
                room[:, k] = np.clip((power + 2 * trust * small) / (size + 2 * trust), 1e-6, 1.0)
        self.each = beta
        self.scale = np.ones(m)
