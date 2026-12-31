"""算法库。每个版本是一份配方（JSON），由这里变成能训练、能预测的模型。"""

from __future__ import annotations

import hashlib
import json
import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.svm import SVC

from .table import calm

MODELS = {
    "rule": "经验规则",
    "one": "只看一列",
    "linear": "线性模型",
    "curve": "曲线模型",
    "near": "找相似的旧例子",
    "forest": "随机森林",
    "boost": "梯度提升树",
    "kernel": "核方法",
    "smooth": "平滑拼合",
    "rhythm": "规律加水平",
    "program": "专用办法",
}
# 参数 -> (下限, 上限, 是否按比例取值, 是否整数)
SPACE = {
    "linear": {"alpha": (1e-3, 1e4, True, False)},
    "curve": {"alpha": (1e-3, 1e4, True, False), "knots": (3, 9, False, True)},
    "near": {"k": (3, 80, True, True)},
    "forest": {"leaf": (1, 40, True, True), "share": (0.15, 1.0, False, False)},
    "boost": {"rate": (0.015, 0.25, True, False), "rounds": (60, 700, True, True), "leaves": (4, 80, True, True),
              "leaf": (3, 120, True, True), "l2": (1e-3, 30.0, True, False), "share": (0.3, 1.0, False, False)},
    "kernel": {"alpha": (1e-3, 30.0, True, False), "gamma": (1e-4, 1.0, True, False)},
    "smooth": {"pairs": (0, 30, False, True), "strict": (0.003, 3.0, True, False)},
    "rhythm": {},
    "program": {},
    "rule": {},
    "one": {},
}
DEFAULT = {
    "linear": {"alpha": 1.0},
    "curve": {"alpha": 3.0, "knots": 5},
    "near": {"k": 15},
    "forest": {"leaf": 3, "share": 0.5},
    "boost": {"rate": 0.06, "rounds": 200, "leaves": 31, "leaf": 20, "l2": 0.1, "share": 1.0},
    "kernel": {"alpha": 0.3, "gamma": 0.02},
    "smooth": {"pairs": 14, "strict": 0.3},
    "rhythm": {"pairs": 1, "after": 1, "year": 0, "phase": 1, "half": 0, "guess": 1, "warm": 1, "mate": 0, "add": 0, "jump": 4.0},
    "program": {},
    "rule": {},
    "one": {},
}


FEAST = {"距春节", "距中秋", "距国庆", "距五一", "距元旦", "距圣诞"}
SEASON = {"月份", "每月第几天", "年内位置1", "年内位置2"}


def canonical(recipe):
    return json.dumps(recipe, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(recipe):
    return hashlib.sha256(canonical(recipe).encode()).hexdigest()[:16]


def make(model, use=(), **more):
    """补齐默认值，使相同含义的配方得到相同的摘要。"""
    recipe = {"model": model, "use": list(use), "params": {**DEFAULT[model], **more.pop("params", {})},
              "without": [], "y": "plain", "recent": None, "loss": "mse", "split": None, "base": None,
              "decide": "residual", "own": False, "repeat": 1, "two": False, "track": False}
    unknown = set(more) - set(recipe) - {"form", "id", "source", "title", "why", "knobs"}
    if unknown:
        raise ValueError(f"配方里有不认识的字段 {sorted(unknown)}")
    recipe.update(more)
    return recipe


def change(recipe, **more):
    out = json.loads(canonical(recipe))
    params = more.pop("params", None)
    out.update(more)
    if params:
        out["params"] = {**out["params"], **params}
    return out


def leaves(recipe):
    """组合里的全部单个版本。"""
    if "members" in recipe:
        return [x for m in recipe["members"] for x in leaves(m)]
    return [recipe]


def half(first, second, spread=(1.0, 1.0)):
    """两个办法各出一半，合成一份配方。比例固定，不按成绩学。

    按比例合成的拆开乘进去；调过把握的和按情况分工的拆不开，整个留着。
    spread 是两边的分数各自有多散，只有挑名单的题才给：那种分数没有统一单位，不换算就等于只听分数大的那个。
    """
    members, weights = [], []
    for side, wide in zip((first, second), spread):
        loose = side["model"] == "mix" and not side.get("soft")
        for recipe, share in zip(side["members"], side["weights"]) if loose else [(side, 1.0)]:
            members.append(recipe)
            weights.append(0.5 / wide * share)
    return {"model": "mix", "members": members, "weights": [w / sum(weights) for w in weights]}


def recode(recipe, old, new):
    """换了一份编号以后，按情况分工的配方照名字把编号对回去。old、new 是两份 vocab。

    类别按先后或多少来编号，加进新记录就可能错位，东店的办法会用到西店头上。0 是空白或没见过，不变；新编号里没有的名字，去掉那一条。
    """
    if "members" not in recipe:
        return recipe
    out = {**recipe, "members": [recode(m, old, new) for m in recipe["members"]]}
    if recipe["model"] == "switch" and recipe["by"] not in ("星期几", "周末"):
        before, after = (v["columns"].get(recipe["by"]) or v.get("levels", {}).get(recipe["by"], []) for v in (old, new))
        if before != after:
            place = {0: 0, **{i: after.index(name) + 1 for i, name in enumerate(before, 1) if name in after}}
            out["pick"] = {str(place[int(g)]): m for g, m in recipe["pick"].items() if int(g) in place}
    return out


class Own(TransformerMixin, BaseEstimator):
    """让每个对象有自己的规律：把“是谁”和“什么情况”两两组合，例如“便当×周末”。

    组合很多而记录有限，所以后面必须接会往共同规律收缩的模型。
    """

    def __init__(self, cats, room=900):
        self.cats, self.room = cats, room

    def fit(self, X, y=None):
        few = {}
        for i in range(X.shape[1]):
            values = np.unique(X[np.isfinite(X[:, i]), i])
            if 2 <= len(values) <= (60 if self.cats[i] else 6):
                few[i] = values
        pairs = [(a, b) for a in few for b in few if a < b and (self.cats[a] or self.cats[b])]
        pairs.sort(key=lambda p: len(few[p[0]]) * len(few[p[1]]))
        self.tables_, total = [], 0
        for a, b in pairs:
            size = len(few[a]) * len(few[b])
            if total + size > self.room:
                break
            self.tables_.append((a, b, few[a], few[b]))
            total += size
        self.width_ = total
        return self

    @staticmethod
    def _code(col, values):
        at = np.searchsorted(values, np.nan_to_num(col, nan=values[0] - 1)).clip(0, len(values) - 1)
        return np.where(values[at] == col, at, -1)

    def transform(self, X):
        out, begin, rows = np.zeros((len(X), self.width_), np.float32), 0, np.arange(len(X))
        for a, b, left, right in self.tables_:
            i, j = self._code(X[:, a], left), self._code(X[:, b], right)
            ok = (i >= 0) & (j >= 0)
            out[rows[ok], begin + i[ok] * len(right) + j[ok]] = 1
            begin += len(left) * len(right)
        return out


class One:
    """只看一列：这一列越高（或越低），结果就越可能发生。高低和可能性之间怎么对应，从旧记录里数出来，只许一路升或一路降。"""

    def __init__(self, at, clf):
        self.at, self.clf = at, clf

    def fit(self, X, y, sample_weight=None):
        from sklearn.isotonic import IsotonicRegression

        self.classes_, x, y = np.array([0, 1]), X[:, self.at].astype(float), np.asarray(y, float)
        ok = np.isfinite(x)
        weight = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        self.usual = float(np.average(y[~ok] if (~ok).sum() >= 20 else y, weights=weight[~ok] if (~ok).sum() >= 20 else weight))
        self.sorted, self.model = np.sort(x[ok]), None
        if ok.sum() >= 2 and self.sorted[0] < self.sorted[-1]:
            self.model = IsotonicRegression(increasing="auto", out_of_bounds="clip").fit(x[ok], y[ok], weight[ok])
            self.size = float(np.ptp(self.model.y_thresholds_))
        return self

    def predict(self, X):
        x = X[:, self.at].astype(float)
        out = np.full(len(x), self.usual)
        ok = np.isfinite(x)
        if self.model is not None and ok.any():
            # 数出来的是一级一级的台阶，同一级里再按这一列的高低分先后
            place = np.searchsorted(self.sorted, x[ok], side="right") / len(self.sorted)
            out[ok] = 0.98 * self.model.predict(x[ok]) + 0.02 * self.size * (place if self.model.increasing_ else 1 - place)
        return out

    def predict_proba(self, X):
        p = np.clip(self.predict(X), 0, 1)
        return np.column_stack([1 - p, p])


class Several:
    """同一个办法在略有不同的数据上学几遍，取平均，减少偶然。"""

    def __init__(self, models):
        self.models = models
        self.classes_ = getattr(models[0], "classes_", None)

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], 0)

    def predict_proba(self, X):
        out = np.zeros((len(X), len(self.classes_)))
        for m in self.models:
            out[:, np.searchsorted(self.classes_, m.classes_)] += m.predict_proba(X) / len(self.models)
        return out


class Halves:
    """先猜有没有，再猜有的话是多少，两者相乘。适合大多数结果是 0 的情况。"""

    def __init__(self, chance, amount):
        self.chance, self.amount = chance, amount

    def predict(self, X):
        return self.chance.predict_proba(X)[:, 1] * self.amount.predict(X)


def _dense(names, cats, spline=0, own=False):
    cat, num = np.flatnonzero(cats), np.flatnonzero(~cats)
    steps = [SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()]
    if spline:
        steps.append(SplineTransformer(n_knots=spline, degree=2, knots="quantile", extrapolation="linear"))
    parts = []
    if len(num):
        parts.append(("num", make_pipeline(*steps), num))
    if len(cat):
        parts.append(("cat", make_pipeline(
            SimpleImputer(strategy="constant", fill_value=-1, keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore", max_categories=40, sparse_output=False)), cat))
    if own:
        parts.append(("own", Own(tuple(bool(c) for c in cats)), np.arange(len(cats))))
    return ColumnTransformer(parts, sparse_threshold=0)


def _estimator(recipe, names, cats, task, quantile, rows, form="auto"):
    kind, p = recipe["model"], recipe["params"]
    clf = task == "class"
    if kind == "one":
        return One(names.index(recipe["form"]), clf)
    if kind == "linear":
        return make_pipeline(_dense(names, cats, 0, recipe["own"]), LogisticRegression(C=1 / p["alpha"], max_iter=400) if clf else Ridge(p["alpha"]))
    if kind == "curve":
        return make_pipeline(_dense(names, cats, int(p["knots"]), recipe["own"]),
                             LogisticRegression(C=1 / p["alpha"], max_iter=400) if clf else Ridge(p["alpha"]))
    if kind == "smooth":
        from .smooth import SmoothClassifier, SmoothRegressor

        return SmoothClassifier(p["pairs"], p["strict"], cats) if clf else SmoothRegressor(p["pairs"], p["strict"], cats, form)
    if kind == "near":
        k = min(int(p["k"]), max(1, rows - 1))
        make_near = KNeighborsClassifier if clf else KNeighborsRegressor
        return make_pipeline(_dense(names, cats), make_near(k, weights="distance"))
    if kind == "kernel":
        gamma = p["gamma"]
        if clf:
            return make_pipeline(_dense(names, cats), SVC(C=1 / p["alpha"], gamma=gamma, probability=False))
        return make_pipeline(_dense(names, cats), KernelRidge(alpha=p["alpha"], kernel="rbf", gamma=gamma))
    if kind == "forest":
        make_forest = ExtraTreesClassifier if clf else ExtraTreesRegressor
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                             make_forest(120, min_samples_leaf=int(p["leaf"]), max_features=float(p["share"]),
                                         bootstrap=True, max_samples=min(1.0, 6000 / rows) if rows > 6000 else None,
                                         oob_score=quantile is None and task == "value", n_jobs=1, random_state=0))
    if kind == "boost":
        shared = dict(learning_rate=p["rate"], max_iter=int(p["rounds"]), max_leaf_nodes=int(p["leaves"]),
                      min_samples_leaf=int(p["leaf"]), l2_regularization=p["l2"], max_features=float(p["share"]),
                      categorical_features=cats if cats.any() else None, early_stopping=False, random_state=0)
        if clf:
            return HistGradientBoostingClassifier(**shared)
        loss = {"mse": "squared_error", "mae": "absolute_error", "poisson": "poisson"}[recipe["loss"]]
        if quantile is not None:
            return HistGradientBoostingRegressor(loss="quantile", quantile=quantile, **shared)
        return HistGradientBoostingRegressor(loss=loss, **shared)
    raise ValueError(f"算法库里没有 {kind}")


def _weights(recipe, board, idx):
    if not recipe["recent"] or board.t is None:
        return None
    age = board.t[idx].max() - board.t[idx]
    return np.maximum(0.5 ** (age / recipe["recent"]), 1e-3)


def rule_prediction(board, recipe):
    """经验规则。只看历史结果，不需要训练。"""
    form, grid = recipe.get("form", "level"), board._main() if board.t is not None else None
    if grid is None:
        return np.full(board.n, np.nan)
    if form == "same" and board.seasons:
        out = np.full(board.n, np.nan)
        for season in board.seasons[:1]:
            backs = board.season_backs(season, 4)
            cells = np.column_stack([board._at(grid, board.series, k) for k in backs])
            seen = np.isfinite(cells).sum(1)
            out = np.where(seen > 0, np.nansum(cells, 1) / np.maximum(seen, 1), np.nan)
    elif form == "median":
        out = board.middle()
    elif form == "last":
        out = board._window(grid, board.series, 1)[0]
    else:
        out = board._window(grid, board.series, 4 * (board.seasons[0] if board.seasons else 5))[0]
    far = board._window(grid, board.series, 0)[0]
    return np.where(np.isfinite(out), out, far)


class Fitted:
    """训练好的单个版本。"""

    def __init__(self, recipe, board, train, centre=False):
        self.recipe, self.problem = recipe, board.problem
        kind = self.problem.kind
        self.binary_rank = kind == "rank" and set(np.unique(board.y[train])) <= {0.0, 1.0}
        self.task = "class" if kind == "class" or self.binary_rank else "value"
        self.classes = len(board.vocab["classes"]) if kind == "class" else 2
        y = board.y[train]
        self.fallback = float(np.median(y)) if self.task == "value" else np.bincount(
            y.astype(int), minlength=self.classes) / len(y)
        self.low = float(y.min()) if self.task == "value" else None
        self.quantile = None
        if kind == "stock" and not centre:
            self.quantile = self.problem.under / (self.problem.under + self.problem.over)
        elif kind == "number" and recipe["decide"] == "median":
            self.quantile = 0.5
        self.models, self.offset, self.first, self.swap, self.lived = {}, None, None, None, None
        self.train = train
        if recipe["model"] == "program":
            self.quantile = None  # 专用办法自己决定该答多少
            return
        if recipe["model"] == "rhythm":
            from .rhythm import Rhythm

            self.rhythm, self.quantile = Rhythm(board, train, recipe["params"], self.quantile or 0.5), None
            return
        self._fit(board, train)

    # ---- 目标变换 ----
    def _to(self, y, base):
        mode = self.recipe["y"]
        if mode == "log":
            return np.log1p(np.maximum(y, 0))
        if mode == "ratio":
            return y / base
        return y

    def _back(self, z, base):
        mode = self.recipe["y"]
        if mode == "log":
            return np.expm1(np.clip(z, *getattr(self, "reach", (-20, 40))))
        if mode == "ratio":
            return z * base
        return z

    def _base(self, board):
        if self.recipe["y"] != "ratio":
            return None
        level = board.level()
        floor = max(1e-6, 0.02 * abs(self.fallback) or 1.0)
        level = np.full(board.n, self.fallback) if level is None else np.where(np.isfinite(level), level, self.fallback)
        return np.maximum(level, floor)

    def _fit(self, board, train):
        r = self.recipe
        if r["model"] == "rule":
            if self.task == "class" and board.t is None:
                return
        elif not len(self._columns(board)[0]):
            raise ValueError("没有可用的列")
        direct = self.quantile is not None and r["model"] == "boost" and r["decide"] == "direct"
        if self.quantile is not None and r["model"] == "forest" and not r["split"] and not r["base"]:
            # 森林自带没见过的样本，不必另外留一份来估计误差
            self._train(board, train, None)
            base = self._base(board)
            known = self.models[0].steps[-1][1].oob_prediction_
            point = np.maximum(self._back(known, None if base is None else base[train]), 0)
            self._margin(board.y[train], point)
            return
        if self.quantile is not None and not direct:
            order = train if board.t is None else train[np.argsort(board.t[train], kind="stable")]
            if board.t is None:
                order = np.random.default_rng(0).permutation(order)
            cut = int(0.8 * len(order))
            self._train(board, order[:cut], None)
            held = order[cut:]
            point = self._point(board, held)
            self._margin(board.y[held], point)
        self._train(board, train, self.quantile if direct else None)

    def _margin(self, y, point):
        """在预测之上留多少余量，以及余量随数量怎么变，都由没学过的记录决定。"""
        best = None
        for power in (0.5, 0.0, 1.0):
            scale = np.maximum(np.abs(point), 1.0) ** power
            offset = float(np.quantile((y - point) / scale, self.quantile))
            gap = y - np.maximum(point + offset * scale, 0)
            loss = float((self.quantile * np.maximum(gap, 0) + (1 - self.quantile) * np.maximum(-gap, 0)).mean())
            if best is None or loss < best * 0.995:
                best, self.offset, self.power = loss, offset, power

    def _columns(self, board):
        names, X, cats = board.matrix(self.recipe["use"], self.recipe["without"])
        return names, self._lived(names, X), cats

    def _lived(self, names, X):
        """日历线索只用学习时经历过的部分。

        还没过过的节日不能算：历史只到国庆前十天时，模型只见过“离国庆 14 到 10 天”，会顺着这点偶然的高低一直推到节后。
        节前节后都经历过才用，超出见过的天数就留空；月份、几号这些限制在见过的范围里。
        """
        spots = [(i, name) for i, name in enumerate(names) if name in FEAST or name in SEASON]
        if self.lived is None:  # 第一次来的是学习用的那张表。记下见过的范围，以后换了新表也照这个来
            self.lived = {}
            for i, name in spots:
                seen = X[self.train, i]
                seen = seen[np.isfinite(seen)]
                self.lived[name] = (seen.min(), seen.max()) if len(seen) else (0, 0)
        for i, name in spots:
            low, high = self.lived[name]
            if name in SEASON:
                X[:, i] = np.clip(X[:, i], low, high) if low < high else X[:, i]
            elif low < 0 < high:
                X[(X[:, i] < low) | (X[:, i] > high), i] = np.nan
            else:
                X[:, i] = np.nan
        return X

    def _segments(self, board, idx):
        name = self.recipe["split"]
        if not name:
            return np.zeros(len(idx), int)
        return segment(board, name)[idx]

    def _train(self, board, train, quantile):
        r = self.recipe
        if r["model"] == "rule":
            return
        names, X, cats = self._columns(board)
        base = self._base(board)
        y = board.y[train]
        if self.task == "value":
            y = self._to(y, None if base is None else base[train])
            if r["y"] == "log":
                # 按倍数学的时候，猜过头一点还原回来就是天文数字，所以只许比见过的多出一倍左右
                self.reach = (float(y.min()) - 0.7, float(y.max()) + 0.7)
        weights = _weights(r, board, train)
        limit = {"kernel": 2500, "near": 40000}.get(r["model"])
        self.first = None
        if r["base"] and self.task == "value":
            # 先用简单的模型抓住大趋势，再让后一个模型修正它的误差
            from .smooth import SmoothRegressor

            def front():
                return SmoothRegressor(8, 0.1, cats) if r["base"] == "smooth" else make_pipeline(_dense(names, cats), Ridge(3.0))
            first = front()
            folds = np.arange(len(train)) * 5 // max(1, len(train)) if board.t is not None else np.arange(len(train)) % 5
            inner = np.zeros(len(train))
            for f in range(5):
                put, rest = folds == f, folds != f
                inner[put] = front().fit(X[train][rest], y[rest]).predict(X[train][put])
            self.first = first.fit(X[train], y)
            y = y - np.clip(inner, y.min(), y.max())
        groups = self._segments(board, train)
        self.models = {}
        for g in np.unique(groups):
            pick = np.flatnonzero(groups == g)
            if r["split"] and (len(pick) < 80 or (self.task == "class" and len(np.unique(y[pick])) < 2)):
                continue
            self.models[int(g)] = self._one(names, X[train[pick]], y[pick], cats, quantile,
                                            None if weights is None else weights[pick], limit)
        if r["split"]:
            self.models[-1] = self._one(names, X[train], y, cats, quantile, weights, limit)

    def _one(self, names, X, y, cats, quantile, weights, limit):
        if limit and len(X) > limit:
            pick = np.arange(len(X) - limit, len(X)) if self.problem.time else np.random.default_rng(0).choice(len(X), limit, False)
            X, y, weights = X[pick], y[pick], None if weights is None else weights[pick]
        times = int(self.recipe["repeat"])
        if times > 1:
            # 每遍随机少看一部分记录，再取平均
            rng = np.random.default_rng(12)
            made = []
            for _ in range(times):
                pick = np.sort(rng.choice(len(X), max(2, int(0.75 * len(X))), replace=False))
                if self.task != "class" or len(np.unique(y[pick])) == len(np.unique(y)):
                    made.append(self._single(names, X[pick], y[pick], cats, quantile, None if weights is None else weights[pick]))
            if made:
                return Several(made)
        return self._single(names, X, y, cats, quantile, weights)

    def _single(self, names, X, y, cats, quantile, weights):
        some = y > 0
        if self.recipe["two"] and self.task == "value" and quantile is None and min(some.sum(), (~some).sum()) >= 30:
            chance = _estimator(self.recipe, names, cats, "class", None, len(X))
            amount = _estimator(self.recipe, names, cats, "value", None, int(some.sum()))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return Halves(chance.fit(X, some.astype(int)), amount.fit(X[some], y[some]))
        # 挑人看的是谁更值得先找，结果大多是 0。按平均误差选办法会选成“全报 0”，所以直接分两步
        form = "两步" if self.problem.kind == "rank" and float((y == 0).mean()) > 0.3 else "auto"
        model = _estimator(self.recipe, names, cats, self.task, quantile, len(X), form)
        args = {}
        if weights is not None and self.recipe["model"] not in ("near",):
            args = {"sample_weight": weights} if self.recipe["model"] in ("boost", "smooth", "one") else {
                model.steps[-1][0] + "__sample_weight": weights}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.task == "class":
                y = y.astype(int)
                if self.recipe["model"] == "kernel":
                    from sklearn.calibration import CalibratedClassifierCV

                    folds = min(3, int(np.bincount(y)[np.unique(y)].min()))
                    if folds < 2:
                        raise ValueError("每一类至少要有两条记录")
                    return CalibratedClassifierCV(model, cv=folds, ensemble=False).fit(X, y)
            elif self.recipe["loss"] == "poisson" and self.recipe["model"] == "boost":
                y = np.maximum(y, 0)
            return model.fit(X, y, **args)

    def apart(self, board, train, part):
        """训练记录的样外预测。平滑拼合有便宜的算法，其余办法要真的重学几遍。"""
        r = self.recipe
        if r["model"] != "smooth" or r["base"] or r["two"] or r["repeat"] > 1:
            out = np.full(len(train), self.fallback)
            for k in np.unique(part):
                put, rest = part == k, part != k
                if rest.sum() > 30:
                    out[put] = Fitted(r, board, train[rest], centre=True)._point(board, train[put])
            return out
        _, X, _ = self._columns(board)
        base = self._base(board)
        base = None if base is None else base[train]
        y, groups, out = self._to(board.y[train], base), self._segments(board, train), np.zeros(len(train))
        rest = ~np.isin(groups, [g for g in self.models if g >= 0])
        for g, model in self.models.items():
            pick = groups == g if g >= 0 else np.ones(len(train), bool)
            show = pick if g >= 0 else rest
            if show.any():
                got = np.zeros(len(train))
                got[pick] = model.apart(X[train[pick]], y[pick], part[pick])
                out[show] = got[show]
        out = self._back(out, base)
        return np.where(np.isfinite(out), out, self.fallback)

    # ---- 预测 ----
    def _written(self, board, idx):
        from .newpart import solve

        name = ("program", self.recipe["id"], canonical(self.recipe["params"]), len(self.train), int(np.sum(self.train)), len(idx), int(np.sum(idx)))
        with board._lock:
            known = board._cache.get(name)
        if known is None:
            known = solve(self.recipe["source"], board, self.train, idx, self.recipe["params"])
            with board._lock:
                board._cache[name] = known
        return known

    def _raw(self, board, idx):
        if self.recipe["model"] == "program":
            out = self._written(board, idx)
            return np.where(np.isfinite(out), out, 1 / self.classes)
        names, whole, _ = self._columns(board)
        X = whole[idx]
        if self.swap is not None:
            # 只在自己的副本上打乱一列，用来看这一列有没有用
            name, other = self.swap
            for i in (i for i, n in enumerate(names) if n == name):
                X[:, i] = whole[other, i]
        groups = self._segments(board, idx)
        if self.task == "class":
            out = np.zeros((len(idx), self.classes))
        else:
            out = np.zeros(len(idx))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for g in np.unique(groups):
                pick = groups == g
                model = self.models.get(int(g), self.models.get(-1))
                if self.task == "class":
                    out[np.ix_(pick, np.asarray(model.classes_, int))] = model.predict_proba(X[pick])
                else:
                    out[pick] = model.predict(X[pick])
            if self.first is not None:
                out = out + self.first.predict(X)
        return out

    def _point(self, board, idx):
        if self.recipe["model"] == "program":
            out = self._written(board, idx)[:, 0]
            return np.where(np.isfinite(out), out, self.fallback)
        if self.recipe["model"] == "rule":
            out = rule_prediction(board, self.recipe)[idx]
            return np.where(np.isfinite(out), out, self.fallback)
        if self.recipe["model"] == "rhythm":
            if board is not self.rhythm.b:
                raise ValueError("这个办法要用训练时的同一张表")
            out = self.rhythm.predict(idx)
            return np.where(np.isfinite(out), out, self.fallback)
        base = self._base(board)
        out = self._back(self._raw(board, idx), None if base is None else base[idx])
        return np.where(np.isfinite(out), out, self.fallback)

    def predict(self, board, idx):
        """判断类别返回每一类的把握，其余返回一个数。"""
        if self.task == "class":
            if self.binary_rank and self.recipe["model"] == "program":
                return self._written(board, idx)[:, 0]
            if self.recipe["model"] == "rule":
                if board.t is None or self.classes > 2:
                    out = np.tile(self.fallback, (len(idx), 1)).astype(float)
                else:
                    one = np.clip(self._rate(board, idx), 0, 1)
                    out = np.column_stack([1 - one, one])
            else:
                out = self._raw(board, idx)
            out = np.clip(out, 1e-4, 1)
            out /= out.sum(1, keepdims=True)
            return out[:, 1] if self.binary_rank else out
        return self._final(board, idx, self._point(board, idx))

    def _final(self, board, idx, out):
        if self.offset is not None:
            out = out + self.offset * np.maximum(np.abs(out), 1.0) ** self.power
        if board.ceiling is not None and self.task == "value":
            out = np.minimum(out, board.ceiling[idx])
        return np.maximum(out, 0) if self.low is not None and self.low >= 0 else out

    def _rate(self, board, idx):
        out = rule_prediction(board, self.recipe)[idx]
        share = self.fallback[1]
        return np.where(np.isfinite(out), 0.9 * out + 0.1 * share, share)


def segment(board, name):
    """按情况分组。分组只依据决定时已知的信息。"""
    key = ("segment", name)
    with board._lock:
        if key not in board._cache:
            if name == "星期几":
                out = board.stamps.dt.day_of_week.to_numpy(int)
            elif name == "周末":
                out = (board.stamps.dt.day_of_week >= 5).to_numpy(int)
            elif name in board.cats:
                out = board.code(name) + 1
            else:
                col = board.value(name)
                levels = board.vocab.setdefault("levels", {}).setdefault(
                    name, [float(v) for v in np.unique(col[np.isfinite(col)])[:12]])
                out = np.where(np.isfinite(col), np.searchsorted(levels, np.nan_to_num(col)) + 1, 0)
            board._cache[key] = out
        return board._cache[key]


class Mixed:
    """几个版本合成一个：加权平均，或按情况分工。"""

    def __init__(self, recipe, board, train):
        self.recipe = recipe
        self.members = [fit(m, board, train) for m in recipe["members"]]

    def predict(self, board, idx):
        return blend(self.recipe, [m.predict(board, idx) for m in self.members],
                     segment(board, self.recipe["by"])[idx] if self.recipe["model"] == "switch" else None)


def blend(recipe, outputs, groups=None):
    if recipe["model"] == "mix":
        out = sum(w * o for w, o in zip(recipe["weights"], outputs))
        return soften(out, recipe["soft"]) if recipe.get("soft") else out
    out = outputs[recipe["other"]].copy()
    for g, member in recipe["pick"].items():
        out[groups == int(g)] = outputs[member][groups == int(g)]
    return out


def soften(pred, how):
    """how 是两个数：把握放平多少，以及结果本身记错的比例。"""
    heat, noise = how
    out = np.clip(pred, 1e-6, 1) ** (1 / heat)
    out /= out.sum(1, keepdims=True)
    return (1 - noise) * out + noise / out.shape[1]


class Tracked:
    """跟着最近的误差修正：最近一直估低，接下来就抬高一点。抬多少由过去的经验决定。"""

    def __init__(self, recipe, board, train):
        self.inner, self.board, self.train = Fitted(change(recipe, track=False), board, train, centre=True), board, train
        self.gap = np.full(board.n, np.nan)
        times = np.unique(board.t[train])
        part = np.searchsorted(times, board.t[train]) * 4 // len(times)
        point = self.inner.apart(board, train, part)
        # 训练记录的误差来自没学过它的模型
        self.gap[train] = board.y[train] - point
        self.floor = max(0.1 * float(np.mean(np.abs(point))), 1e-9)
        self.known = np.zeros(board.n, bool)
        self.known[train] = True
        self.scale = np.ones(board.n)
        self.scale[train] = np.maximum(np.abs(point), self.floor)
        best = None
        for ratio in (False, True):
            feats = self._feats(board, ratio)[train]
            size = self.scale[train] if ratio else 1.0
            want = self.gap[train] / size
            lost = []
            for alpha in (30.0, 1000.0):
                put = part >= 2
                model = self._learn(feats[~put], want[~put], alpha)
                lost.append((float(np.abs((want[put] - feats[put] @ model) * (size[put] if ratio else 1.0)).mean()), alpha, ratio))
            best = min([*lost, *([best] if best else [])])
        self.ratio, still = best[2], float(np.abs(self.gap[train][part >= 2]).mean())
        feats = self._feats(board, self.ratio)[train]
        self.coef = self._learn(feats, self.gap[train] / (self.scale[train] if self.ratio else 1.0), best[1]) if best[0] < still else np.zeros(feats.shape[1])
        if board.problem.kind == "stock":
            # 余量按修正之后还剩多少误差来留
            late = part >= 2
            fixed = point[late] + feats[late] @ self.coef * (self.scale[train][late] if self.ratio else 1.0)
            self.inner.quantile = board.problem.under / (board.problem.under + board.problem.over)
            self.inner._margin(board.y[train][late], np.maximum(fixed, 0))

    @staticmethod
    def _learn(F, e, alpha):
        unit = np.sqrt((F**2).mean(0)) + 1e-12
        Z, cap = F / unit, np.quantile(np.abs(e), 0.99) if len(e) else 1.0
        e = np.clip(e, -cap, cap)
        return np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ e) / unit

    def _feats(self, board, ratio):
        value = self.gap / self.scale if ratio else self.gap
        season = board.seasons[0] if board.seasons else 5
        span, out = max(board.problem.span, 1), []
        widths = sorted({max(span, 3), 2 * max(season, span), 8 * max(season, span)})
        keys, codes = [("own", board.series)], board.series
        if len(board.series_names) > 1:
            keys.append(("all", np.zeros(board.n, int)))
        if board.seasons and season <= 24:
            keys.append(("phase", codes * season + (board.t + board.shift) % season))
        for label, code in keys:
            grid = board._grid(("track", id(self), label), code, value)
            with board._lock:
                board._cache.pop(("grid", ("track", id(self), label)), None)
            if grid is None:
                continue
            for width in widths[1:] if label == "phase" else widths:
                mean, _, n = board._window(grid, code, width)
                out.append(np.where(n > 0, np.nan_to_num(mean), 0.0) * (n / (n + 1.0)))
        return np.column_stack(out) if out else np.zeros((board.n, 1))

    def predict(self, board, idx):
        if not self.coef.any():
            return self.inner.predict(board, idx)
        out = self.inner._point(board, idx)
        if board is not self.board:
            raise ValueError("修正误差要用训练时的同一张表")
        fresh = np.flatnonzero(~self.known & np.isfinite(board.past) & (board.t < board.t[idx].max()))
        if len(fresh):
            point = self.inner._point(board, fresh)
            self.gap[fresh], self.scale[fresh] = board.y[fresh] - point, np.maximum(np.abs(point), self.floor)
            self.known[fresh] = True
        fix = self._feats(board, self.ratio)[idx] @ self.coef
        out = out + fix * (np.maximum(np.abs(out), self.floor) if self.ratio else 1.0)
        return self.inner._final(board, idx, out)


def fit(recipe, board, train):
    calm()
    train = np.asarray(train)
    if board.odd.any():
        train = train[~board.odd[train]]
    if recipe.get("track") and board.t is not None and board.problem.kind in ("number", "stock"):
        return Tracked(recipe, board, np.asarray(train))
    return (Mixed if "members" in recipe else Fitted)(recipe, board, np.asarray(train))
