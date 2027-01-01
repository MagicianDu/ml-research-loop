"""把表变成特征。所有历史类特征只用“决定那一刻”之前的结果，从计算方式上排除偷看未来。"""

from __future__ import annotations

from threading import RLock

import warnings

import numpy as np
import pandas as pd

from . import tidy
from .table import as_number, as_time, calm, finite, numeric, step_of

SPRING = ["2015-02-19", "2016-02-08", "2017-01-28", "2018-02-16", "2019-02-05", "2020-01-25", "2021-02-12",
          "2022-02-01", "2023-01-22", "2024-02-10", "2025-01-29", "2026-02-17", "2027-02-06", "2028-01-26"]
MOON = ["2015-09-27", "2016-09-15", "2017-10-04", "2018-09-24", "2019-09-13", "2020-10-01", "2021-09-21",
        "2022-09-10", "2023-09-29", "2024-09-17", "2025-10-06", "2026-09-25", "2027-09-15", "2028-10-03"]
SEASONS = {"天": (7, 365), "小时": (24, 168), "周": (52,), "月": (12,)}
BLOCKS = {
    "raw": "表里已有的列",
    "tidy": "整理过的列（补上缺的，算出相关两列的差比）",
    "cal": "日历（星期、月份、节日前后）",
    "lag": "最近几期的结果",
    "same": "往年或上周同期的结果",
    "roll": "近期的平均和波动",
    "level": "每个对象长期的平均水平",
    "late": "事后才知道的列的历史值",
    "pair": "两列之间的比例和乘积",
    "past": "已知条件前几期的情况",
}
MAX_CELLS = 40_000_000


def text_codes(col):
    return col.map(lambda v: None if v is None or v != v else (
        str(int(v)) if isinstance(v, (float, np.floating)) and float(v).is_integer() else str(v)))


def types_of(frame, p):
    """每一列是数字还是文字，只凭这些行来定，返回 {列名: 是不是数字}。时间列不动，对象列一律当文字，整列空着的也当文字。"""
    return {c: bool(c not in p.keys and frame[c].notna().any() and (numeric(frame[c]) or as_number(frame[c])[2] == "数字"))
            for c in frame.columns if c != p.time and not pd.api.types.is_datetime64_any_dtype(frame[c])}


def cast(frame, types):
    """照定好的类型转。数字列里读不出数的当空的，就像以后来了一种没见过的写法。"""
    frame = frame.copy()
    for c in [c for c in types if c in frame]:
        col = frame[c]
        frame[c] = (col if numeric(col) else as_number(col)[1]).astype(float) if types[c] else text_codes(col.astype(object).where(col.notna(), None)).astype(object)
    return frame


def truthy(value):
    return str(value).strip().lower() in {"1", "1.0", "是", "有", "true", "yes", "y", "断货", "缺货", "售罄"}


class Multiply:
    """各种影响按倍数叠加，例如周末 1.3 倍、促销 1.8 倍。"""

    def __init__(self, inner):
        self.inner = inner

    def fit(self, X, y):
        z = np.log1p(np.maximum(y, 0))
        self.inner.fit(X, z)
        rough = np.expm1(np.clip(self.inner.predict(X), 0, 40))
        self.scale = float(np.sum(y) / max(np.sum(rough), 1e-9))
        return self

    def predict(self, X):
        return np.expm1(np.clip(self.inner.predict(X), 0, 40)) * self.scale


class Board:
    """一张准备好的表。同一个问题的训练、测试和新数据必须共用同一套编码。"""

    def __init__(self, frame, problem, *, vocab=None, parts=None):
        self.problem = p = problem
        frame = frame.reset_index(drop=True)
        self.stamps = as_time(frame[p.time]) if p.time else None
        if self.stamps is not None:
            keep = self.stamps.notna()
            order = np.argsort(self.stamps[keep].to_numpy(), kind="stable")
            frame = frame[keep].iloc[order]
            self.stamps = self.stamps[keep].iloc[order].reset_index(drop=True)
        self.origin = frame.index.to_numpy()
        if vocab and "types" in vocab:
            frame = cast(frame, vocab["types"])
        self.frame = frame = frame.reset_index(drop=True)
        self.n = len(frame)
        self.vocab = vocab if vocab is not None else self._vocab(frame)
        if "unit" not in self.vocab:
            self.vocab["unit"] = self._units()
        self.parts = parts if parts is not None else {}
        self._cache, self._lock = {}, RLock()
        known = [c for c in self.vocab["columns"] if c not in p.late]
        self.nums = [c for c in known if self.vocab["columns"][c] is None]
        self.cats = [c for c in known if self.vocab["columns"][c] is not None]
        self._target()
        self._time()
        self._demand()
        self._doubt()
        self._top()

    def _vocab(self, frame, like=None):
        """like 是别处定好的 {列名: 数字列为 None}：用哪些列、各是数字还是文字都照它，这里只重编取值的号。"""
        p = self.problem
        columns, when = {}, as_time(frame[p.time]) if p.time else None
        for c in frame.columns:
            if c in (p.target, p.time) or c in p.drop:
                continue
            if like is not None:
                if c in like:
                    columns[c] = None if like[c] is None else self._kinds(text_codes(frame[c]), when)
            elif numeric(frame[c]) and c not in p.keys:
                columns[c] = None
            else:
                stamp = as_time(frame[c])
                if stamp is not None and c not in p.keys:
                    continue
                columns[c] = self._kinds(text_codes(frame[c]), when)
        out = {"columns": columns, "classes": None}
        if p.kind == "class":
            out["classes"] = sorted(text_codes(frame[p.target]).dropna().unique().tolist())
        elif p.kind == "rank" and not numeric(frame[p.target]):
            out["classes"] = sorted(text_codes(frame[p.target]).dropna().unique().tolist())
        if p.time:
            word, seconds = step_of(as_time(frame[p.time]))
            out.update(step=word, seconds=seconds, start=str(as_time(frame[p.time]).min()), anchor=0)
        return out

    @staticmethod
    def _kinds(col, when, most=200):
        """类别的编号。有时间时按第一次出现的先后排：要是按总共出现多少次排，编号本身就说出了这个人以后还会待多久，等于偷看。"""
        if when is None:
            return [str(v) for v in col.value_counts().index[:most]]
        seen = pd.DataFrame({"v": col, "t": when}).dropna()
        first = seen.groupby("v").t.min().reset_index().sort_values(["t", "v"], kind="stable").v.astype(str).tolist()
        if len(first) > most:  # 太多了只留常见的。常不常见，只看最早三成日子，那段日子从不拿来当考题
            early = seen.v[seen.t <= seen.t.min() + (seen.t.max() - seen.t.min()) * 0.3].astype(str).value_counts()
            keep = set([*early.index, *[v for v in first if v not in early.index]][:most])
            first = [v for v in first if v in keep]
        return first

    def _units(self):
        """有的数单位写错了，比如该写万元写成了元。能看出来的，用的时候改回去。"""
        found = {}
        for c in [c for c, kind in self.vocab["columns"].items() if kind is None and c not in (*self.problem.late, *self.problem.asis)]:
            rule = tidy.wrong_unit(self.value(c))
            if rule:
                found[c] = rule
        return found

    def _target(self):
        p, col = self.problem, self.frame.get(self.problem.target)
        if col is None:
            self.y = np.full(self.n, np.nan)
        elif self.vocab["classes"] is not None:
            names = self.vocab["classes"]
            index = {v: i for i, v in enumerate(names)}
            codes = text_codes(col).map(index).to_numpy(dtype=float)
            if p.kind == "rank":
                codes = np.where(np.isnan(codes), np.nan, codes == index.get(p.positive, len(names) - 1))
            self.y = codes.astype(float)
        else:
            self.y = finite(col)

    def _time(self):
        p = self.problem
        if not p.time:
            self.t = None
            return
        start = pd.Timestamp(self.vocab["start"])
        if self.vocab["step"] == "月":
            self.t = ((self.stamps.dt.year - start.year) * 12 + self.stamps.dt.month - start.month).to_numpy(int)
        else:
            self.t = np.floor((self.stamps - start).dt.total_seconds().to_numpy() / self.vocab["seconds"] + 1e-6).astype(int)
        self.shift = max(0, -int(self.t.min())) if self.n else 0
        self.seasons = SEASONS.get(self.vocab["step"], ())
        if p.keys:
            joined = text_codes(self.frame[p.keys[0]]).fillna("?")
            for k in p.keys[1:]:
                joined = joined + "\x1f" + text_codes(self.frame[k]).fillna("?")
            self.series, self.series_names = pd.factorize(joined)
        else:
            self.series, self.series_names = np.zeros(self.n, int), pd.Index(["全部"])
        # 每行距离“做决定那一刻”多少期。一次定 span 期时，越靠后的那几天可用的记录越旧
        self.gap = p.lead + (self.t - self.vocab["anchor"]) % p.span
        seen = np.isfinite(self.y)
        if seen.any():
            ahead = ~seen & (self.t > self.t[seen].max())
            self.gap = np.where(ahead, np.maximum(p.lead, self.t - self.t[seen].max()), self.gap)
        # 结果要等很久才知道，读数却当期就有：读数只藏到做决定那一刻，不能跟着结果一起藏
        self.fresh = self.gap
        quick = [c for c in p.soon if c in self.frame] if p.wait else []
        told = self.frame[quick].notna().any(axis=1).to_numpy() if quick else np.zeros(self.n, bool)
        if told.any():
            near = p.lead - p.wait + (self.t - self.vocab["anchor"]) % p.span
            near = np.where(self.t > self.t[told].max(), np.maximum(near, self.t - self.t[told].max()), near)
            self.fresh = np.minimum(self.gap, near)

    def _doubt(self):
        """找出疑似多打或少打一个零的结果。这些行不拿来学，也不当作历史；打分时照旧算数。"""
        self.odd, self.past = np.zeros(self.n, bool), self.y
        if self.problem.kind not in ("number", "stock"):
            return
        if "doubt" not in self.vocab:
            self.vocab["doubt"] = self._learn_doubt()
        info = self.vocab["doubt"]
        if info is None or not self.n:
            return
        usual = np.maximum(info["model"].predict(self._plain()), 1e-6)
        self.odd = self._typo(self.y, usual, info["spread"])
        self.past = np.where(self.odd, np.nan, self.y)

    @staticmethod
    def _typo(y, usual, spread):
        with np.errstate(invalid="ignore", divide="ignore"):
            times = np.log10(np.maximum(y, 1e-9) / usual)
            return np.isfinite(y) & (y > 0) & (np.abs(np.abs(times) - 1) < 0.22) & (np.maximum(y, usual) >= 20) & (np.abs(times) > 5 * spread)

    def _learn_doubt(self):
        from sklearn.ensemble import HistGradientBoostingRegressor

        ok = np.flatnonzero(np.isfinite(self.y))
        if len(ok) < 200 or self.y[ok].min() < 0 or not (self.nums or self.cats):
            return None
        calm()
        X = self._plain()
        cap = np.quantile(self.y[ok], 0.995)

        def learn(rows):
            return HistGradientBoostingRegressor(loss="poisson", learning_rate=0.1, max_iter=120, min_samples_leaf=20, early_stopping=False,
                                                 random_state=0).fit(X[rows], np.minimum(self.y[rows], cap))
        # 用没见过这一行的模型来判断，否则模型会把打错的数也背下来
        part, usual = np.random.default_rng(8).integers(0, 4, len(ok)), np.zeros(len(ok))
        for k in range(4):
            usual[part == k] = learn(ok[part != k]).predict(X[ok[part == k]])
        usual, some = np.maximum(usual, 1e-6), self.y[ok] > 0
        if some.sum() < 100:
            return None
        gap = np.log10(self.y[ok][some] / usual[some])
        spread = 1.4826 * float(np.median(np.abs(gap - np.median(gap))))
        hit = self._typo(self.y[ok], usual, spread)
        # 真打错的只会是极少数。太多说明本来就这样，不动它
        return {"model": learn(ok[~hit]), "spread": spread} if 0 < hit.mean() <= 0.01 else None

    def _top(self):
        """有的表里有一列是上限，例如预约名额。结果从不超过它，又常常正好顶到它。"""
        if "top" not in self.vocab:
            self.vocab["top"] = None
            ok = np.isfinite(self.past)
            if self.problem.kind == "number" and ok.sum() >= 200:
                for c in self.nums:
                    top = self.value(c)
                    both = ok & np.isfinite(top)
                    if both.sum() < 0.9 * ok.sum():
                        continue
                    equal = np.abs(self.past[both] - top[both]) <= 1e-9 * np.maximum(np.abs(top[both]), 1)
                    if (self.past[both] <= top[both]).mean() >= 0.998 and equal.sum() >= 10 and equal.mean() >= 0.005:
                        self.vocab["top"] = c
                        break
        name = self.vocab["top"]
        self.ceiling = None if name is None else np.where(np.isfinite(self.value(name)), self.value(name), np.inf)

    def _demand(self):
        """卖断货那天的销量只是“至少这么多”。先估出那天正常该有多少，再推算真实需求。

        只补一个平均数会让需求显得比实际整齐，算出来的备货量就不对。所以按可能的分布取一个值，
        取哪个由这一行自己决定，每次运行都一样。
        """
        p = self.problem
        self.capped = np.zeros(self.n, bool)
        if p.kind != "stock" or not p.soldout or p.soldout not in self.frame:
            return
        self.capped = self.frame[p.soldout].map(truthy).to_numpy(bool) & np.isfinite(self.y)
        seen = self.y.copy()
        if "demand" not in self.vocab:
            self.vocab["demand"] = self._learn_demand(seen)
        info = self.vocab["demand"]
        rows = np.flatnonzero(self.capped)
        if info is None or not len(rows):
            return
        key = [self.frame[c].astype(str) for c in ([p.time] if p.time else []) + list(p.keys)] + [pd.Series(seen).astype(str)]
        joined = key[0].str.cat(key[1:], sep="|") if len(key) > 1 else key[0]
        luck = pd.util.hash_pandas_object(joined, index=False).to_numpy()[rows] / 2.0**64
        usual = np.maximum(info["model"].predict(self._plain()[rows]), 1e-6)
        self.y[rows] = self._above(seen[rows], usual, info["curve"], luck)

    def _plain(self):
        """不含任何结果的特征，用来估计正常需求。"""
        blocks = [b for b in ("raw", "cal") if b == "raw" and (self.nums or self.cats) or b == "cal" and self.t is not None]
        data = [self.block(b)[1] for b in blocks] or [np.zeros((self.n, 1), np.float32)]
        return np.hstack(data)

    @staticmethod
    def _curve(ratio, capped):
        """有一部分只知道“至少这么多”时，估计比例的分布。"""
        order = np.argsort(ratio, kind="stable")
        alive, r, w = 1.0, [], []
        for i, row in enumerate(order):
            if not capped[row]:
                drop = alive / (len(order) - i)
                alive -= drop
                r.append(ratio[row])
                w.append(drop)
        return np.array(r), np.array(w)

    @staticmethod
    def _above(seen, usual, curve, luck):
        """在“至少卖了 seen”的条件下，按 luck 从分布里取一个真实需求。"""
        r, w = curve
        total = np.cumsum(w)
        begin = np.searchsorted(r, seen / usual, side="right")
        used = np.where(begin > 0, total[np.maximum(begin - 1, 0)], 0.0)
        left = total[-1] - used
        pick = np.searchsorted(total, used + luck * left, side="left").clip(0, len(r) - 1)
        out = np.where((left > 1e-9) & (begin < len(r)), r[np.maximum(pick, np.minimum(begin, len(r) - 1))] * usual, seen * 1.1)
        return np.maximum(out, seen)

    def _learn_demand(self, seen):
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline

        from .parts import _dense

        calm()
        ok = np.flatnonzero(np.isfinite(seen))
        free = ok[~self.capped[ok]]
        if len(free) < 40 or not self.capped.any() or seen[ok].min() < 0:
            return None
        X, rng = self._plain(), np.random.default_rng(6)
        fold, luck = rng.integers(0, 3, self.n), rng.random(self.n)

        names = [n for b in ("raw", "cal") if b in self._cache for n in self._cache[b][0]]
        cats = np.array([c for b in ("raw", "cal") if b in self._cache for c in self._cache[b][2]] or [False])
        kinds = [lambda: HistGradientBoostingRegressor(loss="poisson", learning_rate=0.1, max_iter=80, max_leaf_nodes=15, min_samples_leaf=15,
                                                       early_stopping=False, random_state=0),
                 lambda: Multiply(make_pipeline(_dense(names, cats, 0, True), Ridge(5.0)))]

        def guess(model, want):
            usual = np.full(self.n, np.nan)
            for f in range(3):
                here, rest = ok[fold[ok] == f], ok[fold[ok] != f]
                if len(here):
                    usual[here] = np.maximum(model().fit(X[rest], want[rest]).predict(X[here]), 1e-6)
            return usual
        want = seen.copy()
        for turn in range(5):
            if turn < 2:
                # 两种估法，用没断货的日子看哪种更准
                tried = [guess(k, want) for k in kinds]
                miss = [float(np.abs(want[ok] - u[ok]).mean()) for u in tried]
                model, usual = kinds[int(np.argmin(miss))], tried[int(np.argmin(miss))]
            else:
                usual = guess(model, want)
            curve = self._curve(seen[ok] / usual[ok], self.capped[ok])
            rows = ok[self.capped[ok]]
            want[rows] = self._above(seen[rows], usual[rows], curve, luck[rows])
        return {"model": model().fit(X[ok], want[ok]), "curve": curve}

    # ---- 历史矩阵 ----
    def _grid(self, name, codes, values):
        """按 (对象, 期) 汇总成累计和，任何窗口的平均值都能直接取。"""
        with self._lock:
            if ("grid", name) not in self._cache:
                rows, span = int(codes.max()) + 1 if self.n else 1, int(self.t.max()) + self.shift + 1
                if rows * span > MAX_CELLS:
                    self._cache["grid", name] = None
                else:
                    ok = np.isfinite(values) & (codes >= 0)
                    flat = codes[ok] * span + self.t[ok] + self.shift
                    total = np.bincount(flat, values[ok], rows * span).reshape(rows, span)
                    count = np.bincount(flat, minlength=rows * span).reshape(rows, span)
                    cell = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
                    seen = (count > 0).astype(float)
                    pad = np.zeros((rows, 1))
                    self._cache["grid", name] = {
                        "cell": np.where(count > 0, cell, np.nan), "sum": np.hstack([pad, np.cumsum(cell, 1)]),
                        "sq": np.hstack([pad, np.cumsum(cell**2, 1)]), "n": np.hstack([pad, np.cumsum(seen, 1)])}
            return self._cache["grid", name]

    def _at(self, grid, codes, back, soon=False):
        """距今 back 期的值。back 小于提前量就是偷看未来，直接报错。soon 表示当期就记下来的列。"""
        if (np.asarray(back) < (self.fresh if soon else self.gap)).any():
            raise ValueError("不能使用提前量以内的结果")
        out = np.full(self.n, np.nan)
        where = self.t + self.shift - back
        ok = (where >= 0) & (codes >= 0)
        out[ok] = grid["cell"][codes[ok], where[ok]]
        return out

    def _window(self, grid, codes, width, soon=False):
        """截止到提前量那一刻，最近 width 期的平均与波动。"""
        end = np.clip(self.t + self.shift - (self.fresh if soon else self.gap) + 1, 0, grid["n"].shape[1] - 1)
        begin = np.maximum(0, end - width) if width else np.zeros_like(end)
        c = np.maximum(codes, 0)
        n = grid["n"][c, end] - grid["n"][c, begin]
        n = np.where(codes >= 0, n, 0)
        safe = np.where(n > 0, n, 1)
        mean = (grid["sum"][c, end] - grid["sum"][c, begin]) / safe
        var = (grid["sq"][c, end] - grid["sq"][c, begin]) / safe - mean**2
        return np.where(n > 0, mean, np.nan), np.where(n > 1, np.sqrt(np.maximum(var, 0)), np.nan), n

    def _main(self):
        return self._grid("y", self.series, self.past)

    def season_backs(self, season, count):
        first = np.ceil(self.gap / season).astype(int)
        return [season * (first + m) for m in range(count)]

    # ---- 特征块 ----
    def block(self, name):
        """返回 (列名列表, 数组, 是否类别列表)。"""
        with self._lock:
            if name not in self._cache:
                made = getattr(self, "_b_" + name)() if name in BLOCKS else self._part(name)
                names = [m[0] for m in made]
                data = np.column_stack([m[1] for m in made]).astype(np.float32) if made else np.empty((self.n, 0), np.float32)
                self._cache[name] = self._align(name, names, data, [len(m) > 2 for m in made])
            return self._cache[name]

    def _align(self, block, names, data, cats):
        """同一个问题的每张表，特征列必须一样。新表里缺的补空，多出来的不用。"""
        fixed, fixed_cats = self.vocab.setdefault("shape", {}).setdefault(block, (names, cats))
        if fixed == names:
            return names, data, cats
        where = {n: i for i, n in enumerate(names)}
        out = np.full((self.n, len(fixed)), np.nan, np.float32)
        for i, n in enumerate(fixed):
            if n in where:
                out[:, i] = data[:, where[n]]
        return fixed, out, fixed_cats

    def available(self):
        out = ["raw"] if self.nums or self.cats else []
        if self.t is not None:
            out += ["cal", "lag", "roll", "level"] + (["same"] if self.seasons else [])
            if self._events() or [c for c in self.problem.late if self.vocab["columns"].get(c, 0) is None]:
                out.append("late")
        if (self.t is None or self.problem.kind == "rank") and self.nums and self._tidy():
            out.append("tidy")
        if len(self.nums) >= 2:
            out.append("pair")
        if self.t is not None and self._moving():
            out.append("past")
        return out

    def home(self, name):
        """这条线索出自哪一块。"""
        return next(b for b in ("raw", "late") if b in self.available() and name in self.block(b)[0])

    def code(self, name):
        with self._lock:
            if ("code", name) not in self._cache:
                index = {v: i for i, v in enumerate(self.vocab["columns"][name])}
                col = self.frame[name] if name in self.frame else pd.Series([None] * self.n)
                self._cache["code", name] = text_codes(col).map(index).fillna(-1).to_numpy(int)
            return self._cache["code", name]

    def value(self, name):
        out = finite(pd.to_numeric(self.frame[name], errors="coerce")) if name in self.frame else np.full(self.n, np.nan)
        rule = self.vocab.get("unit", {}).get(name)
        return out if rule is None else tidy.mend(out, rule)

    def _b_raw(self):
        out = [(c, self.value(c)) for c in self.nums]
        return out + [(c, np.where(self.code(c) < 0, np.nan, self.code(c)), True) for c in self.cats]

    def _tidy(self):
        """整理办法只定一次，之后的新表照用。没什么可整理的就没有这一块。"""
        with self._lock:
            if "tidy" not in self.vocab:
                names, X, cats = self.block("raw")
                plan = tidy.learn(names, X, cats, asis=self.problem.asis) if self.nums and self.n else None
                self.vocab["tidy"] = plan if plan and any(plan.values()) else None
            return self.vocab["tidy"]

    def _b_tidy(self):
        names, X, cats = self.block("raw")
        return tidy.apply(self._tidy(), names, X, cats) if self._tidy() else []

    def _b_cal(self):
        s, word = self.stamps, self.vocab["step"]
        out = [("时间推移", self.t.astype(float))]
        if self.problem.span > 1:
            out.append(("提前了几期", self.gap.astype(float)))
        if word in ("天", "小时", "期"):
            out.append(("星期几", s.dt.day_of_week.to_numpy(float), True))
            out.append(("每月第几天", s.dt.day.to_numpy(float)))
        if word in ("小时", "期") and s.dt.hour.nunique() > 1:
            out.append(("几点", (s.dt.hour + s.dt.minute / 60).to_numpy(float)))
        out.append(("月份", s.dt.month.to_numpy(float)))
        angle = 2 * np.pi * s.dt.day_of_year.to_numpy(float) / 365.25
        out += [("年内位置1", np.sin(angle)), ("年内位置2", np.cos(angle))]
        if word in ("天", "小时"):
            day = s.dt.normalize().to_numpy("datetime64[D]")
            for label, dates in (("距春节", SPRING), ("距中秋", MOON)):
                marks = np.array(dates, dtype="datetime64[D]")
                gap = (day[:, None] - marks[None, :]).astype(int)
                near = gap[np.arange(len(day)), np.abs(gap).argmin(1)] if len(day) else np.empty(0)
                out.append((label, self._close(near)))
            for label, month, dom in (("距国庆", 10, 1), ("距五一", 5, 1), ("距元旦", 1, 1), ("距圣诞", 12, 25)):
                gaps = []
                for add in (-1, 0, 1):
                    mark = pd.to_datetime({"year": s.dt.year + add, "month": month, "day": dom})
                    gaps.append((s.dt.normalize() - mark).dt.days.to_numpy(float))
                gaps = np.column_stack(gaps)
                out.append((label, self._close(gaps[np.arange(self.n), np.abs(gaps).argmin(1)])))
        return out

    def _b_lag(self):
        grid = self._main()
        if grid is None:
            return []
        names = ("最近一期的结果", "再往前一期的结果", "再往前两期的结果")
        return [(name, self._at(grid, self.series, self.gap + k)) for k, name in enumerate(names)]

    def _b_same(self):
        grid, out = self._main(), []
        if grid is None:
            return []
        for season in self.seasons:
            if self.t.max() + self.shift < 1.2 * season:
                continue
            count = 4 if season < 300 else 1
            cells = np.column_stack([self._at(grid, self.series, k) for k in self.season_backs(season, count)])
            with np.errstate(invalid="ignore"):
                seen = np.isfinite(cells).sum(1)
                mean = np.where(seen > 0, np.nansum(cells, 1) / np.maximum(seen, 1), np.nan)
            out.append((f"上个周期（{season}期）同期", cells[:, 0]))
            if count > 1:
                out.append((f"近{count}个周期（{season}期）同期平均", mean))
        return out

    def _b_roll(self):
        grid = self._main()
        if grid is None:
            return []
        base = self.seasons[0] if self.seasons else 5
        out = []
        for width in (base, 4 * base):
            mean, std, _ = self._window(grid, self.series, width)
            out += [(f"近{width}期平均", mean), (f"近{width}期波动", std)]
        if len(self.series_names) > 1:
            whole = self._grid("all", np.zeros(self.n, int), self.past)
            short, _, _ = self._window(whole, np.zeros(self.n, int), base)
            long, _, _ = self._window(whole, np.zeros(self.n, int), 8 * base)
            out.append(("整体近期走势", np.divide(short, long, out=np.full(self.n, np.nan), where=np.abs(long) > 1e-9)))
        return out

    def _b_level(self):
        out, grid = [], self._main()
        if grid is not None:
            mean, _, n = self._window(grid, self.series, 0)
            out += [("这个对象的长期平均", mean), ("已有多少期记录", n)]
            middle = self.middle()
            if np.isfinite(middle).any():
                out.append(("这个对象近期的中位数", middle))
            if self.seasons and self.seasons[0] <= 24:
                season = self.seasons[0]
                phase = self.series * season + (self.t + self.shift) % season
                cell = self._grid("phase", phase, self.past)
                if cell is not None:
                    out.append(("这个对象同一时段的长期平均", self._window(cell, phase, 0)[0]))
        for c in self.cats:
            if c in self.problem.keys and len(self.problem.keys) == 1:
                continue
            codes = self.code(c)
            cell = self._grid("cat:" + c, codes, self.past) if (codes >= 0).any() else None
            if cell is not None:
                out.append((f"“{c}”各类的长期平均", self._window(cell, codes, 0)[0]))
        for c in self.nums:
            col = self.value(c)
            if len(self.series_names) and 2 <= len(np.unique(col[np.isfinite(col)])) <= 6:
                levels = np.unique(col[np.isfinite(col)])
                codes = np.where(np.isfinite(col), self.series * len(levels) + np.searchsorted(levels, np.nan_to_num(col, nan=levels[0])).clip(0, len(levels) - 1), -1)
                cell = self._grid("flag:" + c, codes, self.past)
                if cell is not None:
                    out.append((f"“{c}”相同时这个对象的平均", self._window(cell, codes, 0)[0]))
        return out

    def _events(self):
        """当期就记下来的“是/否”列，和其中少见的那个值，例如“当天是否故障”的“是”。结果要等很久才知道时才用。"""
        kinds = self.vocab["columns"]
        return [(c, kinds[c][-1]) for c in self.problem.soon if self.problem.wait and isinstance(kinds.get(c), list) and len(kinds[c]) == 2]

    def _b_late(self):
        out = []
        for c in self.problem.late:
            if self.vocab["columns"].get(c, 0) is not None:
                continue
            grid = self._grid("late:" + c, self.series, self.value(c))
            if grid is not None:
                width = self.seasons[0] if self.seasons else 5
                soon = c in self.problem.soon
                out.append((f"“{c}”最近一次的值", self._at(grid, self.series, self.fresh if soon else self.gap, soon)))
                near = self._window(grid, self.series, width, soon)[0]
                out.append((f"“{c}”近期平均", near))
                if self.problem.wait and soon:
                    out.append((f"“{c}”近期比平时高多少", near - self._window(grid, self.series, 0, soon)[0]))
                    out.append((f"“{c}”最近在升还是在降", near - self._window(grid, self.series, 4 * width, soon)[0]))
        for c, rare in self._events():
            codes = text_codes(self.frame[c]) if c in self.frame else pd.Series(np.nan, index=range(self.n))
            grid = self._grid(f"event:{c}", self.series, np.where(codes.isna(), np.nan, codes == rare).astype(float))
            if grid is None:
                continue
            place = np.arange(grid["cell"].shape[1])
            last = np.maximum.accumulate(np.where(grid["cell"] > 0, place, -1), axis=1)
            now = self.t + self.shift
            seen = last[np.maximum(self.series, 0), np.clip(now - self.fresh, 0, len(place) - 1)]
            word = {"天": "天数", "周": "周数", "月": "月数", "小时": "小时数"}.get(self.vocab.get("step"), "期数")
            out.append((f"离上次“{c}”为“{rare}”的{word}", np.where((now >= self.fresh) & (self.series >= 0) & (seen >= 0), now - seen, np.nan).astype(float)))
        return out

    def _moving(self):
        """做决定时已经知道、又随时间变化的数字列。"""
        with self._lock:
            if "moving" not in self.vocab:
                found = []
                for c in self.nums:
                    grid = self._grid("raw:" + c, self.series, self.value(c))
                    if grid is None:
                        continue
                    cell = grid["cell"]
                    with np.errstate(invalid="ignore"):
                        step = np.abs(np.diff(cell, axis=1))
                    step = step[np.isfinite(step)]
                    if len(step) and (step > 0).mean() > 0.02:
                        found.append(c)
                self.vocab["moving"] = found[:8]
            return self.vocab["moving"]

    def _b_past(self):
        """昨天的气温、前几天有没有促销，常常还在影响今天。"""
        out, season = [], self.seasons[0] if self.seasons else 5
        for c in self._moving():
            grid = self._grid("raw:" + c, self.series, self.value(c))
            if grid is None:
                continue
            code, now = np.maximum(self.series, 0), self.t + self.shift
            back = np.where(now >= 1, grid["cell"][code, np.maximum(now - 1, 0)], np.nan)
            out.append((f"上一期的“{c}”", back))
            for width in sorted({3, season}):
                begin = np.maximum(now - width, 0)
                n = grid["n"][code, now] - grid["n"][code, begin]
                total = grid["sum"][code, now] - grid["sum"][code, begin]
                out.append((f"前{width}期“{c}”的平均", np.divide(total, n, out=np.full(self.n, np.nan), where=n > 0)))
        return out

    @staticmethod
    def _close(gap):
        """离节日两周以外就不算数，留空。否则“离圣诞很远”会变成季节的替身。"""
        gap = np.asarray(gap, float)
        return np.where(np.abs(gap) <= 14, gap, np.nan)

    def middle(self, width=60):
        """每个对象截止到提前量那一刻，最近若干期的中位数。"""
        with self._lock:
            if "middle" not in self._cache:
                grid, out = self._main(), np.full(self.n, np.nan)
                if grid is not None:
                    cell = grid["cell"]
                    end = np.clip(self.t + self.shift - self.gap + 1, 0, cell.shape[1])
                    want = np.unique(end)
                    if cell.shape[0] * len(want) * width <= 40_000_000:
                        table = np.full((cell.shape[0], cell.shape[1] + 1), np.nan)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            for e in want[want > 0]:
                                table[:, e] = np.nanmedian(cell[:, max(0, e - width):e], axis=1)
                        out = np.where(self.series >= 0, table[np.maximum(self.series, 0), end], np.nan)
                self._cache["middle"] = out
            return self._cache["middle"]

    def _b_pair(self):
        cols = self.nums[:12]
        spread = [(np.nanstd(self.value(c)), c) for c in cols]
        cols = [c for s, c in spread if s > 0][:8]
        out = []
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                x, z = self.value(a), self.value(b)
                out.append((f"{a}×{b}", x * z))
                out.append((f"{a}÷{b}", np.divide(x, z, out=np.full(self.n, np.nan), where=np.abs(z) > 1e-9)))
        return out

    def _part(self, name):
        """大模型写的新部件。只经由隔离运行器取得结果。"""
        if name not in self.parts:
            raise KeyError(f"没有名为 {name} 的部件")
        from .newpart import compute

        return compute(self.parts[name], self)

    def matrix(self, blocks, without=()):
        names, data, cats = [], [], []
        for b in blocks:
            n, d, c = self.block(b)
            keep = [i for i, v in enumerate(n) if v not in without]
            names += [n[i] for i in keep]
            cats += [c[i] for i in keep]
            data.append(d[:, keep])
        return names, np.hstack(data) if data else np.empty((self.n, 0), np.float32), np.array(cats, bool)

    def level(self):
        """每行可用的基准水平，用于按比例建模。"""
        with self._lock:
            if "base" not in self._cache:
                grid = self._main() if self.t is not None else None
                if grid is None:
                    self._cache["base"] = None
                else:
                    width = 8 * (self.seasons[0] if self.seasons else 5)
                    near, _, n = self._window(grid, self.series, width)
                    far, _, _ = self._window(grid, self.series, 0)
                    self._cache["base"] = np.where(n >= 3, near, far)
            return self._cache["base"]
