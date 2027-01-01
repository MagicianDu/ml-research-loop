"""规律加水平：把结果拆成“一直成立的规律”和“慢慢移动的水平”。

规律：星期、钟点、促销、天气、节日，以及它们和对象的配合。各种影响按倍数叠加，每组影响有多可信由数据自己定，没用的自动缩到零。
水平：整体和每个对象各有一条慢线和一条快线，每来一期新结果就更新一次，只用做决定那一刻已经知道的结果。
天气一类的列，如果表里既有事前的预报、又有事后的实际值，就用实际值来学规律，用预报连同它平常的误差来推算。
最后给出的是整个可能的范围，该备多少、该估多少，从这个范围里取。
"""

from __future__ import annotations

import re
import warnings

import numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import log_ndtr, ndtr
from scipy.stats import nbinom

from .smooth import _solve

ROOM = 1800  # 积木总数上限
ROWS = 24000  # 学规律时最多用最近多少条
MANY = 90  # 对象再多，水平就改用较粗的算法
DRAWS = 25
LEAN = 0.85  # 看最近大约六期的估错方向
WEATHER = re.compile("天气|气温|温度|降雨|雨量|降水|湿度|风力|风速|日照|temp|rain|wind|humid|weather|sunshine", re.I)
WARM = re.compile("气温|温度|体感|temp", re.I)
AGO = "（最近一段）"
HOLIDAYS = (("国庆", 10, 1, 0, 6), ("五一", 5, 1, 0, 4), ("元旦", 1, 1, -1, 2))


def suits(board):
    """返回不适合的原因，适合时返回空字符串。"""
    p = board.problem
    if board.t is None or p.kind not in ("number", "stock"):
        return "没有时间先后，用不上。"
    y = board.y[np.isfinite(board.y)]
    if len(y) < 150 or y.min() < 0:
        return "记录太少，或结果有负数，用不上。"
    if (y == 0).mean() > 0.4:
        return "大多数记录的结果是 0，用不上。"
    if 86400 / board.vocab["seconds"] > 48.5:
        return "每天的记录太密，先不用。"
    code = board.series.astype(np.int64) * (int(board.t.max()) + board.shift + 1) + board.t + board.shift
    if len(np.unique(code)) < 0.98 * len(code):
        return "同一个对象同一期有好几条记录，用不上。"
    if np.isfinite(board.y).sum() < 30 * len(board.series_names):
        return "每个对象的记录太少，用不上。"
    return ""


class Term:
    """一组积木。make(取值函数, 行) 返回 (第几块, 数值)，每行只有少数几块不是零。"""

    def __init__(self, name, size, make, uses=(), last=False):
        self.name, self.size, self.make, self.uses, self.last = name, int(size), make, set(uses), last


class Rhythm:
    def __init__(self, board, train, params, quantile=0.5):
        self.b, self.p, self.o, self.quantile = board, board.problem, params, quantile
        self.t, self.s = board.t + board.shift, board.series
        self.S, self.T, self.n = len(board.series_names), int(self.t.max()) + 1, board.n
        self.day = max(1, int(round(86400 / board.vocab["seconds"])))
        self.step = board.vocab["step"]
        self.seen = board.past.copy()
        self.cens = board.capped & np.isfinite(self.seen)
        if self.cens.any():
            from .table import finite

            self.seen[self.cens] = finite(board.frame[self.p.target])[self.cens]
        train = train[np.isfinite(self.seen[train])]
        self.train = train[np.argsort(self.t[train], kind="stable")][-ROWS:]
        self.last = int(self.t[self.train].max())
        self._columns()
        self._tops()
        self._terms()
        self._fit()
        self._residuals()
        self._learn_level()

    # ---- 准备列 ----
    def _columns(self):
        b, tr = self.b, self.train
        self.keys, self.flags, self.nums, self.still, self.full = {}, {}, {}, set(), {}
        stamps = b.stamps.dt
        self.dow = stamps.day_of_week.to_numpy(int)
        self.slot = ((stamps.hour * 60 + stamps.minute) * self.day // 1440).to_numpy(int) if self.day > 1 else np.zeros(self.n, int)
        if self.S > 1:
            self.keys["对象"] = (self.s, self.S)

        def fixed(code):
            """这一列对每个对象是不是固定不变的。"""
            if self.S < 2:
                return False
            pair = np.unique(np.column_stack([self.s[tr], code[tr]]), axis=0)
            return len(pair) <= 1.05 * len(np.unique(self.s[tr]))
        for c in b.cats:
            code, size = self._tight(b.code(c) + 1)
            if c in self.p.keys:
                if len(self.p.keys) > 1:
                    self.keys[c] = (code, size)
            elif len(np.unique(code[tr])) >= 2 and size <= 41:
                (self.keys if fixed(code) else self.flags)[c] = (code, size)
        for c in b.nums:
            x = b.value(c)
            known = x[tr][np.isfinite(x[tr])]
            levels = np.unique(known)
            if len(levels) < 2 and np.isfinite(x[tr]).all():
                continue
            if len(levels) <= 8:
                # 没有空值时不留“空”这一格
                self.full[c] = int(np.isfinite(x).all())
                code = self._level(x, levels) - self.full[c]
                (self.keys if fixed(code) else self.flags)[c] = (code, len(levels) + 1 - self.full[c])
                self.nums["\0" + c] = (x, levels)
            elif len(known) >= 50:
                x = self._carry(x)
                x = np.where(np.isfinite(x), x, np.median(known))
                self.nums[c] = (x, None)
                if fixed(np.unique(x, return_inverse=True)[1]):
                    self.still.add(c)
        self._pairs()

    @staticmethod
    def _tight(code):
        """去掉从没出现过的编号。"""
        seen = np.unique(code)
        return np.searchsorted(seen, code), len(seen)

    @staticmethod
    def _level(x, levels):
        at = np.searchsorted(levels, np.nan_to_num(x, nan=levels[0] - 1)).clip(0, len(levels) - 1)
        near = np.where((at > 0) & (np.abs(levels[np.maximum(at - 1, 0)] - x) < np.abs(levels[at] - x)), at - 1, at)
        return np.where(np.isfinite(x), near + 1, 0)

    def _carry(self, x):
        """空的先沿用这个对象上一期的值。"""
        order = np.lexsort((self.t, self.s))
        v, s = x[order], self.s[order]
        at = np.where(np.isfinite(v), np.arange(len(v)), -1)
        at = np.maximum.accumulate(at)
        good = (at >= 0) & (s[np.maximum(at, 0)] == s)
        out = np.full(len(x), np.nan)
        out[order] = np.where(good, v[np.maximum(at, 0)], np.nan)
        return out

    def _pairs(self):
        """事后才知道的实际值，对应事前的哪一列预报。"""
        self.pairs = {}
        if not self.o["pairs"]:
            return
        for a in self.p.late:
            if self.b.vocab["columns"].get(a, 0) is not None or a == self.p.soldout:
                continue
            real, best = self.b.value(a), None
            for c, (x, _) in self.nums.items():
                x = self.b.value(c.lstrip("\0"))
                if c in self.still:
                    continue
                ok = self.train[np.isfinite(x[self.train]) & np.isfinite(real[self.train])]
                if len(ok) < 100 or x[ok].std() < 1e-12 or real[ok].std() < 1e-12:
                    continue
                tie = float(np.corrcoef(x[ok], real[ok])[0, 1])
                off = np.abs(real[ok] - x[ok]).mean() / (np.abs(real[ok] - real[ok].mean()).mean() + 1e-9)
                if tie > 0.5 and off < 0.8 and 0.5 < real[ok].std() / x[ok].std() < 2 and (best is None or tie > best[0]):
                    best = (tie, c)
            if best and best[1] not in self.pairs:
                self.pairs[best[1]] = real
            elif not best and self.o["guess"] and self._outside(a, real):
                told = self._foretell(real)
                if told is not None:
                    self.nums[a], self.pairs[a] = (told, None), real

        if self.o["warm"] and self.step in ("天", "小时", "期"):
            for c, real in list(self.pairs.items()):
                if c in self.nums and self.nums[c][1] is None and c not in self.p.late and WARM.search(c):
                    self.nums[c + AGO], self.pairs[c + AGO] = (self._linger(self.nums[c][0], real), None), self._linger(real, real)

    def _linger(self, told, real):
        """冷热要过一阵才显出影响，所以再看最近一段的平均：做决定以前的用实际值，以后的用预报。"""
        keep = np.exp(-1 / (3.0 if self.day == 1 else self.day / 6))
        cell = self.s, self.t
        now, fact = np.full((self.S, self.T), np.nan), np.full((self.S, self.T), np.nan)
        now[cell], fact[cell] = told, real
        now = np.where(np.isfinite(now), now, fact)
        fact = np.where(np.isfinite(fact), fact, now)

        def run(x):
            out, last = np.zeros((self.S, self.T + 1)), np.nan_to_num(np.nanmedian(x, 1))
            out[:, 0] = last
            for t in range(self.T):
                last = np.where(np.isfinite(x[:, t]), keep * last + (1 - keep) * x[:, t], last)
                out[:, t + 1] = last
            return out
        a, f = run(fact), run(now)
        known = np.clip(self.t - self.b.gap + 1, 0, self.t)
        fade = keep ** (self.t - known + 1)
        return f[self.s, self.t + 1] + fade * (a[self.s, known] - f[self.s, known]) if told is not real else a[self.s, self.t + 1]

    def _outside(self, name, x):
        """这一列是不是外面的情况，例如天气：同一期里每个对象都一样，或者名字就说明了。

        候诊时间、报废数这类由结果带出来的列不算。
        """
        ok = np.isfinite(x)
        if ok[self.train].sum() < 150 or len(np.unique(x[self.train][ok[self.train]])) < 9:
            return False
        if self.S == 1:
            return bool(WEATHER.search(name))
        order = np.flatnonzero(ok)[np.argsort(self.t[ok], kind="stable")]
        same = self.t[order][1:] == self.t[order][:-1]
        return same.sum() > 0.3 * len(order) and (x[order][1:][same] == x[order][:-1][same]).mean() > 0.98

    def _foretell(self, real):
        """没有预报时，用往年同期和最近几天，估一个做决定那一刻能说得出的数。"""
        line = np.full(self.T, np.nan)
        ok = np.isfinite(real)
        line[self.t[ok]] = real[ok]
        known = np.isfinite(line)
        when = np.zeros(self.T)
        when[self.t] = self.b.stamps.dt.day_of_year.to_numpy(float) + self.slot / self.day
        slot = np.zeros(self.T, int)
        slot[self.t] = self.slot
        past = known & (np.arange(self.T) <= self.last)
        x = line[past]
        value, count = np.unique(x, return_counts=True)
        if count.max() > 0.3 * len(x):
            return np.full(self.n, float(x.mean()))  # 降雨一类的列多半是 0，猜不出哪天下，只用平常的机会
        angle = 2 * np.pi * when / 365.25
        waves = np.column_stack([np.ones(self.T), *(f(k * angle) for k in (1, 2) for f in (np.sin, np.cos))])
        turn = np.eye(self.day)[slot][:, 1:] if self.day > 1 else np.zeros((self.T, 0))
        F, spread = np.hstack([waves, turn, turn * waves[:, [1]], turn * waves[:, [2]]]), float(x.var()) + 1e-12
        hold = np.r_[1e-6, 1, 1, 4, 4, np.full(F.shape[1] - 5, 1.0)]
        rest = 0.2
        for _ in range(3):
            coef = np.linalg.solve(F[past].T @ F[past] + np.diag(hold * rest * 8 * self.day), F[past].T @ x)
            rest = float(((x - F[past] @ coef) ** 2).mean()) / spread
        usual = F @ coef
        off, lines = np.where(known, line - usual, np.nan), []
        for tau in (1.0, 12.0):
            keep, total, much, out = np.exp(-1 / (tau * self.day)), 0.0, 1.0, np.zeros(self.T + 1)
            for t in range(self.T):
                out[t] = total / much
                total, much = total * keep, 1.0 + (much - 1.0) * keep
                if known[t]:
                    total, much = total + off[t], much + 1.0
            out[self.T] = total / much
            lines.append(out)
        # 每一行只看做决定那一刻之前的
        at = np.clip(self.t - self.b.gap + 1, 0, self.T)
        Z = np.column_stack([one[at] for one in lines])
        tr = self.train[np.isfinite(real[self.train])]
        lean = np.linalg.solve(Z[tr].T @ Z[tr] + np.eye(2) * 0.01 * len(tr) * spread * rest, Z[tr].T @ (real[tr] - usual[self.t[tr]]))
        return np.clip(usual[self.t] + Z @ lean, x.min(), x.max())

    def _tops(self):
        """有的对象有上限，例如名额、座位数的几成。结果常常正好顶到它，又几乎从不超过。

        顶到上限的那天，真实需求只知道“至少这么多”，学的时候按这个意思算。
        """
        self.top = np.full(self.n, np.inf)
        if self.p.kind != "number":
            return
        for c, (_, levels) in self.nums.items():
            x = self.b.value(c.lstrip("\0"))
            good = np.isfinite(x) & (x > 0)
            for j in range(self.S):
                mine = self.s == j
                rows = self.train[mine[self.train] & good[self.train] & (self.seen[self.train] > 0)]
                if len(rows) < 60:
                    continue
                part = np.round(self.seen[rows] / x[rows], 5)
                value, count = np.unique(part, return_counts=True)
                best = value[count.argmax()]
                varied = best == 1 or len(np.unique(self.seen[rows][part == best])) > 1
                if count.max() >= max(8, 0.02 * len(rows)) and (part > best + 1e-4).mean() < 0.012 and varied:
                    put = mine & good
                    self.top[put] = np.minimum(self.top[put], best * x[put])
        self.cens = self.cens | (np.isfinite(self.seen) & (self.seen >= self.top - 1e-6))

    # ---- 积木 ----
    def _terms(self):
        self.terms, K = [], dict(self.keys)
        rest = (self.dow >= 5).astype(int)
        cat = {}
        if self.day > 1:
            cat["钟点"] = (self.slot, self.day)
        if self.step in ("天", "小时", "期"):
            cat["星期"] = (self.dow, 7)
        else:
            cat["月份"] = (self.b.stamps.dt.month.to_numpy(int) - 1, 12)

        def one(name, *parts, on=None, cap=700):
            """几个类别拼成一组。parts 里每一项是 (编号, 个数) 或 会随天气变的列名。"""
            size = int(np.prod([self._size(q) for q in parts]))
            if size > cap or size < 2:
                return
            uses = [q for q in parts if isinstance(q, str)]

            def make(get, rows):
                code = np.zeros(len(rows), int)
                for q in parts:
                    code = code * self._size(q) + (get(q, rows) if isinstance(q, str) else q[0][rows])
                return code[:, None], np.ones((len(rows), 1)) if on is None else on[rows][:, None]
            self.terms.append(Term(name, size, make, uses))
        for c, v in K.items():
            one("对象:" + c, v)
        for c, v in cat.items():
            one("日历:" + c, v)
        week, off = (self.dow, 7), (rest, 2)
        if self.day > 1:
            slot = cat["钟点"]
            one("钟点×星期", slot, week)
            for c, v in K.items():
                one(f"钟点×{c}", slot, v)
                one(f"钟点×周末×{c}", slot, off, v)
                one(f"星期×{c}", week, v)
        else:
            for a, u in cat.items():
                for c, v in K.items():
                    one(f"{a}×{c}", u, v)
        for c, (_, size) in self.flags.items():
            one("情况:" + c, c)
            for k, v in K.items():
                one(f"{c}×{k}", c, v, cap=500)
            code = self.flags[c][0]
            often = np.bincount(code[self.train], minlength=size)
            if (often > 0).sum() > 3 and often.max() > 0.6 * often.sum() and c not in self.pairs:
                # 少见的几种情况各自记录太少，先学它们共同的影响，再学各自的不同
                rare = ((code != often.argmax()).astype(int), 2)
                one(f"不平常:{c}", rare)
                for k, v in K.items():
                    one(f"{c}（不分哪种）×{k}", rare, v)
                if "星期" in cat:
                    one(f"{c}（不分哪种）×星期", rare, week)
            if size <= 13:
                if self.day > 1:
                    one(f"{c}×钟点", c, slot)
                    for k, v in K.items():
                        one(f"{c}×钟点×{k}", c, slot, v, cap=500)
                if "星期" in cat:
                    one(f"{c}×星期", c, week if size < 7 else off)
        for c, (x, levels) in self.nums.items():
            if levels is None:
                self._curve(c, x, K, slot if self.day > 1 else None, off)
        self._days(one, K)
        if self.o["after"] and self.step not in ("月", "周"):
            self._after(one, K)
        self._year()
        self._hats()
        kept, total = [], 0
        # 积木太多时先去掉最零碎的配合
        for term in sorted(self.terms, key=lambda q: (q.last, q.size > 60, q.name.count("×"), q.size)):
            if total + term.size <= ROOM:
                kept.append(term)
                total += term.size
        self.terms, taken = [q for q in self.terms if q in kept], set()
        for q in self.terms:
            # 表里的列名可能和这里起的名字一样
            while q.name in taken:
                q.name += "′"
            taken.add(q.name)

    def _size(self, q):
        return self.flags[q][1] if isinstance(q, str) else q[1]

    def _curve(self, c, x, K, slot, off):
        if c in self.p.late:
            x = np.where(np.isfinite(self.pairs[c]), self.pairs[c], x)
        w = x[self.train]
        mid, spread = float(np.median(w)), float(np.std(np.clip(w, *np.quantile(w, [0.01, 0.99])))) or 1.0
        z = (w - mid) / spread
        low, high = float(z.min()) - 0.3, float(z.max()) + 0.3
        # 降雨一类的列大多数是同一个数。折点按其余的数来定，否则全挤在 0 上
        value, count = np.unique(z, return_counts=True)
        crowd = value[count.argmax()] if count.max() > 0.3 * len(z) else None
        some = z if crowd is None else z[z != crowd]
        fine, rough = (np.unique(np.quantile(some, q)) for q in ([0.1, 0.3, 0.5, 0.7, 0.9], [0.33, 0.67]))
        if crowd is not None:
            fine, rough = np.unique(np.r_[crowd, fine]), np.unique(np.r_[crowd, rough])

        def shape(get, rows, knots):
            v = np.clip((get(c, rows) - mid) / spread, low, high)
            return np.column_stack([v, *(np.maximum(v - k, 0) for k in knots)])

        def alone(get, rows):
            h = shape(get, rows, fine)
            return np.tile(np.arange(h.shape[1]), (len(rows), 1)), h
        self.terms.append(Term("数字:" + c, 1 + len(fine), alone, [c]))

        def stairs(get, rows):
            v = (get(c, rows) - mid) / spread
            return np.tile(np.arange(len(fine)), (len(rows), 1)), (v[:, None] > fine).astype(float)
        self.terms.append(Term("台阶:" + c, len(fine), stairs, [c]))
        if c in self.still:
            return
        wide = 1 + len(rough)
        for k, (code, size) in {**K, **({"钟点": slot} if slot else {}), "周末": off}.items():
            if size * wide > 200:
                continue

            def both(get, rows, code=code):
                return code[rows][:, None] * wide + np.arange(wide), shape(get, rows, rough)
            self.terms.append(Term(f"{c}×{k}", size * wide, both, [c]))
        if c.endswith(AGO):
            return
        for f, (_, size) in self.flags.items():
            if not self.o["mate"] or size > 7:
                continue
            # 只出现过几期的情况，配一条曲线会学歪
            seen = np.unique(np.column_stack([self.flags[f][0][self.train], self.t[self.train]]), axis=0)[:, 0]
            enough = (np.bincount(seen, minlength=size) >= 40 * self.day).astype(float)
            if enough.sum() < 2:
                continue

            def mixed(get, rows, f=f, enough=enough):
                code = get(f, rows)
                return code[:, None] * wide + np.arange(wide), shape(get, rows, rough) * enough[code][:, None]
            self.terms.append(Term(f"{c}×{f}", size * wide, mixed, [c, f], last=True))
            if slot and size * self.day <= 200:
                def timed(get, rows, f=f, enough=enough):
                    code = get(f, rows)
                    return (code * self.day + slot[0][rows])[:, None], shape(get, rows, rough)[:, :1] * enough[code][:, None]
                self.terms.append(Term(f"{c}×{f}×钟点", size * self.day, timed, [c, f], last=True))

    def _days(self, one, K):
        """节日前后。只有表里真的经历过才放进来。"""
        if self.step not in ("天", "小时", "期"):
            return
        from .board import MOON, SPRING

        s = self.b.stamps.dt
        day = s.normalize().to_numpy("datetime64[D]")

        def near(dates):
            gap = (day[:, None] - np.array(dates, dtype="datetime64[D]")[None, :]).astype(int)
            return gap[np.arange(len(day)), np.abs(gap).argmin(1)]
        g = near(SPRING)
        spring = np.select([(g >= -14) & (g < -7), (g >= -7) & (g < -2), (g >= -2) & (g <= 0), (g > 0) & (g <= 3), (g > 3) & (g <= 7),
                            (g > 7) & (g <= 16)], [1, 2, 3, 4, 5, 6], 0)
        if len(np.unique(spring[self.train])) > 2:
            on = (spring > 0).astype(float)
            one("春节前后", (spring, 7), on=on)
            for k, v in K.items():
                one(f"春节前后×{k}", (spring, 7), v, on=on, cap=250)
        code, count, years = np.zeros(self.n, int), 1, range(int(s.year.min()) - 1, int(s.year.max()) + 2)
        for _, month, first, begin, end in HOLIDAYS:
            g = near([f"{y}-{month:02d}-{first:02d}" for y in years])
            code[(g >= begin) & (g <= end)] = count
            count += 1
        g = near(MOON)
        code[(g >= -1) & (g <= 1) & (code == 0)] = count
        if len(np.unique(code[self.train])) > 1:
            on = (code > 0).astype(float)
            one("节日", (code, count + 1), on=on)
            for k, v in K.items():
                one(f"节日×{k}", (code, count + 1), v, on=on, cap=250)

    def _after(self, one, K):
        """促销、停业之类过去以后几天，结果常常还受影响。"""
        far = 7 if self.day == 1 else 6
        for c, (code, size) in list(self.flags.items()):
            usual = int(np.bincount(code[self.train]).argmax())
            if size > 7 or not 0.004 < (code[self.train] != usual).mean() < 0.4:
                continue
            grid = np.full((self.S, self.T), usual)
            grid[self.s, self.t] = code
            for back in range(1, far + 1):
                when = self.t - back
                was = np.where(when >= 0, grid[self.s, np.maximum(when, 0)], usual)
                on = (was != usual).astype(float)
                one(f"{c}过后第{back}期", (was, size), on=on)
                if back == 1:
                    for k, v in K.items():
                        one(f"{c}过后×{k}", (was, size), v, on=on, cap=200)

    def _year(self):
        """一年里的高低。历史不到一年零三个月时分不清季节和趋势，不放。"""
        if not self.o["year"] or (self.last - int(self.t[self.train].min())) * self.b.vocab["seconds"] < 455 * 86400 or self.step == "月":
            return
        angle = 2 * np.pi * self.b.stamps.dt.day_of_year.to_numpy(float) / 365.25
        waves = np.column_stack([f(k * angle) for k in (1, 2, 3) for f in (np.sin, np.cos)])
        self.terms.append(Term("一年里的高低", 6, lambda get, rows: (np.tile(np.arange(6), (len(rows), 1)), waves[rows])))

    def _hats(self):
        """学规律时，水平用一条折线代替，免得把水平的变化算到促销、天气头上。"""
        long = {"月": (4, 8), "周": (4, 8)}.get(self.step, (14 * self.day, 28 * self.day))
        for name, code, many, gap in (("水平:整体", np.zeros(self.n, int), 1, long[0]), ("水平:各个对象", self.s, self.S, long[1])):
            if name == "水平:整体" and self.S == 1:
                continue
            count = int(np.ceil(self.T / gap)) + 1
            while count * many > 500 and count > 3:
                gap *= 1.5
                count = int(np.ceil(self.T / gap)) + 1
            if count * many > ROOM // 2:
                continue

            def make(get, rows, code=code, gap=gap, count=count):
                place = np.minimum(self.t[rows], self.last) / gap
                left = np.floor(place).astype(int)
                right = np.minimum(left + 1, count - 1)
                return np.column_stack([code[rows] * count + left, code[rows] * count + right]), np.column_stack([1 - place + left, place - left])
            self.terms.append(Term(name, count * many, make))

    def _get(self, use=None):
        def get(c, rows):
            if use and c in use:
                return use[c][rows]
            return self.flags[c][0][rows] if c in self.flags else self.nums[c][0][rows]
        return get

    def _dense(self, terms, get, rows):
        out, begin, at = np.zeros((len(rows), sum(q.size for q in terms)), np.float32), 0, np.arange(len(rows))
        for q in terms:
            code, value = q.make(get, rows)
            for j in range(code.shape[1]):
                np.add.at(out, (at, begin + code[:, j]), value[:, j]) if j and q.name.startswith("水平") else out.__setitem__((at, begin + code[:, j]), value[:, j])
            begin += q.size
        return out

    def _sum(self, terms, get, rows):
        out = np.zeros(len(rows))
        for q in terms:
            code, value = q.make(get, rows)
            out += (self.beta[q.name][code] * value).sum(1)
        return out

    def _real(self):
        """学规律时用实际天气。没有实际值的行仍用预报。"""
        use = {}
        for c, real in self.pairs.items():
            name = c.lstrip("\0")
            if c in self.nums and self.nums[c][1] is None:
                use[c] = np.where(np.isfinite(real), real, self.nums[c][0])
            else:
                use[name] = np.where(np.isfinite(real), self._level(real, self.nums[c][1]) - self.full[name], self.flags[name][0]) if name in self.flags else None
        return {c: v for c, v in use.items() if v is not None}

    # ---- 学规律 ----
    @staticmethod
    def _least(a):
        """只知道“至少这么多”时，这条记录相当于一条怎样的普通记录。

        a 是这个数比估计高出几个标准差。返回 (相当于高出几个标准差, 有几成分量)。
        估计已经远高于它时，这条记录几乎不说明什么，分量接近 0。
        """
        a = np.clip(a, -8, 8)
        more = np.exp(-0.5 * a * a - 0.9189385 - log_ndtr(-a))
        left = np.maximum(more - a, 1e-9)
        return 1 / left, np.clip(more * left, 1e-9, 1.0), more

    def _mean(self, eta, rows):
        """由规律算出平均结果，以及规律每变动一点，结果变动多少。

        影响可以按倍数叠加，也可以按差额叠加。按差额时，以每个对象自己的平时大小为单位。
        """
        if self.own is None:
            mu = np.exp(np.clip(eta, -6, 14))
            return mu, mu
        own = self.own[self.s[rows]]
        return own * np.maximum(eta, 0.02), np.broadcast_to(own, np.shape(eta))

    def _fit(self):
        tr, y = self.train, self.seen
        self.own = None
        if self.o["add"]:
            sizes = np.array([y[tr[self.s[tr] == j]].mean() if (self.s[tr] == j).any() else np.nan for j in range(self.S)])
            self.own = np.maximum(np.where(np.isfinite(sizes), sizes, np.nanmean(sizes)), 1e-3)
        self._closed()
        zero = float((y[tr] == 0).mean())
        ok = tr[~self.shut[tr]]
        if zero < 0.02:
            ok = ok[y[ok] > 0]
        if len(ok) < 100:
            raise ValueError("可用的记录太少")
        self.actual = self._get(self._real())
        X = self._dense(self.terms, self.actual, ok)
        alive = np.abs(X).sum(0) > 0
        label = np.repeat(np.arange(len(self.terms)), [q.size for q in self.terms])
        X, label = X[:, alive].astype(float), label[alive]
        y, cens = self.seen[ok], self.cens[ok]
        first = X.mean(0)
        X -= first
        many = (y > 0).mean() > 0.9
        mu = np.maximum(y, 0.5) if many else np.full(len(y), y.mean() + 0.1)
        if self.own is not None:
            mu = np.maximum(mu, 0.02 * self.own[self.s[ok]])
        eta, noise, trust, good = np.log(mu), (1.0, 0.03), None, np.ones(len(y), bool)
        weigh = np.ones(len(y)) if not self.o["half"] else 0.5 ** ((self.last - self.t[ok]) / self.day / self.o["half"])
        groups, label = np.unique(label, return_inverse=True)
        for turn in range(9 if cens.any() else 6):
            var = noise[0] * mu + noise[1] * mu**2
            sd = np.sqrt(var)
            slope = mu if self.own is None else self.own[self.s[ok]]
            if self.own is not None and turn == 0:
                eta = mu / slope
            w = weigh * good * slope**2 / var
            if turn == 0 and many:
                z = np.log(np.maximum(y, 0.5)) if self.own is None else y / slope
            else:
                step = np.clip((y - mu) / sd, -3.5, 3.5)
                if cens.any():
                    push, part, _ = self._least((y - mu) / sd)
                    step, w = np.where(cens, np.minimum(push, 3.5), step), np.where(cens, w * part, w)
                z = eta + step * sd / slope
            w /= w.mean()
            mean, shift = np.average(z, weights=w), np.average(X, axis=0, weights=w)
            side, left = X - shift, z - mean
            heavy = side * w[:, None]
            size = np.bincount(label, minlength=len(groups))
            got = _solve(heavy.T @ side, heavy.T @ left, float((w * left**2).sum()), len(y), list(size), 25 if turn in (0, 2, 4, 7) else 6, alpha=trust)
            coef, trust, used = got[0], got[1], got[5]
            if turn in (0, 2) and (used < 0.05).any():
                # 完全没用的组去掉，后面更快
                stay = used >= 0.05
                keep = stay[label]
                fit = side @ coef
                X, first, shift, coef = X[:, keep], first[keep], shift[keep], coef[keep]
                groups, trust = groups[stay], trust[stay]
                label = np.unique(label[keep], return_inverse=True)[1]
                alive[np.flatnonzero(alive)[~keep]] = False
            else:
                fit = side @ coef
            eta = np.clip(mean + fit, -6, 14)
            mu, _ = self._mean(eta, ok)
            var = noise[0] * mu + noise[1] * mu**2 + 1e-9
            r2 = np.minimum((y - mu) ** 2, 12 * var)
            if cens.any():
                # 断货那天的波动也要算进来，只看没断货的日子会把波动估小
                c = np.clip((y - mu) / np.sqrt(var), -8, 8)
                r2 = np.where(cens, var * np.clip(1 + c * self._least(c)[2], 0, 12), r2)
            a, _ = nnls(np.column_stack([mu, mu**2])[good] / var[good, None], r2[good] / var[good])
            loose = len(y) / max(len(y) - used.sum(), 0.5 * len(y))
            noise = max(a[0] * loose, 0.02), max(a[1] * loose, 1e-5)
            # 离谱得像打错的行不拿来学
            times = np.log(np.maximum(y, 0.3) / mu)
            spread = 1.4826 * np.median(np.abs(times[good]))
            typo = (np.abs(np.abs(times) - np.log(10)) < 0.8) & (np.abs(times) > 5 * spread) & (np.maximum(y, mu) >= 15)
            good = ~typo & ~((times < -1.5) & (np.abs(times) > 8 * spread) & (mu > 15))
        self.noise, self.base = noise, float(mean - (first + shift) @ coef)
        full = np.zeros(len(alive))
        full[alive] = coef
        self.beta, begin = {}, 0
        for q in self.terms:
            self.beta[q.name] = full[begin:begin + q.size]
            begin += q.size
        self.used = {self.terms[g].name: float(u) for g, u in zip(groups, used if len(used) == len(groups) else used[used >= 0.05])}
        self.terms = [q for q in self.terms if self.beta[q.name].any()]
        self.level = [q for q in self.terms if q.name.startswith("水平")]
        self.steady = [q for q in self.terms if not q.name.startswith("水平")]

    def _closed(self):
        """有的情况下结果几乎总是 0，例如周一闭馆。这些行直接答 0，不拿来学。"""
        self.shut, tr, y = np.zeros(self.n, bool), self.train, self.seen
        if (y[tr] == 0).mean() >= 0.5 or not (y[tr] == 0).any():
            return
        codes = [v[0] for v in self.flags.values()] + [self.s * 7 + self.dow] + [
            (x == 0).astype(int) for x, levels in self.nums.values() if levels is None]
        for code in codes:
            # 前面的线索已经说明为什么是 0 的行不再算：有“是否营业”这一列时，不能再推出“逢周一必停”
            left = tr[~self.shut[tr]]
            n = np.bincount(code[left], minlength=int(code.max()) + 1)
            none = np.bincount(code[left], y[left] == 0, len(n))
            self.shut |= ((n >= 8) & (none >= 0.9 * n))[code]

    # ---- 水平 ----
    def _residuals(self):
        """每个已知结果比“只看规律”高多少，以及这个差有多大把握。"""
        rows, y = np.flatnonzero(np.isfinite(self.seen)), self.seen
        self.flat = np.full(self.n, np.nan)
        flat = self.base + self._sum(self.steady, self.actual, rows)
        high = self._sum(self.level, self.actual, rows)
        mu, slope = self._mean(flat + high, rows)
        sd = np.sqrt(self.noise[0] * mu + self.noise[1] * mu**2)
        off = np.where(mu > 30, np.log(np.maximum(y[rows], 0.3) / mu), (y[rows] - mu) / mu) if self.own is None else (y[rows] - mu) / slope
        cens = self.cens[rows]
        wild = self.shut[rows] | ((np.abs(off) > np.maximum(6 * sd / slope, 1.2)) & (mu > 30) & ~cens)
        self.R, self.V, self.C = np.full((self.T, self.S), np.nan), np.full((self.T, self.S), np.nan), np.zeros((self.T, self.S), bool)
        at = self.t[rows[~wild]], self.s[rows[~wild]]
        self.R[at], self.V[at], self.C[at] = (off + high)[~wild], ((sd / slope) ** 2)[~wild], cens[~wild]
        self.some_hidden = bool(cens.any())
        self.set = float(cens.mean()) > 0.08  # 断货多时，波动大小以学规律那一步为准

    def _learn_level(self):
        """水平移动得多快、多大，由过去的结果决定。"""
        begin = max(0, self.last + 1 - (500 if self.day == 1 else 100 * self.day))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.mean = np.nan_to_num(np.nanmean(self.R[begin:self.last + 1], 0))
        if self.S > MANY:
            self._learn_wide(begin)
            return
        slow, fast = {"月": (18.0, 3.0), "周": (30.0, 3.0)}.get(self.step, (90.0, 5.0) if self.day == 1 else (30.0, 0.25))
        self.parts, start, room = [], [], []

        def add(name, code, size, sd, tau):
            self.parts.append((name, code, size))
            start.extend([np.log(sd), np.log(tau)])
            room.extend([1.0, 0.7])
        whole = np.zeros(self.S, int)
        if self.S > 1:
            add("整体慢", whole, 1, 0.08, slow)
            add("整体快", whole, 1, 0.04, fast)
            for c, (code, size) in self.keys.items():
                of = np.zeros(self.S, int)
                of[self.s] = code
                of = np.unique(of, return_inverse=True)[1]
                if c != "对象" and 1 < of.max() + 1 < self.S:
                    add("一类:" + c, of, int(of.max()) + 1, 0.08, slow)
        add("各慢", np.arange(self.S), self.S, 0.08, slow)
        add("各快", np.arange(self.S), self.S, 0.04, fast)
        self.phase = bool(self.o["phase"]) and self.day > 1 and self.S * self.day <= 400
        if self.phase:
            # 只有一个对象时，再按最影响钟点规律的那种日子（上班日、休息日）分开记
            self.kind, self.kinds = np.zeros(self.T, int), 0
            if self.S == 1:
                known = [(self.used.get(f"{c}×钟点", 0), c) for c, (_, size) in self.flags.items() if size <= 5]
                code, size = (self.flags[max(known)[1]] if known and max(known)[0] > 5 else ((self.dow >= 5).astype(int), 2))
                self.kind[self.t], self.kinds = code, size
            add("各钟点", None, 0, 0.04, 25.0)
        start, room = np.array([*start, np.log(0.03), 0.0]), np.array([*room, 1.0, 0.3])
        # 参数对所有对象共用，对象多时抽几个来定就够了
        few = 4 if self.phase else 14
        some = np.arange(self.S) if self.S <= few else np.unique(np.linspace(0, self.S - 1, few).astype(int))

        def lost(v):
            return -self._filter(v, begin, self.last + 1, some) + 0.5 * float((((v - start) / room) ** 2).sum())
        got = minimize(lost, start, method="L-BFGS-B", bounds=[(a - 5 * r, a + 5 * r) for a, r in zip(start, room)], options={"maxiter": 15, "eps": 1e-3, "ftol": 1e-5})
        self.pace = got.x if got.fun < lost(start) else start

    # 对象很多时：先从大家的平均里估出整体水平，再让每个对象各自估自己的水平，不互相牵连
    def _learn_wide(self, begin):
        slow, fast = {"月": (18.0, 3.0), "周": (30.0, 3.0)}.get(self.step, (90.0, 5.0) if self.day == 1 else (30.0, 0.25))
        start, room = np.log([0.08, slow, 0.04, fast, 0.03]), np.array([1.0, 0.7, 1.0, 0.7, 1.0])
        self.wide, self.phase = {}, False
        trust = np.where(np.isfinite(self.R), 1 / np.maximum(self.V, 1e-6), 0.0)
        off = np.nan_to_num(self.R - self.mean)
        total = trust.sum(1)
        mean = np.where(total > 0, (trust * off).sum(1) / np.maximum(total, 1e-12), np.nan)[:, None]
        for name, R, V in (("整体", mean, (1 / np.maximum(total, 1e-12))[:, None]), ("各个", None, self.V)):
            if R is None:
                R = self.R - self.mean - self.wide["整体"][1][1:]
            some = np.arange(R.shape[1]) if R.shape[1] <= 400 else np.unique(np.linspace(0, R.shape[1] - 1, 400).astype(int))

            def lost(v):
                return -self._line(v, R[:, some], V[:, some], begin, self.last + 1)[0] + 0.5 * float((((v - start) / room) ** 2).sum())
            got = minimize(lost, start, method="L-BFGS-B", bounds=[(a - 5 * r, a + 5 * r) for a, r in zip(start, room)], options={"maxiter": 15, "eps": 1e-3, "ftol": 1e-5})
            _, after, before = self._line(got.x, R, V, 0, len(R))
            self.wide[name] = got.x, after, before
        self.pace = np.array([0.0, 0.0])

    def _line(self, v, R, V, begin, end):
        """每一列各自有一条慢线和一条快线。返回似然、每一期看过之后的水平，以及每一期开始前的状态。"""
        keep = np.exp(-1 / (np.exp(v[[1, 3]]) * self.day))
        size = np.exp(2 * v[[0, 2]])
        grow, extra = size * (1 - keep**2), np.exp(2 * v[4])
        x, p = np.zeros((R.shape[1], 2)), np.tile(np.array([size[0], 0.0, size[1]]), (R.shape[1], 1))
        after, before, total = np.zeros((len(R) + 1, R.shape[1])), np.zeros((len(R) + 1, R.shape[1], 5)), 0.0
        fade = np.array([keep[0] ** 2, keep[0] * keep[1], keep[1] ** 2])
        for t in range(begin, end):
            x, p = x * keep, p * fade + np.array([grow[0], 0.0, grow[1]])
            before[t, :, :2], before[t, :, 2:] = x, p
            ok = np.isfinite(R[t])
            g1, g2 = p[:, 0] + p[:, 1], p[:, 1] + p[:, 2]
            need = g1 + g2 + np.where(ok, V[t], 1.0) + extra
            gap = np.where(ok, np.nan_to_num(R[t]) - x.sum(1), 0.0)
            total += float((-0.5 * np.log(need) - 4.5 * np.log1p(gap**2 / need / 8))[ok].sum())
            use = ok / need
            x = x + np.column_stack([g1, g2]) * (gap * use)[:, None]
            p = p - np.column_stack([g1 * g1, g1 * g2, g2 * g2]) * use[:, None]
            after[t + 1] = x.sum(1)
        before[end] = np.concatenate([x * keep, p * fade + np.array([grow[0], 0.0, grow[1]])], 1)
        return total, after, before

    def _now_wide(self, rows):
        known = np.clip(self.t[rows] - self.b.gap[rows] + 1, 0, self.T)
        level, loose = self.mean[self.s[rows]].copy(), np.zeros(len(rows))
        ahead = (self.t[rows] - known)[:, None]
        for name, (v, _, before) in self.wide.items():
            at = before[known, 0 if name == "整体" else self.s[rows]]
            keep, size = np.exp(-1 / (np.exp(v[[1, 3]]) * self.day)), np.exp(2 * v[[0, 2]])
            far = keep[None] ** ahead
            level += (at[:, :2] * far).sum(1)
            loose += at[:, 2] * far[:, 0] ** 2 + 2 * at[:, 3] * far[:, 0] * far[:, 1] + at[:, 4] * far[:, 1] ** 2 + (size * (1 - far**2)).sum(1) + np.exp(2 * v[4])
        return level, loose

    def _states(self, v, some):
        """每条线的衰减、波动、起始把握，以及它影响哪些对象。"""
        keep, noise, begin, touch = [], [], [], []
        for j, (_, code, size) in enumerate(self.parts):
            sd, tau = np.exp(v[2 * j]), np.exp(v[2 * j + 1]) * self.day
            if code is None:
                size = len(some) * self.day * (1 + self.kinds)
            else:
                code = np.unique(code[some], return_inverse=True)[1]
                size = int(code.max()) + 1
                line = np.zeros((len(some), size))
                line[np.arange(len(some)), code] = 1
                touch.append(line)
            rho = np.exp(-1 / tau)
            keep.append(np.full(size, rho))
            begin.append(np.full(size, sd**2))
            noise.append(np.full(size, sd**2 * (1 - rho**2)))
        return np.concatenate(keep), np.concatenate(noise), np.concatenate(begin), np.hstack(touch)

    def _slow(self, some):
        """各个对象（或各个钟点）自己那条线在状态里的起点。"""
        begin = 0
        for name, code, _ in self.parts:
            if name == ("各钟点" if self.phase else "各慢"):
                return begin
            begin += int(np.unique(code[some]).size)
        return begin

    def _touch(self, base, some):
        if not self.phase:
            return lambda t: base
        first = int(self.slot[np.argmin(self.t)]) - int(self.t.min())
        out, many = {}, max(1, self.kinds)
        for h in range(self.day):
            for k in range(many):
                side = np.zeros((len(some), len(some) * self.day * (1 + self.kinds)))
                side[np.arange(len(some)), np.arange(len(some)) * self.day + h] = 1
                if self.kinds:
                    side[0, self.day * (1 + k) + h] = 1
                out[h, k] = np.hstack([base, side])
        return lambda t: out[(t + first) % self.day, self.kind[min(t, self.T - 1)] if self.kinds else 0]

    def _filter(self, v, begin, end, some, want=None):
        """逐期更新水平。want 给出需要留下状态的那些期，返回看过之前全部结果时的状态。"""
        keep, noise, start, base = self._states(v, some)
        touch = self._touch(base, some)
        shock, scale = np.exp(2 * v[-2]) if len(some) > 1 else 0.0, np.exp(v[-1])
        R, V, C0, mean = self.R[:, some], self.V[:, some], self.C[:, some], self.mean[some]
        scale = 1.0 if self.set else scale
        x, P, total, saved = np.zeros(len(keep)), np.diag(start), 0.0, {}
        fade, spot = keep[:, None] * keep[None], np.diag_indices(len(keep))
        many = len(some) * (self.day if self.phase else 1)
        lean, slow, first = np.zeros(many), self._slow(some), int(self.slot[np.argmin(self.t)]) - int(self.t.min())
        for t in range(begin, end):
            x = keep * x
            P = P * fade
            P[spot] += noise
            if want is not None and t in want:
                saved[t] = x, P
            ok = np.flatnonzero(np.isfinite(R[t])) if t < len(R) else ()
            if not len(ok):
                continue
            z = touch(t)[ok]
            gap, side, var = R[t, ok] - mean[ok] - z @ x, P @ z.T, V[t, ok] * scale
            C = z @ side + shock
            if self.some_hidden and C0[t, ok].any():
                loose = np.sqrt(var + np.diag(C))
                push, part, _ = self._least(gap / loose)
                hid = C0[t, ok]
                gap, var = np.where(hid, push * loose, gap), np.where(hid, loose**2 / part - np.diag(C), var)
            C[np.arange(len(ok)), np.arange(len(ok))] += var
            try:
                low = np.linalg.cholesky(C)
            except np.linalg.LinAlgError:
                return -1e12
            if self.o["jump"] and not self.set:
                # 连着好几期都朝同一边估错，说明水平跳了一截。放宽这条线的把握，让它马上跟过去
                wide = np.sqrt(np.diag(C))
                at = ok * self.day + (t + first) % self.day if self.phase else ok
                lean[at] = LEAN * lean[at] + (1 - LEAN) * np.where(C0[t, ok], 0.0, np.clip(gap / wide, -3, 3))
                hit = np.flatnonzero(np.abs(lean[at]) > self.o["jump"] * np.sqrt((1 - LEAN) / (1 + LEAN)))
                if len(hit):
                    where = slow + at[hit]
                    P = P.copy()
                    P[where, where] += (1.5 * lean[at[hit]] * wide[hit]) ** 2
                    lean[at[hit]] *= 0.3
                    side = P @ z.T
                    C = z @ side + shock
                    C[np.arange(len(ok)), np.arange(len(ok))] += var
                    low = np.linalg.cholesky(C)
            u, move = np.linalg.solve(low, gap), np.linalg.solve(low, side.T)
            x, P = x + move.T @ u, P - move.T @ move
            # 偶尔离谱的一期按 t 分布算，不让它左右参数
            total += -np.log(np.diag(low)).sum() - 0.5 * (8 + len(ok)) * np.log1p(float(u @ u) / 8)
        return total if want is None else (saved, keep, noise, touch)

    def _now(self, rows):
        """每一行在做决定那一刻的水平，以及这个估计有多不准。"""
        if self.S > MANY:
            return self._now_wide(rows)
        every, v = np.arange(self.S), self.pace
        known = self.t[rows] - self.b.gap[rows] + 1  # 从这一期起还不知道
        begin = max(0, min(self.last, int(known.min())) - (500 if self.day == 1 else 60 * self.day))
        saved, keep, noise, touch = self._filter(v, begin, int(known.max()) + 1, every, set(known.tolist()))
        level, loose, grow = np.zeros(len(rows)), np.zeros(len(rows)), np.maximum(1 - keep**2, 1e-12)
        shock = np.exp(2 * v[-2]) if self.S > 1 else 0.0
        for i, (row, o) in enumerate(zip(rows, known)):
            x, P = saved[max(o, begin)]
            ahead = keep ** (self.t[row] - o)
            z = touch(self.t[row])[self.s[row]]
            f = z * ahead
            level[i] = self.mean[self.s[row]] + f @ x
            loose[i] = f @ P @ f + (z**2 * noise * (1 - ahead**2) / grow).sum() + shock
        return level, loose

    # ---- 作答 ----
    def _guess(self, turn, rows):
        """按预报和它平常的误差，抽一种可能的实际天气。"""
        use = {}
        for c, real in self.pairs.items():
            name = c.lstrip("\0")
            told = self.nums[c][0] if c in self.p.late or c.endswith(AGO) else self.b.value(name)
            ok = self.train[np.isfinite(told[self.train]) & np.isfinite(real[self.train])]
            order = ok[np.argsort(told[ok], kind="stable")]
            before, after = told[order], real[order]
            width = min(max(30, int(0.04 * len(order))), len(order))
            now = np.where(np.isfinite(told[rows]), told[rows], np.median(before))
            at = np.clip(np.searchsorted(before, now) - width // 2, 0, len(order) - width) + (self.t[rows] * 7919 + turn * 104729) % 1000003 % width
            if (after == 0).mean() > 0.3:
                value = np.where(before[at] > 0, after[at] * now / np.maximum(before[at], 1e-9), after[at])
            else:
                value = after[at] + now - before[at]
            full = np.zeros(self.n, float if self.nums[c][1] is None else int)
            full[rows] = value if self.nums[c][1] is None else self._level(value, self.nums[c][1]) - self.full[name]
            use[name] = full
        return use

    def predict(self, rows):
        rows = np.asarray(rows)
        level, loose = self._now(rows)
        paired = {c.lstrip("\0") for c in self.pairs}
        moving = [q for q in self.steady if q.uses & paired]
        calm = self.base + self._sum([q for q in self.steady if q not in moving], self._get(), rows)
        if moving:
            eta = np.stack([calm + self._sum(moving, self._get(self._guess(k, rows)), rows) for k in range(DRAWS)])
        else:
            eta = calm[None]
        mu, slope = self._mean(eta + level, rows)
        var = (self.noise[0] * mu + self.noise[1] * mu**2) * (1.0 if self.set else np.exp(self.pace[-1])) + slope**2 * loose
        out = self._cut(mu, var, self.quantile)
        return np.where(self.shut[rows], 0.0, np.minimum(out, self.top[rows]))

    def weights(self, rows):
        """每条线索让估计上下变动多少，用来说明哪些线索最重要。"""
        out = {"最近的水平": float(np.std(self._now(rows)[0]))}
        for q in self.steady:
            size = float(np.std(self._sum([q], self._get(), rows)))
            names = [n for n in q.name.replace("′", "").split(":")[-1].split("×") if n not in ("周末",)] or [q.name]
            for n in names:
                n = n.split("过后")[0].split("（")[0]
                out[n] = out.get(n, 0.0) + size / len(names)
        return out

    @staticmethod
    def _cut(mu, var, q):
        """从可能的范围里取一个位置。数大用对数正态，数小用负二项。"""
        if np.median(mu) > 30:
            s, low, high = np.sqrt(np.log1p(var / mu**2)), np.log(mu.min(0)) - 3, np.log(mu.max(0)) + 3
            for _ in range(40):
                mid = (low + high) / 2
                under = ndtr((mid[None] - np.log(mu)) / s).mean(0) < q
                low, high = np.where(under, mid, low), np.where(under, high, mid)
            return np.exp((low + high) / 2)
        out, grid = np.zeros(mu.shape[1]), np.arange(0, int(mu.max() * 4 + 30))
        size = mu**2 / np.maximum(var - mu, 0.02 * mu)
        for j in range(mu.shape[1]):
            if var[:, j].mean() > 1.05 * mu[:, j].mean():
                p = nbinom.cdf(grid[None], size[:, j, None], size[:, j, None] / (size[:, j, None] + mu[:, j, None])).mean(0)
            else:
                p = ndtr((grid[None] + 0.5 - mu[:, j, None]) / np.sqrt(np.maximum(var[:, j, None] - 1 / 12, 0.02))).mean(0)
            out[j] = grid[min(int(np.searchsorted(p, q)), len(grid) - 1)]
        return out
