"""原库的条件表达式。只接受不可变的显式基元，无任意代码入口。"""

from dataclasses import dataclass

import numpy as np

from .version_store import key, require


@dataclass(frozen=True)
class Recipe:
    """取用编号为 feature * gates + gate 的信号与条件。quarter 为收缩的四分数。"""

    terms: tuple
    quarter: int = 4

    def row(self):
        return {"terms": list(self.terms), "quarter": self.quarter}

    @classmethod
    def read(cls, x):
        return cls(tuple(x["terms"]), x["quarter"])

    def identity(self):
        return key(self.row())


@dataclass(frozen=True)
class Space:
    features: int
    gates: int
    width: int

    def __post_init__(self):
        require(
            all(
                type(v) is int and v >= 2
                for v in (self.features, self.gates, self.width)
            )
            and self.width < self.size,
            "无效的搜索空间",
        )

    @property
    def size(self):
        return self.features * self.gates

    def check(self, p):
        require(
            isinstance(p, Recipe) and type(p.quarter) is int and 1 <= p.quarter <= 4,
            "收缩参数越界",
        )
        require(
            len(p.terms) == self.width
            and all(type(t) is int and 0 <= t < self.size for t in p.terms)
            and tuple(sorted(set(p.terms))) == p.terms,
            "重复、缺失或越界的条件片段",
        )
        return p

    def apply(self, parent, op, arg, donor=None):
        self.check(parent)
        ids = list(parent.terms)
        q = parent.quarter
        require(
            isinstance(arg, tuple) and all(type(i) is int for i in arg),
            "参数必须为整数元组",
        )
        if op == "shrink":
            require(len(arg) == 1 and donor is None, "收缩参数异常")
            q = arg[0]
        elif op in ("replace", "gate"):
            require(
                len(arg) == 2 and 0 <= arg[0] < self.width and donor is None,
                "未指明修改位置",
            )
            i, x = arg
            if op == "gate":
                require(0 <= x < self.gates, "触发范围越界")
                ids[i] = ids[i] // self.gates * self.gates + x
            else:
                ids[i] = x
        elif op == "splice":
            self.check(donor)
            require(
                0 < len(arg) < self.width
                and len(set(arg)) == len(arg)
                and all(i in donor.terms and i not in parent.terms for i in arg),
                "供体片段无效",
            )
            # 保留共同片段，按位置从父本独有片段中移除相同数量。
            removed = [v for v in ids if v not in donor.terms][: len(arg)]
            ids = [v for v in ids if v not in removed] + list(arg)
        else:
            raise ValueError("未知算子")
        child = self.check(Recipe(tuple(sorted(ids)), q))
        return child, {
            "op": op,
            "arg": list(arg),
            "before": parent.row(),
            "after": child.row(),
            "donor": donor.row() if donor else None,
            "removed": sorted(set(parent.terms) - set(ids)),
            "added": sorted(set(ids) - set(parent.terms)),
            "changed": child != parent,
        }

    def rollback(self, current, log):
        src = self.check(Recipe.read(log["before"]))
        other = Recipe.read(log["donor"]) if log["donor"] else None
        got, verified = self.apply(src, log["op"], tuple(log["arg"]), other)
        require(got == current and verified == log, "修改记录与当前程序不符")
        return src

    def match(self, parent, op, arg, donor=None, *, disabled=()):
        if op in disabled:
            return parent, {"error": "该操作已停用"}, "拒绝"
        try:
            child, receipt = self.apply(parent, op, arg, donor)
            return child, receipt, "生成" if child != parent else "未改变"
        except (TypeError, ValueError, IndexError) as exc:
            return parent, {"error": str(exc)}, "拒绝"


def outcome(*, proven, available, ran, changed, delta):
    """delta 按开发损失减少量记录。无法执行时不构造伪零收益。"""
    if not available:
        return "输入缺失"
    if not proven:
        return "无法证明"
    if not ran:
        return "实现故障"
    if not changed:
        return "未触发"
    if delta is None or not np.isfinite(delta):
        return "无法证明"
    return "实测受损" if delta < 0 else "未改善" if delta == 0 else "开发改善"


def shrink(pred, ref, mask, quarter):
    pred, ref, mask = map(np.asarray, (pred, ref, mask))
    require(
        type(quarter) is int
        and 1 <= quarter <= 4
        and mask.dtype == bool
        and pred.shape == ref.shape == mask.shape
        and np.isfinite(pred).all()
        and np.isfinite(ref).all(),
        "缺失、非法或不兼容的收缩输入",
    )
    if quarter == 4:
        return pred.copy()
    return np.where(mask, ref + (pred - ref) * (quarter / 4), pred)


def compile_bank(signal, gates):
    x = np.asarray(signal, dtype=float)
    g = np.asarray(gates)
    require(
        x.ndim == g.ndim == 2
        and len(x) == len(g)
        and g.dtype == bool
        and np.isfinite(x).all(),
        "信号或触发范围非法",
    )
    return (x[:, :, None] * g[:, None, :]).reshape(len(g), -1)


def screen_donors(base, donors, truth, *, window=12, threshold=0.01):
    """仅限同一供体线段上的绝对误差、2 个等长窗与四个固定步长。返回整个合法集合。"""
    require(
        base.shape == truth.shape
        and truth.ndim == 2
        and truth.shape[1] == 2 * window
        and donors.ndim == 3
        and donors.shape[0] == len(base)
        and donors.shape[2] == 2 * window
        and threshold > 0
        and all(np.isfinite(z).all() for z in (base, donors, truth)),
        "剪枝证明条件不符",
    )
    n, d = donors.shape[:2]
    old = np.abs(base - truth).reshape(n, 2, window).mean(-1)
    ok = np.zeros((n, d, 4), bool)
    i, j = np.indices((n, d)).reshape(2, -1)
    checks = 0
    for k in range(4):
        if not len(i):
            break
        a = (k + 1) / 4
        new = (1 - a) * base[i] + a * donors[i, j]
        err = np.abs(new - truth[i]).reshape(-1, 2, window).mean(-1)
        gain = (old[i] - err) / np.maximum(1e-10, old[i])
        ok[i, j, k] = (gain >= threshold).all(1)
        checks += len(i)
        # 绝对误差凸，改善为凹函数且在零点取零，故 gain(a)/a 单调不升。
        keep = (gain / a >= threshold - 1e-8).all(1)
        i, j = i[keep], j[keep]
    return ok, checks
