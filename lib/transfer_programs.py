"""固定程序库的凸组合进化。特征与真值可见范围由适配器决定，策略不读终评。"""

import time

import numpy as np


def loss(pred, y):
    return np.mean(abs(pred - y), axis=-1)


def gain(old, new):
    return (old - new) / np.maximum(1e-10, old)


def compose(w, p):
    return np.einsum("nd,ndt->nt", w, p, optimize=False)


def scope(p, mask, methods):
    """K02 只准在声明区间修正。其余位置退回同一冻结组合。"""
    return np.where((methods == 2)[:, None, None] & ~mask, p[:, :1, :], p)


def rank(pool, baseline, y):
    """同池比较原平均排名和 K03 的分块净收益排名。"""
    a = abs(pool - y[:, None, :])
    b = abs(baseline - y)
    plain = a.mean(2)
    change = (a - b[:, None, :]).reshape(len(pool), pool.shape[1], 3, -1).mean(3)
    conservative = plain + 0.35 * np.maximum(0, change.max(2)) + 0.12 * change.std(2)
    return plain, conservative


def certificate(p, y, w, min_gain):
    """最小变异强度 1/4 下取 MAE 弦斜率。对更大强度给出改善上界。
    每个供体在两个门中都必须改善。首个可接受的后代出现前，在位者不变。
    """
    if y.shape[1] != 24:
        raise ValueError("需两段各十二期")
    q = compose(w, p)

    def split(v):
        return abs(v - y[:, None, :]).reshape(len(y), -1, 2, 12).mean(-1)

    cur = split(q[:, None, :])
    small = split(0.75 * q[:, None, :] + 0.25 * p)
    upper = np.maximum(0.0, 4 * gain(cur, small))
    margins = upper.min(2)
    possible = margins >= min_gain - 1e-8
    return ~possible.any(1), margins


def design(n, seed, arm, strategies):
    """每个序列一条谱系。交叉与变异来源由同一张冻结供体表确定。"""
    if arm == "none":
        return np.zeros(n, dtype=int)
    if arm == "random":
        return np.random.default_rng(seed + 333).choice([2, 3], size=n)
    return strategies.copy()


def generate(g, d, seed, arm, values, first, switched, lib, positions):
    # 由已观察的供体后代成绩排序。只使用提名窗口，不能查看批准窗口或终评。
    n = len(values)
    rng = np.random.default_rng(seed + g * 10007)
    priority = (
        rng.random((n, d, 4))
        if positions is None
        else rng.random((int(positions.max()) + 1, d, 4))[positions]
    )
    influence = values
    if arm == "initial":
        influence = first
    if arm == "blind" or g == 1:
        influence = np.zeros_like(values)
    priority += np.clip(influence[:, :, None], -0.30, 0.30) * 1.6
    if switched and g > 4:
        # 换向将一份搜索预算交给另一来源的供体，仍需挑战原冠军。
        other = (np.argmax(first, axis=1) < lib)[:, None] != (np.arange(d) < lib)[None, :]
        priority += 0.85 * other[:, :, None]
    if arm == "library":
        priority[:, lib:] = -10
    if arm == "astra":
        priority[:, :lib] = -10
    chosen = np.argsort(-priority.reshape(n, -1), axis=1, kind="stable")[:, :12]
    return chosen // 4, (chosen % 4 + 1) / 4


def run(
    p, y, methods, seed, arm, lib, *, switch=False, full=False, stop=8, resume=None, positions=None
):
    """仅在 A 窗口选出一项，再在 B 窗口核验。保存权重、双亲、代价和批准记录。"""
    n, d, _ = p.shape
    if y.shape != (n, 24) or p.shape[2] != 24 or not 1 <= stop <= 8:
        raise ValueError("错误的开发视图")
    rows = np.arange(n)
    eye = np.eye(d)
    w = np.zeros((n, d))
    w[:, 0] = 1.0
    first = np.zeros_like(w)
    values = first.copy()
    start = 1
    if resume is not None:
        w = resume["w"][:, -1].copy()
        first = resume["first"][:, -1].copy()
        values = resume["memory"][:, -1].copy()
        start = resume["w"].shape[1] + 1
    logs = []
    clocks = np.zeros(3)
    for g in range(start, stop + 1):
        t = time.process_time()
        if (arm == "restart" and g % 2) or (switch and g == 5):
            values = np.zeros_like(values)
        donors, amount = generate(g, d, seed, arm, values, first, switch, lib, positions)
        old = compose(w, p)
        alpha = amount[:, :, None]
        if full:
            genomes = w[:, None, :] * (1 - alpha) + eye[donors] * alpha
            pool = np.einsum("nwd,ndt->nwt", genomes, p[:, :, :12], optimize=False)
        else:
            pool = old[:, None, :12] * (1 - alpha) + p[rows[:, None], donors, :12] * alpha
        t1 = time.process_time()
        a, b = rank(pool, old[:, :12], y[:, :12])
        olda = loss(old[:, :12], y[:, :12])
        raw = gain(olda[:, None], a)
        objective = np.where((methods == 3)[:, None], b, a)
        scale = np.maximum(1e-9, olda)
        order = np.argsort(np.round(objective / scale[:, None], 9), axis=1, kind="stable")
        j = order[:, 0]
        child = w * (1 - amount[rows, j, None]) + eye[donors[rows, j]] * amount[rows, j, None]
        t2 = time.process_time()
        oldb = loss(old[:, 12:], y[:, 12:])
        newb = loss(compose(child, p[:, :, 12:]), y[:, 12:])
        boost = gain(oldb, newb)
        passed = (raw[rows, j] >= 0.01) & (boost >= 0.01)
        if arm == "old_approval":
            passed = raw[rows, j] >= 0.01
        if arm == "frozen" and g > 1:
            passed[:] = False
        next_w = np.where(passed[:, None], child, w)
        # 供体繁衍分使用所有后代相对在位者的边际改善，不使用冠军批准记录。
        sums = np.zeros_like(w)
        counts = np.zeros_like(w)
        np.add.at(sums, (rows[:, None], donors), raw)
        np.add.at(counts, (rows[:, None], donors), 1.0)
        observed = sums / np.maximum(1.0, counts)
        values = np.where(counts > 0, 0.3 * values + 0.7 * observed, values * 0.85)
        if g == 1:
            first = values.copy()
        clocks += [t1 - t, t2 - t1, time.process_time() - t2]
        logs.append(
            dict(
                parent=w,
                w=next_w,
                donor=donors.astype("i2"),
                alpha=amount,
                order=order.astype("i2"),
                A=np.where(passed, a[rows, j], olda),
                B=np.where(passed, newb, oldb),
                accepted=passed,
                proposed=child,
                margin=raw[rows, j],
                gain=boost,
                best=raw.max(1),
                memory=values,
                first=first,
            )
        )
        w = next_w
    if not logs:
        raise ValueError("没有新一代")
    return {k: np.stack([r[k] for r in logs], axis=1) for k in logs[0]}, clocks


def describe(prefix, p, y, scale):
    """第四代可见状态，禁止查询任何未发生的提名或终评结果。"""
    if prefix["w"].shape[1] != 4:
        raise ValueError("只能在第四代决策")
    a, b = prefix["A"], prefix["B"]
    cert, margins = certificate(p, y, prefix["w"][:, -1], 0.01)
    prev = prefix["accepted"]
    stale = np.where(prev, np.arange(1, 5), 0).max(1)
    x = np.column_stack(
        [
            a[:, -1] / scale,
            b[:, -1] / scale,
            gain(a[:, 0], a[:, -1]),
            gain(b[:, 0], b[:, -1]),
            prev.mean(1),
            (4 - stale) / 4,
            prefix["margin"][:, -1],
            prefix["gain"][:, -1],
            prefix["best"].mean(1),
            prefix["gain"].mean(1),
            prefix["margin"].std(1),
            prefix["w"][:, -1, 0],
            margins.max(1),
            (margins >= 0.01).mean(1),
            np.mean(abs(np.diff(y, axis=1)), 1) / scale,
            abs(gain(a[:, -1], b[:, -1])),
            np.max(prefix["memory"][:, -1], 1),
            prefix["w"][:, -1].max(1),
        ]
    )
    return np.clip(x, -4, 4), cert
