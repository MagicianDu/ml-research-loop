"""从校准期残差发现修正树，跨任务仅传递运算和特征结构。

历史矩阵 h 每列是一个预测样本，按距目标日从近到远排列 28 天。
用基础期各对象均值将序列归一到 100 后再构造历史矩阵。
"""

from datetime import date

import numpy as np

from .version_store import key, require

FEATURES = (
    "昨日",
    "上周同日",
    "昨日对上周",
    "近三日周差",
    "近七日周差",
    "同日偏离",
    "上周对前周",
    "昨日对近周",
    "周内振幅",
    "同日中位数",
    "近周均值",
    "昨天的变化",
    "两周差异",
    "周水平比",
    "同日中位绝对偏差",
    "近三日对前四日",
)

ORIGIN = date(2010, 1, 1)

OPS = ("差", "和", "积", "绝对差", "最大", "相对差")


def expression(x, spec):
    op, a, b = spec
    require(
        0 <= op < len(OPS) and 0 <= a < len(FEATURES) and 0 <= b < len(FEATURES) and a != b,
        "表达式越界",
    )
    u = x[a]
    v = x[b]
    if op == 0:
        return u - v
    if op == 1:
        return u + v
    if op == 2:
        return u * v
    if op == 3:
        return np.abs(u - v)
    if op == 4:
        return np.maximum(u, v)
    return (u - v) / (1 + np.abs(v))


def combine(x, features, weights):
    return (x[features] * weights[None, :]).sum(axis=1)


def split(x, sign, focus, gene):
    # 按错误方向与输入共变程度选择两个量。用多个分位点区分正负误差。
    idx = np.arange(len(FEATURES))
    center = sign * focus
    center -= center.mean()
    scores = combine(x, idx, center) / (np.sqrt((x * x).sum(1)) + 1e-8)
    order = np.argsort(-np.abs(scores), kind="stable")
    i, j, k = gene
    first = int(order[i % 5])
    other = int(order[(i % 5 + 1 + j % 9) % len(order)])
    # 两个方向相反时偏向差，同向偏向和。保留非线性分支。
    op = (i // 5 + j // 4 + k) % len(OPS)
    if op in (0, 1):
        op = int(scores[first] * scores[other] > 0)
    form = [op, first, other]
    v = expression(x, form)
    vals = v[focus > 1]
    if len(vals) < 24:
        vals = v
    cuts = np.unique(
        np.partition(vals, [len(vals) // 4, len(vals) // 2, 3 * len(vals) // 4])[
            [len(vals) // 4, len(vals) // 2, 3 * len(vals) // 4]
        ]
    )
    masks = v[None, :] <= cuts[:, None]
    sizes = masks.sum(1)
    valid = (sizes >= 36) & (sizes <= len(sign) - 36)
    if not valid.any():
        return None
    gain = np.abs((masks * center).sum(1)) / np.sqrt(np.maximum(1, sizes * (len(sign) - sizes)))
    ix = int(np.argmax(np.where(valid, gain, -1)))
    return form, float(cuts[ix]), masks[ix]


def branch(x, res, focus, gene, depth):
    # 每个叶子在校准段估计残差中位数，少量样本向零收缩。
    leaf = float(np.median(res) * len(res) / (len(res) + 40))
    if depth == 0 or len(res) < 100:
        return leaf
    entry = split(x, np.sign(res - leaf), focus, gene)
    if entry is None:
        return leaf
    form, cut, left = entry
    children = []
    for j, take in enumerate([left, ~left]):
        # 两条子树独立生长，保留没有足够证据继续拆分的叶子。
        nxt = [gene[0] + 1 + j, gene[1] + 2 + j, gene[2] + 1]
        d = depth - 1 if (focus[take] > 1).sum() >= 24 else 0
        children.append(branch(x[:, take], res[take], focus[take], nxt, d))
    return [form, cut, *children]


def induce(c, p, failed, gene, shuffle=0):
    res = c["y"] - p
    harm = np.maximum(0, np.abs(c["y"] - failed) - np.abs(res))
    priority = np.abs(res) + harm
    if shuffle:
        priority = np.random.Generator(np.random.PCG64(shuffle)).permutation(priority)
    ix = np.argpartition(priority, -(len(priority) // 4))[-(len(priority) // 4) :]
    focus = np.ones(len(p))
    focus[ix] = 3.0
    tree = branch(c["x"], res, focus, gene, 1 + int((gene[0] + gene[1]) % 3 != 0))
    hard = ix[np.argsort(-priority[ix], kind="stable")[:6]]
    evidence = [
        [
            int(c["t"][j]),
            int(c["q"][j]),
            round(float(res[j]), 6),
            round(float(harm[j]), 6),
        ]
        for j in hard
    ]
    return {
        "tree": tree,
        "cases": evidence,
        "n": len(ix),
        "harmed": int(np.sum(harm[ix] > 0)),
        "id": key([tree, gene[2]]),
    }


def evaluate_tree(tree, x):
    if isinstance(tree, (int, float)):
        return float(tree)
    form, cut, left, right = tree
    return np.where(expression(x, form) <= cut, evaluate_tree(left, x), evaluate_tree(right, x))


def topology(t, depth=0):
    if isinstance(t, (float, int)):
        return None
    require(depth < 2 and len(t) == 4, "非法程序")
    (op, x, y), _, left, right = t
    require(op in range(6) and x != y and x in range(16) and y in range(16), "未知原语")
    return [[op, x, y], topology(left, depth + 1), topology(right, depth + 1)]


def project(rows):
    groups = {}
    for r in rows:
        form = topology(r["coef"]["tree"])
        if form is None:
            continue
        record = groups.setdefault(key(form), {"tree": form, "origins": []})
        record["origins"].append([r["seed"], r["j"]])
    return [{"id": k, **groups[k]} for k in sorted(groups)]


CONTEXTS = (
    "星期与变化方向",
    "对象与周末",
    "同日偏离与周末",
    "近期水平与方向",
    "周内波动与周末",
)
# 置乱保持同一棵树的深度、运算、输入相等关系，切断原来信号语义。
PERM = (8, 12, 5, 6, 10, 11, 0, 14, 4, 15, 9, 2, 3, 1, 7, 13)


def contexts(c):
    g, x = c["g"], c["x"]
    weekend = g[4]
    segment = g[6]
    # 校准期为完整自然年，每两个月一段，保留观测为零的日期。
    dates = np.datetime64("2010-01-01") + c["t"].astype("timedelta64[D]")
    require(len(np.unique(dates.astype("datetime64[Y]"))) == 1, "校准期不能混合年份")
    block = (dates.astype("datetime64[M]").astype(int) % 12) // 2
    groups = [
        g[12],
        2 * c["q"] + weekend,
        2 * np.digitize(x[5], [-0.6, -0.2, 0.2, 0.6]) + weekend,
        np.digitize(x[10], [-0.7, -0.2, 0.2, 0.7]) * 3 + segment,
        g[13],
    ]
    return block, groups


def recurring(residual, context):
    block, groups = context
    require(
        residual.ndim == 1
        and residual.shape == block.shape
        and np.isfinite(residual).all()
        and np.array_equal(np.unique(block), np.arange(6)),
        "需要六个时间块的有限残差",
    )
    require(
        all(
            g.shape == block.shape
            and np.issubdtype(g.dtype, np.integer)
            and g.min() >= 0
            and g.max() <= max(100, len(g))
            for g in groups
        ),
        "分组错误",
    )
    weights = np.ones(len(residual))
    evidence = []
    # 第1至4块确定方向，第5、6块复核。每段都要求样本量，按块等权，单日贡献截尾。
    clipped = np.clip(residual, -15.0, 15.0)
    for family, group in enumerate(groups):
        k = int(group.max()) + 1
        idx = block * k + group
        n = np.bincount(idx, minlength=6 * k).reshape(6, k)
        avg = np.bincount(idx, clipped, minlength=6 * k).reshape(6, k) / np.maximum(n, 1)
        direction = np.sign(avg[:4].mean(0))
        oriented = avg * direction
        support = (n >= 8) & (oriented >= 0.25)
        valid = (support[:4].sum(0) >= 3) & support[4] & support[5]
        strength = np.minimum(3, np.maximum(0, np.median(oriented, 0)))
        for j in np.flatnonzero(valid):
            evidence.append(
                [
                    family,
                    int(j),
                    int(direction[j]),
                    n[:, j].tolist(),
                    np.round(avg[:, j], 5).tolist(),
                ]
            )
        active = valid[group] & (residual * direction[group] > 0)
        weights = np.where(active, np.maximum(weights, 2.0 + strength[group]), weights)
    return weights, evidence


def refit(shape, x, res, focus, permute=False):
    """相同的树形、原语和输入序号。对每个节点只用本地误差拟合阈值和叶值。"""
    if shape is None or len(res) < 72:
        return float(np.median(res) * len(res) / (len(res) + 40)) if len(res) else 0.0
    (op, a, b), left, right = shape
    form = [op, PERM[a], PERM[b]] if permute else [op, a, b]
    v = expression(x, form)
    vals = v[focus > 1]
    if len(vals) < 60:
        vals = v
    js = [int(len(vals) * q) for q in (0.25, 0.5, 0.75)]
    choices = np.partition(vals, js)[js]
    sides = v[None, :] <= choices[:, None]
    sizes = sides.sum(1)
    good = (sizes >= 36) & (sizes <= len(v) - 36)
    if not good.any():
        return float(np.median(res) * len(res) / (len(res) + 40))
    signal = np.sign(res - np.median(res)) * focus
    signal -= signal.mean()
    gain = np.abs((sides * signal).sum(1)) / np.sqrt(np.maximum(1, sizes * (len(v) - sizes)))
    which = int(np.argmax(np.where(good, gain, -np.inf)))
    mask = sides[which]
    return [
        form,
        float(choices[which]),
        refit(left, x[:, mask], res[mask], focus[mask], permute),
        refit(right, x[:, ~mask], res[~mask], focus[~mask], permute),
    ]


def variables(h, t, q):
    # h[0] 为前一日，h[6] 正好是目标前七个自然日。
    dates = np.datetime64(ORIGIN) + t.astype("timedelta64[D]")
    month = dates.astype("datetime64[M]").astype(int) % 12
    dow = (t + ORIGIN.weekday()) % 7
    avg = h[:7].mean(0)
    last = h[7:14].mean(0)
    week = h[6::7]
    med = np.median(week, axis=0)
    dev = h[:7] - h[7:14]
    loc = np.median(dev, axis=0)
    dx = dev[0]
    spread = np.ptp(h[:7], axis=0)
    x = np.array(
        [
            h[0] - 100,
            h[6] - 100,
            dx,
            dev[:3].mean(0),
            avg - last,
            h[6] - med,
            h[6] - h[13],
            h[0] - avg,
            spread,
            med - 100,
            avg - 100,
            h[0] - h[1],
            h[6] - h[20],
            100 * (avg - last) / (last + 10),
            np.median(np.abs(week - med), axis=0),
            h[:3].mean(0) - h[3:7].mean(0),
        ]
    )
    x = np.clip(x / 25, -16, 16)
    season = month // 3
    wk = (dow >= 5).astype(int)
    sign = np.digitize(dx, [-10, 10])
    level = np.digitize(med, [60, 90, 120, 160])
    jump = np.digitize(spread, [20, 50, 100])
    g = np.array(
        [
            q * 0,
            q,
            dow,
            season,
            wk,
            (dow == 0) * 2 + (dow == 5),
            sign,
            level,
            jump,
            q * 7 + dow,
            q * 4 + season,
            q * 3 + sign,
            dow * 3 + sign,
            wk * 4 + jump,
        ],
        dtype=int,
    )
    theta = (month + 0.5) * np.pi / 6
    calendar = np.eye(7)[dow]
    z = np.column_stack(
        (
            np.ones(len(t)),
            x.T,
            calendar,
            np.sin(theta),
            np.cos(theta),
            calendar * x[2, :, None],
            calendar * x[4, :, None],
            np.clip(loc, -80, 80) / 25,
        )
    )
    fixed = [
        h[6],
        med,
        med + 0.6 * loc,
        med * np.clip((avg + 10) / (last + 10), 0.7, 1.4),
    ]
    return x, g, z, fixed


def calibrate(history, days, entity, truth, prediction, gene, *, donor=None, permute=False):
    """在本任务重估阈值及叶值。days 是距 2010-01-01 的天数，entity 为从零开始的对象编号。"""
    y = np.asarray(truth, dtype=float)
    p = np.asarray(prediction, dtype=float)
    h = np.asarray(history, dtype=float)
    t = np.asarray(days)
    q = np.asarray(entity)
    require(
        y.ndim == 1
        and y.size > 0
        and y.shape == p.shape == t.shape == q.shape
        and h.shape == (28, y.size),
        "校准目标与历史未对齐",
    )
    require(
        np.isfinite(h).all()
        and np.isfinite(y).all()
        and np.isfinite(p).all()
        and np.issubdtype(t.dtype, np.integer)
        and np.issubdtype(q.dtype, np.integer)
        and q.min() >= 0
        and q.max() < len(q),
        "校准输入不合规",
    )
    require(
        len(gene) == 3 and all(type(i) is int and i >= 0 for i in gene) and gene[2] in range(1, 5),
        "修正参数应含两个非负索引和一到四的强度",
    )
    x, g, _, _ = variables(h, t, q)
    res = y - p
    focus, patterns = recurring(res, contexts(dict(x=x, g=g, t=t, q=q)))
    if donor is None:
        require(not permute, "置乱需要指定来源")
        tree = branch(x, res, focus, gene, 1 + int((gene[0] + gene[1]) % 3 != 0))
        source = None
    else:
        require(donor["id"] == key(donor["tree"]) and donor["tree"] is not None, "来源结构不一致")
        source = donor["id"]
        tree = refit(donor["tree"], x, res, focus, permute)
    return {
        "tree": tree,
        "id": key([tree, gene[2]]),
        "source": source,
        "patterns": patterns,
        "n": int((focus > 1).sum()),
    }
