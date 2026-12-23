"""在固定程序库中识别可获批且能改善留出预测的机会。接口只接收第四代状态。"""

from math import comb

import numpy as np

from .transfer_programs import compose, gain
from .transfer_value import logistic, sigmoid, upper
from .version_store import require


def rank_probability(eligible, score, subset):
    """从给定集合中等概率取十二项，返回按 A 窗排序的第一项可过双窗的概率。
    实际生成器有历史偏置，此无偏抽样值只作统计特征。并列用稳定顺序。
    """
    n = subset.sum(1)
    require(np.isin(n, [24, 32, 56]).all(), "候选集合异常")
    idx = np.argsort(np.where(subset, -score, np.inf), axis=1, kind="stable")
    ok = np.take_along_axis(eligible & subset, idx, axis=1)
    mass = np.zeros((len(n), 56))
    for count in (24, 32, 56):
        mass[n == count, :count] = [comb(count - 1 - i, 11) / comb(count, 12) for i in range(count)]
    return (ok * mass).sum(1), np.where(ok.any(1), ok.argmax(1), n)


def inspect_pool(p, y, w, first, memory, scale):
    """分母为十二期绝对误差。最小步先排除不可能通过的供体，再计算有竞争力的档位。
    未评价档位使用凸性给出的改善上界，排序相关值为保守的近似信号。
    """
    require(
        p.ndim == 3
        and p.shape[1:] == (14, 24)
        and y.shape == (len(p), 24)
        and w.shape == memory.shape == first.shape == (len(p), 14)
        and len(p) > 0,
        "需要固定的十四项、两段十二期",
    )
    require(
        scale.shape == (len(p),)
        and (scale > 0).all()
        and (w >= 0).all()
        and np.allclose(w.sum(1), 1)
        and all(np.isfinite(k).all() for k in (p, y, w, first, memory, scale)),
        "权重、尺度或输入无效",
    )
    n = len(y)
    q = compose(w, p)
    cur = abs(q - y).reshape(n, 2, 12).mean(-1)
    step = abs(0.75 * q[:, None] + 0.25 * p - y[:, None]).reshape(n, 14, 2, 12).mean(-1)
    small = gain(cur[:, None], step)
    threshold = 0.01 - 1e-8
    maybe = (4 * small >= threshold).all(-1)
    coarse = ~maybe.any(1)
    cost = np.full(n, 28, dtype=int)
    # 先按凸性上界排除双窗门槛。未计算的 A 窗候选保留理论上界。
    a = small[:, :, 0, None] * np.arange(1, 5)
    b = np.full_like(a, -np.inf)
    b[:, :, 0] = small[:, :, 1]
    extra = np.zeros(n, dtype=int)
    for j in range(1, 4):
        u, d = np.where(maybe)
        if not len(u):
            break
        alpha = (j + 1) / 4
        test = abs((1 - alpha) * q[u] + alpha * p[u, d] - y[u]).reshape(len(u), 2, 12).mean(-1)
        value = gain(cur[u], test)
        a[u, d, j] = value[:, 0]
        b[u, d, j] = value[:, 1]
        maybe[u, d] = (value / alpha >= threshold).all(1)
        extra += np.bincount(u, minlength=n)
    ok = ((a >= threshold) & (b >= threshold)).reshape(n, 56)
    proof = ~ok.any(1)
    cost += 2 * extra
    flat = a.reshape(n, 56)
    opp = np.repeat(((first.argmax(1) < 8)[:, None] != (np.arange(14) < 8)[None]), 4, axis=1)
    common = np.ones_like(ok)
    prior, r_all = rank_probability(ok, flat, common)
    shift, r_shift = rank_probability(ok, flat, opp)
    prior_home, r_home = rank_probability(ok, flat, ~opp)
    best = np.where(ok, flat, -1).argmax(1)
    owner = best // 4
    ix = np.arange(n)
    stable = np.minimum(a, b).reshape(n, 56)
    strongest = stable.max(1)

    def within(t):
        hit = ok & t
        return np.column_stack(
            [
                np.log1p(100 * np.max(np.where(hit, flat, 0), 1)),
                np.log1p(100 * np.max(np.where(hit, stable, 0), 1)),
                np.log1p(hit.sum(1)),
                hit.any(1),
                np.max(np.where(hit, np.repeat(memory, 4, axis=1), -0.3), 1).clip(-0.3, 0.3),
            ]
        )

    base = np.column_stack(
        [
            np.log1p(10 * cur.mean(1) / scale),
            gain(cur[:, 0], cur[:, 1]).clip(-2, 1),
            np.log1p(ok.sum(1)),
            np.log1p(100 * strongest.clip(0)),
            memory[ix, owner].clip(-0.3, 0.3),
            np.log1p(100 * abs(flat.max(1) - flat[ix, best])),
            np.log1p(np.minimum(r_all, 24)),
            prior,
            np.sqrt(prior),
            np.log1p(np.minimum(r_shift, 20)),
            shift,
            np.sqrt(shift),
            np.log1p(np.minimum(r_home, 20)),
            prior_home,
            opp[ix, best],
            w.max(1),
        ]
    )
    x = np.column_stack([base, within(common), within(opp), within(~opp)])
    require(np.isfinite(x).all(), "非有限特征")
    return dict(
        x=x,
        coarse=coarse,
        proof=proof,
        windows=cost,
        possible=ok.sum(1),
        random_prior=prior,
        switch_prior=shift,
        rank=r_all,
        boost_rank=r_shift,
    )


def features(p, y, pre, scale):
    require(
        pre["w"].shape == (len(y), 4, 14) and all(z.shape[1] == 4 for z in pre.values()),
        "只允许第四代以前的轨迹",
    )
    return inspect_pool(p, y, pre["w"][:, -1], pre["first"][:, -1], pre["memory"][:, -1], scale)


def design(x, model):
    require(x.ndim == 2 and np.isfinite(x).all(), "输入特征无效")
    z = np.clip((x - model["mu"]) / model["sd"], -3, 3)
    return np.column_stack([np.ones(len(x)), z])


def train(x, proof, changed, outcomes):
    """替换发生与替换后获益分开拟合。每个决策用两条审计路径，三种子不得充当独立样本。"""
    require(
        np.isfinite(outcomes).all()
        and outcomes.shape == changed.shape == (len(x), 2)
        and not changed[proof].any()
        and np.all(outcomes[~changed] == 0),
        "轨迹与标签冲突",
    )
    target = outcomes >= 0.005
    keep = ~proof
    require(keep.sum() >= 60 and changed.sum(0).min() >= 20, "有效历史不足")
    model = dict(mu=x[keep].mean(0).tolist(), sd=np.maximum(x[keep].std(0), 0.03).tolist())
    h = design(x, model)
    coeff = []
    for j in [0, 1]:
        m = changed[:, j]
        coeff.extend(
            [
                logistic(h[keep], m[keep]),
                logistic(h[m], target[m, j]),
                logistic(h[m], outcomes[m, j] < -0.005),
            ]
        )
    coeff.append(logistic(h[keep], target.any(1)[keep]))
    model["beta"] = np.column_stack(coeff).tolist()
    model["n"] = len(keep)
    return model


def forecast(f, model):
    h = design(f["x"], model)
    score = sigmoid(h @ model["beta"])
    rate = score[:, [0, 3]]
    benefit = rate * score[:, [1, 4]]
    harm = rate * score[:, [2, 5]]
    joint = np.maximum(benefit.max(1), np.minimum(score[:, 6], benefit.sum(1)))
    risk = f["proof"]
    for z in (benefit, harm, rate, joint):
        z[risk] = 0
    return dict(prob=benefit, damage=harm, rate=rate, chance=joint)


def calibration(groups):
    """两个校准族各有足量低风险样本且错停上界均通过才允许模型独立叫停。"""
    require(len(groups) >= 2, "需要两个校准族")
    result = {}
    for name, (prob, closed, actual) in groups.items():
        require(
            prob.ndim == 1
            and prob.shape == closed.shape == actual.shape
            and np.isfinite(prob).all()
            and closed.dtype == np.bool_
            and actual.dtype == np.bool_
            and np.all((prob >= 0) & (prob <= 1)),
            "校准输入无效",
        )
        flag = (prob <= 0.025) & ~closed
        n = int(flag.sum())
        misses = int((flag & actual).sum())
        bound = upper(misses, n)
        result[name] = dict(n=n, misses=misses, upper=bound, passes=bool(n >= 60 and bound <= 0.05))
    return dict(groups=result, learned=all(r["passes"] for r in result.values()))


def decide(f, pred, *, learning=False, paused=False):
    """任何单独统计停研须经独立校准。未授权时只停无法批准的对象。"""
    n = len(f["x"])
    if paused:
        return np.full(n, -1, dtype=int)
    require(
        all(
            np.isfinite(arr).all() and (arr >= 0).all() and (arr <= 1).all()
            for arr in pred.values()
        ),
        "概率无效",
    )
    require(
        pred["prob"].shape == pred["damage"].shape == (n, 2)
        and pred["chance"].shape == f["proof"].shape == (n,)
        and f["proof"].dtype == np.bool_,
        "输入不一致",
    )
    score = pred["prob"] - 0.20 * pred["damage"]
    best = np.where(score[:, 1] - score[:, 0] > 0.005, 2, 1)
    return np.where(f["proof"] | (learning & (pred["chance"] <= 0.025)), 0, best)
