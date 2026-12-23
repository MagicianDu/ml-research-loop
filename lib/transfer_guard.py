"""已开封后的改进。只用第四代可见的供体、在位程序及两段开发误差。"""

import numpy as np

from .transfer_programs import compose, gain
from .transfer_value import decide_paths


def refine(p, y, pre, *, protocol):
    """对弦界暂不能排除且最小步尚未通过的供体，逐档验证必要条件。
    两段各 12 期，评估一档算一次双窗口额外复核，不进化任何未来一代。
    """
    if (
        p.ndim != 3
        or y.ndim != 2
        or pre.ndim != 3
        or len(y) == 0
        or p.shape[1] == 0
        or len(p) != len(y)
        or pre.shape != (len(y), 4, p.shape[1])
        or np.any(pre < 0)
        or not np.allclose(pre.sum(-1), 1.0)
    ):
        raise ValueError("输入未按对象、期数或供体权重对齐")
    if (
        protocol["mutations"] != [0.25, 0.5, 0.75, 1.0]
        or protocol["approval"] != 0.01
        or protocol["at"] != 4
        or pre.shape[1] != 4
        or y.shape[1] != 24
        or p.shape[2] != 24
    ):
        raise ValueError("供体、门槛或步长协议不匹配")
    if not (np.isfinite(pre).all() and np.isfinite(p).all() and np.isfinite(y).all()):
        raise ValueError("有缺失，不能证明可停")
    q = compose(pre[:, 3], p)
    current = abs(q - y).reshape(len(y), 2, 12).mean(-1)
    threshold = protocol["approval"] - 1e-8
    small = abs(0.75 * q[:, None, :] + 0.25 * p - y[:, None, :]).reshape(len(y), -1, 2, 12).mean(-1)
    improvement = gain(current[:, None], small)
    maybe = (improvement * 4 >= threshold).all(-1)
    certified = ~maybe.any(1)
    can_move = (improvement >= threshold).all(-1).any(1)
    work = np.zeros(len(q), int)
    for a in protocol["mutations"][1:]:
        i, j = np.where(maybe & ~can_move[:, None])
        if not len(i):
            break
        work += np.bincount(i, minlength=len(q))
        errors = abs((1 - a) * q[i] + a * p[i, j] - y[i]).reshape(len(i), 2, 12).mean(-1)
        change = gain(current[i], errors)
        # 若该档仍不足以在最大步越过门槛，凸性可以排除所有更大步长。
        maybe[i, j] = (change / a >= threshold).all(1)
        can_move[i[(change >= threshold).all(1)]] = True
    return certified, ~can_move, work


def batched(x, cert, model, *, paused=False):
    """批量计算与逐对象等价的动作。旧模型没有获得独立的统计停研授权。"""
    from .transfer_value import predict

    if (
        x.ndim != 2
        or x.shape[1] != 18
        or cert.shape != (len(x),)
        or cert.dtype != np.bool_
        or not np.isfinite(x).all()
    ):
        raise ValueError("无效动作输入")
    if model["allow_learned_stop"]:
        raise ValueError("需重新验证准入策略")
    v, p = predict(x, model)
    value = v - 0.025 * p[:, 1:3]
    switch = (value[:, 1] - value[:, 0] + 0.02 * (p[:, 3] - p[:, 4])) > 0.001
    labels = np.where(cert, 0, np.where(switch, 2, 1))
    # 复用同一优先级和相同名额的规则。每种动作至少调用一次原决策核。
    unique, ix = np.unique(labels, return_index=True)
    selected = decide_paths(x[ix], cert[ix], model, paused=paused)["choice"]
    if paused:
        if not np.all(selected == -1):
            raise ValueError("不能越过暂停")
        return np.full(len(labels), -1, dtype=int)
    if not np.array_equal(unique, selected):
        raise ValueError("优先级不一致")
    return labels
