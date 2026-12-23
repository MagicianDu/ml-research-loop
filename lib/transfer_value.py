"""P4.4。按整任务族留出校准，预测继续和换向相对于冻结的价值及风险。"""

import numpy as np

from .research_decision import Route, State, decide


def upper(events, n):
    """单侧 95% Wilson 上界，序列相关性另列。"""
    if n == 0:
        return None
    z = 1.644853626951
    p = events / n
    return float(
        (p + z * z / (2 * n) + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    )


def basis(x, model):
    z = np.clip((x - model["center"]) / model["sd"], -3, 3)
    return np.column_stack(
        [np.ones(len(z)), z, np.maximum(z, 0), z[:, 12] * z[:, 13], z[:, 3] * z[:, 7]]
    )


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def logistic(h, y):
    coef = np.zeros(h.shape[1])
    reg = np.diag([0.001] + [8.0] * (len(coef) - 1))
    for _ in range(25):
        p = sigmoid(h @ coef)
        change = np.linalg.solve((h.T * (p * (1 - p))) @ h + reg, h.T @ (p - y) + reg @ coef)
        coef -= change
        if np.max(abs(change)) < 1e-7:
            break
    return coef


def fit(rows):
    """按开发源拟合。传入每个对象的首个种子，禁止将种子当独立样本。"""
    x = np.concatenate([r["x"] for r in rows])
    v = np.concatenate([r["outcome"] for r in rows])
    model = dict(center=x.mean(0).tolist(), sd=np.maximum(x.std(0), 0.005).tolist())
    h = basis(x, model)
    reg = np.diag([0] + [25.0] * (h.shape[1] - 1))
    model["coef"] = np.linalg.solve(h.T @ h + reg, h.T @ np.clip(v, -0.5, 0.5)).tolist()
    model["risk"] = np.array(
        [
            logistic(h, y)
            for y in (
                v.max(1) >= 0.005,
                v[:, 0] < -0.005,
                v[:, 1] < -0.005,
                v[:, 1] - v[:, 0] > 0.005,
                v[:, 0] - v[:, 1] > 0.005,
            )
        ]
    ).T.tolist()
    model["development"] = len(x)
    return model


def predict(x, model):
    h = basis(x, model)
    z = h @ model["risk"]
    return h @ model["coef"], sigmoid(z + np.asarray(model.get("bias", 0)))


def calibrate(model, groups):
    """分割共形误差带取两族较宽值。学习停研阈值固定，禁止扫描验证集挑阈值。"""
    calibration = {}
    radii = []
    enable = True
    for name, row in groups.items():
        y = row["outcome"]
        v, p = predict(row["x"], model)
        err = np.max(abs(y - v), axis=1)
        q = float(np.sort(err)[min(len(err) - 1, int(np.ceil(0.90 * (len(err) + 1))) - 1)])
        radii.append(q)
        pick = ~row["cert"] & (p[:, 0] <= 0.025)
        n = int(pick.sum())
        fail = int(np.sum(pick & (y.max(1) >= 0.005)))
        bound = upper(fail, n)
        enable = enable and n >= 60 and bound <= 0.05
        calibration[name] = dict(
            n=len(y),
            radius=q,
            learned_stops=n,
            missed=fail,
            bound=bound,
            brier=float(np.mean((p[:, 0] - (y.max(1) >= 0.005)) ** 2)),
            certified=float(row["cert"].mean()),
        )
    if len(calibration) < 2:
        raise ValueError("至少需要两个独立校准族")
    # 仅以独立校准族调整事件率，不重拟合特征，停止准入使用未调整的概率。
    logits = []
    actual = []
    for row in groups.values():
        z = basis(row["x"], model) @ model["risk"]
        y = row["outcome"]
        logits.append(z)
        actual.append(
            np.column_stack(
                [
                    y.max(1) >= 0.005,
                    y[:, 0] < -0.005,
                    y[:, 1] < -0.005,
                    y[:, 1] - y[:, 0] > 0.005,
                    y[:, 0] - y[:, 1] > 0.005,
                ]
            )
        )
    z = np.vstack(logits)
    truth = np.vstack(actual)
    bias = np.zeros(5)
    for _ in range(15):
        prob = sigmoid(z + bias)
        bias -= ((prob - truth).sum(0) + 4 * bias) / ((prob * (1 - prob)).sum(0) + 4)
    return {
        **model,
        "evidence": calibration,
        "radius": max(radii),
        "allow_learned_stop": bool(enable),
        "bias": bias.tolist(),
        "training_risk": np.mean(truth, 0).tolist(),
    }


def decide_paths(x, cert, model, *, paused=False):
    """对不确定的路线只分配一次固定四代补证。返回 0 停、1 原线路、2 换向、-1 暂停。"""
    v, p = predict(x, model)
    q = model["radius"]
    raw = sigmoid(basis(x, model) @ model["risk"])
    learned = (raw[:, 0] <= 0.025) & model["allow_learned_stop"] & ~cert
    value = v - 0.025 * p[:, 1:3]
    switch = (value[:, 1] - value[:, 0] + 0.02 * (p[:, 3] - p[:, 4])) > 0.001
    choices = []
    priorities = []
    for i, close in enumerate(cert):
        routes = []
        for j, name in enumerate(("继承", "换向")):
            if close:
                route = Route(name, (0.0, 0.0), reliable=True)
            else:
                # 区间为族级诊断，不把边际覆盖当作单对象可靠下界。
                route = Route(
                    name,
                    (float(v[i, j] - q), float(v[i, j] + q)),
                    reliable=False,
                    probe="余下四代" if int(switch[i]) == j else "",
                    probe_cost=48,
                )
            routes.append(route)
        result = decide(
            State(
                "继承",
                tuple(routes),
                0.005,
                paused=paused,
                authorized=True,
                checks=1,
                remaining=48,
                slots=dict(extend=0, test=1, explore=0),
            )
        )
        priorities.append(result["priority"])
        if result["priority"] == 1:
            choices.append(-1)
        elif result["priority"] == 9:
            choices.append(0)
        elif learned[i] and result["priority"] == 7:
            choices.append(0)
        elif result["priority"] == 7:
            choices.append(1 if result["route"] == "继承" else 2)
        else:
            raise ValueError("超出冻结动作集合")
    return dict(
        choice=np.asarray(choices),
        priority=np.asarray(priorities),
        values=v,
        prob=p,
        raw=raw,
        learned=learned,
    )
