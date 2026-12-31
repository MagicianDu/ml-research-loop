# -*- coding: utf-8 -*-
"""第三套盲测题生成脚本。运行：python generate.py  （固定种子，可重复）
输出：data/*.csv, data/tasks.json, data/README.md, data/answers/*"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
ANS = os.path.join(DATA, "answers")
os.makedirs(ANS, exist_ok=True)
SEED = 20260713
MC = 4000
TASKS, NOTES = [], {}


def rng_for(i):
    return np.random.default_rng([SEED, i])


# ---------------------------------------------------------------- 日历
def _dr(a, b):
    return [d for d in pd.date_range(a, b)]


HOL = {}
for a, b, n in [
    ("2023-06-22", "2023-06-24", "端午"), ("2023-09-29", "2023-10-06", "国庆"),
    ("2023-12-30", "2024-01-01", "元旦"), ("2024-02-10", "2024-02-17", "春节"),
    ("2024-04-04", "2024-04-06", "清明"), ("2024-05-01", "2024-05-05", "劳动节"),
    ("2024-06-08", "2024-06-10", "端午"), ("2024-09-15", "2024-09-17", "中秋"),
    ("2024-10-01", "2024-10-07", "国庆"), ("2025-01-01", "2025-01-01", "元旦"),
    ("2025-01-28", "2025-02-04", "春节"), ("2025-04-04", "2025-04-06", "清明"),
    ("2025-05-01", "2025-05-05", "劳动节"), ("2025-05-31", "2025-06-02", "端午"),
    ("2025-10-01", "2025-10-08", "国庆"),
]:
    for d in _dr(a, b):
        HOL[d] = n
MAKEUP = {pd.Timestamp(x) for x in [
    "2023-06-25", "2023-10-07", "2023-10-08", "2024-02-04", "2024-02-18", "2024-04-07",
    "2024-04-28", "2024-05-11", "2024-09-14", "2024-09-29", "2024-10-12", "2025-01-26",
    "2025-02-08", "2025-04-27", "2025-09-28", "2025-10-11"]}


def is_workday(d):
    d = pd.Timestamp(d)
    if d in HOL:
        return False
    if d in MAKEUP:
        return True
    return d.day_of_week < 5


# ---------------------------------------------------------------- 一维隐状态的精确网格滤波
class ArGrid:
    def __init__(self, rho, sig, n=101, width=4.5):
        sd = sig / np.sqrt(1 - rho ** 2)
        self.x = np.linspace(-width * sd, width * sd, n)
        P = np.exp(-0.5 * ((self.x[None, :] - rho * self.x[:, None]) / sig) ** 2)
        self.P = P / P.sum(1, keepdims=True)
        p0 = np.exp(-0.5 * (self.x / sd) ** 2)
        self.p0 = p0 / p0.sum()

    def step(self, p):
        return p @ self.P

    def update(self, p, ll):
        w = p * np.exp(ll - ll.max())
        return w / w.sum()


def ar_path(rng, T, rho, sig):
    x = np.empty(T)
    x[0] = rng.normal(0, sig / np.sqrt(1 - rho ** 2))
    for t in range(1, T):
        x[t] = rho * x[t - 1] + rng.normal(0, sig)
    return x


def nb_sample(rng, mu, k):
    mu = np.maximum(np.asarray(mu, float), 1e-9)
    return rng.poisson(rng.gamma(k, mu / k))


def save_csv(df, name):
    df.to_csv(os.path.join(DATA, name + ".csv"), index=False, encoding="utf-8")


def save_ans(df, fn):
    df.to_csv(os.path.join(ANS, fn), index=False, encoding="utf-8")


def add_task(name, problem, target, time, keys, kind, lead, span, late, loss, ev,
             naive_rule, naive, oracle, rows, classes=None, under=None, over=None,
             capacity=None, pool=None, sold_out=None, group=None, true_file=None, extra=None):
    t = {"name": name, "file": f"data/{name}.csv", "problem": problem, "target": target,
         "time": time, "keys": keys, "kind": kind}
    if classes:
        t["classes"] = classes
    t.update({"lead": lead, "span": span, "late": late, "under_cost": under, "over_cost": over,
              "capacity": capacity, "pool": pool, "sold_out": sold_out})
    if group:
        t["group"] = group
    if true_file:
        t["true_target_file"] = true_file
    t.update({"loss": loss, "eval": ev, "naive_rule": naive_rule,
              "naive_loss": round(float(naive), 5), "oracle_loss": round(float(oracle), 5),
              "oracle_file": f"data/answers/{name}_oracle.csv"})
    if extra:
        t.update(extra)
    t["rows"] = int(rows)
    TASKS.append(t)


ABS = "absolute error: mean over rows of |y - prediction|"


def lag_naive(df, time, keys, target, lags, test_mask):
    """同一对象、若干固定间隔之前的值；第一个没有就往前再找。"""
    idx = df.set_index(keys + [time])[target] if keys else df.set_index(time)[target]
    look = idx.to_dict()
    out = []
    sub = df[test_mask]
    kv = list(zip(*[sub[k] for k in keys])) if keys else [()] * len(sub)
    for k, t in zip(kv, sub[time]):
        v = np.nan
        for L in lags:
            key = tuple(k) + (t - L,) if keys else t - L
            if key in look and not pd.isna(look[key]):
                v = look[key]
                break
        out.append(v)
    return np.array(out, float)


# ================================================================ 1 医院门诊
def make_clinic():
    rng = rng_for(1)
    days = pd.date_range("2023-06-05", periods=910)
    T, test0 = len(days), 910 - 182
    depts = ["内科", "外科", "儿科", "呼吸科", "皮肤科", "骨科", "眼科", "口腔科", "妇科", "中医科"]
    base = dict(zip(depts, [205, 118, 172, 88, 112, 96, 84, 98, 104, 58]))
    adult = [1.26, 1.10, 1.03, 1.00, 0.97, 0.78, 0.56]
    child = [0.96, 0.84, 0.82, 0.84, 0.94, 1.38, 1.26]
    leisure = [0.92, 0.88, 0.90, 0.90, 1.00, 1.36, 1.12]
    dowf = {d: adult for d in depts}
    dowf["儿科"] = child
    dowf["眼科"] = leisure
    dowf["口腔科"] = leisure
    season = {"儿科": (0.26, 355), "呼吸科": (0.38, 10), "皮肤科": (0.30, 200), "骨科": (0.08, 20),
              "内科": (0.10, 5), "中医科": (0.16, 205)}
    trend = {"中医科": 0.17, "眼科": 0.09, "口腔科": 0.06, "内科": 0.02}
    limit = {"儿科": 27, "皮肤科": 24, "眼科": 18, "口腔科": 13}          # 每位医生限号
    typ_doc = {"内科": 9, "外科": 6, "儿科": 8, "呼吸科": 5, "皮肤科": 6, "骨科": 5, "眼科": 6,
               "口腔科": 9, "妇科": 5, "中医科": 4}
    shift = {"内科": 0.80, "骨科": 0.70, "妇科": 0.88}                    # 东院区开诊
    shift_day = pd.Timestamp("2024-10-14")
    hol = np.array([d in HOL for d in days])
    work = np.array([is_workday(d) for d in days])
    after = np.ones(T)
    for t in range(1, T):
        if not hol[t] and hol[t - 1] and t >= 3 and hol[max(0, t - 3):t].all():
            after[t] = 1.30
            if t + 1 < T:
                after[t + 1] = 1.12
    doy = days.day_of_year.values
    temp = 18 - 13 * np.cos(2 * np.pi * (doy - 20) / 365.25) + ar_path(rng, T, 0.75, 2.0) + 4
    recs, oracle = [], {}
    K = 60.0
    rows_state = {}
    for d in depts:
        rho, sig = (0.965, 0.045) if d in ("儿科", "呼吸科") else (0.955, 0.030)
        x = ar_path(rng, T, rho, sig)
        amp, pk = season.get(d, (0.04, 100))
        mu = base[d] * np.array([dowf[d][w] for w in days.day_of_week])
        # 调休上班日的周末按平日周三算
        for t in range(T):
            if days[t] in MAKEUP:
                mu[t] = base[d] * dowf[d][2]
        mu = mu * np.exp(amp * np.cos(2 * np.pi * (doy - pk) / 365.25))
        mu = mu * np.exp(trend.get(d, 0.0) * np.arange(T) / 365.25)
        mu = mu * np.where(hol, 0.74 if d in ("儿科", "呼吸科") else 0.42, 1.0) * after
        mu = mu * np.where(days >= shift_day, shift.get(d, 1.0), 1.0)
        tdoc = np.full(T, typ_doc[d], float)
        wk = days.day_of_week.values >= 5
        if d not in ("儿科", "眼科", "口腔科"):
            tdoc = np.where(wk, np.ceil(tdoc * 0.7), tdoc)
        tdoc = np.where(hol, np.ceil(tdoc * 0.6), tdoc)
        doc = np.maximum(1, tdoc + rng.choice([-2, -1, 0, 1], T, p=[0.06, 0.2, 0.62, 0.12]))
        closed = (d in ("中医科", "骨科")) & (days.day_of_week.values == 6)    # 周日不开诊
        doc = np.where(closed, 0, doc)

        def law(docs):
            if d in limit:
                return mu.copy(), docs * limit[d]
            m = mu * np.where(docs > 0, (np.maximum(docs, 1) / tdoc) ** 0.35, 0)
            return m, np.where(docs > 0, 10 ** 9, 0)

        m, cap = law(doc)
        arr = nb_sample(rng, m * np.exp(x), K)
        y = np.minimum(arr, cap).astype(int)
        refused = np.maximum(arr - cap, 0)
        load = y / np.maximum(doc, 1)
        wait = np.where(doc > 0, 8 + 1.35 * load + rng.normal(0, 4, T), 0).clip(0)
        doc_seen = doc.astype(float)
        doc_seen[rng.random(T) < 0.012] = np.nan
        df = pd.DataFrame({"日期": days, "科室": d, "就诊人次": y, "排班医生数": doc_seen,
                           "日历标记": ["节假日" if h else ("工作日" if w else "周末") for h, w in zip(hol, work)],
                           "导诊台编号": rng.integers(1, 5, T), "当天最高气温": np.round(temp, 1),
                           "平均候诊分钟": np.round(wait, 0).astype(int),
                           "临时退号数": rng.poisson(1 + 0.025 * y) * (doc > 0)})
        recs.append(df)
        # ---- oracle：滤波到每个 7 天块开始前，再向前推
        g = ArGrid(rho, sig)
        doc_for = np.where(np.isnan(doc_seen), np.where(closed, 0, tdoc), doc_seen)
        mf, capf = law(doc_for)
        p = g.p0.copy()
        filt = [None] * T
        for t in range(T):
            p = g.step(p) if t else p
            if cap[t] > 0:
                mm = m[t] * np.exp(g.x)
                pr = K / (K + mm)
                ll = stats.nbinom.logsf(y[t] - 1, K, pr) if y[t] >= cap[t] else stats.nbinom.logpmf(y[t], K, pr)
                p = g.update(p, ll)
            filt[t] = p
        pred = np.full(T, np.nan)
        for b in range(test0, T, 7):
            q = filt[b - 1]
            for t in range(b, b + 7):
                q = g.step(q)
                xs = rng.choice(g.x, MC, p=q)
                pred[t] = np.median(np.minimum(nb_sample(rng, mf[t] * np.exp(xs), K), capf[t]))
        oracle[d] = pred
    df = pd.concat(recs, ignore_index=True)
    df["_o"] = np.concatenate([oracle[d] for d in depts])
    df["_k"] = df["科室"].map({d: i for i, d in enumerate(depts)})
    df = df.sort_values(["日期", "_k"]).reset_index(drop=True)
    ts = days[test0]
    tr = np.where((df["日期"] < ts) & (df["就诊人次"] > 0))[0]
    bad = rng.choice(tr, 16, replace=False)                  # 录入错误（只在历史里）
    v = df["就诊人次"].values.copy()
    v[bad[:7]] = v[bad[:7]] * 10
    v[bad[7:]] = 0
    df["就诊人次"] = v
    drop = rng.choice(np.setdiff1d(np.where(df["日期"] < ts)[0], bad), 55, replace=False)
    df = df.drop(index=drop).reset_index(drop=True)
    te = (df["日期"] >= ts).values
    y = df.loc[te, "就诊人次"].values
    nv = lag_naive(df, "日期", ["科室"], "就诊人次", [pd.Timedelta(days=7 * i) for i in (1, 2, 3)], te)
    naive = np.abs(y - nv).mean()
    orc = np.abs(y - df.loc[te, "_o"]).mean()
    save_ans(pd.DataFrame({"row_id": np.where(te)[0], "日期": df.loc[te, "日期"].dt.strftime("%Y-%m-%d"),
                           "科室": df.loc[te, "科室"], "oracle": df.loc[te, "_o"]}), "clinic_visits_oracle.csv")
    out = df.drop(columns=["_o", "_k"])
    out["日期"] = out["日期"].dt.strftime("%Y-%m-%d")
    save_csv(out, "clinic_visits")
    add_task("clinic_visits", "我们医院每周日晚上要把下周七天每个科室每天大概来多少病人估出来，好安排护士、窗口和叫号。",
             "就诊人次", "日期", ["科室"], "number", 1, 7, ["当天最高气温", "平均候诊分钟", "临时退号数"], ABS,
             {"split": "last 20% of dates, consecutive non-overlapping 7-day blocks",
              "test_start": ts.strftime("%Y-%m-%d"), "test_end": days[-1].strftime("%Y-%m-%d"),
              "blocks": 26, "n_rows": int(te.sum()),
              "note": "each block is predicted with data up to the day before the block starts"},
             "同科室上周同一天的就诊人次", naive, orc, len(out))
    NOTES["clinic_visits"] = """倍数型 + 限号上限 + 缓慢变化的隐状态。
- 期望人次 = 科室基数 × 星期系数（成人科室周一最高、周末低；儿科/眼科/口腔科周末高）× 年内季节（呼吸科、儿科冬高，皮肤科、中医科夏高）× 趋势（中医科每年约 +17%，眼科 +9%，口腔科 +6%）× 节假日（儿科/呼吸科 0.74，其余 0.42）× 长假后第一天 1.30、第二天 1.12 × exp(隐状态)。
- 隐状态：每科室一条 AR(1)（日系数 0.955 到 0.965），所以最近两三周的高低有用。
- 儿科、皮肤科、眼科、口腔科限号：人次不超过 医生数×每人限号（27/24/18/13）；其余科室医生数的弹性 0.35。
- 中医科、骨科周日不开诊（医生数 0，人次 0）。调休上班的周末按周三算。
- 2024-10-14 东院区开诊：内科 ×0.80、骨科 ×0.70、妇科 ×0.88，此后不恢复。
- 噪声：负二项（k=60）。历史里 7 行多写一个 0、9 行漏记成 0，55 行缺失；排班医生数约 1.2% 缺失。
- 无用列：导诊台编号；最高气温除了季节以外没有额外作用。候诊分钟、退号数是当天结果。
- oracle：已知全部参数，用网格贝叶斯滤波估隐状态，取 1 到 7 天后预测分布的中位数。"""


# ================================================================ 2 水厂供水（英文列名）
def make_water():
    rng = rng_for(2)
    D = 800
    days = pd.date_range("2023-10-01", periods=D)
    T = D * 24
    ts = pd.date_range("2023-10-01", periods=T, freq="h")
    h = ts.hour.values
    di = np.arange(T) // 24
    doy = days.day_of_year.values
    dmean = 15.5 - 13.5 * np.cos(2 * np.pi * (doy - 22) / 365.25) + ar_path(rng, D, 0.78, 2.1)
    amp = rng.uniform(3.0, 6.0, D)
    fc = dmean[di] + amp[di] * np.cos(2 * np.pi * (h - 15) / 24)
    blk = np.arange(T) // 12
    nb = blk.max() + 1
    err = rng.normal(0, 1.1, nb)[blk] + rng.normal(0, 0.5, T)
    act = fc + err
    summer = np.isin(days.month.values, [5, 6, 7, 8, 9])
    rf = (rng.random(nb) < np.where(summer[np.arange(nb) // 2], 0.36, 0.20)).astype(int)
    ra = (rng.random(nb) < np.where(rf == 1, 0.78, 0.06)).astype(int)
    work = np.array([is_workday(d) for d in days])[di]
    lunar = np.zeros(D)
    for a in ("2024-02-10", "2025-01-29"):
        k = (days - pd.Timestamp(a)).days.values
        lunar = np.maximum(lunar, np.clip(np.minimum((k + 6) / 4, (13 - k) / 5), 0, 1))
    lunar = lunar[di]
    prof_w = np.array([610, 560, 535, 530, 560, 700, 1020, 1290, 1240, 1080, 1010, 1040,
                       1090, 1000, 940, 930, 980, 1130, 1330, 1420, 1390, 1240, 980, 760], float)
    prof_h = np.array([660, 600, 560, 540, 550, 610, 770, 980, 1190, 1280, 1290, 1270,
                       1230, 1120, 1060, 1050, 1090, 1210, 1360, 1430, 1400, 1270, 1040, 820], float)
    grow = 95 * (1 - np.exp(-np.arange(T) / 24 / 420))
    fac_end = pd.Timestamp("2024-11-18")
    cold_plant = pd.Timestamp("2025-03-17")
    evening = np.isin(h, [18, 19, 20, 21, 22])
    noon = (h >= 11) & (h <= 17)

    def law(temp, rain):
        """temp, rain 可以带 MC 维度 (T, M)"""
        ex = (lambda a: a[:, None]) if temp.ndim == 2 else (lambda a: a)
        b = np.where(work, prof_w[h], prof_h[h])
        b = b + grow + np.where(work & (h >= 7) & (h <= 19) & (ts < fac_end), 165.0, 0.0)
        b = b + np.where((ts >= cold_plant) & ((h >= 22) | (h <= 4)), 95.0, 0.0)
        b = b - lunar * np.where((h >= 6) & (h <= 23), 240.0, 90.0)
        water = 21.0 * np.maximum(temp - 24, 0) * ex(evening.astype(float)) * np.where(rain > 0, 0.2, 1.0)
        cool = 13.0 * np.maximum(temp - 30, 0) * ex(noon.astype(float))
        frost = 16.0 * np.clip(-temp, 0, 6) * ex(((h >= 21) | (h <= 6)).astype(float))
        return ex(b) + water + cool + frost

    rho, sig, sn = 0.988, 6.5, 17.0
    x = ar_path(rng, T, rho, sig)
    f = law(act, ra[blk])
    y = f + x + rng.normal(0, sn, T)
    y = np.round(y, 0)
    # ---- oracle：卡尔曼 + 对天气误差做蒙特卡洛
    test0 = (D - 160) * 24
    m, P = 0.0, sig ** 2 / (1 - rho ** 2)
    fm, fp = np.empty(T), np.empty(T)
    for t in range(T):
        if t:
            m, P = rho * m, rho ** 2 * P + sig ** 2
        G = P / (P + sn ** 2)
        m, P = m + G * (y[t] - f[t] - m), (1 - G) * P
        fm[t], fp[t] = m, P
    M = 600
    te_t = np.arange(test0, T)
    hh = te_t % 12 + 1
    org = te_t - hh
    # 天气误差
    eb = rng.normal(0, 1.1, (nb, M))
    er = rng.normal(0, 0.5, (T, M))
    rr = (rng.random((nb, M)) < np.where(rf == 1, 0.78, 0.06)[:, None]).astype(int)
    fc_seen = np.round(fc, 1)
    miss = rng.random(T) < 0.006
    tmc = fc_seen[:, None] + eb[blk] + er
    med = np.empty(T - test0)
    full = law(tmc, rr[blk])[te_t]
    sdh = np.sqrt(rho ** (2 * hh) * fp[org] + sig ** 2 * (1 - rho ** (2 * hh)) / (1 - rho ** 2) + sn ** 2)
    sims = full + (rho ** hh * fm[org])[:, None] + sdh[:, None] * rng.normal(size=full.shape)
    med = np.median(sims, axis=1)
    press = 0.46 - 0.00007 * (y - 1000) + rng.normal(0, 0.006, T)
    turb = np.exp(rng.normal(-1.6, 0.25, T))
    df = pd.DataFrame({"timestamp": ts, "supply_m3h": y.astype(int), "temp_forecast_c": np.where(miss, np.nan, fc_seen),
                       "rain_forecast": rf[blk], "is_workday": work.astype(int),
                       "shift_team": np.array(list("ABCD"))[(np.arange(T) // 12) % 4],
                       "temp_actual_c": np.round(act, 1), "rain_actual": ra[blk],
                       "outlet_pressure_mpa": np.round(press, 3), "turbidity_ntu": np.round(turb, 3)})
    df["_o"] = np.nan
    df.loc[test0:, "_o"] = med
    bad = rng.choice(np.arange(200, test0 - 200), 14, replace=False)
    v = df["supply_m3h"].values.copy()
    v[bad[:9]] = 0
    v[bad[9:]] = v[bad[9:]] * 10
    df["supply_m3h"] = v
    drop = np.concatenate([np.arange(3100, 3119), np.arange(9001, 9009), np.arange(12340, 12353)])
    df = df.drop(index=drop).reset_index(drop=True)
    te = (df["timestamp"] >= ts[test0]).values
    yy = df.loc[te, "supply_m3h"].values
    nv = lag_naive(df, "timestamp", [], "supply_m3h", [pd.Timedelta(days=i) for i in (1, 2, 3)], te)
    naive, orc = np.abs(yy - nv).mean(), np.abs(yy - df.loc[te, "_o"]).mean()
    save_ans(pd.DataFrame({"row_id": np.where(te)[0], "timestamp": df.loc[te, "timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                           "oracle": df.loc[te, "_o"].round(2)}), "water_supply_oracle.csv")
    out = df.drop(columns="_o")
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    save_csv(out, "water_supply")
    add_task("water_supply", "我们水厂一天分两个班，每班开始前要把接下来12个小时每小时要送出去多少水报给泵房，报不准水泵就得来回调，请帮我一次报出12个数。",
             "supply_m3h", "timestamp", [], "number", 1, 12,
             ["temp_actual_c", "rain_actual", "outlet_pressure_mpa", "turbidity_ntu"],
             "absolute error: mean over hours of |y - prediction|",
             {"split": "last 20% of time, two blocks per calendar day: 00:00-11:00 and 12:00-23:00",
              "test_start": ts[test0].strftime("%Y-%m-%d %H:%M:%S"), "test_end": ts[-1].strftime("%Y-%m-%d %H:%M:%S"),
              "blocks": 320, "n_rows": int(te.sum()),
              "note": "each 12-hour block is predicted with data up to the hour before the block starts"},
             "昨天同一小时的供水量", naive, orc, len(out))
    NOTES["water_supply"] = """加法型 + 温度门槛 + 最近状态（单条小时序列）。
- 供水 = 小时曲线（工作日/休息日两套）+ 缓慢增长（逐渐变平，上限约 95）+ 大厂白天用水 165（工作日 7-19 点，2024-11-18 搬走后消失）+ 冷库夜间用水 95（2025-03-17 起，22-4 点）− 春节返乡（白天最多 240，夜里 90，节前约 6 天到节后约 13 天逐步进出）。
- 晚上 18-22 点浇灌：21×max(实际气温−24,0)，实际下雨时只剩两成；11-17 点降温用水：13×max(气温−30,0)；21-6 点防冻滴水：16×min(max(−气温,0),6)。
- 隐状态：小时 AR(1)，系数 0.988，标准差约 42，所以上一班报完时的偏差可以往后带；观测噪声标准差 17。
- 预报气温误差：每班一个共同偏差（标准差 1.1）加小时误差 0.5；预报有雨时 78% 真下，预报无雨时 6% 下。
- 无用列：shift_team、turbidity_ntu。outlet_pressure 是供水的结果。历史里 9 行为 0、5 行多一个 0，缺 40 小时；temp_forecast 约 0.6% 缺失。
- oracle：已知参数的卡尔曼滤波 + 对天气误差做蒙特卡洛，取中位数。（缺失的预报气温在 oracle 里按原值计，影响可忽略。）"""


# ================================================================ 3 二手车定价
def make_car():
    rng = rng_for(3)
    N = 3200
    ser = pd.DataFrame([
        ("丰和", "丰和朗行", "汽油", 12.8, 0.095, 1.5), ("丰和", "丰和锐混", "混动", 16.5, 0.082, 1.8),
        ("北川", "北川K5", "汽油", 9.6, 0.128, 1.5), ("北川", "北川EV3", "纯电", 13.9, 0.165, None),
        ("德驰", "德驰A4", "汽油", 31.5, 0.115, 2.0), ("德驰", "德驰X5", "汽油", 58.0, 0.122, 3.0),
        ("启程", "启程E6", "纯电", 24.8, 0.150, None), ("启程", "启程小蚁", "纯电", 6.2, 0.180, None),
        ("海拓", "海拓MPV", "汽油", 21.6, 0.090, 2.0), ("海拓", "海拓越野", "汽油", 27.9, 0.078, 2.4),
        ("嘉诺", "嘉诺飞", "汽油", 14.3, 0.120, 1.4), ("嘉诺", "嘉诺双擎", "混动", 19.2, 0.098, 2.0)],
        columns=["品牌", "车系", "能源类型", "gp", "dep", "disp"])
    i = rng.choice(len(ser), N, p=np.array([12, 9, 10, 8, 9, 5, 9, 6, 8, 7, 9, 8]) / 100)
    s = ser.iloc[i].reset_index(drop=True)
    ev = (s["能源类型"] == "纯电").values
    hy = (s["能源类型"] == "混动").values
    age = np.where(ev, rng.gamma(2.6, 1.15, N), rng.gamma(3.0, 1.75, N)).clip(0.3, 14).round(1)
    trim = rng.choice(["低配", "中配", "高配"], N, p=[0.3, 0.45, 0.25])
    tf = pd.Series(trim).map({"低配": 0.90, "中配": 1.0, "高配": 1.17}).values
    guide = (s["gp"].values * tf * np.exp(rng.normal(0, 0.03, N))).round(2)
    km = (age * np.exp(rng.normal(np.log(1.55), 0.42, N))).clip(0.1, 45).round(2)
    trans = np.minimum(rng.poisson(0.25 + 0.13 * age), 5)
    acc = np.where(rng.random(N) < 0.06, "重大", np.where(rng.random(N) < 0.21, "轻微", "无"))
    grade = np.where(rng.random(N) < 0.28, "A", np.where(rng.random(N) < 0.74, "B", "C"))
    color = rng.choice(["白", "黑", "灰", "银", "红", "蓝", "绿"], N, p=[0.33, 0.22, 0.15, 0.09, 0.09, 0.08, 0.04])
    city = rng.choice(["上海", "杭州", "成都", "武汉", "西安", "沈阳"], N, p=[0.2, 0.18, 0.2, 0.16, 0.14, 0.12])
    soh = np.where(ev, (100 - 2.0 * age - 0.45 * km + rng.normal(0, 2.4, N)).clip(55, 100), np.nan).round(0)
    month = rng.integers(1, 13, N)

    def law(g):
        first = np.where(ev, 0.23, np.where(hy, 0.11, 0.145))
        lp = np.log(g) - first * np.minimum(age, 1) - s["dep"].values * np.maximum(age - 1, 0) \
            + 0.0035 * np.maximum(age - 6, 0) ** 2 * (~ev)
        over = km - 1.55 * age
        lp += np.where(ev, -0.006, -0.017) * np.clip(over, -6, 15)
        lp += np.where((km > 10) & ~ev, -0.07, 0.0)
        lp += np.where(ev & (np.nan_to_num(soh, nan=100) < 80), -0.21, 0.0)
        lux = g > 28
        lp += np.where(acc == "重大", np.where(lux, -0.34, -0.22), np.where(acc == "轻微", np.where(lux, -0.08, -0.04), 0))
        lp += -0.028 * np.maximum(trans - 1, 0)
        lp += np.where(grade == "A", 0.035, np.where(grade == "C", -0.075, 0))
        lp += np.where(np.isin(color, ["红", "蓝", "绿"]), np.where(g < 10, 0.015, -0.035), 0)
        lp += np.where((city == "上海") & ev, 0.07, 0) + np.where(np.isin(city, ["沈阳", "西安"]) & ev, -0.09, 0)
        lp += np.where((s["车系"] == "海拓越野") & np.isin(city, ["成都", "西安"]), 0.06, 0)
        return np.exp(lp) * 10000

    price = np.round(law(guide) * np.exp(rng.normal(0, 0.065, N)) / 100) * 100
    g_seen = guide.copy()
    g_seen[rng.random(N) < 0.045] = np.nan
    g_or = np.where(np.isnan(g_seen), s["gp"].values * tf, guide)
    km_seen = km.copy()
    w = rng.random(N) < 0.009
    km_seen[w] = np.round(km[w] * 10000)
    soh_seen = soh.copy()
    df = pd.DataFrame({"车源编号": [f"C{100000 + 7 * j}" for j in range(N)], "品牌": s["品牌"], "车系": s["车系"],
                       "配置": trim, "能源类型": s["能源类型"], "排量升": s["disp"].astype(float), "新车指导价万": g_seen,
                       "车龄年": age, "行驶里程万公里": km_seen, "过户次数": trans, "事故记录": acc, "车况评级": grade,
                       "颜色": color, "所在城市": city, "电池健康度": soh_seen, "收车月份": month,
                       "评估师工号": rng.integers(201, 219, N), "成交价": price.astype(int)})
    ids = np.sort(rng.choice(N, N // 5, replace=False))
    mask = np.zeros(N, bool)
    mask[ids] = True
    bad = rng.choice(np.where(~mask)[0], 6, replace=False)
    df.loc[bad, "成交价"] = (df.loc[bad, "成交价"] // 10)
    pred = law(g_or)
    med = df[~mask].groupby("车系")["成交价"].median()
    y = df.loc[ids, "成交价"].values
    naive = np.abs(y - df.loc[ids, "车系"].map(med).values).mean()
    orc = np.abs(y - pred[ids]).mean()
    save_ans(pd.DataFrame({"row_id": ids, "车源编号": df.loc[ids, "车源编号"], "oracle": pred[ids].round(0)}),
             "used_car_oracle.csv")
    save_csv(df, "used_car")
    add_task("used_car", "我开二手车行，收进来的每台车都要标一个成交得掉的价，想按车况条件估出每台大概能卖多少钱。",
             "成交价", None, ["车源编号"], "number", 0, 1, [], ABS,
             {"split": "random 20% of rows; row_ids are 0-based data-row positions in the CSV",
              "n_rows": len(ids), "row_ids": [int(k) for k in ids]},
             "同车系的成交价中位数", naive, orc, N)
    NOTES["used_car"] = """倍数型（对数价可加）+ 几处门槛和交叉。
- 价 = 新车指导价 × 折旧：第一年汽油 14.5%、混动 11%、纯电 23%（对数），以后每年按车系 0.078 到 0.18；非纯电 6 年以上折旧变缓。
- 里程看“比同龄多跑多少”（每年 1.55 万公里为准）：每万公里 −1.7%，纯电只 −0.6%；非纯电超过 10 万公里再 −7%。
- 纯电电池健康度低于 80 再 −21%。
- 事故：轻微 −4%，重大 −22%；指导价 28 万以上的车更重（−8%、−34%）。
- 过户从第 2 次起每次 −2.8%；车况 A +3.5%、C −7.5%；红蓝绿 −3.5%，但 10 万以下小车 +1.5%。
- 城市：上海纯电 +7%；沈阳、西安纯电 −9%；海拓越野在成都、西安 +6%。
- 噪声：对数正态 6.5%。
- 无用列：车源编号、评估师工号、收车月份、排量（由车系决定）。错误：约 0.9% 的里程写成了公里；指导价约 4.5% 缺失；历史里 6 个成交价少写一位。电池健康度、排量对不适用的车为空。
- oracle：代真实公式；指导价缺失时用车系基价×配置系数。"""


# ================================================================ 4 培训班续费
def make_renew():
    rng = rng_for(4)
    N = 5000
    course = rng.choice(["英语", "数学", "编程", "美术", "舞蹈", "篮球"], N, p=[0.24, 0.22, 0.14, 0.16, 0.13, 0.11])
    acad = np.isin(course, ["英语", "数学", "编程"])
    grade = rng.choice(np.arange(0, 10), N, p=[0.10, 0.10, 0.12, 0.13, 0.13, 0.12, 0.11, 0.08, 0.06, 0.05])
    months = np.maximum(1, np.round(rng.gamma(1.7, 6.5, N))).astype(int).clip(1, 48)
    att = np.where(rng.random(N) < 0.2, rng.beta(5, 4.5, N), rng.beta(14, 2.4, N)).round(2)
    prog = np.round(rng.normal(4, 7.5, N) + 6 * (att - 0.8), 0)
    tested = rng.random(N) < 0.86
    chg = (rng.random(N) < 0.23).astype(int)
    left = rng.integers(0, 41, N)
    dist = np.round(rng.gamma(2.0, 1.9, N), 1).clip(0.2, 25)
    disc = rng.choice([0, 5, 10, 15, 20], N, p=[0.42, 0.2, 0.2, 0.1, 0.08])
    comp = np.minimum(rng.poisson(0.22 + 0.25 * chg), 4)
    sib = (rng.random(N) < 0.17).astype(int)
    talk = rng.poisson(1.6, N)
    pay = rng.choice(["一次付清", "分期", "按月"], N, p=[0.46, 0.27, 0.27])
    chan = rng.choice(["老生推荐", "地推", "网络广告", "自己上门"], N, p=[0.3, 0.25, 0.27, 0.18])

    def law(dst):
        z = np.full(N, 0.35)
        z += np.where(att < 0.6, -1.9, np.where(att < 0.8, -1.9 + (att - 0.6) / 0.2 * 2.3, 0.4))
        z += 0.28 * np.log(months) + np.where((months >= 11) & (months <= 13), -1.0, 0)
        z += np.where(tested, np.where(acad, 0.085 * np.clip(prog, -10, 14), 0.01 * prog), -0.25)
        z += np.where(chg == 1, np.where(months < 6, -1.3, -0.45), 0)
        z += np.where(np.isin(grade, [6, 9]) & ~acad, -1.5, 0) + np.where(np.isin(grade, [7, 8]) & acad, 0.7, 0)
        z += -np.minimum(0.17 * np.maximum(dst - 3, 0), 1.5) * np.where(sib == 1, 0.4, 1.0)
        z += np.where(left < 10, 0.075 * disc, 0.008 * disc)
        z += -0.85 * np.minimum(comp, 2) * np.where(talk >= 3, 0.35, 1.0)
        z += np.where(talk == 0, -0.35, np.where(talk >= 6, -0.4, 0.1))
        z += np.where(pay == "按月", -0.4, 0) + np.where(chan == "老生推荐", 0.35, np.where(chan == "网络广告", -0.25, 0))
        return 1 / (1 + np.exp(-z))

    p = law(dist)
    y = (rng.random(N) < p).astype(int)
    dseen = dist.copy()
    dm = rng.random(N) < 0.03
    dseen[dm] = np.nan
    draws = rng.choice(dist, 200)
    pint = np.mean([law(np.full(N, v)) for v in draws], axis=0)
    po = np.where(dm, pint, p)
    aseen = att.copy()
    w = rng.random(N) < 0.012
    aseen[w] = np.round(att[w] * 100)
    df = pd.DataFrame({"学员编号": [f"S{20000 + 3 * j}" for j in range(N)], "课程": course, "年级": grade, "已学月数": months,
                       "近三月出勤率": aseen, "最近测评进步分": np.where(tested, prog, np.nan), "半年内换过老师": chg,
                       "剩余课时": left, "家到校区公里": dseen, "续费优惠百分比": disc, "投诉次数": comp, "有兄弟姐妹同校": sib,
                       "近30天沟通次数": talk, "付款方式": pay, "来源渠道": chan,
                       "登记前台": rng.choice(["甲", "乙", "丙", "丁"], N), "教室楼层": rng.integers(2, 6, N), "是否续费": y})
    ids = np.sort(rng.choice(N, N // 5, replace=False))
    mask = np.zeros(N, bool)
    mask[ids] = True
    r = df.loc[~mask, "是否续费"].mean()
    yt = y[ids]
    ll = lambda yy, q: -np.mean(yy * np.log(q) + (1 - yy) * np.log(1 - q))
    save_ans(pd.DataFrame({"row_id": ids, "学员编号": df.loc[ids, "学员编号"], "oracle_p": po[ids].round(6)}),
             "class_renewal_oracle.csv")
    save_csv(df, "class_renewal")
    add_task("class_renewal", "我开培训班，这期快结束了，想知道每个学员会续费的可能性有多大，好让老师先去找拿不准的家长聊。",
             "是否续费", None, ["学员编号"], "class", 0, 1, [],
             "log loss: mean of -[y ln p + (1-y) ln(1-p)], natural log",
             {"split": "random 20% of rows; row_ids are 0-based data-row positions in the CSV",
              "n_rows": len(ids), "row_ids": [int(k) for k in ids]},
             "每个人都报历史平均续费率", ll(yt, np.full(len(ids), r)), ll(yt, po[ids]), N)
    NOTES["class_renewal"] = """门槛 + 交叉的 0/1 题（对数几率上相加，再按概率抽签）。
- 出勤率低于 0.6 很差，0.6 到 0.8 之间快速变好，0.8 以上不再变。
- 学得越久越稳，但 11 到 13 个月（年度到期）有一个坑。
- 进步分只对英语/数学/编程有用（−10 到 14 之间线性）；没测评的略低。
- 换老师：不满 6 个月的影响大（−1.3），老学员小（−0.45）。
- 六年级、九年级的美术/舞蹈/篮球明显流失（−1.5）；七八年级的学科类更愿意续（+0.7）。
- 距离 3 公里以外才有影响，封顶；有兄弟姐妹同校时只剩四成。
- 优惠几乎只对剩余课时少于 10 的人有用。
- 投诉最多算 2 次，近 30 天沟通 3 次以上能化解大半；沟通 0 次或 6 次以上都不好。
- 按月付款 −0.4；老生推荐 +0.35、网络广告 −0.25。
- 无用列：学员编号、登记前台、教室楼层。错误：约 1.2% 出勤率写成了百分数（如 85）；距离约 3% 缺失。
- oracle：真实概率；距离缺失的人对距离分布取平均。"""


# ================================================================ 5 鞋服退货原因（英文列名）
def make_return():
    rng = rng_for(5)
    N = 4500
    classes = ["too_small", "too_large", "quality_issue", "color_mismatch", "changed_mind"]
    cat = rng.choice(["tshirt", "shirt", "trousers", "dress", "jacket", "sneakers", "boots"], N,
                     p=[0.18, 0.13, 0.18, 0.14, 0.13, 0.15, 0.09])
    brand = rng.choice(["Aven", "Birch", "Corda", "Delmo", "Esker", "Fable", "Gorse"], N,
                       p=[0.2, 0.17, 0.15, 0.14, 0.13, 0.11, 0.10])
    bias = pd.Series(brand).map({"Aven": 0.0, "Birch": -0.75, "Corda": 0.15, "Delmo": 0.7, "Esker": -0.2,
                                 "Fable": 0.0, "Gorse": -0.45}).values
    height = np.round(rng.normal(167, 8, N)).clip(145, 195)
    bmi = rng.normal(22.6, 3.0, N).clip(16, 36)
    weight = np.round(bmi * (height / 100) ** 2, 1)
    usual = np.clip(np.round(3.9 + 0.055 * (height - 167) + 0.24 * (bmi - 22.6) + rng.normal(0, 0.6, N)), 1, 8).astype(int)
    ordered = np.clip(usual + rng.choice([-2, -1, 0, 1, 2], N, p=[0.04, 0.2, 0.5, 0.21, 0.05]), 1, 8)
    fabric = np.where(np.isin(cat, ["sneakers", "boots"]), rng.choice(["mesh", "leather"], N),
                      rng.choice(["cotton", "knit", "denim", "polyester"], N, p=[0.36, 0.26, 0.16, 0.22]))
    price = np.round(np.exp(rng.normal(5.25, 0.5, N)) * np.where(np.isin(cat, ["jacket", "boots"]), 1.7, 1.0), 0)
    disc = rng.choice([0, 10, 20, 30, 40, 50, 60], N, p=[0.3, 0.14, 0.16, 0.14, 0.12, 0.09, 0.05])
    supplier = rng.choice(["S1", "S2", "S3", "S4", "S5"], N, p=[0.27, 0.23, 0.2, 0.17, 0.13])
    lot = rng.integers(1, 13, N)
    color = rng.choice(["black", "white", "navy", "beige", "coral", "mint", "burgundy"], N,
                       p=[0.24, 0.2, 0.16, 0.14, 0.09, 0.08, 0.09])
    photos = rng.integers(1, 10, N)
    items = np.minimum(1 + rng.poisson(1.3, N), 8)
    days = np.minimum(1 + rng.poisson(rng.gamma(2.2, 2.2, N)), 25)
    buyer_photo = (rng.random(N) < 0.16).astype(int)
    prev = rng.poisson(1.1, N)

    def law(b):
        gap = (ordered - usual) + bias
        gap = gap - np.where(np.isin(cat, ["trousers", "dress"]), 0.13 * (b - 22.6), 0.0)
        gap = gap - np.where(cat == "boots", 0.5, 0)
        gap = gap * np.where(fabric == "knit", 0.5, 1.0)
        U = np.zeros((N, 5))
        U[:, 0] = -0.55 + 1.9 * np.maximum(-gap - 0.15, 0) - 1.4 * np.maximum(gap, 0)
        U[:, 1] = -0.65 + 1.7 * np.maximum(gap - 0.15, 0) - 1.4 * np.maximum(-gap, 0)
        U[:, 2] = -0.55 + np.where((supplier == "S4") & (lot >= 7), 2.0, 0) + np.where(price < 110, 0.8, 0) \
            + 0.95 * (days > 8) + 1.9 * buyer_photo + np.where(cat == "sneakers", 0.3, 0)
        bright = np.isin(color, ["coral", "mint", "burgundy"])
        U[:, 3] = -1.2 + bright * np.where(photos <= 3, 2.6, 1.3) + np.where((color == "beige") & (photos <= 3), 1.0, 0) \
            + 0.8 * buyer_photo
        U[:, 4] = -0.4 + 0.026 * np.maximum(disc - 20, 0) * 1.6 + 0.42 * np.minimum(items - 1, 4) \
            + 0.12 * np.minimum(prev, 5) - 0.7 * (days > 8)
        U *= 1.25
        e = np.exp(U - U.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    P = law(bmi_from := weight / (height / 100) ** 2)
    k = (P.cumsum(1) < rng.random(N)[:, None]).sum(1).clip(0, 4)
    wm = rng.random(N) < 0.05
    # 体重缺失：给定平时尺码和身高，对 BMI 的条件分布取平均
    res = bmi_from - 22.6
    hs = 0.055 * (height - 167)
    A = np.column_stack([np.ones(N), usual, hs])
    coef, *_ = np.linalg.lstsq(A, res, rcond=None)
    cen, sdv = A @ coef, (res - A @ coef).std()
    pint = np.mean([law(22.6 + cen + sdv * z) for z in stats.norm.ppf((np.arange(41) + 0.5) / 41)], axis=0)
    Po = np.where(wm[:, None], pint, P)
    hseen = height.astype(float).copy()
    w = rng.random(N) < 0.01
    hseen[w] = np.round(height[w] / 100, 2)
    fab = pd.Series(fabric, dtype=object)
    df = pd.DataFrame({"return_id": [f"R{500000 + 11 * j}" for j in range(N)], "category": cat, "brand": brand,
                       "ordered_size_no": ordered, "usual_size_no": usual, "height_cm": hseen,
                       "weight_kg": np.where(wm, np.nan, weight), "fabric": fab, "price": price.astype(int),
                       "discount_pct": disc, "supplier": supplier, "production_month": lot, "color": color,
                       "listing_photos": photos, "items_in_order": items, "days_to_return": days,
                       "buyer_uploaded_photo": buyer_photo, "previous_returns": prev,
                       "courier": rng.choice(["K1", "K2", "K3"], N), "pack_station": rng.integers(1, 13, N),
                       "return_reason": np.array(classes)[k]})
    ids = np.sort(rng.choice(N, N // 5, replace=False))
    mask = np.zeros(N, bool)
    mask[ids] = True
    fr = np.array([(k[~mask] == c).mean() for c in range(5)])
    naive = -np.log(fr[k[ids]]).mean()
    orc = -np.log(np.clip(Po[ids, k[ids]], 1e-6, 1)).mean()
    od = pd.DataFrame({"row_id": ids, "return_id": df.loc[ids, "return_id"]})
    for c, nme in enumerate(classes):
        od["p_" + nme] = Po[ids, c].round(6)
    save_ans(od, "return_reason_oracle.csv")
    save_csv(df, "return_reason")
    add_task("return_reason", "我们网店卖衣服鞋子，顾客一申请退货，我就想先判断真正的原因是五种里的哪一种，好决定让他换码、赔钱还是直接退。",
             "return_reason", None, ["return_id"], "class", 0, 1, [],
             "log loss: mean of -ln(probability given to the true class), natural log, probabilities clipped at 1e-6",
             {"split": "random 20% of rows; row_ids are 0-based data-row positions in the CSV",
              "n_rows": len(ids), "row_ids": [int(v) for v in ids]},
             "每次都报五种原因的历史占比", naive, orc, N, classes=classes)
    NOTES["return_reason"] = """五选一：五个“得分”过 softmax 后抽签。
- 合身差 = 下单码 − 平时码 + 品牌偏差（Birch −0.75、Gorse −0.45、Esker −0.2、Corda +0.15、Delmo +0.7）；裤子和裙子还要减 0.13×(BMI−22.6)；靴子再减 0.5；针织料子合身差减半。负得越多越像 too_small，正得越多越像 too_large。
- quality_issue：供应商 S4 且生产月份 7 月以后（很强）、价格 110 以下、8 天以后才退、买家传了照片。
- color_mismatch：coral/mint/burgundy 三种颜色，商品图不超过 3 张时更明显；beige 且图少也有。
- changed_mind：折扣超过 20% 的部分、一单多件、以前退得多；8 天以后退的少。
- 无用列：return_id、courier、pack_station。错误：约 1% 身高写成米；体重约 5% 缺失。
- oracle：真实概率；体重缺失时按平时码和身高对 BMI 取平均。"""


# ================================================================ 6 广告线索筛选
def make_leads():
    rng = rng_for(6)
    B, n, cap = 30, 600, 60
    N = B * n
    b = np.repeat(np.arange(B), n)
    dates = pd.date_range("2025-03-03", periods=B, freq="7D")
    new = b >= 17
    chs = ["信息流", "搜索", "短视频", "老客户介绍", "小区地推"]
    p1, p2 = [0.33, 0.21, 0.24, 0.07, 0.15], [0.27, 0.20, 0.32, 0.07, 0.14]
    u = rng.random(N)
    c1, c2 = np.cumsum(p1), np.cumsum(p2)
    ch = np.array(chs)[np.where(new, np.searchsorted(c2, u), np.searchsorted(c1, u)).clip(0, 4)]
    dist = rng.choice(["东城", "西城", "南湖", "高新", "临港"], N, p=[0.24, 0.2, 0.2, 0.22, 0.14])
    house = rng.choice(["新房毛坯", "二手房", "旧房翻新"], N, p=[0.45, 0.3, 0.25])
    area = np.round(np.exp(rng.normal(np.log(98), 0.33, N))).clip(30, 420)
    ratio = np.exp(rng.normal(np.log(0.13), 0.55, N))
    budget = np.maximum(1, np.round(area * ratio, 0))
    ratio = budget / area
    bm = rng.random(N) < 0.11
    hour = rng.choice(24, N, p=(lambda w: w / w.sum())(np.array(
        [3, 2, 1.5, 1, 1, 1.5, 2, 4, 5, 6, 7, 7, 8, 6, 5, 5, 5, 6, 7, 9, 11, 11, 9, 6], float)))
    stay = np.round(np.exp(rng.normal(3.9, 1.0, N))).clip(2, 1800)
    cases = rng.poisson(1.2 + 0.4 * np.log(stay))
    wx = (rng.random(N) < 0.37).astype(int)
    mon = np.where(house == "新房毛坯", rng.integers(-6, 19, N), np.nan)
    times = 1 + rng.poisson(0.5, N)

    z = np.full(N, -4.35)
    z += pd.Series(ch).map({"信息流": -0.5, "搜索": 0.7, "短视频": -0.7, "老客户介绍": 1.5, "小区地推": 0.1}).values
    z += np.where(new & (ch == "短视频"), 1.5, 0) + np.where(new & (ch == "信息流"), -0.8, 0)
    z += pd.Series(dist).map({"东城": 0.1, "西城": 0, "南湖": -0.3, "高新": 0.35, "临港": -0.1}).values
    m0 = np.nan_to_num(mon, nan=99)
    z += np.where(house == "新房毛坯", np.where((m0 >= -1) & (m0 <= 3), 1.5, np.where(m0 > 9, -1.1, 0)), 0)
    z += np.where(house == "旧房翻新", 0.17 * np.minimum(cases, 7), 0.04 * np.minimum(cases, 7))
    z += 0.42 * np.clip(np.log(stay / 50), -2.5, 1.3)
    z += np.where(hour <= 5, -1.0, 0) + np.where((hour >= 19) & (hour <= 22) & (ch == "短视频"), 0.4, 0)
    z += 0.8 * wx + np.where(times >= 4, -0.8, np.where(times == 2, 0.35, 0))
    z += np.where(bm, -0.35, np.where(ratio < 0.055, -1.1, np.where(ratio > 0.42, -1.6, 0)))
    pr = 1 / (1 + np.exp(-z))
    rel = np.where(bm, 1.0, np.clip(ratio / 0.13, 0.5, 2.2))
    amt = area * 0.105 * pd.Series(house).map({"新房毛坯": 1.15, "二手房": 0.9, "旧房翻新": 0.75}).values \
        * pd.Series(dist).map({"东城": 1.05, "西城": 1.0, "南湖": 0.9, "高新": 1.18, "临港": 0.95}).values * (0.55 + 0.45 * rel)
    amt = np.where(area > 180, amt * 1.25, amt)
    sg = 0.30
    win = rng.random(N) < pr
    money = np.where(win, np.round(amt * np.exp(rng.normal(-sg ** 2 / 2, sg, N)), 2), 0.0)
    ev = pr * amt
    call = np.round(np.where(win, rng.gamma(5, 2.6, N), rng.gamma(1.3, 1.9, N)), 1)
    aseen = area.copy()
    w = rng.random(N) < 0.005
    aseen[w] = area[w] * 10
    sseen = stay.copy()
    sm = rng.random(N) < 0.02
    df = pd.DataFrame({"批次日期": dates[b].strftime("%Y-%m-%d"), "线索编号": [f"L{300000 + j}" for j in range(N)],
                       "渠道": ch, "城区": dist, "房屋情况": house, "面积平米": aseen.astype(int),
                       "填写预算万": np.where(bm, np.nan, budget), "距交房月数": mon, "留资钟点": hour,
                       "页面停留秒": np.where(sm, np.nan, sseen), "看过案例数": cases, "是否留微信": wx, "累计留资次数": times,
                       "落地页版本": rng.choice(["v1", "v2", "v3"], N), "素材编号": rng.integers(1, 41, N),
                       "首次通话分钟": call, "签约金额万": money})
    # 停留秒缺失时 oracle 用 对停留秒分布的平均
    dz = 0.42 * np.clip(np.log(stay / 50), -2.5, 1.3)
    zq = np.exp(3.9 + stats.norm.ppf((np.arange(41) + 0.5) / 41))
    avg = np.mean([1 / (1 + np.exp(-(z - dz + 0.42 * np.clip(np.log(v / 50), -2.5, 1.3)))) for v in zq], axis=0)
    evo = np.where(sm, avg * amt, ev)
    te0 = B - 6
    sh, shx = [], []
    for k in range(te0, B):
        i = np.where(b == k)[0]
        pick = i[np.argsort(-evo[i], kind="stable")[:cap]]
        sh.append(money[pick].sum() / money[i].sum())
        shx.append(ev[pick].sum() / ev[i].sum())
    ids = np.where(b >= te0)[0]
    save_ans(pd.DataFrame({"row_id": ids, "批次日期": df.loc[ids, "批次日期"], "线索编号": df.loc[ids, "线索编号"],
                           "oracle_expected_money": evo[ids].round(5)}), "ad_leads_oracle.csv")
    save_csv(df, "ad_leads")
    add_task("ad_leads", "我们装修公司每周从广告上收到六百条客户线索，销售只跟得过来六十条，请告诉我先跟哪些，签下来的钱才最多。",
             "签约金额万", "批次日期", ["线索编号"], "rank", 1, 1, ["首次通话分钟"],
             "1 - money captured share: per batch, money of the chosen 60 / money of all 600; averaged over batches, subtracted from 1",
             {"split": "last 20% of batches", "test_start": dates[te0].strftime("%Y-%m-%d"),
              "test_end": dates[-1].strftime("%Y-%m-%d"), "batches": 6, "n_rows": len(ids)},
             "随便跟六十条（期望值）", 1 - cap / n, 1 - np.mean(sh), N, capacity=cap, pool=n, group="批次日期",
             extra={"oracle_loss_expected": round(float(1 - np.mean(shx)), 5),
                    "expected_note": "*_expected: same formula with each lead's true expected money instead of the realised money (less noisy)"})
    NOTES["ad_leads"] = """两段式：签不签（对数几率相加再抽签）× 签多少（倍数型）。
- 渠道：老客户介绍 > 搜索 > 小区地推 > 信息流 > 短视频；第 18 批（2025-06-30）起平台换了投放方式，短视频质量大涨（+1.5）、信息流变差（−0.8），短视频占比也上升。
- 新房：交房前 3 个月到交房后 1 个月最容易签；离交房 9 个月以上难签。旧房翻新看案例数更有用。
- 停留时间取对数，两头封顶；0-5 点留的多为误点；晚上 19-22 点的短视频好一些；留微信 +0.8；留 2 次最好，4 次以上多半是同行或比价。
- 预算/面积：低于 0.055 万/平米或高于 0.42 都不可信；没填预算略差。
- 金额 ≈ 面积×0.105 万×房屋系数×城区系数×(0.55+0.45×相对预算)，180 平米以上再 ×1.25；对数噪声 0.30。
- 无用列：线索编号、落地页版本、素材编号。错误：约 0.5% 面积多写一个 0；停留秒 2% 缺失。首次通话分钟是跟进以后才有的。
- oracle：按真实期望金额排序取前 60。"""


# ================================================================ 7 花店备货（有卖断货）
def make_flower():
    rng = rng_for(7)
    T, test0 = 730, 584
    days = pd.date_range("2024-01-01", periods=T)
    stores = ["步行街店", "商场店", "医院旁店", "社区店"]
    fl = ["玫瑰", "百合", "康乃馨", "向日葵", "洋桔梗", "绣球"]
    mix = np.array([[46, 16, 13, 14, 15, 9], [38, 13, 10, 12, 19, 14], [15, 24, 33, 21, 8, 5], [22, 17, 15, 11, 12, 7]], float)
    dow = np.array([[0.85, 0.82, 0.88, 0.95, 1.2, 1.4, 1.15], [0.75, 0.75, 0.82, 0.9, 1.2, 1.55, 1.4],
                    [1.12, 1.05, 1.05, 1.02, 1.05, 0.95, 0.85], [0.9, 0.88, 0.92, 0.95, 1.1, 1.2, 1.15]])
    seas = {"玫瑰": (0.06, 60), "百合": (0.08, 330), "康乃馨": (0.08, 120), "向日葵": (0.42, 190), "洋桔梗": (0.12, 130), "绣球": (0.40, 155)}
    tr = {"洋桔梗": 0.22, "康乃馨": -0.08}
    reg = {"玫瑰": 8, "百合": 12, "康乃馨": 5, "向日葵": 9, "洋桔梗": 10, "绣球": 22}
    fest = {}
    for y in (2024, 2025):
        fest[pd.Timestamp(y, 2, 14)] = "情人节"
        fest[pd.Timestamp(y, 3, 8)] = "妇女节"
        fest[pd.Timestamp(y, 5, 20)] = "520"
        fest[pd.Timestamp(y, 9, 10)] = "教师节"
        fest[pd.Timestamp(y, 12, 24)] = "平安夜"
        fest[pd.Timestamp(y, 12, 25)] = "圣诞节"
    fest.update({pd.Timestamp("2024-05-12"): "母亲节", pd.Timestamp("2025-05-11"): "母亲节",
                 pd.Timestamp("2024-08-10"): "七夕", pd.Timestamp("2025-08-29"): "七夕",
                 pd.Timestamp("2024-09-17"): "中秋", pd.Timestamp("2025-10-06"): "中秋",
                 pd.Timestamp("2024-02-10"): "春节", pd.Timestamp("2025-01-29"): "春节"})
    eff = {"情人节": dict(玫瑰=5.0, 洋桔梗=2.0, 绣球=1.6, 百合=1.3), "520": dict(玫瑰=3.8, 洋桔梗=1.8, 绣球=1.6),
           "七夕": dict(玫瑰=4.2, 洋桔梗=1.9, 绣球=1.5, 向日葵=1.3), "妇女节": dict(玫瑰=1.8, 康乃馨=1.9, 洋桔梗=1.7, 百合=1.6, 向日葵=1.4, 绣球=1.4),
           "母亲节": dict(康乃馨=5.0, 百合=2.0, 洋桔梗=1.4), "教师节": dict(向日葵=2.6, 康乃馨=2.4, 百合=1.7, 洋桔梗=1.3),
           "平安夜": dict(玫瑰=1.9, 绣球=1.3), "圣诞节": dict(玫瑰=1.7, 绣球=1.3), "中秋": dict(百合=1.4, 洋桔梗=1.2),
           "春节": dict(玫瑰=0.5, 百合=0.7, 康乃馨=0.5, 向日葵=0.5, 洋桔梗=0.5, 绣球=0.5)}
    festf = np.ones((T, 6))
    for t, d in enumerate(days):
        for j, f in enumerate(fl):
            if d in fest:
                festf[t, j] *= eff[fest[d]].get(f, 1.0)
            nx = d + pd.Timedelta(days=1)
            if nx in fest and d not in fest and fest[nx] != "春节":
                festf[t, j] *= 1 + 0.38 * (eff[fest[nx]].get(f, 1.0) - 1)
            for cny in ("2024-02-10", "2025-01-29"):
                k = (pd.Timestamp(cny) - d).days
                if 1 <= k <= 7:
                    festf[t, j] *= 1.9 if f in ("百合", "绣球") else 1.35
                if -5 <= k <= -1:
                    festf[t, j] *= 0.6
    wsum = np.isin(days.month.values, [4, 5, 6, 7, 8])
    ur = rng.random(T)
    wea = np.where(ur < np.where(wsum, 0.09, 0.03), "大雨", np.where(ur < np.where(wsum, 0.30, 0.20), "小雨",
                   np.where(ur < 0.6, "阴", "晴")))
    wf = {"步行街店": {"大雨": 0.55, "小雨": 0.8}, "商场店": {"大雨": 0.95, "小雨": 1.06}, "医院旁店": {"大雨": 0.85, "小雨": 0.97},
          "社区店": {"大雨": 0.68, "小雨": 0.88}}
    comp_day = pd.Timestamp("2025-02-24")
    doy = days.day_of_year.values
    promo = np.zeros((T, 4, 6), int)                           # 每周定一次特价花
    for wk in range(0, T, 7):
        for s in range(4):
            if rng.random() < 0.55:
                promo[wk + 3:wk + 7, s, rng.integers(0, 6)] = 1
    for t, d in enumerate(days):
        if any((d + pd.Timedelta(days=k)) in fest for k in (0, 1)):
            promo[t] = 0
    K, rho, sig = 14.0, 0.93, 0.055
    CU, CO = 5, 2
    rows, tru, orc = [], [], []
    for s, st in enumerate(stores):
        for j, f in enumerate(fl):
            a, pk = seas[f]
            pf = np.where(promo[:, s, j] == 1, 0.75, 1.0)
            up = np.where(festf[:, j] > 1.7, 1.25, 1.0)          # 节日涨价
            pricev = np.round(reg[f] * pf * up * (1.05 if st == "商场店" else 1.0), 1)
            pro_eff = np.where(promo[:, s, j] == 1, 1.65 if st in ("社区店", "步行街店") else 1.25, 1.0)
            # 玫瑰做特价时抢走洋桔梗的生意
            cross = np.where((promo[:, s, 0] == 1) & (f == "洋桔梗"), 0.78, 1.0)
            mu = mix[s, j] * dow[s][days.day_of_week.values] * np.exp(a * np.cos(2 * np.pi * (doy - pk) / 365.25)) \
                * np.exp(tr.get(f, 0.0) * np.arange(T) / 365.25) * festf[:, j] * pro_eff * cross \
                * np.array([wf[st].get(w, 1.0) for w in wea])
            if st == "社区店":
                mu = mu * np.where(days >= comp_day, 0.72, 1.0)
            x = ar_path(rng, T, rho, sig)
            D = nb_sample(rng, mu * np.exp(x), K)
            # 老板的老办法：最近三个同星期销量均值×1.2，过节加倍一些
            sales, stock = np.zeros(T, int), np.zeros(T, int)
            for t in range(T):
                h = [sales[t - 7 * i] / (1 + 0.6 * (festf[t - 7 * i, j] - 1)) for i in (1, 2, 3) if t - 7 * i >= 0]
                ref = np.mean(h) if h else mu[t]
                q = ref * 1.32 * (1 + 0.72 * (festf[t, j] - 1)) * (1.3 if promo[t, s, j] else 1) * np.exp(rng.normal(0, 0.12))
                stock[t] = max(3, int(np.ceil(q + 1)))
                sales[t] = min(D[t], stock[t])
            sold = (D >= stock).astype(int)
            g = ArGrid(rho, sig, n=81)
            p = g.p0.copy()
            pred = np.full(T, np.nan)
            for t in range(T):
                p = g.step(p) if t else p
                if t >= test0:
                    xs = rng.choice(g.x, MC, p=p)
                    pred[t] = np.quantile(nb_sample(rng, mu[t] * np.exp(xs), K), CU / (CU + CO), method="higher")
                mm = mu[t] * np.exp(g.x)
                pk_ = K / (K + mm)
                ll = stats.nbinom.logsf(sales[t] - 1, K, pk_) if sold[t] else stats.nbinom.logpmf(sales[t], K, pk_)
                p = g.update(p, ll)
            rows.append(pd.DataFrame({"日期": days, "门店": st, "花材": f, "实际销量": sales, "是否售罄": sold, "售价": pricev,
                                      "是否特价": promo[:, s, j], "节日": [fest.get(d, "") for d in days], "天气预报": wea,
                                      "当天报废支数": np.maximum(stock - D, 0), "_d": D, "_o": pred, "_s": s, "_f": j}))
    df = pd.concat(rows).sort_values(["日期", "_s", "_f"]).reset_index(drop=True)
    df.insert(9, "值班店员", rng.choice(["小赵", "小钱", "小孙", "小李", "小周"], len(df)))
    df["节日"] = df["节日"].replace("", np.nan)
    df.loc[rng.random(len(df)) < 0.007, "天气预报"] = np.nan
    ts = days[test0]
    hist = (df["日期"] < ts).values
    drop = (df["门店"] == "医院旁店") & (df["日期"] >= "2024-06-17") & (df["日期"] <= "2024-06-23")   # 装修停业
    drop |= hist & (rng.random(len(df)) < 0.003)
    df = df[~drop].reset_index(drop=True)
    bad = rng.choice(np.where((df["日期"] < ts) & (df["实际销量"] > 5) & (df["是否售罄"] == 0))[0], 12, replace=False)
    df.loc[bad, "实际销量"] = df.loc[bad, "实际销量"] * 10
    te = (df["日期"] >= ts).values
    d = df.loc[te, "_d"].values
    cost = lambda q: np.mean(CU * np.maximum(d - q, 0) + CO * np.maximum(q - d, 0))
    nv = lag_naive(df, "日期", ["门店", "花材"], "实际销量", [pd.Timedelta(days=7 * i) for i in (1, 2, 3)], te)
    ds = df["日期"].dt.strftime("%Y-%m-%d")
    save_ans(pd.DataFrame({"row_id": np.arange(len(df)), "日期": ds, "门店": df["门店"], "花材": df["花材"], "真实需求": df["_d"]}),
             "flower_shop_true_demand.csv")
    save_ans(pd.DataFrame({"row_id": np.where(te)[0], "日期": ds[te], "门店": df.loc[te, "门店"], "花材": df.loc[te, "花材"],
                           "oracle": df.loc[te, "_o"]}), "flower_shop_oracle.csv")
    out = df.drop(columns=["_d", "_o", "_s", "_f"])
    out["日期"] = ds
    save_csv(out, "flower_shop")
    add_task("flower_shop", "我有四家花店，每天晚上要定好第二天每家店每种花进多少支，进少了客人空手走，进多了花会蔫掉扔掉，少一支比多一支亏得多，请告诉我该进多少。",
             "实际销量", "日期", ["门店", "花材"], "stock", 1, 1, ["是否售罄", "当天报废支数"],
             "cost: mean over rows of 5*max(d-q,0) + 2*max(q-d,0), d = TRUE uncapped demand from the answers file",
             {"split": "last 20% of dates", "test_start": ts.strftime("%Y-%m-%d"), "test_end": days[-1].strftime("%Y-%m-%d"),
              "n_rows": int(te.sum())},
             "同店同花上周同一天的实际销量", cost(nv), cost(df.loc[te, "_o"].values), len(out),
             under=CU, over=CO, sold_out="是否售罄", true_file="data/answers/flower_shop_true_demand.csv")
    NOTES["flower_shop"] = """倍数型 + 节日 + 卖断货截断。售罄行占比约 {:.0%}。
- 需求 = 店×花基数 × 店的星期系数 × 花的季节（向日葵、绣球夏高）× 趋势（洋桔梗每年 +22%，康乃馨 −8%）× 节日 × 特价 × 天气 × exp(隐状态)。
- 节日因花而异：情人节/520/七夕玫瑰 4 到 5 倍；母亲节康乃馨 5 倍；教师节向日葵、康乃馨 2.5 倍左右；节日前一天有约四成的提前效应；春节前 7 天百合、绣球 1.9 倍，其余 1.35 倍；春节后几天 0.6。
- 特价：步行街店、社区店 1.65 倍，另两家 1.25 倍；玫瑰特价时同店洋桔梗 ×0.78。
- 天气：大雨步行街店 0.55、社区店 0.68，商场店几乎不受影响（小雨反而略多）。
- 2025-02-24 社区店对面开了竞争店，需求 ×0.72，此后不恢复。
- 隐状态：每店每花一条日 AR(1)，系数 0.93；噪声负二项 k=14。
- 实际销量 = min(需求, 老板当天进货)；售罄=1 时真实需求可能更高。进货按近三周同星期销量的老办法。
- 无用列：值班店员。当天报废是事后结果。历史里 12 行销量多一个 0；医院旁店装修停业一周；约 0.3% 行缺失；天气预报约 0.7% 缺失。
- oracle：已知参数的截断滤波，取需求预测分布的 5/7 分位。（天气缺失行按原值计，影响可忽略。）""".format(df["是否售罄"].mean())


# ================================================================ 8 共享单车投放（无卖断货）
def make_bike():
    rng = rng_for(8)
    T, test0 = 600, 480
    days = pd.date_range("2024-03-01", periods=T)
    names = [("人民广场地铁口", "地铁口", 150), ("东站地铁口", "地铁口", 190), ("文苑路地铁口", "地铁口", 110), ("临湖地铁口", "地铁口", 85),
             ("创智园", "写字楼", 105), ("金融街", "写字楼", 130), ("软件谷", "写字楼", 95),
             ("翠苑小区", "居民区", 90), ("和平里", "居民区", 75), ("阳光城", "居民区", 100), ("梧桐湾", "居民区", 65),
             ("师范大学", "高校", 140), ("理工学院", "高校", 115), ("滨江公园", "公园", 80), ("植物园", "公园", 60), ("体育中心", "公园", 70)]
    S = len(names)
    doy, dw = days.day_of_year.values, days.day_of_week.values
    work = np.array([is_workday(d) for d in days])
    hol = np.array([d in HOL for d in days])
    vac = np.array([(d.month in (7, 8)) or (pd.Timestamp("2025-01-15") <= d <= pd.Timestamp("2025-02-16")) for d in days])
    tf = 18 - 12.5 * np.cos(2 * np.pi * (doy - 20) / 365.25) + 5 + ar_path(rng, T, 0.72, 2.3)
    rainp = np.where(np.isin(days.month.values, [5, 6, 7, 8]), 0.40, 0.24)
    rf = np.where(rng.random(T) < rainp, np.round(rng.gamma(0.9, 9.0, T) + 0.2, 1), 0.0)
    wind = np.minimum(1 + rng.poisson(1.7, T), 8)

    def draw_rain(r, size=None):
        n = r.shape if size is None else (len(r), size)
        rr = r if size is None else np.broadcast_to(r[:, None], n)
        a = rr * np.exp(rng.normal(-0.06, 0.45, n)) * (rng.random(n) > 0.15)
        b = rng.gamma(0.8, 5.0, n) * (rng.random(n) < 0.07)
        return np.where(rr > 0, a, b)

    ra = np.round(draw_rain(rf), 1)
    event = np.zeros((T, S), int)
    for s in range(S):
        if names[s][1] == "公园":
            event[:, s] = (rng.random(T) < np.where(work, 0.03, 0.17))
        elif names[s][0] in ("人民广场地铁口", "金融街"):
            event[:, s] = rng.random(T) < 0.04
    metro = pd.Timestamp("2025-01-06")
    fee = pd.Timestamp("2024-10-21")
    grow = 0.16 * (1 - np.exp(-np.arange(T) / 260))

    def law(s, t, rain, state):
        nm, ty, B = names[s]
        w, h = work[t], hol[t]
        if ty == "地铁口":
            b = B * (1.0 if w else 0.62)
        elif ty == "写字楼":
            b = B * (1.0 if w else 0.22)
        elif ty == "居民区":
            b = B * (1.0 if w else 0.75)
        elif ty == "高校":
            b = B * ((1.0 if w else 0.8) if not vac[t] else 0.28)
        else:
            b = B * (0.55 if w else 1.45)
        b *= {0: 1.05, 4: 0.96}.get(int(dw[t]), 1.0) if w else 1.0
        b *= 1 + grow[t] + state
        if days[t] >= fee and ty in ("居民区", "地铁口"):         # 起步价上调，短途用户走掉一部分
            b *= 0.88
        T_ = tf[t]
        b -= B * (0.028 * max(T_ - 31, 0) + 0.017 * max(12 - T_, 0))
        if wind[t] >= 5:
            b -= 0.12 * B
        if days[t] >= metro and nm == "临湖地铁口":
            b += 62
        ev = event[t, s] * (55 if ty == "公园" else 30)
        if ty == "公园" and not w and 18 <= T_ <= 29:
            ev = ev + 0.35 * B
        hard = 0.42 if ty in ("公园",) else 0.60
        k = np.where(rain >= 10, hard - 0.22, np.where(rain >= 2.5, hard + 0.12, 1.0))
        return np.maximum((np.maximum(b, 0.06 * B) + ev) * k, 1.0)

    rho, sig = 0.94, 0.028
    x = ar_path(rng, T, rho, sig)
    mu = np.array([[law(s, t, ra[t], x[t]) for s in range(S)] for t in range(T)], float)
    sd = lambda m: 3 + 0.115 * m
    y = np.maximum(0, np.round(mu + sd(mu) * rng.normal(size=mu.shape))).astype(int)
    CU, CO = 3, 1
    g = ArGrid(rho, sig, n=81)
    p = g.p0.copy()
    pred = np.full((T, S), np.nan)
    rs = draw_rain(rf, MC)
    for t in range(T):
        p = g.step(p) if t else p
        if t >= test0:
            xs = rng.choice(g.x, MC, p=p)
            for s in range(S):
                m = law(s, t, rs[t], xs)
                pred[t, s] = np.quantile(np.maximum(0, np.round(m + sd(m) * rng.normal(size=MC))), CU / (CU + CO))
        ll = np.zeros(len(g.x))
        for s in range(S):
            m = law(s, t, np.full(len(g.x), ra[t]), g.x)
            ll += stats.norm.logpdf(y[t, s], m, sd(m))
        p = g.update(p, ll)
    t_, s_ = np.repeat(np.arange(T), S), np.tile(np.arange(S), T)
    tseen = np.round(tf, 1)
    df = pd.DataFrame({"日期": days[t_], "站点": [names[k][0] for k in s_], "站点类型": [names[k][1] for k in s_], "用车需求": y.ravel(),
                       "是否工作日": work[t_].astype(int), "学校是否放假": vac[t_].astype(int), "附近有活动": event.ravel(),
                       "预报最高气温": tseen[t_], "预报降雨毫米": rf[t_], "预报风力级": wind[t_],
                       "车锁批次": rng.choice(["L1", "L2", "L3"], T * S), "实际降雨毫米": ra[t_],
                       "平均骑行分钟": np.round(rng.normal(13, 1.6, T * S) + np.where(np.array([names[k][1] for k in s_]) == "公园", 9, 0), 1),
                       "当天报修车辆": rng.poisson(0.5 + 0.02 * y.ravel()), "_o": pred.ravel()})
    df.loc[rng.random(len(df)) < 0.008, "预报最高气温"] = np.nan
    ts = days[test0]
    hist = np.where(df["日期"] < ts)[0]
    bad = rng.choice(hist, 12, replace=False)
    v = df["用车需求"].values.copy()
    v[bad[:6]] = v[bad[:6]] * 10
    v[bad[6:]] = 0
    df["用车需求"] = v
    drop = rng.choice(np.setdiff1d(hist, bad), 40, replace=False)
    df = df.drop(index=drop).reset_index(drop=True)
    te = (df["日期"] >= ts).values
    d = df.loc[te, "用车需求"].values
    cost = lambda q: np.mean(CU * np.maximum(d - q, 0) + CO * np.maximum(q - d, 0))
    nv = lag_naive(df, "日期", ["站点"], "用车需求", [pd.Timedelta(days=7 * i) for i in (1, 2, 3)], te)
    ds = df["日期"].dt.strftime("%Y-%m-%d")
    save_ans(pd.DataFrame({"row_id": np.where(te)[0], "日期": ds[te], "站点": df.loc[te, "站点"],
                           "oracle": df.loc[te, "_o"].round(2)}), "bike_station_oracle.csv")
    out = df.drop(columns="_o")
    out["日期"] = ds
    save_csv(out, "bike_station")
    add_task("bike_station", "我们管共享单车，每天夜里要用货车把车拉到各个站点，给第二天早高峰用。摆少了有人扫不到车，摆多了占地方还要再拉走，少一辆比多一辆亏得多，请告诉我每个站点该摆多少辆。（没扫到车的人在手机上也留了记录，已经算进需求里。）",
             "用车需求", "日期", ["站点"], "stock", 1, 1, ["实际降雨毫米", "平均骑行分钟", "当天报修车辆"],
             "cost: mean over rows of 3*max(d-q,0) + 1*max(q-d,0), d = the target column (demand is fully recorded, no sold-out)",
             {"split": "last 20% of dates", "test_start": ts.strftime("%Y-%m-%d"), "test_end": days[-1].strftime("%Y-%m-%d"),
              "n_rows": int(te.sum())},
             "同站点上周同一天的用车需求", cost(nv), cost(df.loc[te, "_o"].values), len(out), under=CU, over=CO)
    NOTES["bike_station"] = """以加法为主 + 下雨门槛 + 全城共同的最近状态。
- 各类站点的工作日/休息日基数不同：写字楼周末只剩两成，公园周末近三倍，高校放假只剩不到三成。周一略高、周五略低。
- 气温：高于 31 度每度减基数的 2.8%，低于 12 度每度减 1.7%；风力 5 级以上减 12%；公园在休息日且 18 到 29 度时再加 35%。
- 附近有活动：公园 +55，其余 +30。
- 实际降雨 ≥2.5 毫米时打折（公园 0.54，其余 0.72），≥10 毫米再低（0.20 / 0.38）。预报有雨时 15% 不下；预报无雨时 7% 会下。
- 全城有缓慢增长（逐渐变平，上限约 16%），再加一个全城共享的日 AR(1) 状态（系数 0.94）。
- 2024-10-21 起步价上调：居民区、地铁口基数 ×0.88。2025-01-06 临湖地铁口开了新出口：+62。
- 噪声：正态，标准差 3 + 11.5%×均值。
- 无用列：车锁批次。实际降雨、骑行分钟、报修车辆是当天结果。历史里 6 行多一个 0、6 行漏记为 0，40 行缺失；预报气温约 0.8% 缺失。
- oracle：已知参数，用 16 个站点共同滤波估全城状态，对降雨误差做蒙特卡洛，取 0.75 分位。"""


def write_readme():
    s = ["# 第三套盲测题：内部规律和打分办法（比赛结束前请勿打开）", "",
         "由 generate.py 生成（固定种子，可重复）。所有录入错误里，目标列的错误只出现在历史部分，测试期的目标列是干净的；说明列的错误和缺失在测试期也会有。",
         "row_id 一律是该题 csv 的数据行位置（从 0 开始，不含表头）。flower_shop_true_demand.csv 覆盖全部行；各 oracle 文件只含测试行。", "",
         "| 题名 | 类型 | 行数 | 测试行数 | 最简单做法 | naive | oracle |", "|---|---|---|---|---|---|---|"]
    for t in TASKS:
        s.append(f"| {t['name']} | {t['kind']} | {t['rows']} | {t['eval']['n_rows']} | {t['naive_rule']} | {t['naive_loss']} | {t['oracle_loss']} |")
    s += ["", "时间题：每次只能用本块开始以前的数据（late 列在本块内不可见），预测完一块再放出这一块的结果。naive 遇到历史行缺失时再往前找一期。", ""]
    for t in TASKS:
        s += [f"## {t['name']}（{t['kind']}）", "", f"题目：{t['problem']}", "", f"打分：{t['loss']}", "", NOTES[t["name"]], ""]
    with open(os.path.join(DATA, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(s))


if __name__ == "__main__":
    for fn in (make_flower, make_clinic, make_water, make_renew, make_leads, make_return, make_car, make_bike):
        fn()
        t = TASKS[-1]
        print(t["name"], t["kind"], t["rows"], t["eval"]["n_rows"], t["naive_loss"], t["oracle_loss"], flush=True)
    with open(os.path.join(DATA, "tasks.json"), "w", encoding="utf-8") as fh:
        json.dump(TASKS, fh, ensure_ascii=False, indent=2)
    write_readme()
