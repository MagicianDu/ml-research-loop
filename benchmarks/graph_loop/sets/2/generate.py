# -*- coding: utf-8 -*-
"""第二套盲测题生成脚本。固定种子，重复运行得到同样的文件。
用法：python generate.py          生成全部数据并自查
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
ANS = os.path.join(DATA, "answers")
os.makedirs(ANS, exist_ok=True)
SEED = 20261225
TASKS = []


def rng_for(k):
    return np.random.default_rng([SEED, k])


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def nb(rng, mu, k):
    """均值 mu、方差 mu+mu^2/k 的计数"""
    return rng.poisson(rng.gamma(k, np.maximum(mu, 1e-9) / k))


def ar1(rng, n, phi, sd):
    e = rng.normal(0, sd, n)
    x = np.zeros(n)
    x[0] = e[0] / np.sqrt(1 - phi ** 2)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def logloss(P, yi):
    return float(-np.log(np.clip(P[np.arange(len(yi)), yi], 1e-6, 1)).mean())


def pin(d, q, cu, co):
    return float((cu * np.maximum(d - q, 0) + co * np.maximum(q - d, 0)).mean())


def drange(s, e):
    return pd.date_range(s, e)


HOL = pd.DatetimeIndex(np.concatenate([drange(a, b).values for a, b in [
    ("2023-09-29", "2023-10-06"), ("2024-01-01", "2024-01-01"), ("2024-02-10", "2024-02-17"),
    ("2024-04-04", "2024-04-06"), ("2024-05-01", "2024-05-05"), ("2024-06-08", "2024-06-10"),
    ("2024-09-15", "2024-09-17"), ("2024-10-01", "2024-10-07"), ("2025-01-01", "2025-01-01"),
    ("2025-01-28", "2025-02-04"), ("2025-04-04", "2025-04-06"), ("2025-05-01", "2025-05-05"),
    ("2025-05-31", "2025-06-02"), ("2025-10-01", "2025-10-08")]]))
MAKEUP = pd.DatetimeIndex(["2023-10-07", "2023-10-08", "2024-02-04", "2024-02-18", "2024-04-07", "2024-04-28",
                           "2024-05-11", "2024-09-14", "2024-09-29", "2024-10-12", "2025-01-26", "2025-02-08",
                           "2025-04-27", "2025-09-28", "2025-10-11"])
SCHOOL_OFF = [("2023-07-08", "2023-08-31"), ("2024-01-20", "2024-02-24"), ("2024-07-06", "2024-08-30"),
              ("2025-01-14", "2025-02-15"), ("2025-07-05", "2025-08-31")]


def school_off(d):
    f = np.zeros(len(d), bool)
    for a, b in SCHOOL_OFF:
        f |= (d >= a) & (d <= b)
    return f


def city_temp(rng, dates, mean=17.0, amp=12.0):
    doy = dates.day_of_year.values
    return mean - amp * np.cos(2 * np.pi * (doy - 20) / 365.25) + ar1(rng, len(dates), 0.75, 1.9)


def rain_forecast(rng, dates, p_wet=0.42, p_dry=0.22, scale=9.0):
    """逐日预报雨量：有干湿连续性，夏天更大"""
    n = len(dates)
    f = np.zeros(n)
    wet = False
    summer = 1 + 0.7 * np.sin(2 * np.pi * (dates.day_of_year.values - 110) / 365.25)
    for i in range(n):
        wet = rng.random() < (p_wet if wet else p_dry)
        if wet:
            f[i] = rng.gamma(0.9, scale * max(summer[i], 0.3))
    return np.round(f, 1)


def rain_actual_given(rng, f):
    """预报给定后的实际雨量：多数按比例偏差，偶尔空报或漏报"""
    f = np.asarray(f, float)
    u = rng.random(f.shape)
    a = f * np.exp(rng.normal(-0.05, 0.40, f.shape))
    a = np.where((f > 0) & (u < 0.12), 0.0, a)
    a = np.where((f == 0) & (u < 0.05), rng.gamma(1.0, 4.0, f.shape), a)
    return np.round(a, 1)


def save(name, df, oracle, task):
    df.to_csv(os.path.join(DATA, f"{name}.csv"), index=False)
    oracle.to_csv(os.path.join(ANS, f"{name}_oracle.csv"), index=False)
    base = {"name": name, "file": f"data/{name}.csv", "problem": None, "target": None, "time": None, "keys": [],
            "kind": None, "lead": 1, "span": 1, "late": [], "under_cost": None, "over_cost": None, "capacity": None,
            "pool": None, "sold_out": None}
    tail = {"oracle_file": f"data/answers/{name}_oracle.csv", "rows": int(len(df))}
    t = {**base, **task, **tail}
    for k in ("naive_loss", "oracle_loss", "oracle_loss_expected"):
        if k in t:
            t[k] = round(float(t[k]), 5)
    TASKS.append(t)


def drop_train_rows(rng, df, is_test, frac):
    """只在训练期随机缺掉少量行"""
    kill = (~is_test) & (rng.random(len(df)) < frac)
    return ~kill


def lag_lookup(df, keys, time, target, delta, fallback):
    """按 keys+time 找 delta 之前的记录；缺行时再往前找一次，还没有就用 fallback"""
    s = df.set_index(keys + [time])[target]
    s = s[~s.index.duplicated()]
    out = np.full(len(df), np.nan)
    for m in (1, 2, 3):
        idx = pd.MultiIndex.from_arrays([df[k] for k in keys] + [df[time] - delta * m])
        v = s.reindex(idx).values.astype(float)
        out = np.where(np.isnan(out), v, out)
    return np.where(np.isnan(out), fallback, out)


# ---------------------------------------------------------------- 1 快递件量
def parcel_volume():
    rng = rng_for(1)
    n = 910
    dates = pd.date_range("2023-07-03", periods=n)
    ntest = 182
    test_start = dates[n - ntest]
    dow = dates.day_of_week.values
    t = np.arange(n)
    # 平台活动力度 0~3，提前公布
    s = np.zeros(n + 6, int)
    ext = pd.date_range("2023-06-27", periods=n + 6)
    for i, d in enumerate(ext):
        md = (d.month, d.day)
        if d.month == 11 and d.day <= 11:
            s[i] = 3 if d.day in (1, 11) else 1
        elif d.month == 6 and d.day <= 18:
            s[i] = 3 if d.day in (1, 18) else 1
        elif md in ((12, 12), (3, 8), (9, 9)):
            s[i] = 2
        elif d.month == 1 and 5 <= d.day <= 12:
            s[i] = 1
        elif rng.random() < 0.05:
            s[i] = rng.choice([1, 2], p=[0.7, 0.3])
    g = np.array([0, 0.12, 0.45, 1.30])[s]
    w = [0.0, 0.30, 0.36, 0.22, 0.12]
    push = sum(w[k] * g[6 - k:n + 6 - k] for k in range(5))
    strength = s[6:]
    temp = city_temp(rng, dates)
    rain = rain_forecast(rng, dates)
    hol = dates.isin(HOL)
    mk = dates.isin(MAKEUP)
    off = school_off(dates)
    kind_day = np.where(hol, "法定假日", np.where(mk, "调休上班", np.where(dow >= 5, "周末", "工作日")))
    work = (kind_day == "工作日") | (kind_day == "调休上班")
    cny = np.ones(n)
    for a in ("2024-02-10", "2025-01-29"):
        k = (dates - pd.Timestamp(a)).days.values
        cny = np.where((k >= -8) & (k < -2), 0.72, cny)
        cny = np.where((k >= -2) & (k <= 4), 0.18, cny)
        cny = np.where((k > 4) & (k <= 8), 0.55, cny)
        cny = np.where((k > 8) & (k <= 16), 1.22, cny)
    day_noise = rng.normal(0, 0.045, n)
    sites = [("城东一部", "社区", 620, 0.16), ("城东二部", "社区", 430, 0.10), ("湖滨部", "社区", 780, 0.05),
             ("金融街部", "写字楼", 560, 0.12), ("科技园部", "写字楼", 840, 0.24), ("大学城部", "校园", 690, 0.08),
             ("小商品城部", "批发市场", 1450, 0.02), ("建材市场部", "批发市场", 510, -0.06)]
    wk = {"社区": [1.02, 1.05, 1.03, 1.0, 0.98, 0.97, 0.90], "写字楼": [1.12, 1.10, 1.06, 1.04, 1.0, 0.42, 0.30],
          "校园": [1.08, 1.04, 1.0, 1.0, 1.02, 0.95, 0.86], "批发市场": [1.15, 1.05, 1.0, 1.0, 1.06, 0.92, 0.70]}
    sens = {"社区": 1.0, "写字楼": 0.65, "校园": 1.25, "批发市场": 0.22}
    frames = []
    for j, (nm, tp, b, gr) in enumerate(sites):
        W = np.array(wk[tp])
        f = np.where(work, W[np.minimum(dow, 4)], W[dow])
        if tp == "写字楼":
            f = np.where(hol, 0.33, f)
        else:
            f = np.where(hol, 0.86, f)
        season = 1 + 0.07 * np.cos(2 * np.pi * (dates.day_of_year.values - 335) / 365.25)
        mu = b * np.exp(gr * t / 365) * f * season * cny * (1 + sens[tp] * push)
        if tp == "校园":
            mu = mu * np.where(off, 0.24, 1.0)
        mu = mu * np.where(rain > 25, 0.90, 1.0)
        comp = np.full(n, [1, 2, 0, 1, 1, 2, 3, 1][j])
        if nm == "湖滨部":
            z = dates >= "2025-03-10"
            comp = comp + z
            mu = mu * np.where(z, 0.74, 1)
        if nm == "金融街部":
            z = dates >= "2024-05-20"
            comp = comp + z
            mu = mu * np.where(z, 0.80, 1)
        if nm == "城东一部":
            mu = mu * np.where(dates >= "2025-04-14", 0.66, 1)
        y = np.round(mu * np.exp(day_noise + rng.normal(0, 0.085, n)))
        staff = np.maximum(1, np.round(y / 115 + rng.normal(0, 0.7, n)))
        compl = rng.poisson(0.004 * y * np.where(rain > 10, 1.8, 1) + 0.3)
        score = np.round(np.clip(4.5 + ar1(rng, n, 0.95, 0.04), 3.5, 5), 1)
        frames.append(pd.DataFrame({
            "日期": dates, "网点": nm, "网点类型": tp, "日子类型": kind_day, "平台活动力度": strength,
            "学校是否放假": off.astype(int), "附近竞品网点数": comp, "预报最高气温": np.round(temp + 4, 1),
            "预报降雨毫米": rain, "网点评分": score, "当天出勤人数": staff.astype(int), "当天投诉件数": compl,
            "到件量": y.astype(int), "_mu": mu}))
    df = pd.concat(frames).sort_values(["日期", "网点"], kind="stable").reset_index(drop=True)
    te = (df["日期"] >= test_start).values
    df = df[drop_train_rows(rng, df, te, 0.012)].reset_index(drop=True)
    te = (df["日期"] >= test_start).values
    tr = np.flatnonzero(~te)
    bad = rng.choice(tr, 24, replace=False)
    df.loc[bad[:12], "到件量"] *= 10
    df.loc[bad[12:], "到件量"] = 0
    df.loc[rng.random(len(df)) < 0.015, "预报最高气温"] = np.nan
    df.loc[rng.random(len(df)) < 0.02, "网点评分"] = np.nan
    nv = lag_lookup(df, ["网点"], "日期", "到件量", pd.Timedelta(days=7), df["到件量"].median())
    y = df["到件量"].values
    orc = np.round(df["_mu"].values, 2)
    row = np.flatnonzero(te)
    out = df.drop(columns="_mu").assign(日期=df["日期"].dt.strftime("%Y-%m-%d"))
    save("parcel_volume", out, pd.DataFrame({"row_id": row, "oracle_prediction": orc[te]}), {
        "problem": "我们公司管着八个快递网点，每周日晚上要把下一周七天每个网点每天大概到多少件定下来，好安排人手和车，请帮我报出来。",
        "target": "到件量", "time": "日期", "keys": ["网点"], "kind": "number", "lead": 1, "span": 7,
        "late": ["当天出勤人数", "当天投诉件数"],
        "loss": "absolute error: mean over rows of |y - prediction|",
        "eval": {"split": "last 20% of dates, consecutive non-overlapping 7-day blocks",
                 "test_start": str(test_start.date()), "test_end": str(dates[-1].date()), "blocks": ntest // 7,
                 "n_rows": int(te.sum()), "note": "each block is predicted with data up to the day before the block starts"},
        "naive_rule": "同网点上周同一天的到件量",
        "naive_loss": np.abs(y - nv)[te].mean(), "oracle_loss": np.abs(y - orc)[te].mean()})


# ---------------------------------------------------------------- 2 网约车需求（英文列名）
def ride_demand():
    rng = rng_for(2)
    nd, ntd, span = 200, 40, 4
    H = nd * 24
    ts = pd.date_range("2025-03-03", periods=H, freq="h")
    day = ts.normalize()
    hour, dow = ts.hour.values, ts.day_of_week.values
    test0 = (nd - ntd) * 24
    hol = day.isin(HOL)
    free = (dow >= 5) | hol
    dts = pd.date_range("2025-03-03", periods=nd)
    temp = np.repeat(city_temp(rng, dts), 24) + 4.0 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 0.5, H)
    # 逐小时降雨预报：一段一段的
    rf = np.zeros(H)
    i = 0
    while i < H:
        i += int(rng.exponential(46)) + 1
        L = int(rng.integers(2, 11))
        if i < H:
            seg = rng.gamma(1.3, 2.6) * np.sin(np.linspace(0.4, np.pi - 0.4, L)) * rng.uniform(0.7, 1.3, L)
            rf[i:i + L] = seg[:len(rf[i:i + L])]
        i += L
    rf = np.round(rf, 1)
    ra = rain_actual_given(rng, rf)
    fare = np.where(ts >= "2025-06-16", 14.0, 12.0)
    fare_eff = np.where(ts >= "2025-06-16", 0.87, 1.0)
    coupon = np.zeros(H, int)
    for d in rng.choice(nd, 26, replace=False):
        coupon[d * 24 + 10:d * 24 + 22] = 1

    def bump(h, c, w):
        z = np.minimum(np.abs(h - c), 24 - np.abs(h - c))
        return np.exp(-0.5 * (z / w) ** 2)

    prof = {
        "cbd": np.where(free, 14 + 40 * bump(hour, 14, 4) + 38 * bump(hour, 20, 2.5),
                        10 + 135 * bump(hour, 8.5, 1.3) + 62 * bump(hour, 13, 2.5) + 170 * bump(hour, 18.5, 1.7)),
        "residential": np.where(free, 10 + 66 * bump(hour, 11, 3.2) + 58 * bump(hour, 18, 3),
                                9 + 128 * bump(hour, 7.6, 1.2) + 34 * bump(hour, 13, 3) + 80 * bump(hour, 19.5, 2)),
        "rail_station": 22 + 60 * bump(hour, 10, 3) + 74 * bump(hour, 17, 3.2) + 48 * bump(hour, 22, 1.4)
                        + np.where((dow == 4) | (dow == 6), 46 * bump(hour, 19, 2.5), 0),
        "bar_street": 5 + 26 * bump(hour, 13, 3) + np.where((dow == 4) | (dow == 5), 150, 72) * bump(hour, 23, 1.8)
                      + np.where((dow == 5) | (dow == 6), 70, 24) * bump(hour, 1, 1.2)}
    zones = list(prof)
    rush = ((hour >= 7) & (hour <= 9)) | ((hour >= 17) & (hour <= 20))
    PHI, K = 0.82, 55.0

    def rainfx(r, h):
        up = np.minimum(r, 5) / 5 * np.where(rush[h], 0.62, 0.34)
        return (1 + up) * np.where(r > 14, 0.62, 1.0)

    frames = []
    for z in zones:
        ev = np.zeros(H)
        nev = {"cbd": 14, "residential": 0, "rail_station": 10, "bar_street": 22}[z]
        for d in rng.choice(nd, nev, replace=False):
            ev[d * 24 + int(rng.choice([20, 21, 22]))] = np.round(rng.uniform(1500, 9000), -2)
        ev_add = 0.016 * ev + 0.007 * np.r_[0, ev[:-1]]
        m0 = prof[z] * fare_eff * np.where(coupon == 1, 1.16, 1.0) * (1 + 0.010 * np.maximum(temp - 30, 0))
        m0 = m0 * np.where(hol & (z == "rail_station"), 1.35, 1.0)
        m = m0 * rainfx(ra, np.arange(H)) + ev_add
        y = np.zeros(H, int)
        x = 0.0
        for h in range(H):
            y[h] = nb(rng, m[h] * np.exp(PHI * x), K)
            x = np.log((y[h] + 1) / (m[h] + 1))
        # 参考答案：每个区块开始时已知上一小时，往后模拟四小时取中位数
        orc = np.full(H, np.nan)
        S = 1500
        st = np.arange(test0, H, span)
        xs = np.repeat(np.log((y[st - 1] + 1) / (m[st - 1] + 1))[:, None], S, 1)
        for k in range(span):
            h = st + k
            r = rain_actual_given(rng, np.repeat(rf[h][:, None], S, 1))
            mm = m0[h][:, None] * rainfx(r, h[:, None]) + ev_add[h][:, None]
            ys = nb(rng, mm * np.exp(PHI * xs), K)
            orc[h] = np.median(ys, axis=1)
            xs = np.log((ys + 1) / (mm + 1))
        drv = np.round(0.42 * y + 9 + rng.normal(0, 3, H)).clip(1)
        wait = np.round(3 + 5.5 * y / (drv * 2.4 + 6) + 0.12 * ra + rng.normal(0, 0.6, H), 1).clip(0.5)
        frames.append(pd.DataFrame({
            "timestamp": ts, "zone": z, "is_holiday": hol.astype(int), "temp_forecast_c": np.round(temp, 1),
            "rain_forecast_mm": rf, "event_attendance": ev.astype(int), "coupon_on": coupon, "base_fare": fare,
            "app_build": rng.integers(410, 429, H), "actual_rain_mm": ra, "active_drivers": drv.astype(int),
            "avg_wait_min": wait, "ride_requests": y, "_o": orc, "_h": np.arange(H)}))
    df = pd.concat(frames).sort_values(["timestamp", "zone"], kind="stable").reset_index(drop=True)
    te = (df["_h"] >= test0).values
    df = df[drop_train_rows(rng, df, te, 0.006)].reset_index(drop=True)
    te = (df["_h"] >= test0).values
    for h0 in rng.choice(np.arange(200, test0 - 200), 7, replace=False):  # 系统故障，记成 0
        df.loc[df["_h"].between(h0, h0 + 2), "ride_requests"] = 0
    df.loc[rng.random(len(df)) < 0.01, "temp_forecast_c"] = np.nan
    y = df["ride_requests"].values
    nv = lag_lookup(df, ["zone"], "timestamp", "ride_requests", pd.Timedelta(days=7), df["ride_requests"].median())
    orc = df["_o"].values
    row = np.flatnonzero(te)
    out = df.drop(columns=["_o", "_h"]).assign(timestamp=df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"))
    save("ride_demand", out, pd.DataFrame({"row_id": row, "oracle_prediction": orc[te]}), {
        "problem": "我们做网约车调度，每四个小时要提前估一次接下来四个小时每个片区每小时有多少人叫车，好把司机往那边引，请帮我报出来。",
        "target": "ride_requests", "time": "timestamp", "keys": ["zone"], "kind": "number", "lead": 1, "span": span,
        "late": ["actual_rain_mm", "active_drivers", "avg_wait_min"],
        "loss": "absolute error: mean over rows of |y - prediction|",
        "eval": {"split": "last 20% of time, consecutive non-overlapping 4-hour blocks starting at 00/04/08/12/16/20",
                 "test_start": str(ts[test0]), "test_end": str(ts[-1]), "blocks": ntd * 24 // span,
                 "n_rows": int(te.sum()), "note": "each block is predicted with data up to the hour before the block starts"},
        "naive_rule": "同片区上周同一天同一小时的叫车数",
        "naive_loss": np.abs(y - nv)[te].mean(), "oracle_loss": np.abs(y - orc)[te].mean()})


# ---------------------------------------------------------------- 3 农产品到货损耗（没有时间）
def produce_loss():
    rng = rng_for(3)
    n = 3000
    cats = ["草莓", "叶菜", "番茄", "葡萄", "苹果", "土豆"]
    c = rng.choice(6, n, p=[0.14, 0.24, 0.20, 0.14, 0.16, 0.12])
    origin = rng.choice(["本地", "山东", "云南", "陕西", "海南", "河北"], n, p=[0.2, 0.24, 0.16, 0.14, 0.1, 0.16])
    km0 = pd.Series(origin).map({"本地": 60, "山东": 620, "云南": 2100, "陕西": 1150, "海南": 2300, "河北": 320}).values
    km = np.round(km0 * rng.lognormal(0, 0.18, n))
    truck = np.where(km > 900, rng.choice(["冷藏车", "保温车", "普通车"], n, p=[0.62, 0.28, 0.10]),
                     rng.choice(["冷藏车", "保温车", "普通车"], n, p=[0.30, 0.33, 0.37]))
    hours = np.round(km / rng.normal(62, 6, n).clip(45) + rng.gamma(2, 1.3, n), 1)
    outside = rng.uniform(2, 36, n)
    temp = np.where(truck == "冷藏车", 4 + rng.gamma(2, 1.0, n) + 0.05 * outside,
                    np.where(truck == "保温车", 6 + 0.42 * outside + rng.normal(0, 1.8, n),
                             1.5 + 0.90 * outside + rng.normal(0, 1.8, n)))
    temp = np.round(np.clip(temp, -2, 40), 1)
    wait = np.round(rng.gamma(2.2, 2.6, n), 1)
    pre = np.where(rng.random(n) < 0.42, 0.0, np.round(rng.gamma(3, 1.3, n), 1))
    pack = rng.choice(["泡沫箱", "纸箱", "塑料筐"], n, p=[0.28, 0.42, 0.30])
    layer = rng.integers(3, 13, n)
    ton = np.round(rng.uniform(1.5, 18, n), 1)
    moist = np.round(rng.normal(84, 7, n).clip(50, 99))
    drv = rng.integers(1, 26, n)
    plate = rng.integers(0, 10, n)
    k = np.array([0.0105, 0.0078, 0.0036, 0.0050, 0.0011, 0.0008])[c]
    q10 = np.array([2.9, 2.6, 2.1, 2.4, 1.9, 1.7])[c]
    decay = k * (hours + 0.8 * wait) * q10 ** ((temp - 5) / 10) * (1 - 0.38 * (1 - np.exp(-pre / 2.0)))
    rot = 62 * (1 - np.exp(-decay ** 1.15))
    lim = pd.Series(pack).map({"泡沫箱": 9, "纸箱": 6, "塑料筐": 8}).values
    soft = np.array([1.5, 0.8, 1.0, 1.2, 0.35, 0.15])[c]
    crush = soft * np.maximum(layer - lim, 0) * (0.55 + 0.45 * np.minimum(km / 1000, 2))
    chill = np.where((c == 2) & (temp < 8), 0.75 * (8 - temp) * np.minimum(hours / 20, 1.5), 0)
    dry = np.where((c == 1) & (moist < 80), 0.16 * (80 - moist), 0)
    mu = 0.7 + rot + crush + chill + dry
    y = np.round(np.clip(mu * np.exp(rng.normal(0, 0.17, n)) + rng.normal(0, 0.25, n), 0, 95), 2)
    r_temp, r_hours = temp.copy(), hours.copy()
    b = rng.choice(n, 40, replace=False)
    r_temp[b[:22]] = np.round(temp[b[:22]] * 1.8 + 32, 1)   # 记成华氏度
    r_hours[b[22:]] = np.round(hours[b[22:]] * 60)          # 记成分钟
    df = pd.DataFrame({
        "批次编号": [f"PC{100000 + i}" for i in range(n)], "品类": np.array(cats)[c], "产地": origin, "运输方式": truck,
        "路程公里": km.astype(int), "在途小时": r_hours, "途中平均温度": r_temp, "车厢湿度": moist, "采收到装车小时": wait,
        "预冷小时": pre, "包装方式": pack, "堆码层数": layer, "装载吨数": ton, "司机驾龄": drv, "车牌尾号": plate,
        "损耗率": y})
    df.loc[rng.random(n) < 0.03, "车厢湿度"] = np.nan
    df.loc[rng.random(n) < 0.04, "采收到装车小时"] = np.nan
    te = np.zeros(n, bool)
    te[rng.choice(n, n // 5, replace=False)] = True
    row = np.flatnonzero(te)
    med = df[~te].groupby("品类")["损耗率"].median()
    nv = df["品类"].map(med).values
    save("produce_loss", df, pd.DataFrame({"row_id": row, "oracle_prediction": np.round(mu[te], 4)}), {
        "problem": "我做生鲜批发，每车货到之前想按它的品种、路程、温度这些条件，估一估到货时会坏掉百分之几，好跟供货方谈价钱。",
        "target": "损耗率", "keys": ["批次编号"], "kind": "number", "lead": 0, "span": 1,
        "loss": "absolute error: mean over rows of |y - prediction|",
        "eval": {"split": "random 20% of rows; row_ids are 0-based data-row positions in the CSV", "n_rows": len(row),
                 "row_ids": row.tolist()},
        "naive_rule": "同品类的损耗率中位数",
        "naive_loss": np.abs(y - nv)[te].mean(), "oracle_loss": np.abs(y - mu)[te].mean()})


# ---------------------------------------------------------------- 4 贷款逾期（两类，英文列名）
def loan_overdue():
    rng = rng_for(4)
    n = 6000
    age = np.round(np.clip(rng.gamma(9, 2.0, n) + 19, 20, 66)).astype(int)
    job = rng.choice(["salaried", "self_employed", "freelance", "civil_servant"], n, p=[0.55, 0.20, 0.15, 0.10])
    jl = pd.Series(job).map({"salaried": 0, "self_employed": 0.12, "freelance": -0.22, "civil_servant": 0.08}).values
    income = np.round(np.exp(rng.normal(8.95 + jl + 0.008 * (age - 35), 0.42)), -1)
    amount = np.round(np.exp(rng.normal(10.4 + 0.45 * (np.log(income) - 8.95), 0.55)), -2).clip(3000, 300000)
    term = rng.choice([6, 12, 24, 36], n, p=[0.12, 0.38, 0.30, 0.20])
    other = np.round(income * rng.beta(1.6, 6, n), -1)
    tenure = np.round(rng.gamma(1.4, 28, n)).clip(0, (age - 18) * 12).astype(int)
    inq = nb(rng, np.full(n, 2.1), 1.4)
    pdc = nb(rng, np.full(n, 0.45), 0.6).clip(0, 9)
    home = rng.choice(["own", "mortgage", "rent", "family"], n, p=[0.24, 0.30, 0.32, 0.14])
    chan = rng.choice(["app", "branch", "agent"], n, p=[0.55, 0.22, 0.23])
    purpose = rng.choice(["consumer", "renovation", "education", "turnover"], n, p=[0.48, 0.2, 0.12, 0.2])
    hr = np.where(rng.random(n) < 0.08, rng.integers(0, 6, n), rng.integers(7, 24, n))
    tail = rng.integers(0, 10, n)
    rate = np.where(chan == "agent", 0.012, 0.0095)
    inst = amount * rate / (1 - (1 + rate) ** -term.astype(float))
    burden = (inst + other) / income
    z = -3.35 + 5.2 * np.clip(burden - 0.38, 0, 0.55) + 0.62 * np.sqrt(pdc) + np.where(inq >= 5, 0.85, 0.05 * inq)
    z += np.where(job == "freelance", 0.35, np.where(job == "civil_servant", -0.6, 0))
    z += np.where((tenure < 12) & np.isin(job, ["salaried", "freelance"]), 0.55, 0)
    z += 0.0016 * (age - 41) ** 2 * np.where(age < 41, 1.0, 0.45)
    z += np.where((home == "rent") & (purpose == "turnover"), 0.75, 0) + np.where(home == "own", -0.35, 0)
    z += np.where(hr < 6, 0.50, 0) + np.where(chan == "agent", 0.30, 0)
    miss = rng.random(n) < np.where(chan == "agent", 0.09, 0.03)
    z += np.where(miss, 0.45, 0)
    p = sig(z)
    y = (rng.random(n) < p).astype(int)
    r_inc = income.astype(float).copy()
    bad = rng.choice(n, 36, replace=False)
    r_inc[bad[:20]] = np.round(income[bad[:20]] * 12)       # 填成年收入
    r_inc[bad[20:]] = np.round(income[bad[20:]] / 1000, 1)  # 填成千元
    r_inc[miss] = np.nan
    r_ten = tenure.astype(float)
    r_ten[rng.random(n) < 0.025] = np.nan
    df = pd.DataFrame({
        "loan_id": [f"L{700000 + i}" for i in range(n)], "age": age, "job_type": job, "monthly_income": r_inc,
        "loan_amount": amount.astype(int), "term_months": term, "other_monthly_debt": other.astype(int),
        "months_at_job": r_ten, "inquiries_6m": inq, "past_due_count": pdc, "home_status": home, "channel": chan,
        "purpose": purpose, "apply_hour": hr, "phone_tail": tail, "overdue": y})
    te = np.zeros(n, bool)
    te[rng.choice(n, n // 5, replace=False)] = True
    row = np.flatnonzero(te)
    P = np.c_[1 - p, p]
    b = y[~te].mean()
    save("loan_overdue", df, pd.DataFrame({"row_id": row, "p_overdue": np.round(p[te], 6)}), {
        "problem": "我们放小额贷款，客户来申请的时候，想知道这个人以后逾期不还的可能性有多大，好决定批不批、批多少。",
        "target": "overdue", "keys": ["loan_id"], "kind": "class", "lead": 0, "span": 1,
        "loss": "log loss: mean of -[y ln p + (1-y) ln(1-p)], natural log",
        "eval": {"split": "random 20% of rows; row_ids are 0-based data-row positions in the CSV", "n_rows": len(row),
                 "row_ids": row.tolist()},
        "naive_rule": "每个人都报历史平均逾期率",
        "naive_loss": logloss(np.tile([1 - b, b], (te.sum(), 1)), y[te]), "oracle_loss": logloss(P[te], y[te])})


# ---------------------------------------------------------------- 5 工单分派（五类）
def ticket_route():
    rng = rng_for(5)
    n = 4200
    teams = ["物流组", "维修组", "技术组", "账务组", "投诉组"]
    prods = ["冰箱洗衣机", "空调", "厨房小电", "智能门锁", "摄像头", "扫地机器人"]
    pr = rng.choice(6, n, p=[0.2, 0.18, 0.22, 0.13, 0.12, 0.15])
    chan = rng.choice(["电话", "微信", "网页", "邮件"], n, p=[0.36, 0.36, 0.2, 0.08])
    days = np.round(np.where(rng.random(n) < 0.4, rng.gamma(1.6, 3.5, n), rng.gamma(1.3, 170, n))).clip(0, 1500)
    price = np.round(np.exp(np.array([8.1, 8.2, 5.8, 7.1, 5.9, 7.6])[pr] + rng.normal(0, 0.35, n)))
    paid = np.where(rng.random(n) < np.where(days < 5, 0.72, 0.965), "已付清", "分期中")
    level = rng.choice(["普通", "银卡", "金卡"], n, p=[0.68, 0.22, 0.10])
    urge = nb(rng, np.where(days > 5, 0.65, 0.9), 0.8).clip(0, 9)
    recent = rng.poisson(0.7, n) + (rng.random(n) < 0.06) * rng.integers(2, 6, n)
    words = np.round(rng.lognormal(3.7, 0.65, n)).clip(3, 900)
    att = np.where(chan == "电话", 0, rng.poisson(0.9, n))
    has = rng.random(n) < np.array([0.16, 0.24, 0.05, 0.42, 0.38, 0.40])[pr]
    fam = rng.choice([1, 2, 3], n, p=[0.45, 0.38, 0.17])
    code = np.where(has, [f"E{f}{d:02d}" for f, d in zip(fam, rng.integers(1, 9, n))], "")
    hr = rng.integers(7, 24, n)
    agent = rng.integers(101, 140, n)
    smart = pr >= 3
    ship = np.array([12, 14, 5, 7, 5, 6])[pr]   # 到货安装周期
    P = np.zeros((n, 5))
    angry = (urge >= 3) | ((recent >= 4) & (level != "普通"))
    for i in range(n):
        if angry[i]:
            q = [0.09, 0.08, 0.06, 0.05, 0.72] if level[i] != "普通" else [0.15, 0.13, 0.09, 0.06, 0.57]
        elif has[i] and fam[i] == 3:
            q = [0.02, 0.05, 0.13, 0.77, 0.03]
        elif has[i] and fam[i] == 1:
            q = [0.01, 0.10, 0.84, 0.02, 0.03] if smart[i] else [0.02, 0.55, 0.36, 0.03, 0.04]
        elif has[i]:
            q = [0.05, 0.38, 0.50, 0.02, 0.05] if smart[i] and days[i] < 30 else [0.01, 0.82, 0.11, 0.02, 0.04]
        elif days[i] <= ship[i]:
            q = [0.78, 0.05, 0.08, 0.06, 0.03]
        elif paid[i] == "分期中":
            q = [0.04, 0.12, 0.10, 0.70, 0.04]
        elif smart[i]:
            w = 1 / (1 + np.exp(-(np.log(words[i]) - 3.7) * 2.2))
            q = [0.04, 0.18 + 0.38 * (1 - w), 0.24 + 0.40 * w, 0.06, 0.06]
        else:
            o = 1 / (1 + np.exp(-(days[i] - 200) / 60))
            q = [0.08 * (1 - o) + 0.02, 0.48 + 0.30 * o, 0.10, 0.20 * (1 - o) + 0.04, 0.06]
        q = np.array(q)
        if att[i] >= 2:
            q = q * [0.8, 1.5, 1.2, 0.8, 1.0]
        if chan[i] == "电话":
            q = q * [1.25, 1.0, 0.75, 0.9, 1.35]
        P[i] = q / q.sum()
    yi = (rng.random(n)[:, None] > np.cumsum(P, 1)).sum(1).clip(0, 4)
    r_days = days.copy()
    r_days[rng.choice(n, 16, replace=False)] = -1
    r_price = price.copy()
    ix = rng.choice(n, 14, replace=False)
    r_price[ix] = r_price[ix] * 100
    df = pd.DataFrame({
        "工单编号": [f"GD{2400000 + i}" for i in range(n)], "提交渠道": chan, "产品线": np.array(prods)[pr],
        "距下单天数": r_days.astype(int), "订单金额": r_price, "付款状态": paid, "客户等级": level, "催单次数": urge,
        "近30天工单数": recent, "描述字数": words, "附件数": att, "错误代码": code, "提交小时": hr, "接线员工号": agent,
        "处理组": np.array(teams)[yi]})
    df.loc[rng.random(n) < 0.03, "描述字数"] = np.nan
    df.loc[rng.random(n) < 0.025, "客户等级"] = np.nan
    te = np.zeros(n, bool)
    te[rng.choice(n, n // 5, replace=False)] = True
    row = np.flatnonzero(te)
    b = np.bincount(yi[~te], minlength=5) / (~te).sum()
    o = pd.DataFrame(np.round(P[te], 6), columns=[f"p_{t}" for t in teams])
    o.insert(0, "row_id", row)
    save("ticket_route", df, o, {
        "problem": "客服每收到一张工单，我想马上知道该派给五个组里的哪一组，免得派错了来回转，请给出每个组的把握有多大。",
        "target": "处理组", "keys": ["工单编号"], "kind": "class", "classes": teams, "lead": 0, "span": 1,
        "loss": "log loss: mean of -ln(probability given to the true class), natural log, probabilities clipped at 1e-6",
        "eval": {"split": "random 20% of rows; row_ids are 0-based data-row positions in the CSV", "n_rows": len(row),
                 "row_ids": row.tolist()},
        "naive_rule": "每次都报五个组的历史占比",
        "naive_loss": logloss(np.tile(b, (te.sum(), 1)), yi[te]), "oracle_loss": logloss(P[te], yi[te])})


# ---------------------------------------------------------------- 6 理赔核查（排序）
def claim_audit():
    rng = rng_for(6)
    nb_, pool, cap, ntb = 30, 600, 50, 6
    n = nb_ * pool
    bt = np.repeat(np.arange(nb_), pool)
    dates = pd.date_range("2025-03-10", periods=nb_, freq="7D")
    kind = rng.choice(["车损", "人伤", "家财", "货运"], n, p=[0.56, 0.18, 0.15, 0.11])
    lm = pd.Series(kind).map({"车损": 8.35, "人伤": 9.0, "家财": 8.2, "货运": 9.1}).values
    amt = np.exp(rng.normal(lm, 0.75))
    # 五千元以下免现场查勘：一部分单子卡在线下
    near = (rng.random(n) < 0.045)
    amt = np.where(near, rng.uniform(4600, 4999, n), amt)
    amt = np.round(np.clip(amt, 300, 90000))
    shops = [f"修{i:02d}" for i in range(1, 25)]
    shop = np.where(kind == "车损", rng.choice(shops, n, p=np.r_[np.full(8, 0.065), np.full(16, 0.03)]), "无")
    region = rng.choice(["东区", "西区", "南区", "北区", "开发区"], n, p=[0.25, 0.2, 0.22, 0.18, 0.15])
    pol = np.round(rng.uniform(1, 365, n))
    pol = np.where(rng.random(n) < 0.05, rng.integers(1, 25, n), pol)
    delay = np.round(np.where(rng.random(n) < 0.8, rng.exponential(6, n), rng.exponential(70, n)), 1)
    hist = nb(rng, np.full(n, 0.9), 1.0)
    acc = rng.choice(24, n, p=(lambda q: q / q.sum())(np.r_[np.full(6, 1.2), np.full(14, 4.5), np.full(4, 2.5)]))
    photo = np.where(rng.random(n) < 0.78, "有", "无")
    chan = rng.choice(["直销", "代理", "网销"], n, p=[0.3, 0.4, 0.3])
    age = np.round(rng.normal(42, 11, n).clip(19, 78))
    clerk = rng.integers(1, 61, n)
    z = np.full(n, -4.05)
    z += np.where(pol < 30, 1.35, 0) + np.where((amt >= 4500) & (amt < 5000), 1.15, 0)
    night = (acc >= 22) | (acc <= 4)
    z += np.where(night & (photo == "无"), 1.5, np.where(photo == "无", 0.45, np.where(night, 0.2, 0)))
    z += 0.55 * np.log1p(hist) + np.where(delay > 72, 0.8, 0)
    z += np.where((chan == "代理") & (kind == "货运"), 0.9, 0)
    z += np.where(np.isin(shop, ["修03", "修11", "修17"]), 1.5, 0)
    z += np.where((shop == "修06") & (bt >= 17), 2.1, 0)          # 换老板后变坏
    z += np.where((shop == "修03") & (bt >= 14), -1.3, 0)         # 被约谈后收敛
    z += 0.08 * np.sin(2 * np.pi * bt / 26)
    p = sig(z)
    hit = rng.random(n) < p
    full = np.where(pol < 30, 0.70, 0.30)                          # 全额拒赔的概率，否则追回一部分
    sm = pd.Series(kind).map({"车损": 0.38, "人伤": 0.25, "家财": 0.45, "货运": 0.35}).values
    part = rng.beta(sm * 8, (1 - sm) * 8)
    share = np.where(rng.random(n) < full, 1.0, part)
    money = np.round(np.where(hit, amt * share, 0.0))
    exp = p * amt * (full + (1 - full) * sm)
    spent = np.round(1.2 + 0.00004 * amt + np.where(hit, rng.gamma(4, 1.3, n), rng.gamma(2, 0.7, n)), 1)
    perm = np.concatenate([b * pool + rng.permutation(pool) for b in range(nb_)])
    r_delay = delay.copy()
    r_delay[rng.random(n) < 0.02] = np.nan
    r_age = age.copy()
    r_age[rng.choice(n, 40, replace=False)] = 0
    ph = photo.astype(object)
    ph[rng.random(n) < 0.012] = None
    df = pd.DataFrame({
        "批次日期": dates[bt].strftime("%Y-%m-%d"), "理赔单号": [f"LP{5000000 + i}" for i in range(n)], "险种": kind,
        "报案金额": amt.astype(int), "保单已生效天数": pol.astype(int), "报案延迟小时": r_delay, "出险钟点": acc,
        "有无现场照片": ph, "过去两年理赔次数": hist, "维修厂": shop, "地区": region, "投保渠道": chan, "被保人年龄": r_age.astype(int),
        "经办人编号": clerk, "核查用时小时": spent, "追回金额": money.astype(int)})
    df = df.iloc[perm].reset_index(drop=True)
    money, exp, bt = money[perm], exp[perm], bt[perm]
    te = bt >= nb_ - ntb
    row = np.flatnonzero(te)
    ol, oe = [], []
    for b in range(nb_ - ntb, nb_):
        ix = np.flatnonzero(bt == b)
        top = ix[np.argsort(-exp[ix], kind="stable")[:cap]]
        ol.append(money[top].sum() / money[ix].sum())
        oe.append(exp[top].sum() / exp[ix].sum())
    save("claim_audit", df, pd.DataFrame({"row_id": row, "expected_value": np.round(exp[te], 3)}), {
        "problem": "每周有六百张理赔单，核查员只查得过来五十张，请告诉我先查哪些，追回来的钱才最多。",
        "target": "追回金额", "time": "批次日期", "keys": ["理赔单号"], "kind": "rank", "lead": 1, "span": 1,
        "late": ["核查用时小时"], "capacity": cap, "pool": pool, "group": "批次日期",
        "loss": f"1 - money captured share: per batch, money of the chosen {cap} / money of all {pool}; averaged over batches, subtracted from 1",
        "eval": {"split": "last 20% of batches", "test_start": str(dates[nb_ - ntb].date()),
                 "test_end": str(dates[-1].date()), "batches": ntb, "n_rows": int(te.sum())},
        "naive_rule": "随便查五十张（期望值）", "naive_loss": 1 - cap / pool, "oracle_loss": 1 - np.mean(ol),
        "oracle_loss_expected": 1 - np.mean(oe),
        "expected_note": "*_expected: same formula with each claim's true expected money instead of the realised money (less noisy)"})


# ---------------------------------------------------------------- 7 酒店早餐备餐（会卖断）
def hotel_breakfast():
    rng = rng_for(7)
    n, ntest, cu, co = 520, 104, 5, 2
    dates = pd.date_range("2024-03-18", periods=n)
    test_start = dates[n - ntest]
    dow = dates.day_of_week.values
    temp = city_temp(rng, dates, 16, 12)
    fc = np.round(temp - 4 + rng.normal(0, 0.8, n), 1)
    hol = dates.isin(HOL)
    free = (dow >= 5) | hol    # 早餐日期是周六周日（前一晚是周五周六）或假期
    hotels = [("江景店", "商务", 210, 120), ("会展店", "商务", 320, 150), ("老城店", "度假", 160, 90),
              ("湖畔店", "度假", 240, 110), ("乐园店", "亲子", 280, 130)]
    dishes = ["白粥", "鸡蛋", "面点", "牛奶", "鲜果杯", "现煮面条"]
    rate = {"商务": [0.26, 0.62, 0.55, 0.36, 0.22, 0.30], "度假": [0.36, 0.66, 0.60, 0.34, 0.38, 0.27],
            "亲子": [0.33, 0.78, 0.66, 0.62, 0.46, 0.18]}
    cold = np.array([0.018, 0.0, 0.004, -0.008, -0.016, 0.014])
    frames = []
    for nm, tp, cap_g, seat in hotels:
        occ = 0.60 + (0.14 * np.where(free, -1, 1) if tp == "商务" else 0.20 * np.where(free, 1, -0.45))
        occ = occ + 0.10 * np.sin(2 * np.pi * (dates.day_of_year.values - 110) / 365.25) + ar1(rng, n, 0.6, 0.06)
        if tp != "商务":
            occ = occ + np.where(school_off(dates), 0.12, 0)
        guests = np.round(cap_g * np.clip(occ, 0.12, 1.0)).astype(int)
        grp = np.where(rng.random(n) < (0.22 if tp == "商务" else 0.35), rng.uniform(0.15, 0.6, n), 0)
        group = np.round(guests * grp).astype(int)
        kids = rng.binomial(guests - group, {"商务": 0.02, "度假": 0.10, "亲子": 0.30}[tp])
        incl = np.round({"商务": 0.72, "度假": 0.58, "亲子": 0.80}[tp] + rng.normal(0, 0.03, n), 2)
        if nm == "老城店":                    # 改成房价都含早
            incl = np.where(dates >= "2025-02-24", np.round(0.88 + rng.normal(0, 0.02, n), 2), incl)
        single = guests - group
        eaters = group * 0.95 + single * (incl * 0.90 + (1 - incl) * 0.22)
        crowd = np.minimum(1, (seat * 1.25 / np.maximum(eaters, 1)) ** 0.55)
        eaters = eaters * crowd
        common = rng.normal(0, 0.06, n)
        music = rng.choice(["轻音乐", "钢琴", "爵士"], n)
        leave = np.round(guests * rng.uniform(0.3, 0.7, n)).astype(int)
        came = np.round(eaters * np.exp(common + rng.normal(0, 0.03, n))).astype(int)
        for j, d in enumerate(dishes):
            mu = eaters * rate[tp][j] * np.exp(cold[j] * (12 - np.clip(fc, -2, 26)))
            gshare = group / np.maximum(guests, 1)
            mu = mu * (1 + np.array([0.30, 0.15, 0.25, -0.10, -0.35, -0.55])[j] * gshare)
            if d in ("牛奶", "鲜果杯"):
                mu = mu * (1 + 1.1 * kids / np.maximum(guests, 1))
            if d == "现煮面条":
                mu = mu * np.where(dow == 6, 1.18, 1.0)
            K = 45.0
            y = nb(rng, mu * np.exp(common), K)
            # 过去厨房的备法：按平均比例乘入住人数再加一点余量
            ref = guests * np.mean(mu / guests) * 1.17
            prep = np.maximum(3, np.round(ref * rng.lognormal(0, 0.13, n))).astype(int)
            sold = np.minimum(y, prep)
            S = 3000
            orc = np.quantile(nb(rng, mu[:, None] * np.exp(rng.normal(0, 0.06, (n, S))), K), cu / (cu + co), axis=1)
            frames.append(pd.DataFrame({
                "日期": dates, "酒店": nm, "餐品": d, "酒店类型": tp, "前一晚入住人数": guests, "其中团队人数": group,
                "其中儿童人数": kids, "含早比例": incl, "预报早晨气温": fc, "是否节假日": hol.astype(int),
                "餐厅背景音乐": music, "退房人数": leave, "进餐厅人数": came,
                "是否卖完": (y >= prep).astype(int), "实际取用份数": sold, "_y": y, "_o": orc}))
    df = pd.concat(frames)
    df["_a"] = df["酒店"].map({h[0]: i for i, h in enumerate(hotels)}) * 10 + df["餐品"].map({d: i for i, d in enumerate(dishes)})
    df = df.sort_values(["日期", "_a"], kind="stable").reset_index(drop=True)
    te = (df["日期"] >= test_start).values
    df = df[drop_train_rows(rng, df, te, 0.01)].reset_index(drop=True)
    te = (df["日期"] >= test_start).values
    tr = np.flatnonzero(~te & (df["是否卖完"].values == 0))
    df.loc[rng.choice(tr, 18, replace=False), "实际取用份数"] *= 10
    hd = df[["日期", "酒店"]].drop_duplicates()
    gone = hd[rng.random(len(hd)) < 0.015]
    key = pd.MultiIndex.from_frame(df[["日期", "酒店"]]).isin(pd.MultiIndex.from_frame(gone))
    df["含早比例"] = df["含早比例"].astype(float).where(~key)
    nv = lag_lookup(df, ["酒店", "餐品"], "日期", "实际取用份数", pd.Timedelta(days=7), df["实际取用份数"].median())
    d, o = df["_y"].values, df["_o"].values
    row = np.flatnonzero(te)
    ds = df["日期"].dt.strftime("%Y-%m-%d")
    pd.DataFrame({"row_id": np.arange(len(df)), "日期": ds, "酒店": df["酒店"], "餐品": df["餐品"], "真实需求": d}).to_csv(
        os.path.join(ANS, "hotel_breakfast_true_demand.csv"), index=False)
    out = df.drop(columns=["_y", "_o", "_a"]).assign(日期=ds)
    save("hotel_breakfast", out, pd.DataFrame({"row_id": row, "oracle_prediction": o[te]}), {
        "problem": "我们有五家酒店，每天晚上要定好第二天早餐每样东西准备多少份，不够吃客人会投诉要赔钱，做多了只能倒掉，不够比做多要亏得多，请告诉我该备多少。",
        "target": "实际取用份数", "time": "日期", "keys": ["酒店", "餐品"], "kind": "stock", "lead": 1, "span": 1,
        "late": ["是否卖完", "进餐厅人数", "退房人数"], "under_cost": cu, "over_cost": co, "sold_out": "是否卖完",
        "true_target_file": "data/answers/hotel_breakfast_true_demand.csv",
        "loss": f"cost: mean over rows of {cu}*max(d-q,0) + {co}*max(q-d,0), d = TRUE uncapped demand from the answers file",
        "eval": {"split": "last 20% of dates", "test_start": str(test_start.date()), "test_end": str(dates[-1].date()),
                 "n_rows": int(te.sum())},
        "naive_rule": "同酒店同餐品上周同一天的实际取用份数",
        "naive_loss": pin(d[te], nv[te], cu, co), "oracle_loss": pin(d[te], o[te], cu, co)})


# ---------------------------------------------------------------- 8 外卖骑手排班（没有卖断，一次定一周）
def rider_shift():
    rng = rng_for(8)
    n, ntest, cu, co = 560, 112, 2, 3
    dates = pd.date_range("2024-03-25", periods=n)
    test_start = dates[n - ntest]
    dow = dates.day_of_week.values
    t = np.arange(n) / 365
    temp = np.round(city_temp(rng, dates, 18, 12) + 4, 1)
    rf = rain_forecast(rng, dates)
    ra = rain_actual_given(rng, rf)
    hol = dates.isin(HOL)
    we = (dow >= 5) | hol
    off = school_off(dates)
    act = np.zeros(n, int)
    act[rng.choice(n, 62, replace=False)] = 1
    slots = ["早餐", "午餐", "下午茶", "晚餐", "夜宵"]
    areas = {  # 平日底数、周末加减、年增长人数
        "万达": ([7, 26, 12, 30, 13], [1, 4, 5, 9, 4], 4.0), "软件园": ([12, 44, 15, 27, 9], [-7, -27, -8, -14, -3], 6.5),
        "师大": ([10, 33, 14, 31, 22], [-2, 1, 3, 2, 4], 1.0), "老城区": ([9, 21, 8, 24, 10], [1, 2, 2, 3, 1], -1.5),
        "新城": ([6, 17, 8, 21, 8], [2, 5, 3, 6, 2], 7.5), "医院周边": ([11, 24, 9, 20, 11], [-1, -4, -1, -2, 0], 0.5)}
    rain_c = np.array([1.2, 3.2, 1.6, 4.2, 2.2])
    share = np.array([0.4, 1.0, 0.5, 1.0, 0.5])
    frames = []
    for a, (b, w, gr) in areas.items():
        shock = rng.normal(0, 0.9, n)
        for j, s in enumerate(slots):
            m = b[j] + w[j] * we + gr * share[j] * t + act * [0, 3.0, 1.5, 4.0, 1.0][j]
            if s in ("午餐", "下午茶"):
                m = m + 0.55 * np.maximum(temp - 32, 0)
            if s in ("晚餐", "夜宵"):
                m = m + 0.50 * np.maximum(8 - temp, 0)
            if a == "师大":
                m = m - off * np.array([6, 21, 8, 19, 15])[j]
            if a == "新城" and s in ("午餐", "晚餐"):
                m = m + 8 * (dates >= "2025-04-28")
            sd = 0.7 + 0.055 * np.maximum(m, 1)

            def rfx(r):
                return rain_c[j] * np.minimum(r, 30) / 10 + np.where(r > 1, 0.8, 0)
            y = np.maximum(0, np.round(m + rfx(ra) + shock + rng.normal(0, 1, n) * sd)).astype(int)
            S = 3000
            sim = m[:, None] + rfx(rain_actual_given(rng, np.repeat(rf[:, None], S, 1))) + rng.normal(0, 0.9, (n, S)) \
                + rng.normal(0, 1, (n, S)) * sd[:, None]
            orc = np.quantile(np.maximum(0, np.round(sim)), cu / (cu + co), axis=1)
            orders = np.round(y * rng.normal(11.5, 0.7, n)).clip(0).astype(int)
            frames.append(pd.DataFrame({
                "日期": dates, "商圈": a, "时段": s, "是否法定假日": hol.astype(int), "学校是否放假": off.astype(int),
                "平台满减日": act, "预报最高气温": temp, "预报降雨毫米": rf, "站点水电读数尾数": rng.integers(0, 100, n),
                "当天实际降雨毫米": ra, "当天订单数": orders,
                "平均送达分钟": np.round(27 + 0.35 * np.minimum(ra, 30) + 0.05 * y + rng.normal(0, 2, n), 1),
                "所需骑手数": y, "_o": orc, "_a": list(areas).index(a) * 10 + j}))
    df = pd.concat(frames).sort_values(["日期", "_a"], kind="stable").reset_index(drop=True)
    te = (df["日期"] >= test_start).values
    df = df[drop_train_rows(rng, df, te, 0.008)].reset_index(drop=True)
    te = (df["日期"] >= test_start).values
    tr = np.flatnonzero(~te)
    bad = rng.choice(tr, 26, replace=False)
    df.loc[bad[:14], "所需骑手数"] *= 10
    df.loc[bad[14:], "所需骑手数"] = 0
    df.loc[df["日期"].isin(rng.choice(dates, 9, replace=False)), "预报最高气温"] = np.nan
    nv = lag_lookup(df, ["商圈", "时段"], "日期", "所需骑手数", pd.Timedelta(days=7), df["所需骑手数"].median())
    d, o = df["所需骑手数"].values, df["_o"].values
    row = np.flatnonzero(te)
    out = df.drop(columns=["_o", "_a"]).assign(日期=df["日期"].dt.strftime("%Y-%m-%d"))
    save("rider_shift", out, pd.DataFrame({"row_id": row, "oracle_prediction": o[te]}), {
        "problem": "我们是外卖站，每周日要排好下一周七天每个商圈每个时段上多少个骑手，人排多了白付工钱，比人不够时临时加价借人还要亏一些，请告诉我每班排几个人。",
        "target": "所需骑手数", "time": "日期", "keys": ["商圈", "时段"], "kind": "stock", "lead": 1, "span": 7,
        "late": ["当天实际降雨毫米", "当天订单数", "平均送达分钟"], "under_cost": cu, "over_cost": co,
        "loss": f"cost: mean over rows of {cu}*max(d-q,0) + {co}*max(q-d,0), d = 所需骑手数 in the CSV (fully observed, no sell-out)",
        "eval": {"split": "last 20% of dates, consecutive non-overlapping 7-day blocks", "test_start": str(test_start.date()),
                 "test_end": str(dates[-1].date()), "blocks": ntest // 7, "n_rows": int(te.sum()),
                 "note": "each block is predicted with data up to the day before the block starts"},
        "naive_rule": "同商圈同时段上周同一天所需的骑手数",
        "naive_loss": pin(d[te], nv[te], cu, co), "oracle_loss": pin(d[te], o[te], cu, co)})


def check():
    """自查：重新读盘，核对行数、切分、参考成绩、事后列"""
    tasks = json.load(open(os.path.join(DATA, "tasks.json"), encoding="utf-8"))
    ok = True

    def need(c, msg):
        nonlocal ok
        if not c:
            ok = False
            print("  不对：", msg)
    for t in tasks:
        df = pd.read_csv(os.path.join(HERE, t["file"]))
        o = pd.read_csv(os.path.join(HERE, t["oracle_file"]))
        ev = t["eval"]
        need(len(df) == t["rows"] and 600 <= len(df) <= 20000, "行数")
        cols = [t["target"], *t["keys"], *t["late"]] + ([t["time"]] if t["time"] else [])
        need(all(c in df.columns for c in cols), "列名")
        need(t["target"] not in t["late"], "目标不能在事后列里")
        need(df[t["target"]].notna().all(), "目标有缺失")
        if t["time"]:
            te = (df[t["time"]] >= ev["test_start"]).values
            need(df[t["time"]].max() == ev["test_end"], "test_end")
            u = np.sort(df[t["time"]].unique())
            need(abs((u >= ev["test_start"]).mean() - 0.2) < 0.005, "测试期不是最后 20%")
            need(not df.duplicated(t["keys"] + [t["time"]]).any(), "同一时刻有重复")
            if "blocks" in ev:
                need((u >= ev["test_start"]).sum() == ev["blocks"] * t["span"], "区块数")
                need(te.sum() == ev["blocks"] * t["span"] * df[t["keys"]].drop_duplicates().shape[0], "测试期不完整")
        else:
            te = np.zeros(len(df), bool)
            te[ev["row_ids"]] = True
            need(t["lead"] == 0 and t["span"] == 1, "lead/span")
            need(len(set(ev["row_ids"])) == ev["n_rows"], "row_ids")
        need(te.sum() == ev["n_rows"], "n_rows")
        need(np.array_equal(o["row_id"].values, np.flatnonzero(te)), "oracle row_id")
        y = df[t["target"]].values[te]
        if t["kind"] == "number":
            L = np.abs(y - o["oracle_prediction"]).mean()
        elif t["kind"] == "stock":
            d = y
            if t["sold_out"]:
                a = pd.read_csv(os.path.join(HERE, t["true_target_file"]))
                need(len(a) == len(df) and (a["row_id"].values == np.arange(len(df))).all(), "真实需求对不上")
                d = a["真实需求"].values[te]
                so = df[t["sold_out"]].values[te] == 1
                need((d[~so] == y[~so]).all() and (d[so] >= y[so]).all(), "卖断标记对不上")
            L = pin(d, o["oracle_prediction"].values, t["under_cost"], t["over_cost"])
        elif t["kind"] == "rank":
            g = df.loc[te].assign(e=o["expected_value"].values)
            need((g.groupby(t["group"]).size() == t["pool"]).all(), "每批数量")
            L = 1 - np.mean([x.nlargest(t["capacity"], "e")[t["target"]].sum() / x[t["target"]].sum()
                             for _, x in g.groupby(t["group"])])
        elif "classes" in t:
            need(set(df[t["target"]]) == set(t["classes"]), "类别")
            P = o[[f"p_{c}" for c in t["classes"]]].values
            L = logloss(P, pd.Series(y).map({c: i for i, c in enumerate(t["classes"])}).values)
        else:
            p = o.iloc[:, 1].values
            L = logloss(np.c_[1 - p, p], y.astype(int))
        need(abs(L - t["oracle_loss"]) < 2e-3 * max(1, t["oracle_loss"]), f"oracle 重算 {L} vs {t['oracle_loss']}")
        need(t["oracle_loss"] < 0.85 * t["naive_loss"], "oracle 没有明显好过 naive")
        print(f"{t['name']:16s} {t['kind']:7s} 行数={t['rows']:6d} 测试={ev['n_rows']:5d} "
              f"naive={t['naive_loss']} oracle={t['oracle_loss']}")
    print("自查通过" if ok else "自查没通过")
    return ok


if __name__ == "__main__":
    for f in (parcel_volume, ride_demand, produce_loss, loan_overdue, ticket_route, claim_audit, hotel_breakfast,
              rider_shift):
        f()
    with open(os.path.join(DATA, "tasks.json"), "w", encoding="utf-8") as fh:
        json.dump(TASKS, fh, ensure_ascii=False, indent=1)
    raise SystemExit(0 if check() else 1)
