# -*- coding: utf-8 -*-
"""Eight simulated business datasets with known best-achievable loss.

AUDIT ONLY: whoever runs the comparison should not read this file, data/README.md
or data/answers/ until the comparison is finished.

Outputs (all deterministic):
  data/<name>.csv                 what a user would have
  data/tasks.json                 task descriptions + naive / simple / oracle loss
  data/README.md                  mechanisms
  data/answers/<name>_oracle.csv  oracle prediction for each test row
  data/answers/shop_stock_true_demand.csv
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ANS = DATA / "answers"
ANS.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- calendar
HOLIDAYS = [
    ("元旦", "2022-12-31", "2023-01-02"), ("春节", "2023-01-21", "2023-01-27"),
    ("清明", "2023-04-05", "2023-04-05"), ("劳动节", "2023-04-29", "2023-05-03"),
    ("端午", "2023-06-22", "2023-06-24"), ("国庆", "2023-09-29", "2023-10-06"),
    ("元旦", "2023-12-30", "2024-01-01"), ("春节", "2024-02-10", "2024-02-17"),
    ("清明", "2024-04-04", "2024-04-06"), ("劳动节", "2024-05-01", "2024-05-05"),
    ("端午", "2024-06-08", "2024-06-10"), ("中秋", "2024-09-15", "2024-09-17"),
    ("国庆", "2024-10-01", "2024-10-07"), ("元旦", "2025-01-01", "2025-01-01"),
    ("春节", "2025-01-28", "2025-02-04"), ("清明", "2025-04-04", "2025-04-06"),
    ("劳动节", "2025-05-01", "2025-05-05"), ("端午", "2025-05-31", "2025-06-02"),
    ("国庆", "2025-10-01", "2025-10-08"),
]
MAKEUP = pd.to_datetime([
    "2023-06-25", "2023-10-07", "2023-10-08", "2024-02-04", "2024-02-18", "2024-04-07",
    "2024-04-28", "2024-05-11", "2024-09-14", "2024-09-29", "2024-10-12", "2025-01-26",
    "2025-02-08", "2025-04-27"])
SPRING = pd.to_datetime(["2023-01-21", "2024-02-10", "2025-01-28"])


def holiday_names(dates):
    out = np.full(len(dates), "", dtype=object)
    for name, a, b in HOLIDAYS:
        out[(dates >= a) & (dates <= b)] = name
    return out


def school_break(dates):
    md = dates.month * 100 + dates.day
    return ((md >= 115) & (md <= 222)) | ((md >= 703) & (md <= 831))


def ar1(rng, n, phi, sd):
    e = rng.normal(0, sd, n)
    x = np.empty(n)
    x[0] = e[0] / np.sqrt(1 - phi ** 2)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def doy_wave(dates, low_day=20):
    return -np.cos(2 * np.pi * (dates.day_of_year.values - low_day) / 365.25)


def knock_out(rng, s, frac):
    s = s.astype(float if pd.api.types.is_numeric_dtype(s) else object).copy()
    s[rng.random(len(s)) < frac] = np.nan
    return s


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def stock_cost(d, q, under=4.0, over=1.0):
    d, q = np.asarray(d, float), np.asarray(q, float)
    return float(np.mean(under * np.maximum(d - q, 0) + over * np.maximum(q - d, 0)))


def logloss_bin(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def logloss_multi(y, P, classes):
    P = np.clip(np.asarray(P, float), 1e-6, 1)
    P = P / P.sum(1, keepdims=True)
    idx = pd.Index(classes).get_indexer(y)
    return float(-np.mean(np.log(P[np.arange(len(y)), idx])))


def money_loss(df, score, money, group, cap):
    shares = []
    for g in np.unique(group):
        m = group == g
        top = np.argsort(-score[m], kind="stable")[:cap]
        shares.append(money[m][top].sum() / money[m].sum())
    return float(1 - np.mean(shares))


def write_csv(df, name):
    df.to_csv(DATA / f"{name}.csv", index=False, encoding="utf-8")


def write_ans(df, name):
    df.to_csv(ANS / f"{name}.csv", index=False, encoding="utf-8")


TASKS, README = [], []

# ================================================================ 1 shop_stock
def make_shop_stock():
    rng = np.random.default_rng(20101)
    n = 600
    dates = pd.date_range("2024-01-05", periods=n)
    test_i = 480
    hol = holiday_names(dates)
    is_hol = hol != ""
    brk = np.asarray(school_break(dates))
    temp = np.round(19 + 11.5 * doy_wave(dates) + ar1(rng, n, 0.75, 2.2))
    dow = dates.day_of_week.values
    to_spring = np.min([np.where((s - dates).days > 0, (s - dates).days, 999) for s in SPRING], axis=0)
    presf = (to_spring >= 1) & (to_spring <= 8)

    dow_f = {"office": [1.15, 1.15, 1.10, 1.10, 1.20, 0.60, 0.50],
             "campus": [1.0, 1.0, 1.0, 1.0, 1.10, 1.05, 0.95],
             "home": [0.90, 0.88, 0.90, 0.92, 1.05, 1.30, 1.25],
             "station": [1.0, 0.9, 0.9, 0.95, 1.25, 1.15, 1.20]}
    hol_f = {"office": 0.45, "campus": 0.55, "home": 1.10, "station": 1.60}
    shops = [("城东写字楼店", "office", 0, 1.10), ("大学城店", "campus", 0, 1.25),
             ("阳光小区店", "home", 0, 1.00), ("火车站店", "station", 0, 1.35),
             ("滨江店", "home", 200, 0.95), ("科技园店", "office", 430, 0.95)]
    # name, base, list price, max promo lift, pull-forward dip, NB size r, pre-festival factor
    items = [("瓶装水", 44, 2.0, 0.5, 0.12, 14, 1.0), ("鲜牛奶", 26, 6.5, 0.7, 0.0, 16, 1.15),
             ("面包", 22, 7.9, 0.8, 0.0, 10, 1.0), ("冰淇淋", 15, 5.0, 0.9, 0.08, 5, 1.0),
             ("方便面", 18, 4.5, 1.9, 0.45, 5, 0.9), ("抽纸", 9, 19.9, 2.4, 0.60, 3.5, 1.5)]

    def temp_effect(item, t):
        if item == "瓶装水":
            return 0.55 * (1 - np.exp(-np.maximum(t - 21, 0) / 8))
        if item == "冰淇淋":
            return np.clip(0.085 * (t - 22), -1.3, 1.05)
        if item == "方便面":
            return 0.012 * np.maximum(15 - t, 0)
        return np.zeros_like(t)

    recs = []
    for sname, stype, opened, scale in shops:
        level = np.zeros(n)
        for i in range(1, n):
            level[i] = 0.985 * level[i - 1] + rng.normal(0, 0.03) if i % 7 == 0 else level[i - 1]
        known = np.r_[0, level[:-1]]           # what can be known the evening before
        struct = np.zeros(n)
        if sname == "阳光小区店":               # a competitor opens across the street
            k = np.arange(n) - 330
            struct += np.where(k >= 0, np.log(0.70 + 0.14 * (1 - np.exp(-np.maximum(k, 0) / 60))), 0)
        if opened:
            age = np.arange(n) - opened
            struct += np.log(1 - 0.55 * np.exp(-np.maximum(age, 0) / 28))
        cal = np.log(np.array(dow_f[stype])[dow])
        cal = np.where(is_hol, np.log(hol_f[stype]), cal)
        if stype == "campus":
            cal = cal + np.where(brk, np.log(0.38), 0)
        shop_rows = []
        for iname, base, price, lift, dip, r, pre in items:
            disc = np.zeros(n)
            since = np.full(n, 999)
            strength = np.zeros(n)
            i = int(rng.integers(5, 30))
            while i < n:
                L = int(rng.integers(3, 8))
                d = float(rng.choice([0.1, 0.2, 0.3, 0.4], p=[.25, .35, .25, .15]))
                disc[i:i + L] = d
                e = i + L
                since[e:e + 15] = np.arange(1, 16)[: max(0, min(15, n - e))]
                strength[e:e + 15] = (1 - np.exp(-d / 0.18))
                i = e + int(rng.integers(12, 45))
            since = np.where(disc > 0, 999, since)
            lp = np.full(n, price)
            if iname == "鲜牛奶":
                lp[380:] = 7.2
            promo = np.log(1 + lift * (1 - np.exp(-disc / 0.18)))
            after = np.where(since < 999, np.log(1 - dip * strength * np.exp(-(since - 1) / 4.0)), 0)
            fixed = (np.log(base * scale) + cal + struct + temp_effect(iname, temp) + promo + after
                     - 0.8 * np.log(lp / price) + np.where(presf & (stype != "campus"), np.log(pre), 0))
            mu, mu_known = np.exp(fixed + level), np.exp(fixed + known)
            dem = rng.negative_binomial(r, r / (r + mu))
            bulk = rng.random(n) < 0.003
            dem = dem + np.where(bulk, rng.poisson(mu * 2.5), 0)
            q = stats.nbinom.ppf(0.8, r, r / (r + mu_known))
            sales, sold = np.zeros(n, int), np.zeros(n, int)
            hist = []
            for t in range(opened, n):
                ref = np.mean(hist[-14:]) if hist else mu[t]
                ref *= 1.45 if disc[t] > 0 else 1.0
                stock = max(1, int(np.ceil(ref * np.exp(rng.normal(0.50, 0.24)))))
                sales[t] = min(dem[t], stock)
                sold[t] = int(dem[t] >= stock)
                hist.append(sales[t])
            shop_rows.append(pd.DataFrame({
                "日期": dates, "门店": sname, "商品": iname, "标价": lp, "折扣力度": disc,
                "是否节假日": is_hol.astype(int), "是否寒暑假": brk.astype(int), "预报最高气温": temp,
                "实际销量": sales, "是否售罄": sold, "真实需求": dem, "oracle": q, "_i": np.arange(n)}))
        s = pd.concat(shop_rows)
        tot = s.groupby("_i")["真实需求"].sum().values
        foot = np.round(40 + 1.7 * tot * np.exp(rng.normal(0, 0.10, n))).astype(int)
        s["进店人数"] = foot[s["_i"].values]
        s["收银台数"] = {"office": 2, "campus": 3, "home": 2, "station": 4}[stype]
        s["值班编号"] = rng.integers(100, 160, n)[s["_i"].values]
        keep = s["_i"] >= opened
        if sname == "火车站店":                 # closed for refurbishment
            keep &= ~s["_i"].between(260, 268)
        recs.append(s[keep])
    df = pd.concat(recs)
    df["_s"] = df["门店"].map({s[0]: k for k, s in enumerate(shops)})
    df["_p"] = df["商品"].map({s[0]: k for k, s in enumerate(items)})
    df = df.sort_values(["_i", "_s", "_p"]).reset_index(drop=True)
    df["日期"] = df["日期"].dt.strftime("%Y-%m-%d")
    df["标价"] = knock_out(rng, df["标价"], 0.02)
    df["预报最高气温"] = knock_out(rng, df["预报最高气温"], 0.015)
    pub = df[["日期", "门店", "商品", "标价", "折扣力度", "是否节假日", "是否寒暑假", "预报最高气温",
              "收银台数", "值班编号", "进店人数", "是否售罄", "实际销量"]]
    write_csv(pub, "shop_stock")
    write_ans(df.assign(row_id=df.index)[["row_id", "日期", "门店", "商品", "真实需求"]], "shop_stock_true_demand")
    te = (df["_i"] >= test_i).values
    write_ans(df[te].assign(row_id=df.index[te])[["row_id", "真实需求", "oracle"]], "shop_stock_oracle")

    g = df.groupby(["门店", "商品"])["实际销量"]
    fb = g.transform(lambda s: s.expanding().mean().shift(1)).fillna(df["实际销量"].mean())
    lag7 = g.shift(7).fillna(fb)
    ma = g.transform(lambda s: s.shift(1).rolling(14, min_periods=1).mean()).fillna(fb)
    y = df["真实需求"].values[te]
    TASKS.append(dict(
        name="shop_stock", file="data/shop_stock.csv",
        problem="我有几家便利店，每天晚上要定好明天每家店每种商品备多少货，备少了丢生意比备多了压货要亏得多，请告诉我该备多少。",
        target="实际销量", time="日期", keys=["门店", "商品"], kind="stock", lead=1, span=1,
        late=["是否售罄", "进店人数"], under_cost=4, over_cost=1, capacity=None, pool=None, sold_out="是否售罄",
        true_target_file="data/answers/shop_stock_true_demand.csv",
        loss="cost: mean over rows of 4*max(d-q,0) + 1*max(q-d,0), d = TRUE uncapped demand from the answers file",
        eval=dict(split="last 20% of dates", test_start=str(dates[test_i].date()), test_end=str(dates[-1].date()), n_rows=int(te.sum())),
        naive_rule="同店同商品上周同一天的实际销量", naive_loss=stock_cost(y, lag7.values[te]),
        simple_rule="最近14天平均销量乘1.3", simple_loss=stock_cost(y, 1.3 * ma.values[te]),
        oracle_loss=stock_cost(y, df["oracle"].values[te]), oracle_file="data/answers/shop_stock_oracle.csv"))
    README.append(f"""## shop_stock ({len(df)} rows)
Demand ~ negative binomial, item-specific dispersion (r 3.5-16), so the 0.8 quantile / mean ratio differs by item.
log mean = item base x shop scale + weekday by shop type (office/campus/home/station) + holiday by shop type + campus breaks (x0.38)
+ item-specific temperature response (water saturates, ice cream clipped-linear, noodles slightly up in cold)
+ promo lift saturating in discount, + post-promo dip for storable items (noodles, tissue; decays over ~4 days)
+ price elasticity -0.8 (milk list price rises at day 380) + pre-Spring-Festival uplift + weekly mean-reverting drift per shop.
Regime: competitor near 阳光小区店 from day 330 (x0.70 recovering to x0.84). 滨江店 opens day 200, 科技园店 day 430 (ramp-up, tau 28 d).
火车站店 closed days 260-268 (rows absent). 0.3% bulk orders. Stock = noisy 14-day average rule; sales = min(demand, stock); sold-out share {df['是否售罄'].mean():.3f}.
收银台数, 值班编号 carry no extra information. 进店人数 is a noisy function of same-day shop total demand (late).
Oracle: 0.8 NB quantile, knows all effects and the shop drift up to the day before.""")
    return pub


# ================================================================ 2 visitors
def make_visitors():
    rng = np.random.default_rng(20202)
    n = 875
    dates = pd.date_range("2023-04-01", periods=n)
    test_i = 700
    hol = holiday_names(dates)
    is_hol = hol != ""
    brk = np.asarray(school_break(dates))
    dow = dates.day_of_week.values
    month = dates.month.values
    seas_t = 17 + 11 * doy_wave(dates, 22)
    a = ar1(rng, n, 0.75, 2.0)
    temp = seas_t + a
    p_rain = np.array([.22, .25, .33, .36, .38, .48, .38, .36, .30, .22, .20, .18])[month - 1]
    rain = np.where(rng.random(n) < p_rain, rng.gamma(0.8, 13, n), 0)

    def weather(kind, r, t):
        wet = 1 - np.exp(-r / 8)
        if kind == "outdoor":
            return -0.75 * wet - 0.0022 * np.clip(t - 21, -20, 14) ** 2
        if kind == "water":
            return -0.9 * wet + 1.5 * expit((t - 27) / 1.8) - 1.0
        if kind == "indoor":
            return 0.28 * wet + 0.012 * np.maximum(t - 28, 0)
        return -0.10 * wet

    # name, kind, base, weekday profile (Mon..Sun), holiday, break, cap, opens
    V = [("市博物馆", "museum", 3300, [0, .8, .8, .85, .95, 1.6, 1.5], 1.9, 1.45, 5000, 0),
         ("野生动物园", "outdoor", 4200, [.6, .6, .6, .65, .8, 1.9, 1.8], 2.7, 1.35, 15000, 0),
         ("水上乐园", "water", 4200, [.75, .75, .75, .8, 1.0, 1.6, 1.55], 1.7, 1.50, 9000, 0),
         ("室内游乐场", "indoor", 900, [.6, .6, .65, .65, .9, 1.9, 1.8], 1.5, 1.55, 2200, 0),
         ("科技馆", "museum", 1800, [0, 1.05, 1.1, 1.15, 1.1, 1.3, 1.2], 1.2, 0.95, 4000, 0),
         ("古镇景区", "outdoor", 5200, [.65, .6, .6, .7, .9, 1.7, 1.5], 3.4, 1.10, 30000, 0),
         ("海洋馆", "indoor", 2600, [.65, .65, .65, .7, .9, 1.7, 1.65], 1.8, 1.50, 7000, 456)]
    ev_eff = {"museum": {"特展": .35, "夜场": .10, "亲子周": .08}, "outdoor": {"特展": .05, "夜场": .25, "亲子周": .15},
              "water": {"特展": 0, "夜场": .30, "亲子周": .12}, "indoor": {"特展": .05, "夜场": .05, "亲子周": .30}}
    hpos = np.zeros(n)                              # first/last day of a long holiday is weaker
    for i in range(n):
        if is_hol[i] and (i == 0 or i == n - 1 or not is_hol[i - 1] or not is_hol[i + 1]):
            hpos[i] = -0.18
    phi, sd_s = 0.93, 0.045
    out = []
    K = 2000
    for vname, kind, base, prof, hf, bf, cap, opened in V:
        s = ar1(rng, n, phi, sd_s)
        openf = np.ones(n, int)
        if prof[0] == 0:
            openf[(dow == 0) & ~is_hol] = 0
        if kind == "water":
            openf[~((dates.month * 100 + dates.day >= 520) & (dates.month * 100 + dates.day <= 915))] = 0
        ev = np.full(n, "无", dtype=object)
        i = int(rng.integers(10, 60))
        while i < n:
            L = int(rng.choice([7, 14, 30]))
            ev[i:i + L] = rng.choice(["特展", "夜场", "亲子周"])
            i += L + int(rng.integers(25, 90))
        pr = np.array([x if x > 0 else 1.0 for x in prof])
        det = np.log(base) + np.log(pr[dow])
        det = np.where(is_hol, np.log(base) + np.log(hf) + hpos, det)
        weekday_break = brk & ~is_hol & (dow < 5)
        det += np.where(weekday_break, np.log(bf), 0) + np.where(brk & ~is_hol & (dow >= 5), 0.4 * np.log(bf), 0)
        det += np.array([ev_eff[kind].get(e, 0.0) for e in ev])
        fee = np.full(n, {"市博物馆": 0, "野生动物园": 120, "水上乐园": 160, "室内游乐场": 88, "科技馆": 30, "古镇景区": 60, "海洋馆": 150}[vname], float)
        if vname == "古镇景区":                     # metro line opens, day 520
            det += np.where(np.arange(n) >= 520, 0.30 * (1 - np.exp(-np.maximum(np.arange(n) - 520, 0) / 15)), 0)
        if vname == "野生动物园":                   # ticket price up
            fee[430:] = 150
            det[430:] -= 0.14
        if opened:                                  # honeymoon after opening
            det += 0.7 * np.exp(-np.maximum(np.arange(n) - opened, 0) / 45)
        sd_e = 0.10 if kind != "outdoor" else 0.13
        x = np.exp(det + weather(kind, rain, temp) + s + rng.normal(0, sd_e, n))
        y = np.where(openf == 1, np.minimum(np.round(x), cap), 0)
        orc = np.full(n, np.nan)
        origin = np.full(n, -1)
        for o in range(test_i - 1, n - 1, 7):
            ss, aa = np.full(K, s[o]), np.full(K, a[o])
            for t in range(o + 1, min(o + 8, n)):
                ss = phi * ss + rng.normal(0, sd_s, K)
                aa = 0.75 * aa + rng.normal(0, 2.0, K)
                rr = np.where(rng.random(K) < p_rain[t], rng.gamma(0.8, 13, K), 0)
                xx = np.exp(det[t] + weather(kind, rr, seas_t[t] + aa) + ss + rng.normal(0, sd_e, K))
                orc[t] = np.median(np.minimum(xx, cap)) if openf[t] else 0
                origin[t] = o
        yy = y.copy()
        if vname in ("野生动物园", "室内游乐场", "科技馆", "古镇景区"):   # typing errors, history only
            for j in rng.choice(np.where((openf == 1) & (np.arange(n) < test_i - 30))[0], 2, replace=False):
                yy[j] = yy[j] * 10
        d = pd.DataFrame({"日期": dates, "场馆": vname, "是否开放": openf, "节假日": np.where(is_hol, hol, "平日"),
                          "是否寒暑假": brk.astype(int), "活动": ev, "门票价格": fee, "预约上限": cap,
                          "保洁班次": rng.integers(1, 4, n), "当天降雨量": np.round(rain, 1), "当天平均气温": np.round(temp, 1),
                          "客流人数": yy.astype(int), "oracle": orc, "origin": origin, "_i": np.arange(n)})
        out.append(d[d["_i"] >= opened])
    df = pd.concat(out)
    df["_v"] = df["场馆"].map({v[0]: k for k, v in enumerate(V)})
    df = df.sort_values(["_i", "_v"]).reset_index(drop=True)
    df["公众号阅读量"] = np.round(np.exp(rng.normal(7.5, 0.6, len(df)))).astype(int)
    for c, f in (("当天平均气温", 0.02), ("当天降雨量", 0.02), ("公众号阅读量", 0.05)):
        df[c] = knock_out(rng, df[c], f)
    te = (df["_i"] >= test_i).values
    df["日期"] = df["日期"].dt.strftime("%Y-%m-%d")
    pub = df[["日期", "场馆", "是否开放", "节假日", "是否寒暑假", "活动", "门票价格", "预约上限", "保洁班次",
              "当天降雨量", "当天平均气温", "公众号阅读量", "客流人数"]]
    write_csv(pub, "visitors")
    ans = df[te].assign(row_id=df.index[te], origin_date=[str(dates[o].date()) for o in df["origin"][te]])
    write_ans(ans[["row_id", "日期", "场馆", "origin_date", "客流人数", "oracle"]], "visitors_oracle")
    g = df.groupby("场馆")["客流人数"]
    lag7 = g.shift(7).values
    roll = g.transform(lambda s: (s.shift(7) + s.shift(14) + s.shift(21) + s.shift(28)) / 4).values
    y = df["客流人数"].values[te]
    TASKS.append(dict(
        name="visitors", file="data/visitors.csv",
        problem="我们管着几个场馆，每周要提前知道接下来七天每个馆每天大概来多少人，好排班和安排车辆。",
        target="客流人数", time="日期", keys=["场馆"], kind="number", lead=1, span=7,
        late=["当天降雨量", "当天平均气温", "公众号阅读量"], under_cost=None, over_cost=None, capacity=None, pool=None, sold_out=None,
        loss="absolute error: mean over rows of |y - prediction|",
        eval=dict(split="last 20% of dates, consecutive non-overlapping 7-day blocks", test_start=str(dates[test_i].date()),
                  test_end=str(dates[-1].date()), blocks=25, n_rows=int(te.sum()),
                  note="each block is predicted with data up to the day before the block starts"),
        naive_rule="同场馆上周同一天的人数", naive_loss=mae(y, lag7[te]),
        simple_rule="同场馆最近四周同一天的平均", simple_loss=mae(y, roll[te]),
        oracle_loss=mae(y, df["oracle"].values[te]), oracle_file="data/answers/visitors_oracle.csv"))
    README.append(f"""## visitors ({len(df)} rows)
Seven venues. log mean = base + weekday profile + holiday factor (first/last day weaker) + school-break factor (weekdays mostly)
+ event effect by venue kind + weather by kind (outdoor: rain saturating, comfort parabola in temperature; water park: logistic in temperature;
indoor: rain helps) + slow AR(1) level (phi .93) + noise 10-13%. Then capped at 预约上限 and zero when closed (Mondays; water park off season).
Regimes: 古镇景区 metro line from day 520 (+30%), 野生动物园 ticket price rise day 430 (-14%), 海洋馆 opens day 456 with a honeymoon that fades (tau 45 d).
Eight x10 typing errors, all before the test period. 保洁班次 and 公众号阅读量 are irrelevant.
Rain and temperature are only known afterwards. Oracle: Monte-Carlo median given the level and temperature at the block origin; weather integrated out.""")
    return pub


# ================================================================ 3 power
def make_power():
    rng = np.random.default_rng(20303)
    nd = 800
    days = pd.date_range("2023-06-01", periods=nd)
    test_d = 640
    H = np.arange(24)
    is_hol = holiday_names(days) != ""
    makeup = days.isin(MAKEUP)
    dow = days.day_of_week.values
    shifts = np.where(dow < 5, 2, np.where(dow == 5, 1, 0))
    busy = np.zeros(nd, bool)
    i = 20
    while i < nd:
        L = int(rng.integers(10, 35)); busy[i:i + L] = True; i += L + int(rng.integers(25, 70))
    shifts = np.where(busy & (dow < 5), 3, shifts)
    shifts = np.where(makeup, 2, shifts)
    shifts = np.where(is_hol, 0, shifts)
    units = np.where(shifts > 0, np.round(shifts * rng.normal(100, 16, nd) * np.where(busy, 1.12, 1)), 0)
    base_day = 16.5 + 11.5 * doy_wave(days, 20) + ar1(rng, nd, 0.8, 1.7)
    amp = np.clip(rng.normal(4.2, 1.1, nd), 1.5, 7)
    actual_smooth = base_day[:, None] + amp[:, None] * np.cos(2 * np.pi * (H - 15) / 24)[None]
    rho, sde = 0.93, 0.55

    def err_paths(shape):
        e = np.empty(shape + (24,))
        e[..., 0] = rng.normal(0, sde / np.sqrt(1 - rho ** 2), shape)
        for h in range(1, 24):
            e[..., h] = rho * e[..., h - 1] + rng.normal(0, sde, shape)
        return e
    fc = np.round(actual_smooth, 1)
    bias = lambda f: 0.09 * np.maximum(f - 26, 0)          # hot days are under-forecast
    act = fc + bias(fc) + err_paths((nd,))

    act_flags = np.zeros((nd, 24))
    act_flags[:, 8:16] = (shifts >= 1)[:, None]
    act_flags[:, 16:24] = (shifts >= 2)[:, None]
    act_flags[:, 0:8] = (shifts >= 3)[:, None]
    ramp = np.ones(24); ramp[8] = 0.72; ramp[12] = 0.70; ramp[18] = 0.85; ramp[23] = 0.80
    per_shift = np.where(shifts > 0, units / np.maximum(shifts, 1), 0)
    intensity = 1.35 * (1 - np.exp(-per_shift / 75))
    line2 = (np.arange(nd) >= 520).astype(float)
    office = np.zeros((nd, 24))
    office[:, 8:19] = (((dow < 5) & ~is_hol) | makeup)[:, None]

    def load_mean(d, h, th):
        """d, h arrays; th = thermally lagged temperature (same shape or broadcastable)."""
        on = act_flags[d, h]
        prod = on * ramp[h] * intensity[d] * (290 + 70 * line2[d])
        occ = 0.25 + 0.75 * np.maximum(on, 0.6 * office[d, h])
        cool = 230 * (1 - np.exp(-np.maximum(th - 20.5, 0) / 8.0)) * occ
        heat = 95 * np.log1p(np.exp((9 - th) / 2.5)) / 3.5 * occ
        kick = 45 * ((h >= 6) & (h <= 8)) * ((dow[d] == 0) | (is_hol[np.maximum(d - 1, 0)])) * (shifts[d] > 0)
        light = 28 * ((h >= 18) | (h <= 6))
        return 95 + 12 * line2[d] + prod + cool + heat + kick + light + 40 * office[d, h]

    lam = 0.75                                          # building thermal inertia
    flat = act.ravel()
    th = np.empty(nd * 24); th[0] = flat[0]
    for t in range(1, nd * 24):
        th[t] = lam * th[t - 1] + (1 - lam) * flat[t]
    dd, hh = np.repeat(np.arange(nd), 24), np.tile(H, nd)
    phi, sdd, sdh = 0.8, 0.016, 0.022
    day_lvl = ar1(rng, nd, phi, sdd)
    y = load_mean(dd, hh, th) * np.exp(day_lvl[dd] + rng.normal(0, sdh, nd * 24))
    for s0 in rng.choice(np.arange(24 * 30, 24 * 630), 9, replace=False):       # breakdowns / curtailment
        L = int(rng.integers(2, 7)); y[s0:s0 + L] *= rng.uniform(0.25, 0.5)
    for s0 in rng.choice(np.arange(24 * 645, 24 * 795), 2, replace=False):
        L = int(rng.integers(2, 5)); y[s0:s0 + L] *= rng.uniform(0.3, 0.5)
    for s0 in rng.choice(np.arange(24 * 5, 24 * 600), 6, replace=False):        # meter stuck at zero
        y[s0:s0 + int(rng.integers(1, 5))] = 0
    y = np.round(y, 1)

    K = 400
    orc = np.full(nd * 24, np.nan)
    D = np.arange(test_d, nd)
    f = fc[D][:, None, :]
    paths = f + bias(f) + err_paths((len(D), K))
    cur = np.repeat(th[D * 24 - 1][:, None], K, 1)
    lv = phi * day_lvl[D - 1][:, None] + rng.normal(0, sdd, (len(D), K))
    for h in H:
        cur = lam * cur + (1 - lam) * paths[:, :, h]
        m = load_mean(D[:, None], np.full((len(D), 1), h), cur) * np.exp(lv + rng.normal(0, sdh, cur.shape))
        orc[D * 24 + h] = np.median(m, 1)
    ts = np.repeat(days.values, 24) + (hh * np.timedelta64(1, "h"))
    tariff = np.where((hh >= 23) | (hh < 7), "valley", np.where(np.isin(hh, [10, 11, 13, 14, 18, 19, 20]), "peak", "flat"))
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(ts).strftime("%Y-%m-%d %H:%M:%S"),
        "is_holiday": is_hol[dd].astype(int), "planned_shifts": shifts[dd], "planned_units": units[dd].astype(float),
        "tariff_band": tariff, "temp_forecast_c": fc.ravel(),
        "temp_actual_c": np.round(flat, 1),
        "humidity_pct": np.round(np.clip(66 + ar1(rng, nd * 24, 0.97, 2.4), 18, 100)),
        "grid_frequency_hz": np.round(rng.normal(50, 0.015, nd * 24), 3),
        "meter_firmware": np.where(dd < 333, "v2.1", "v2.3"), "load_kw": y})
    miss_day = rng.random(nd) < 0.02
    df.loc[miss_day[dd], "planned_units"] = np.nan
    for c, fr in (("temp_actual_c", 0.015), ("humidity_pct", 0.03), ("temp_forecast_c", 0.004)):
        df[c] = knock_out(rng, df[c], fr)
    write_csv(df, "power")
    te = dd >= test_d
    write_ans(pd.DataFrame({"row_id": np.where(te)[0], "timestamp": df["timestamp"][te], "load_kw": y[te], "oracle": orc[te]}), "power_oracle")
    s = pd.Series(y)
    prof = pd.Series(y).groupby([shifts[dd], hh]).transform(lambda q: q.rolling(10, min_periods=1).mean().shift(1))
    TASKS.append(dict(
        name="power", file="data/power.csv",
        problem="我们厂每天零点前要报第二天24小时每小时用多少电，报偏了要被罚钱，请帮我一次报出24个数。",
        target="load_kw", time="timestamp", keys=[], kind="number", lead=1, span=24,
        late=["temp_actual_c", "humidity_pct", "grid_frequency_hz"], under_cost=None, over_cost=None, capacity=None, pool=None, sold_out=None,
        loss="absolute error: mean over hours of |y - prediction|",
        eval=dict(split="last 20% of time, one block per calendar day 00:00-23:00", test_start=str(days[test_d]), test_end=df["timestamp"].iloc[-1],
                  blocks=int(nd - test_d), n_rows=int(te.sum()), note="each day is predicted with data up to 23:00 the day before"),
        naive_rule="上周同一天同一小时的用电", naive_loss=mae(y[te], s.shift(168).values[te]),
        simple_rule="最近10个同班次数日子同一小时的平均", simple_loss=mae(y[te], prof.values[te]),
        oracle_loss=mae(y[te], orc[te]), oracle_file="data/answers/power_oracle.csv"))
    README.append(f"""## power ({len(df)} rows)
Load = standby + production (active shift x saturating function of units per shift x hourly ramp/lunch dip) + cooling (saturating above 20.5C, scaled by occupancy)
+ heating (softplus below 9C) + start-up kick after a rest day (06-08h) + night lighting + office hours. Temperature acts through a thermally lagged
temperature (exponential, 0.75/h). Regime: second production line from day 520 (+70 kW at full intensity, +12 standby).
Forecast error is AR within the day and hot days are under-forecast (9% of degrees above 26C). Day-level AR(1) (phi .8) plus 2.2% hourly noise.
9 breakdowns in history, 2 in test (unpredictable); 6 stuck-at-zero meter spells, history only. humidity, frequency, firmware, tariff band irrelevant (band is a function of hour).
Oracle: Monte-Carlo median given forecast, plan, and thermal state / day level at midnight.""")
    return df


# ================================================================ 4 churn
def make_churn():
    rng = np.random.default_rng(20404)
    n = 4000
    age = np.clip(np.round(rng.gamma(9, 4.4, n)), 18, 82)
    city = rng.choice(["一线", "二线", "三线及以下"], n, p=[.25, .4, .35])
    ten = np.clip(np.round(rng.gamma(1.3, 24, n)) + 1, 1, 160)
    contract = np.where(rng.random(n) < expit(-0.2 + 0.012 * ten), rng.choice(["一年约", "两年约"], n, p=[.62, .38]), "按月付")
    fee = np.round(np.exp(rng.normal(4.35, 0.42, n)) / 5) * 5 + 9
    prev = np.round(np.exp(rng.normal(2.7, 0.65, n)), 1)
    ratio = np.exp(rng.normal(-0.03, 0.33, n) - (rng.random(n) < .12) * rng.exponential(0.7, n))
    recent = np.round(np.maximum(prev * ratio, 0.1), 1)
    comp = rng.poisson(0.35 + 0.25 * (rng.random(n) < .2) * 4)
    broad = (rng.random(n) < 0.42).astype(int)
    promo = np.where(rng.random(n) < 0.45, rng.integers(0, 365, n), -1)
    score = np.clip(np.round(rng.normal(3.7 - 0.35 * np.minimum(comp, 4), 0.9)), 1, 5)
    score = np.where(rng.random(n) < 0.35, np.nan, score)
    contact = np.where(rng.random(n) < 0.3 + 0.4 * (comp > 0), np.round(rng.exponential(120, n)) + 1, np.nan)
    pay = rng.choice(["自动扣款", "微信", "支付宝", "营业厅"], n, p=[.35, .3, .25, .1])
    monthly = contract == "按月付"
    real_ratio = recent / prev
    logit = (-2.62 + 0.85 * monthly - 0.75 * (contract == "两年约") - 0.42 * np.log(ten / 18)
             + np.where(monthly, 0.62, 0.30) * np.minimum(comp, 4)
             - 1.5 * np.clip(np.log(real_ratio), -1.6, 0.4)
             + 1.15 * ((promo >= 0) & (promo <= 30)) - 0.45 * broad
             + np.where(np.isnan(score), 0.30, -0.30 * (np.nan_to_num(score) - 3.6))
             + 0.55 * np.log(fee / 80) - 0.35 * (pay == "自动扣款") - 0.010 * (age - 40))
    p = expit(logit)
    y = (rng.random(n) < p).astype(int)
    df = pd.DataFrame({
        "客户编号": rng.permutation(np.arange(100001, 100001 + n)), "年龄": age.astype(int), "城市级别": city, "在网月数": ten.astype(int),
        "合约类型": contract, "月费": fee.astype(int), "前三月月均流量GB": prev, "近三月月均流量GB": recent, "近半年投诉次数": comp,
        "是否绑宽带": broad, "优惠剩余天数": np.where(promo >= 0, promo, np.nan), "最近满意度评分": score,
        "上次联系客服距今天数": contact, "付款方式": pay, "归属营业厅": rng.integers(1, 41, n),
        "手机系统": rng.choice(["安卓", "苹果", "其他"], n, p=[.6, .36, .04]), "累计积分": np.round(rng.gamma(2, 900, n)).astype(int),
        "是否流失": y})
    df["手机系统"] = knock_out(rng, df["手机系统"], 0.05)
    write_csv(df, "churn")
    te = np.sort(rng.choice(n, n // 5, replace=False)); tr = np.setdiff1d(np.arange(n), te)
    write_ans(pd.DataFrame({"row_id": te, "是否流失": y[te], "oracle_p": p[te]}), "churn_oracle")
    tmp = pd.Series(y[tr]).groupby([contract[tr], np.minimum(comp[tr], 2)]).mean()
    simp = np.array([tmp[(contract[k], min(comp[k], 2))] for k in te])
    TASKS.append(dict(
        name="churn", file="data/churn.csv", problem="我想知道哪些手机套餐客户快要跑了，每个人跑掉的可能性有多大，好提前去挽留。",
        target="是否流失", time=None, keys=["客户编号"], kind="class", lead=0, span=1, late=[], under_cost=None, over_cost=None,
        capacity=None, pool=None, sold_out=None, loss="log loss: mean of -[y ln p + (1-y) ln(1-p)], natural log",
        eval=dict(split="random 20% of rows; row_ids are 0-based data-row positions in the CSV", n_rows=len(te), row_ids=te.tolist()),
        naive_rule="每个人都报历史平均流失率", naive_loss=logloss_bin(y[te], np.full(len(te), y[tr].mean())),
        simple_rule="按合约类型和投诉次数分组的历史流失率", simple_loss=logloss_bin(y[te], simp),
        oracle_loss=logloss_bin(y[te], p[te]), oracle_file="data/answers/churn_oracle.csv"))
    README.append(f"""## churn ({n} rows, positive share {y.mean():.3f})
Mostly additive logistic model: contract type, log tenure, log fee, broadband, auto-pay, age, satisfaction (not answered = its own effect).
Extra structure: usage ratio recent/previous (needs two columns, clipped), complaints count double for month-to-month customers,
a jump when the discount ends within 30 days. 归属营业厅, 手机系统, 累计积分, 城市级别 irrelevant; 上次联系客服距今天数 only a proxy of complaints.
Oracle: true probability.""")
    return df


# ================================================================ 5 call_list
def make_call_list():
    rng = np.random.default_rng(20505)
    nb, pool, cap = 10, 2000, 200
    N = 8000
    c_age = np.clip(np.round(rng.normal(44, 13, N)), 20, 80)
    c_tier = rng.choice(["普通", "白银", "黄金", "钻石"], N, p=[.55, .27, .13, .05])
    c_city = rng.choice(["东区", "西区", "南区", "北区"], N)
    c_buyrate = rng.gamma(1.1, 1.5, N)
    products = ["理财", "保险", "基金", "理财", "基金", "保险", "理财", "保险", "基金", "保险"]
    months = pd.date_range("2025-01-06", periods=nb, freq="28D")
    parts = []
    for b in range(nb):
        ids = rng.choice(N, pool, replace=False)
        age, tier = c_age[ids], c_tier[ids]
        t = pd.Series(tier).map({"普通": 0, "白银": 1, "黄金": 2, "钻石": 3}).values
        buys = rng.poisson(c_buyrate[ids])
        ticket = np.where(buys > 0, np.round(np.exp(rng.normal(6.3 + 0.42 * t - 0.10 * np.minimum(buys, 6), 0.5, pool)), 0), np.nan)
        since = np.where(buys > 0, np.ceil(rng.exponential(200 / (0.6 + np.maximum(buys, 1) * 0.5))), np.nan)
        since = np.where(buys > 0, np.clip(since, 1, 365), np.nan)
        logins = rng.negative_binomial(1.2, 1.2 / (1.2 + 3 + 0.5 * buys))
        called = rng.poisson(1.6, pool)
        prod = products[b]

        def expected(age_):
            fit = {"理财": 0.9 * np.exp(-((age_ - 48) / 13) ** 2), "保险": 1.1 * expit((age_ - 50) / 4),
                   "基金": 1.0 * np.exp(-((age_ - 33) / 9) ** 2)}[prod]
            lg = (-4.35 + fit + 0.55 * np.log1p(logins) + 0.38 * np.minimum(buys, 5)
                  + np.where(np.isnan(since), 0, 0.8 * np.exp(-np.nan_to_num(since) / 45))
                  - 0.16 * np.maximum(called - 1, 0) ** 1.3 - 0.45 * (t == 3))
            p = expit(lg)
            mu = 7.2 + 0.62 * t - 0.12 * np.minimum(buys, 6) + {"理财": 0.35, "保险": 0.0, "基金": -0.25}[prod] \
                + 0.35 * (np.log(np.nan_to_num(ticket, nan=np.exp(6.3))) - 6.3)
            return p, mu
        p, mu = expected(age)
        sig = 0.55
        buy = rng.random(pool) < p
        money = np.where(buy, np.round(np.exp(mu + rng.normal(0, sig, pool)), 0), 0)
        dur = np.round(np.where(buy, rng.gamma(5, 75, pool), rng.gamma(1.3, 60, pool))).astype(int)
        amiss = rng.random(pool) < 0.03
        ev = p * np.exp(mu + sig ** 2 / 2)
        alt = np.zeros(pool)
        for _ in range(60):
            pp, mm = expected(rng.choice(c_age, pool)); alt += pp * np.exp(mm + sig ** 2 / 2)
        ev = np.where(amiss, alt / 60, ev)
        parts.append(pd.DataFrame({
            "批次日期": months[b].strftime("%Y-%m-%d"), "客户编号": ids + 500001, "本期主推产品": prod,
            "年龄": np.where(amiss, np.nan, age), "客户等级": tier, "片区": c_city[ids], "近一年购买次数": buys,
            "历史平均客单价": ticket, "距上次购买天数": since, "近30天登录次数": logins, "近90天被叫次数": called,
            "号码尾数": rng.integers(0, 10, pool), "坐席组": rng.choice(["A组", "B组", "C组"], pool),
            "本次通话时长秒": dur, "成交金额": money.astype(int), "ev": ev, "_b": b}))
    df = pd.concat(parts, ignore_index=True)
    pub = df.drop(columns=["ev", "_b"])
    write_csv(pub, "call_list")
    te = (df["_b"] >= 8).values
    write_ans(df[te].assign(row_id=df.index[te])[["row_id", "批次日期", "客户编号", "成交金额", "ev"]]
              .rename(columns={"ev": "oracle_expected_money"}), "call_list_oracle")
    m, g = df["成交金额"].values[te].astype(float), df["_b"].values[te]
    simple = (df["近一年购买次数"] * df["历史平均客单价"].fillna(0)).values[te]
    ev = df["ev"].values[te]
    first = -np.arange(te.sum(), dtype=float)
    TASKS.append(dict(
        name="call_list", file="data/call_list.csv",
        problem="每一期有两千个老客户，电话员只打得完两百个，请告诉我先打给谁，成交的钱才最多。",
        target="成交金额", time="批次日期", keys=["客户编号"], kind="rank", lead=1, span=1, late=["本次通话时长秒"],
        under_cost=None, over_cost=None, capacity=cap, pool=pool, sold_out=None, group="批次日期",
        loss="1 - money captured share: per batch, money of the chosen 200 / money of all 2000; averaged over batches, subtracted from 1",
        eval=dict(split="last 20% of batches", test_start=str(months[8].date()), test_end=str(months[9].date()), batches=2, n_rows=int(te.sum())),
        naive_rule="随便打两百个（期望值）", naive_loss=1 - cap / pool,
        simple_rule="按购买次数乘客单价从高到低打", simple_loss=money_loss(None, simple, m, g, cap),
        oracle_loss=money_loss(None, ev, m, g, cap), oracle_file="data/answers/call_list_oracle.csv",
        oracle_loss_expected=money_loss(None, ev, ev, g, cap), simple_loss_expected=money_loss(None, simple, ev, g, cap),
        expected_note="*_expected: same formula with each customer's true expected money instead of the realised money (less noisy)"))
    README.append(f"""## call_list ({len(df)} rows, share with money {np.mean(df['成交金额'] > 0):.3f})
Hurdle: P(buy) logistic in product-age fit (three products rotate, each with its own age curve), log logins, purchase count (saturating at 5),
recency (exp decay 45 d), call fatigue (convex after the first call), diamond customers harder to win. Amount lognormal (sigma .55): higher tier and higher past ticket -> larger,
frequent buyers -> smaller. So probability and amount partly pull in opposite directions. 片区, 号码尾数, 坐席组 irrelevant. 本次通话时长秒 is a consequence of the call (late).
Never-bought customers have empty ticket and recency; 3% of ages missing at random. Oracle ranks by true expected money (age integrated out when missing).""")
    return pub


# ================================================================ 6 machine_fault
def make_machine_fault():
    rng = np.random.default_rng(20606)
    n = 640
    cls = ["bearing_wear", "imbalance", "misalignment", "lubrication_loss"]
    mtypes = ["pump", "fan", "compressor"]
    prior = {"pump": [.34, .18, .32, .16], "fan": [.27, .47, .12, .14], "compressor": [.40, .15, .22, .23]}
    mt = rng.choice(mtypes, n, p=[.4, .33, .27])
    PR = np.array([prior[m] for m in mt])
    y = np.array([rng.choice(4, p=q) for q in PR])
    rpm = np.round(rng.uniform(900, 3000, n), -1)
    load = np.round(rng.beta(4, 2.2, n) * 100)
    amb = np.round(rng.normal(24, 6, n), 1)
    lr, L = np.log(rpm / 1500), load / 100
    # each feature: value transform, mean given class k, sd
    M = {
        "v1": (lambda k: -0.1 + 2.0 * lr + 0.35 * L + 0.95 * (k == 1) + 0.15 * (k == 2), 0.45),
        "v2": (lambda k: -0.9 + 1.0 * lr + 0.90 * L + 1.00 * (k == 2) + 0.10 * (k == 1), 0.45),
        "ku": (lambda k: np.log(3.2) + 0.48 * (k == 0) + 0.18 * (k == 3) + 0 * L, 0.27),
        "tb": (lambda k: amb + 13 + 22 * L + 6 * (rpm / 1500) + 11.5 * (k == 3) + 3.5 * (k == 0) + 2.5 * (k == 2), 5.0),
        "cu": (lambda k: 8 + 21 * L + 1.3 * (k == 2), 1.6),
        "ac": (lambda k: 66 + 13 * lr + 4.0 * (k == 3) + 2.0 * (k == 0), 3.4),
        "oi": (lambda k: 2.6 + 0.85 * (k == 0) + 0.30 * (k == 3) + 0 * L, 0.70),
    }
    X = {}
    for f, (mu, sd) in M.items():
        X[f] = np.choose(y, [mu(k) * np.ones(n) for k in range(4)]) + rng.normal(0, sd, n)
    for f, fr in (("oi", 0.12), ("ac", 0.05), ("ku", 0.04)):
        X[f] = knock_out(rng, pd.Series(X[f]), fr).values
    lp = np.log(PR)
    for f, (mu, sd) in M.items():
        for k in range(4):
            lp[:, k] += np.nan_to_num(-0.5 * ((X[f] - mu(k)) / sd) ** 2)
    P = np.exp(lp - lp.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    eps = 0.03                                            # technicians write down the wrong type
    flip = rng.random(n) < eps
    lab = np.where(flip, (y + rng.integers(1, 4, n)) % 4, y)
    P = (1 - eps) * P + eps * (1 - P) / 3
    name = np.array(cls)[lab]
    df = pd.DataFrame({
        "record_id": rng.permutation(np.arange(7001, 7001 + n)), "machine_type": mt, "rpm": rpm.astype(int), "load_pct": load.astype(int),
        "ambient_temp_c": amb, "vib_1x_mm_s": np.round(np.exp(X["v1"]), 3), "vib_2x_mm_s": np.round(np.exp(X["v2"]), 3),
        "vib_kurtosis": np.round(np.exp(X["ku"]), 2), "bearing_temp_c": np.round(X["tb"], 1), "current_a": np.round(X["cu"], 2),
        "acoustic_db": np.round(X["ac"], 1), "oil_particles": np.round(np.exp(X["oi"]), 1),
        "inlet_pressure_bar": np.round(rng.normal(4.1, 0.5, n), 2), "humidity_pct": np.round(rng.uniform(25, 90, n)).astype(int),
        "sensor_batch": rng.choice(["S1", "S2", "S3", "S4"], n), "days_since_calibration": rng.integers(1, 180, n), "fault_type": name})
    write_csv(df, "machine_fault")
    te = np.sort(rng.choice(n, n // 5, replace=False)); tr = np.setdiff1d(np.arange(n), te)
    a = pd.DataFrame(P[te], columns=["p_" + c for c in cls]); a.insert(0, "row_id", te); a.insert(1, "fault_type", name[te])
    write_ans(a, "machine_fault_oracle")
    fr = np.array([(name[tr] == c).mean() for c in cls])
    tab = pd.crosstab(mt[tr], name[tr], normalize="index")[cls]
    TASKS.append(dict(
        name="machine_fault", file="data/machine_fault.csv", problem="机器一报警，我想根据传感器的读数马上知道是四种毛病里的哪一种，好让师傅带对配件。",
        target="fault_type", time=None, keys=["record_id"], kind="class", classes=cls, lead=0, span=1, late=[], under_cost=None, over_cost=None,
        capacity=None, pool=None, sold_out=None, loss="log loss: mean of -ln(probability given to the true class), natural log, probabilities clipped at 1e-6",
        eval=dict(split="random 20% of rows; row_ids are 0-based data-row positions in the CSV", n_rows=len(te), row_ids=te.tolist()),
        naive_rule="每次都报四种毛病的历史占比", naive_loss=logloss_multi(name[te], np.tile(fr, (len(te), 1)), cls),
        simple_rule="按机器类型分组的历史占比", simple_loss=logloss_multi(name[te], tab.loc[mt[te]].values, cls),
        oracle_loss=logloss_multi(name[te], P[te], cls), oracle_file="data/answers/machine_fault_oracle.csv"))
    README.append(f"""## machine_fault ({n} rows)
Class drawn from machine-type priors; sensors Gaussian (log scale for vibration, kurtosis, oil) given class and operating point.
1x vibration scales with rpm^2 (imbalance raises it), 2x vibration with rpm and load (misalignment), bearing temperature with ambient + load + rpm (lubrication loss),
kurtosis and oil particles (bearing wear), acoustic (lubrication). Raw readings overlap; readings corrected for operating point separate well.
3% wrong labels. Missing at random in oil, acoustic, kurtosis. Pressure, humidity, sensor batch, calibration days irrelevant. Oracle: exact Bayes posterior incl. label noise.""")
    return df


# ================================================================ 7 house_rent
def make_house_rent():
    rng = np.random.default_rng(20707)
    n = 2400
    cen = {"中心区": (0, 0, .22), "滨江区": (4, 5, .16), "高新区": (-7, 3, .05), "老城区": (2, -4, .06), "北郊": (1, 13, -.12), "西郊": (-14, -4, -.18)}
    names = list(cen)
    k = rng.choice(6, n, p=[.2, .16, .2, .17, .14, .13])
    cx, cy, ce = np.array([cen[m] for m in names]).T
    x, yk = cx[k] + rng.normal(0, 1.9, n), cy[k] + rng.normal(0, 1.9, n)
    share = rng.random(n) < 0.24
    rooms = rng.choice([1, 2, 3, 4], n, p=[.27, .40, .26, .07])
    area = np.where(share, np.round(rng.uniform(8, 26, n), 1), np.round(np.array([0, 42, 74, 105, 145])[rooms] * np.exp(rng.normal(0, .17, n)), 1))
    halls = np.where(rooms == 1, rng.integers(0, 2, n), rng.integers(1, 3, n))
    ymean = np.array([2002, 2013, 2012, 1993, 2010, 2006])[k]
    year = np.clip(np.round(rng.normal(ymean, 6.5)), 1978, 2024)
    total = np.where(year < 2000, rng.choice([5, 6, 7], n), rng.choice([6, 11, 18, 26, 33], n, p=[.2, .22, .28, .2, .14 - .04]))
    lift = np.where(total > 7, 1, (rng.random(n) < 0.12).astype(int))
    floor = np.ceil(rng.random(n) * total).astype(int)
    metro = np.round(np.clip(rng.gamma(1.6, np.array([330, 480, 520, 420, 900, 1100])[k]), 40, 6000), -1)
    deco = rng.choice(["简装", "精装", "豪装", "毛坯"], n, p=[.42, .44, .09, .05])
    orient = rng.choice(["南", "南北", "东", "西", "北"], n, p=[.38, .24, .15, .12, .11])
    school = (rng.random(n) < np.array([.45, .3, .25, .5, .15, .15])[k]).astype(int)

    def logmu(year_, metro_):
        age_ = 2025 - year_
        r = np.hypot(x, yk)
        hot = np.exp(-((x + 7.5) ** 2 + (yk - 4.5) ** 2) / (2 * 1.7 ** 2))
        m = np.where(share, 7.18 + 0.38 * np.log(area / 15), 8.22 + 0.74 * np.log(area / 75) + 0.03 * (halls - 1))
        m = m + ce[k] - 0.022 * r + 0.24 * hot
        m = m + (0.13 + 0.012 * r) * np.exp(-metro_ / 650)
        m = m + np.where(lift == 1, 0.035 * np.log(floor), -0.045 * np.maximum(floor - 3, 0) - 0.03 * (floor == 1))
        m = m - 0.011 * np.minimum(age_, 24)
        d = pd.Series(deco).map({"毛坯": -.2, "简装": 0, "精装": .10, "豪装": .20}).values
        m = m + d * (1 + 0.6 * (age_ < 10)) + pd.Series(orient).map({"南": .03, "南北": .05, "东": 0, "西": -.02, "北": -.05}).values
        return m + 0.07 * school * ((rooms >= 2) & ~share)
    mu = logmu(year, metro)
    heavy = rng.random(n) < 0.025
    noise = lambda s: rng.normal(0, 0.085, s) + (rng.random(s) < 0.025) * rng.normal(0, 0.35, s)
    rent = np.exp(mu + rng.normal(0, 0.085, n) + heavy * rng.normal(0, 0.35, n))
    rent = np.round(rent / 10) * 10
    te = np.sort(rng.choice(n, n // 5, replace=False)); tr = np.setdiff1d(np.arange(n), te)
    typo = rng.choice(tr, 6, replace=False)
    rent[typo] = rent[typo] * 10
    ymiss, mmiss = rng.random(n) < 0.12, rng.random(n) < 0.05
    orc = np.exp(mu)
    draws = np.empty((n, 300))
    by_d = [np.where(k == j)[0] for j in range(6)]
    for q in range(300):
        pick = np.empty(n, int)
        for j in range(6):
            pick[by_d[j]] = rng.choice(by_d[j], len(by_d[j]))
        draws[:, q] = logmu(np.where(ymiss, year[pick], year), np.where(mmiss, metro[pick], metro)) + noise(n)
    miss = ymiss | mmiss
    orc[miss] = np.exp(np.median(draws[miss], 1))
    df = pd.DataFrame({
        "房源编号": rng.permutation(np.arange(300001, 300001 + n)), "区域": np.array(names)[k],
        "经度": np.round(120.50 + x / 95.0, 5), "纬度": np.round(31.20 + yk / 111.0, 5),
        "出租方式": np.where(share, "合租", "整租"), "面积": area, "室": rooms, "厅": halls, "所在楼层": floor, "总楼层": total,
        "有无电梯": np.where(lift == 1, "有", "无"), "建成年份": np.where(ymiss, np.nan, year), "装修": deco, "朝向": orient,
        "距地铁米数": np.where(mmiss, np.nan, metro), "附近有无学校": school, "照片张数": rng.integers(3, 21, n),
        "发布渠道": rng.choice(["中介", "房东", "平台"], n, p=[.6, .15, .25]), "描述字数": np.round(rng.gamma(4, 45, n)).astype(int),
        "月租金": rent.astype(int)})
    write_csv(df, "house_rent")
    write_ans(pd.DataFrame({"row_id": te, "月租金": rent[te].astype(int), "oracle": np.round(orc[te], 1)}), "house_rent_oracle")
    t = df.iloc[tr]
    med = t.groupby("出租方式")["月租金"].median()
    um = (t["月租金"] / t["面积"]).groupby([t["区域"], t["出租方式"]]).median()
    e = df.iloc[te]
    TASKS.append(dict(
        name="house_rent", file="data/house_rent.csv", problem="我手上有一批房子要出租，想知道每套按它的条件每个月该租多少钱才合适。",
        target="月租金", time=None, keys=["房源编号"], kind="number", lead=0, span=1, late=[], under_cost=None, over_cost=None,
        capacity=None, pool=None, sold_out=None, loss="absolute error: mean over rows of |y - prediction|",
        eval=dict(split="random 20% of rows; row_ids are 0-based data-row positions in the CSV", n_rows=len(te), row_ids=te.tolist()),
        naive_rule="同出租方式的租金中位数", naive_loss=mae(rent[te], med.loc[e["出租方式"]].values),
        simple_rule="同区域同出租方式的每平米租金中位数乘面积", simple_loss=mae(rent[te], um.loc[list(zip(e["区域"], e["出租方式"]))].values * e["面积"].values),
        oracle_loss=mae(rent[te], orc[te]), oracle_file="data/answers/house_rent_oracle.csv"))
    README.append(f"""## house_rent ({n} rows)
log rent: whole flats area^0.74, shared rooms area^0.38 on another base; district effect, distance to centre, one local hot spot near (-7.5, 4.5) km;
metro premium decaying over 650 m and larger far from the centre; floor good with a lift, bad above 3 without; building age matters up to 24 years;
decoration worth more in buildings under 10 years; school matters for whole flats with 2+ rooms; orientation small.
Noise 8.5% plus 2.5% heavy-tailed rows; six x10 typing errors, none in the listed test rows. 12% missing year, 5% missing metro distance (random).
照片张数, 发布渠道, 描述字数 irrelevant. Oracle: conditional median, missing values integrated over the same district.""")
    return df


# ================================================================ 8 spare_parts
def make_spare_parts():
    rng = np.random.default_rng(20808)
    nm, npart, test_m = 60, 120, 48
    months = pd.date_range("2021-07-01", periods=nm, freq="MS")
    mo = months.month.values
    cats = ["轴承", "密封件", "滤芯", "皮带", "电控件"]
    parts = []
    for i in range(npart):
        cat = rng.choice(cats, p=[.25, .25, .2, .15, .15])
        rate = np.exp(rng.normal({"轴承": -.8, "密封件": -.4, "滤芯": -.1, "皮带": -.65, "电控件": -1.3}[cat], 0.8))
        m = np.exp(rng.normal(1.15, 0.65))
        start = int(rng.integers(8, 40)) if rng.random() < 0.12 else 0
        inst0, gr = rng.integers(15, 220), rng.normal(0.002, 0.006)
        inst = np.maximum(np.round(inst0 * np.exp(gr * np.arange(nm) + np.cumsum(rng.normal(0, .006, nm)))), 1)
        r = rate * (inst / inst0) ** 0.8
        if cat == "滤芯":
            r = r * np.exp(0.22 * np.cos(2 * np.pi * (mo - 7) / 12))
        if rng.random() < 0.06:                            # being phased out
            r = r * np.exp(-np.maximum(np.arange(nm) - int(rng.integers(20, 45)), 0) / 9)
        p = 1 - np.exp(-r)
        size = 1 + rng.negative_binomial(2.0, 2.0 / (2.0 + m), nm)
        d = np.where(rng.random(nm) < p, size, 0)
        if rng.random() < 0.10:                            # a one-off big order
            j = int(rng.integers(start, nm)); d[j] += int(rng.integers(20, 60))
        u = (0.5 - (1 - p)) / p
        q = np.where(1 - p >= 0.5, 0, 1 + stats.nbinom.ppf(np.clip(u, 0, 1), 2.0, 2.0 / (2.0 + m)))
        price = np.round(np.exp(rng.normal({"轴承": 5, "密封件": 3.2, "滤芯": 4, "皮带": 4.3, "电控件": 6.4}[cat], .5)), 1)
        parts.append(pd.DataFrame({"月份": months.strftime("%Y-%m-%d"), "备件编号": f"BJ{1000 + i}", "备件类别": cat, "在用设备数": inst.astype(int),
                                   "采购单价": price, "供货周期天数": int(rng.choice([7, 15, 30, 45, 60])), "库位": rng.choice(list("ABCDEF")) + str(rng.integers(1, 30)),
                                   "需求量": d.astype(int), "oracle": q, "_m": np.arange(nm)})[start:])
    df = pd.concat(parts).sort_values(["_m", "备件编号"]).reset_index(drop=True)
    df["采购单价"] = knock_out(rng, df["采购单价"], 0.03)
    pub = df.drop(columns=["oracle", "_m"])
    write_csv(pub, "spare_parts")
    te = (df["_m"] >= test_m).values
    write_ans(df[te].assign(row_id=df.index[te])[["row_id", "月份", "备件编号", "需求量", "oracle"]], "spare_parts_oracle")
    g = df.groupby("备件编号")["需求量"]
    last = g.shift(1).fillna(0).values
    med = g.transform(lambda s: s.shift(1).rolling(24, min_periods=1).median()).fillna(0).values
    y = df["需求量"].values[te]
    TASKS.append(dict(
        name="spare_parts", file="data/spare_parts.csv", problem="仓库里一百多种维修备件，很多月份根本没人领，我想知道下个月每种大概会用掉几个。",
        target="需求量", time="月份", keys=["备件编号"], kind="number", lead=1, span=1, late=[], under_cost=None, over_cost=None,
        capacity=None, pool=None, sold_out=None, loss="absolute error: mean over rows of |y - prediction|",
        eval=dict(split="last 20% of months, one month at a time", test_start=str(months[test_m].date()), test_end=str(months[-1].date()), n_rows=int(te.sum())),
        naive_rule="上个月用了几个就报几个", naive_loss=mae(y, last[te]),
        simple_rule="每种备件最近24个月的中位数", simple_loss=mae(y, med[te]), zero_loss=mae(y, np.zeros(te.sum())),
        oracle_loss=mae(y, df["oracle"].values[te]), oracle_file="data/answers/spare_parts_oracle.csv"))
    README.append(f"""## spare_parts ({len(df)} rows, zero share {np.mean(df['需求量'] == 0):.3f})
Per part: P(any demand) = 1-exp(-rate), order size 1 + negative binomial; rates and sizes are part-specific and nearly constant.
Weak drivers only: installed base^0.8, mild summer season for 滤芯, ~6% of parts phased out, ~12% introduced late, rare one-off big orders.
This is the task where a simple rule (a per-part trailing median) is meant to be close to the best. 单价, 供货周期, 库位 irrelevant.
Oracle: exact median of the demand distribution (one-off orders ignored).""")
    return pub


# ================================================================ sanity
def task_loss(t, df, te, pred):
    """Loss of a prediction vector for the test rows (class tasks: probability matrix)."""
    y = df[t["target"]].values[te]
    if t["name"] == "shop_stock":
        y = pd.read_csv(ROOT / t["true_target_file"])["真实需求"].values[te]
        return stock_cost(y, pred)
    if t["kind"] == "number":
        return mae(y, pred)
    if t["kind"] == "rank":
        return money_loss(None, pred, y.astype(float), df[t["group"]].values[te], t["capacity"])
    return logloss_bin(y, pred[:, 1]) if t["name"] == "churn" else logloss_multi(y, pred, sorted(t["classes"]))


def test_mask(t, df):
    if t["time"]:
        return (df[t["time"]] >= t["eval"]["test_start"]).values
    m = np.zeros(len(df), bool); m[t["eval"]["row_ids"]] = True
    return m


def sanity():
    """Reload every CSV; no single known-in-advance column may come near the oracle on its own."""
    lines = []
    for t in TASKS:
        df = pd.read_csv(ROOT / t["file"])
        t["rows"] = len(df)
        assert 400 <= len(df) <= 20000, t["name"]
        te = test_mask(t, df)
        assert te.sum() == t["eval"]["n_rows"], (t["name"], te.sum())
        assert df[t["target"]].notna().all()
        kc = ([t["time"]] if t["time"] else []) + t["keys"]
        assert not df.duplicated(kc).any(), t["name"]
        assert t["oracle_loss"] < 0.9 * t["naive_loss"], (t["name"], t["oracle_loss"], t["naive_loss"])
        assert t["oracle_loss"] < t["simple_loss"], t["name"]
        ytr = df[t["target"]].values[~te]
        best = []
        for c in df.columns:
            if c in (t["target"], t["time"]):
                continue
            col = df[c]
            x = (pd.Series(pd.factorize(col)[0]) if not pd.api.types.is_numeric_dtype(col) else col).astype(float).fillna(-9999).values[:, None]
            if t["kind"] == "class":
                P = DecisionTreeClassifier(min_samples_leaf=25, random_state=0).fit(x[~te], ytr).predict_proba(x[te])
            else:
                P = DecisionTreeRegressor(min_samples_leaf=25, random_state=0).fit(x[~te], ytr).predict(x[te])
            l = task_loss(t, df, te, P)
            best.append((l, c, c in t["late"]))
            if c not in t["late"]:
                assert l > 1.05 * t["oracle_loss"], ("possible leak", t["name"], c, l, t["oracle_loss"])
        ok = min(b for b in best if not b[2])
        late = min([b for b in best if b[2]], default=(np.nan, "-", True))
        lines.append(f"| {t['name']} | {len(df)} | {t['naive_loss']:.4g} | {t['simple_loss']:.4g} | {t['oracle_loss']:.4g} | {ok[1]} {ok[0]:.4g} | {late[1]} {late[0]:.4g} |")
    return lines


def main():
    t0 = time.time()
    for f in (make_shop_stock, make_visitors, make_power, make_churn, make_call_list, make_machine_fault, make_house_rent, make_spare_parts):
        f()
    lines = sanity()

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return round(float(o), 5)
        return int(o) if isinstance(o, np.integer) else o
    hide = ("simple_rule", "simple_loss", "zero_loss", "simple_loss_expected")   # would hint at the mechanisms; README has them
    public = [{k: v for k, v in t.items() if k not in hide} for t in TASKS]
    (DATA / "tasks.json").write_text(json.dumps(clean(public), ensure_ascii=False, indent=1), encoding="utf-8")
    head = ("# Mechanisms (AUDIT ONLY - do not read before the comparison is finished)\n\n"
            "Generated by generate.py. Oracle = knows the mechanism and everything observable at decision time (including slow hidden levels up to that moment), not the noise.\n\n")
    table = ("\n\n## Sanity table\n| task | rows | naive | simple rule | oracle | best single known column (tree) | best single late column |\n|---|---|---|---|---|---|---|\n" + "\n".join(lines) + "\n\nSimple rules: " + "; ".join(f"{t['name']} = {t['simple_rule']}" for t in TASKS) + "\n")
    (DATA / "README.md").write_text(head + "\n\n".join(README) + table, encoding="utf-8")
    for t in TASKS:                                          # nothing here reveals a mechanism
        print(f"{t['name']:14s} rows {t['rows']:6d}  naive {t['naive_loss']:.4g}  oracle {t['oracle_loss']:.4g}")
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
