# -*- coding: utf-8 -*-
"""第六套盲测题生成脚本。固定种子，可重复。
每题分别保存 csv、oracle、draws；最后写 tasks.json 和 README.md。
统一做法：
 - 时间题的“状态”全部由已经发生、已经入表的数据决定（观测驱动），所以给定历史后，未来分布是精确可算的；
 - draws：站在每次做决定的那一刻，保持已知条件不变，重抽噪声（含当时还不知道的实际天气）200 次；
 - oracle：用另外一批独立重抽（不是那 200 次）算出的最优报数。
"""
import json, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data"); ANS = os.path.join(DATA, "answers")
os.makedirs(ANS, exist_ok=True)
SEED = 60606
ND = 200
TASKS = []; REPORT = []; README = []

CNY = pd.to_datetime(["2022-02-01", "2023-01-22", "2024-02-10", "2025-01-29", "2026-02-17", "2027-02-06"])
DUANWU = pd.to_datetime(["2022-06-03", "2023-06-22", "2024-06-10", "2025-05-31", "2026-06-19"])
ZHONGQIU = pd.to_datetime(["2022-09-10", "2023-09-29", "2024-09-15", "2025-10-06", "2026-09-25"])


def holiday_names(dates):
    out = np.array(["无"] * len(dates), dtype=object)
    s = pd.Series(range(len(dates)), index=dates)

    def put(a, n, name):
        for k in range(n):
            d = a + pd.Timedelta(days=k)
            if d in s.index:
                out[s[d]] = name
    for y in range(2022, 2028):
        put(pd.Timestamp(y, 1, 1), 1, "元旦"); put(pd.Timestamp(y, 4, 4), 3, "清明")
        put(pd.Timestamp(y, 5, 1), 5, "五一"); put(pd.Timestamp(y, 10, 1), 7, "国庆")
    for d in DUANWU: put(d, 3, "端午")
    for d in ZHONGQIU: put(d, 1, "中秋")
    for d in CNY: put(d - pd.Timedelta(days=1), 8, "春节")
    return out


def cny_offset(dates):
    """离最近一次春节初一的天数，节前为负。"""
    a = np.array([[(d - c).days for c in CNY] for d in dates])
    return a[np.arange(len(a)), np.abs(a).argmin(1)]


def temp_process(rng, dates, mean=17., amp=12., sd=2.4, rho=0.75):
    doy = dates.day_of_year.values
    base = mean - amp * np.cos(2 * np.pi * (doy - 20) / 365.25)
    e = np.zeros(len(dates))
    for t in range(1, len(dates)):
        e[t] = rho * e[t - 1] + rng.normal(0, sd * np.sqrt(1 - rho ** 2))
    return base + e


def rain_process(rng, dates, wet=0.30, summer=0.18, scale=9.):
    doy = dates.day_of_year.values
    p = wet + summer * np.sin(2 * np.pi * (doy - 95) / 365.25)
    r = np.zeros(len(dates)); prev = False
    for t in range(len(dates)):
        q = min(0.9, p[t] * (1.6 if prev else 0.75)); prev = rng.random() < q
        if prev:
            r[t] = rng.gamma(0.8, scale * (1 + 0.6 * np.sin(2 * np.pi * (doy[t] - 95) / 365.25)))
    return np.round(r, 1)


def rain_actual(rng, fc, shape):
    """实际降雨：预报有雨时按倍数偏差，预报无雨时偶尔有小雨。fc 可广播到 shape。"""
    fc = np.broadcast_to(fc, shape)
    a = fc * np.exp(rng.normal(-0.05, 0.38, shape))
    b = np.where(rng.random(shape) < 0.07, rng.gamma(0.8, 3.0, shape), 0.0)
    return np.round(np.where(fc > 0.05, a, b), 1)


def pinball(d, q, cu, co):
    return cu * np.maximum(d - q, 0) + co * np.maximum(q - d, 0)


def save(df, name):
    df.to_csv(os.path.join(DATA, name + ".csv"), index=False)


def save_draws(name, rid, draws):
    assert draws.shape == (len(rid), ND), draws.shape
    np.savez_compressed(os.path.join(ANS, name + "_draws.npz"), row_id=np.asarray(rid, dtype=np.int64), draws=draws)


def save_oracle(name, rid, d):
    out = pd.DataFrame({"row_id": rid})
    for k, v in d.items(): out[k] = v
    out.to_csv(os.path.join(ANS, name + "_oracle.csv"), index=False)


def base_task(**k):
    t = dict(name=None, file=None, problem=None, target=None, time=None, keys=[], kind=None, lead=0, span=1, late=[],
             under_cost=None, over_cost=None, capacity=None, pool=None, sold_out=None)
    t.update(k); t["file"] = "data/%s.csv" % t["name"]
    return t


def lag_naive(df, keys, time, target, test_mask, step, tries=6):
    """同一对象上一周同一时刻；缺了就再往前一周。"""
    look = df[keys + [time, target]].copy()
    q = df.loc[test_mask, keys + [time]].copy()
    ans = np.full(len(q), np.nan)
    for k in range(1, tries + 1):
        m = q.copy(); m[time] = m[time] - step * k
        v = m.merge(look, on=keys + [time], how="left")[target].values.astype(float)
        ans = np.where(np.isnan(ans), v, ans)
    return ans


def share(labels_a, labels_b):
    """两段时间各状态占比的最大差（百分点）。"""
    a = pd.Series(labels_a).value_counts(normalize=True); b = pd.Series(labels_b).value_counts(normalize=True)
    idx = a.index.union(b.index)
    return float((a.reindex(idx, fill_value=0) - b.reindex(idx, fill_value=0)).abs().max() * 100)


def finish(task, rows, naive, oracle, oracle_draws, extra=None):
    task["naive_loss"] = round(float(naive), 5); task["oracle_loss"] = round(float(oracle), 5)
    task["oracle_file"] = "data/answers/%s_oracle.csv" % task["name"]
    task["rows"] = int(rows)
    if extra: task.update(extra)
    TASKS.append(task)
    REPORT.append((task["name"], task["kind"], rows, task["eval"]["n_rows"], naive, oracle, oracle_draws,
                   abs(oracle - oracle_draws) / oracle_draws * 100))
    print("%-14s %-7s rows=%d test=%d naive=%.5f oracle=%.5f draws=%.5f gap=%.2f%%" % REPORT[-1], flush=True)


# ------------------------------------------------------------------ 1 垃圾清运
def garbage():
    name = "garbage_haul"; rng = np.random.default_rng(SEED + 1)
    S, D, B = 16, 1085, 7; T0 = 868
    dates = pd.date_range("2023-09-04", periods=D)
    wd = dates.day_of_week.values; doy = dates.day_of_year.values; hol = holiday_names(dates); co = cny_offset(dates)
    typ = np.array(["老城区", "新小区", "城中村", "商圈"] * 4, dtype=object)
    hh = np.round(rng.uniform(2200, 7800, S) * np.where(typ == "商圈", 0.55, 1), -1)
    shops = np.round(np.where(typ == "商圈", rng.uniform(260, 520, S), rng.uniform(30, 170, S)))
    kg = pd.Series(typ).map({"老城区": 2.1, "新小区": 1.75, "城中村": 2.6, "商圈": 1.9}).values
    market = np.zeros(S, bool); market[[0, 2, 5, 8, 10, 14]] = True
    moff = rng.integers(0, 5, S)
    is_market = np.array([(np.arange(D) + moff[s]) % 5 == 0 if market[s] else np.zeros(D, bool) for s in range(S)]).T
    p1 = pd.Timestamp("2025-04-01"); p2 = pd.Timestamp("2025-10-13")
    phase = np.where(np.isin(np.arange(S), [1, 3, 4, 6, 9, 12, 13, 15]), 0, 1)
    pol = np.array([[max(0, (d - (p1 if phase[s] == 0 else p2)).days + 1) for s in range(S)] for d in dates])
    fc_r = rain_process(rng, dates); fc_t = np.round(temp_process(rng, dates) + 4, 1)
    wshop = np.array([0.95, 0.9, 0.92, 0.97, 1.12, 1.35, 1.25])
    whome = np.array([1.13, 1.0, 0.97, 0.96, 0.98, 1.0, 1.04])
    mk_size = rng.uniform(2.2, 4.6, S); area = np.arange(S) // 4

    def base(t, rain):
        """rain: (M,S) 当天实际降雨（同片区相同）；返回 (M,S) 没考虑大雨延误时的应清量"""
        home = hh * kg / 1000 * whome[wd[t]]
        ramp = np.minimum(pol[t] / 30., 1.0)
        home = home * (1 - 0.15 * ramp)
        c = co[t]
        out = np.ones(S)
        if -9 <= c <= -3: out = np.where(typ == "城中村", 1.05, 1.22)
        elif -2 <= c <= 12: out = pd.Series(typ).map({"老城区": 1.05, "新小区": 0.80, "城中村": 0.45, "商圈": 0.85}).values
        home = home * out
        if hol[t] in ("国庆", "五一"): home = home * np.where(typ == "新小区", 0.88, 1.0)
        shop = shops * 0.021 * wshop[wd[t]]
        if -1 <= c <= 5: shop = shop * 0.4
        elif hol[t] in ("国庆", "五一", "元旦", "端午", "中秋"): shop = shop * 1.25
        melon = 0.0011 * hh * np.exp(-((doy[t] - 205) / 26.) ** 2) * 0.32
        leaf = np.where(typ == "老城区", 2.6, 0.7) * np.exp(-((doy[t] - 328) / 13.) ** 2)
        mk = mk_size * (0.35 * is_market[t] + (1.0 * is_market[t - 1] if t > 0 else 0))
        wet = 0.00022 * hh[None, :] * 0.11 * np.minimum(np.maximum(rain - 5, 0), 40)
        return (home + shop + melon + leaf + mk)[None, :] + wet

    def step(t, st, r, g):
        """st=(L,e,carry)；r 当天各站实际降雨 (M,S)"""
        L, e, carry = st
        b = base(t, r); heavy = r > 25
        mu = np.where(heavy, 0.80 * b, b) + carry + L + 0.28 * e
        sd = 0.35 + 0.045 * b
        en = g.standard_normal(b.shape) * sd
        y = np.maximum(mu + en, 0.2)
        return y, (0.992 * L + 0.09 * en, en, np.where(heavy, 0.20 * b, 0.0))

    act_r = rain_actual(rng, fc_r[:, None], (D, 4))[:, area]
    st = tuple(np.zeros((1, S)) for _ in range(3)); Y = np.zeros((D, S))
    g2 = np.random.default_rng(SEED + 101); MO = 1500
    dr = np.zeros((D - T0, S, ND)); orc = np.zeros((D - T0, S))
    for t in range(D):
        if t >= T0 and (t - T0) % B == 0:
            M = ND + MO; s2 = tuple(np.repeat(x, M, 0) for x in st)
            for k in range(B):
                yy, s2 = step(t + k, s2, rain_actual(g2, fc_r[t + k], (M, 4))[:, area], g2)
                yy = np.round(yy, 1)
                dr[t - T0 + k] = yy[:ND].T; orc[t - T0 + k] = np.median(yy[ND:], 0)
        y, st = step(t, st, act_r[t:t + 1], rng); Y[t] = np.round(y[0], 1)

    names = ["%s%02d站" % ({"老城区": "老", "新小区": "新", "城中村": "村", "商圈": "商"}[typ[s]], s + 1) for s in range(S)]
    trucks = rng.integers(2, 7, S)
    rec = []
    for t in range(D):
        for s in range(S):
            rec.append((t, s, dates[t], names[s], typ[s], hh[s], shops[s], trucks[s], int(is_market[t, s]), int(pol[t, s] > 0),
                        hol[t], fc_t[t], fc_r[t], act_r[t, s], Y[t, s], "东南西北"[area[s]] + "片区"))
    df = pd.DataFrame(rec, columns=["t", "s", "日期", "中转站", "街道类型", "居民户数", "商铺数", "登记车辆数", "是否集市日", "是否定时投放",
                                    "节假日", "预报最高气温", "预报降雨毫米", "实际降雨毫米", "清运吨数", "片区"])
    n = len(df); dev = (df.t < T0).values
    df["过磅车次"] = np.maximum(1, np.round(df["清运吨数"] / 4.6 + rng.normal(0, 0.6, n))).astype(int)
    df["磅房湿度"] = np.round(np.clip(rng.normal(62, 11, n), 20, 98))
    for c, p in [("居民户数", .006), ("磅房湿度", .02), ("预报最高气温", .005)]:
        df.loc[rng.random(n) < p, c] = np.nan
    bad = dev & (rng.random(n) < 0.0015); df.loc[bad, "清运吨数"] = np.round(df.loc[bad, "清运吨数"] * 10, 1)
    drop = dev & (rng.random(n) < 0.006); df = df[~drop].reset_index(drop=True)
    te = (df.t >= T0).values; rid = np.where(te)[0]; tt = df.t.values[te] - T0; ss = df.s.values[te]
    draws = dr[tt, ss]; o = orc[tt, ss]; y = df["清运吨数"].values[te]
    nv = lag_naive(df, ["中转站"], "日期", "清运吨数", te, pd.Timedelta(days=7))
    out = df.drop(columns=["t", "s"]); out["日期"] = out["日期"].dt.strftime("%Y-%m-%d")
    out = out[["日期", "中转站", "片区", "街道类型", "居民户数", "商铺数", "登记车辆数", "是否集市日", "是否定时投放", "节假日", "预报最高气温", "预报降雨毫米",
               "实际降雨毫米", "过磅车次", "磅房湿度", "清运吨数"]]
    save(out, name); save_draws(name, rid, draws.astype(np.float32)); save_oracle(name, rid, {"oracle": np.round(o, 3)})
    task = base_task(name=name, problem="我们管着全区十六个垃圾中转站，每周要提前排好接下来七天的清运车，想知道每个站每天大概要清走多少吨垃圾。",
                     target="清运吨数", time="日期", keys=["中转站"], kind="number", lead=1, span=7, late=["实际降雨毫米", "过磅车次", "磅房湿度"])
    ps = dates[T0 - 364]; pe = ps + pd.Timedelta(days=D - T0)
    task["loss"] = "absolute error: mean over rows of |y - prediction|"
    task["eval"] = dict(split="last 20% of dates, consecutive non-overlapping 7-day blocks", test_start=str(dates[T0].date()),
                        test_end=str(dates[-1].date()), practice_start=str(ps.date()), practice_end=str(pe.date()), blocks=(D - T0) // 7,
                        n_rows=int(te.sum()), note="each block is predicted with data up to the day before the block starts")
    task["naive_rule"] = "同一个站上周同一天的清运吨数"
    finish(task, len(out), np.abs(y - nv).mean(), np.abs(y - o).mean(), np.abs(draws - o[:, None]).mean())
    README.append(("garbage_haul 垃圾清运（number，按天，一次报七天）", """
写法：加法为主。应清量 = 居民部分 + 商铺部分 + 瓜皮季 + 落叶季 + 集市 + 雨水增重。
- 居民部分 = 户数 × 每户公斤数（老城区 2.1、新小区 1.75、城中村 2.6、商圈 1.9）× 星期系数（周一最高 1.13）。
- 定时投放实行后，居民部分在 30 天内逐步降 15%；一批 2025-04-01、一批 2025-10-13 实行。
- 春节前 3 到 9 天增加（约 22%，城中村 5%）；初一前 2 天到后 12 天：城中村剩 45%，新小区剩 80%，商圈 85%，老城区 105%。国庆五一新小区降 12%。
- 商铺部分 = 商铺数 × 0.021 × 星期系数（周六 1.35）；春节 0.4 倍，其他假日 1.25 倍。
- 集市：当天 0.35 份，第二天 1 份（每站 2.2 到 4.6 吨）。瓜皮季在 7 月下旬，落叶季在 11 月下旬（老城区更明显）。
- 实际降雨超过 5 毫米开始增重；超过 25 毫米当天只清得走 80%，剩下 20% 第二天补上。增重 = 0.0000242 × 户数 × min(降雨 − 5, 40)。预报全区一个数，实际降雨四个片区各不相同。
- 最近状态：当天误差的 28% 带到第二天，9% 留进缓慢变化的水平（每天衰减到 0.992）。噪声标准差 = 0.35 + 4.5% × 应清量。
- 没用的列：磅房湿度、登记车辆数。录入错误：开发期 0.15% 的吨数多写一个零；少量缺行、缺户数。
- oracle：站在每周开始前一天，已知全部历史和预报，重抽实际降雨与误差 1500 次取中位数。
"""))
    def lab(m): return ["热" if x >= 28 else "冷" if x < 14 else "中" for x in fc_t[m]]
    tix = np.arange(D); pa = (dates >= ps) & (dates < pe)
    return name, share(lab(pa), lab(tix >= T0))


# ------------------------------------------------------------------ 2 售后热线
def hotline():
    name = "service_hotline"; rng = np.random.default_rng(SEED + 2)
    D, T0 = 960, 768
    dates = pd.date_range("2023-12-10", periods=D)
    wd = dates.day_of_week.values; hol = holiday_names(dates); ish = hol != "无"
    fcd = temp_process(rng, dates, 16.5, 12.5, 2.6); hrs = np.arange(24)
    diur = 3.8 * np.sin(2 * np.pi * (hrs - 9) / 24)
    fc = np.round(fcd[:, None] + diur[None, :] + rng.normal(0, 0.3, (D, 24)), 1)
    wk = np.array([2, 1.4, 1, .8, .8, 1.2, 3, 9, 28, 47, 52, 45, 33, 36, 44, 46, 43, 38, 34, 36, 33, 23, 11, 5.])
    we = np.array([3, 2, 1.4, 1, .9, 1.1, 2, 5, 15, 30, 40, 42, 37, 35, 36, 36, 34, 32, 33, 37, 36, 28, 16, 7.])
    sms = np.zeros((D, 24)); cand = np.where((wd < 5) & ~ish)[0]
    for d in cand:
        if rng.random() < 0.13: sms[d, rng.choice([10, 10, 15])] = np.round(rng.uniform(15, 90))
    ker = np.array([0.34, 0.30, 0.17, 0.09, 0.05, 0.03])
    sadd = np.zeros((D, 24))
    for d in range(D):
        for h in np.where(sms[d] > 0)[0]:
            for k, w in enumerate(ker):
                if h + k < 24: sadd[d, h + k] += 1.25 * sms[d, h] * w
    recall = pd.Timestamp("2025-09-10"); app = pd.Timestamp("2025-06-02")

    def base(d, tact):
        """tact (M,24) 当天实际气温"""
        shp = we if (wd[d] >= 5 or ish[d]) else wk
        lg = np.zeros(24) + 0.00035 * d
        if not ish[d]:
            if wd[d] == 0: lg += 0.17
            if d > 0 and ish[d - 1]: lg += 0.33
        else: lg -= 0.25
        if hol[d] == "春节": lg -= 0.45
        if dates[d] >= app: lg += np.where((hrs >= 8) & (hrs <= 20), -0.19, 0)
        if dates[d] >= recall: lg += 0.45 * np.exp(-(dates[d] - recall).days / 40.)
        tm = tact.mean(1)
        th = np.minimum(0.085 * np.maximum(tm - 24.0, 0), 0.75) + np.minimum(0.05 * np.maximum(4 - tm, 0), 0.35)
        return shp[None, :] * np.exp(lg[None, :] + th[:, None]) + sadd[d][None, :]

    def step(d, s, tact, g):
        b = base(d, tact); M = b.shape[0]
        lam = b * np.exp(s + g.normal(0, 0.06, M))[:, None]
        y = g.poisson(lam * g.gamma(30, 1 / 30., b.shape))
        r = np.clip(np.log((y.sum(1) + 5) / (b.sum(1) + 5)), -1, 1)
        return y, 0.62 * r

    def draw_t(g, d, M): return np.round(fc[d][None, :] + g.normal(0, 1.2, M)[:, None] + g.normal(0, 0.35, (M, 24)), 1)
    Y = np.zeros((D, 24), int); TA = np.zeros((D, 24)); s = np.zeros(1)
    g2 = np.random.default_rng(SEED + 102); MO = 2000
    dr = np.zeros((D - T0, 24, ND)); orc = np.zeros((D - T0, 24))
    for d in range(D):
        if d >= T0:
            M = ND + MO; yy, _ = step(d, np.repeat(s, M), draw_t(g2, d, M), g2)
            dr[d - T0] = yy[:ND].T; orc[d - T0] = np.median(yy[ND:], 0)
        TA[d] = draw_t(rng, d, 1)[0]
        y, s = step(d, s, TA[d][None, :], rng); Y[d] = y[0]
    ag = np.where((hrs >= 8) & (hrs <= 21), 9, 2)[None, :] + np.where(wd >= 5, -2, 0)[:, None] * ((hrs >= 8) & (hrs <= 21))[None, :]
    ag = np.maximum(1, ag + rng.integers(-1, 2, (D, 24)))
    n = D * 24; dd = np.repeat(np.arange(D), 24); hh = np.tile(hrs, D)
    df = pd.DataFrame({"d": dd, "h": hh, "ts": dates[dd] + pd.to_timedelta(hh, unit="h"), "calls": Y.ravel().astype(float),
                       "temp_forecast_c": fc.ravel(), "temp_actual_c": TA.ravel(), "sms_sent_k": sms.ravel().astype(int),
                       "is_holiday": ish[dd].astype(int), "agents_on_shift": ag.ravel(),
                       "trunk_line_id": rng.choice(["A", "B", "C"], n)})
    df["avg_wait_sec"] = np.round(np.clip(12 + 7 * df.calls / df.agents_on_shift + rng.normal(0, 6, n), 0, None), 1)
    dev = (df.d < T0).values
    df.loc[rng.random(n) < .006, "temp_forecast_c"] = np.nan
    df.loc[rng.random(n) < .01, "avg_wait_sec"] = np.nan
    bad = dev & (rng.random(n) < .0012); df.loc[bad, "calls"] = 0.0   # 系统掉线记成 0
    drop = dev & (rng.random(n) < .003); df = df[~drop].reset_index(drop=True)
    te = (df.d >= T0).values; rid = np.where(te)[0]; i = df.d.values[te] - T0; j = df.h.values[te]
    draws = dr[i, j]; o = orc[i, j]; y = df.calls.values[te]
    df["_k"] = 0
    nv = lag_naive(df, ["_k"], "ts", "calls", te, pd.Timedelta(days=7))
    out = df[["ts", "calls", "temp_forecast_c", "temp_actual_c", "sms_sent_k", "is_holiday", "agents_on_shift", "trunk_line_id", "avg_wait_sec"]].copy()
    out["calls"] = out["calls"].astype(int); out["ts"] = out["ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
    save(out, name); save_draws(name, rid, draws.astype(np.int32)); save_oracle(name, rid, {"oracle": o})
    ps = pd.Timestamp(dates[T0]) - pd.Timedelta(days=365); pe = ps + pd.Timedelta(days=D - T0)
    task = base_task(name=name, problem="我们是做空调和热水器的，售后热线每天晚上要排好第二天的客服班，想一次知道第二天二十四个小时每小时大概会打进来多少个电话。",
                     target="calls", time="ts", keys=[], kind="number", lead=1, span=24, late=["temp_actual_c", "avg_wait_sec"])
    task["loss"] = "absolute error: mean over hours of |y - prediction|"
    task["eval"] = dict(split="last 20% of time, one block per calendar day 00:00-23:00", test_start=str(dates[T0]),
                        test_end=str(dates[-1] + pd.Timedelta(hours=23)), practice_start=str(ps), practice_end=str(pe), blocks=D - T0,
                        n_rows=int(te.sum()), note="each day is predicted with data up to 23:00 the day before")
    task["naive_rule"] = "上周同一天同一小时的来电数"
    finish(task, len(out), np.abs(y - nv).mean(), np.abs(y - o).mean(), np.abs(draws - o[:, None]).mean())
    README.append(("service_hotline 售后热线（number，按小时，一次报 24 个，英文列名）", """
写法：倍数为主，短信那部分是加上去的。
- 工作日与周末/假日两条不同的小时曲线；每天增长 0.035%；周一 +17%，假日后第一天 +33%（对数），假日 −25%，春节再 −45%。
- 气温用当天实际日均温：高于 24 度每度 +8.5%（最多 +75%），低于 4 度每低一度 +5%（最多 +35%）。
- 短信：发出后 6 小时内按 0.34/0.30/0.17/0.09/0.05/0.03 带来 1.25 × 千条数 的来电。
- 2025-06-02 上线自助报修，8 到 20 点的来电降 19%，夜间不变。2025-09-10 产品召回，来电 +45%，约 40 天衰减。
- 最近状态：昨天全天来电比按规律该有的多（少）几成，今天延续其中 62%；另有每天 6% 的整体波动和每小时的计数噪声。
- 没用的列：trunk_line_id；agents_on_shift 只反映排班，不影响来电。录入错误：开发期约 0.12% 的小时因掉线记成 0，少量缺行。
- oracle：站在前一晚，重抽实际气温与噪声 2000 次取中位数。
"""))
    tm = fcd
    def lab(m): return ["热" if x >= 24 else "冷" if x < 4 else "中" for x in tm[m]]
    pa = (dates >= ps) & (dates < pe)
    return name, share(lab(pa), lab(np.arange(D) >= T0))


# ------------------------------------------------------------------ 3 货船油耗
def ship():
    name = "ship_fuel"; rng = np.random.default_rng(SEED + 3); n = 12500
    typ = rng.choice(["散货船", "集装箱船", "油船", "多用途船"], n, p=[.42, .22, .16, .20])
    dwt = np.round(np.clip(np.exp(rng.normal(np.log(3400), 0.45, n)) * np.where(typ == "集装箱船", 1.25, 1), 900, 12000), -1)
    empty = rng.random(n) < .12
    ratio = np.where(empty, 0, rng.beta(4.2, 1.7, n))
    cargo = np.round(dwt * ratio)
    routes = {"R1": (165, 0), "R2": (290, 1), "R3": (410, 1), "R4": (560, 2), "R5": (735, 2), "R6": (980, 3), "R7": (1240, 4)}
    rt = rng.choice(list(routes), n, p=[.2, .2, .17, .15, .12, .09, .07])
    dist = np.array([routes[r][0] for r in rt]) * rng.uniform(.94, 1.08, n); dist = np.round(dist)
    locks = np.array([routes[r][1] for r in rt])
    up = rng.random(n) < .5
    month = rng.integers(1, 13, n)
    level = np.round(np.clip(5.0 - 2.1 * np.cos(2 * np.pi * (month - 1.2) / 12) + rng.normal(0, .7, n), 2.2, 9.5), 2)
    speed = np.round(np.where(up, rng.normal(11.6, 1.6, n), rng.normal(17.4, 2.0, n)).clip(7, 24), 1)
    wait = np.round(np.where(locks > 0, rng.gamma(1.6, 5.2, n) * np.sqrt(np.maximum(locks, 1)), 0), 1)
    age = np.round(rng.uniform(1, 28, n)); eng = rng.choice(["国一", "国二", "气电混动"], n, p=[.45, .40, .15])

    def gen_foul(g, k): return np.round(np.clip(g.gamma(2.2, 130, k), 1, 1100))
    def gen_wind(g, k): return g.choice([1, 2, 3, 4, 5, 6, 7], k, p=[.13, .24, .26, .19, .11, .05, .02]).astype(float)
    foul = gen_foul(rng, n); wind = gen_wind(rng, n)
    ct = pd.Series(typ).map({"散货船": 1.0, "集装箱船": 1.12, "油船": 0.95, "多用途船": 1.05}).values

    def mean(foul, wind, ix):
        cur = 2.2 + 0.5 * (level[ix] - 2.2)
        stw = np.where(up[ix], speed[ix] + cur, np.maximum(speed[ix] - cur, 5.5))
        disp = 0.34 * dwt[ix] + cargo[ix]
        f = 0.0295 * ct[ix] * disp ** 0.63 * (stw / 14.) ** 2.15 * dist[ix]
        f = f * (1 + 0.19 * (1 - np.exp(-foul / 260.))) * (1 + 0.028 * np.maximum(wind - 3, 0) ** 1.35)
        rr = cargo[ix] / dwt[ix]
        f = f * np.where((level[ix] < 4.0) & (rr > 0.7), 1 + 0.115 * (4.0 - level[ix]), 1.0)
        f = f * (1 + 0.004 * np.maximum(age[ix] - 10, 0))
        f = f * np.select([eng[ix] == "气电混动", eng[ix] == "国二"], [np.where(stw < 13, 0.80, 0.96), 0.965], 1.0)
        return f + 13.5 * wait[ix] + 4.0 * dist[ix] / speed[ix]

    def noise(g, m, wind):
        return m * np.exp(g.normal(0, 1, m.shape) * (0.055 + 0.012 * np.maximum(wind - 4, 0)))
    allix = np.arange(n)
    y = np.maximum(np.round(noise(rng, mean(foul, wind, allix), wind)), 5)
    mf = rng.random(n) < .035; mw = rng.random(n) < .02
    df = pd.DataFrame({"航次编号": ["HC%05d" % k for k in rng.permutation(n) + 10000], "船型": typ, "载重吨": dwt, "实际载货吨": cargo, "航线": rt,
                       "航程公里": dist, "方向": np.where(up, "上水", "下水"), "月份": month, "水位米": level, "平均航速": speed, "风力级": np.where(mw, np.nan, wind),
                       "等闸小时": wait, "船龄年": age, "主机类型": eng, "距上次清船底天数": np.where(mf, np.nan, foul),
                       "加油商": rng.choice(["甲", "乙", "丙"], n), "船员人数": rng.integers(6, 13, n), "油耗公斤": y})
    cm = rng.random(n) < .008; df.loc[cm, "水位米"] = np.round(level[cm] * 100)
    rid = np.sort(rng.choice(n, n // 5, replace=False)); tm = np.zeros(n, bool); tm[rid] = True
    bad = ~tm & (rng.random(n) < .003); df.loc[bad, "油耗公斤"] = df.loc[bad, "油耗公斤"] * 10
    g2 = np.random.default_rng(SEED + 103)

    def sim(M):
        a = np.zeros((len(rid), M))
        for m in range(M):
            f = np.where(mf[rid], gen_foul(g2, len(rid)), foul[rid]); w = np.where(mw[rid], gen_wind(g2, len(rid)), wind[rid])
            a[:, m] = np.maximum(np.round(noise(g2, mean(f, w, rid), w)), 5)
        return a
    draws = sim(ND); o = np.median(sim(2000), 1); yt = df["油耗公斤"].values[rid]
    df["油耗公斤"] = df["油耗公斤"].astype(int)
    med = df[~tm].groupby("船型")["油耗公斤"].median(); nv = df.loc[rid, "船型"].map(med).values
    save(df, name); save_draws(name, rid, draws.astype(np.int32)); save_oracle(name, rid, {"oracle": np.round(o, 1)})
    task = base_task(name=name, problem="我们有一批内河货船，想在每趟跑完、报油耗之前，按船和这一趟的情况估出该烧多少公斤油，好看出谁报多了。",
                     target="油耗公斤", keys=["航次编号"], kind="number", lead=0, span=1)
    task["loss"] = "absolute error: mean over rows of |y - prediction|"
    task["eval"] = dict(split="random 20% of rows; row_ids are 0-based data-row positions in the CSV", n_rows=len(rid), row_ids=[int(x) for x in rid])
    task["naive_rule"] = "同船型的油耗中位数"
    finish(task, n, np.abs(yt - nv).mean(), np.abs(yt - o).mean(), np.abs(draws - o[:, None]).mean())
    README.append(("ship_fuel 内河货船油耗（number，没有时间）", """
写法：幂次相乘，再加两项。
- 水流速度 = 2.2 + 0.5 × (水位 − 2.2) 公里/时；对水航速 = 上水：航速 + 水流；下水：航速 − 水流（至少 5.5）。
- 主项 = 0.0295 × 船型系数（散货 1、集装箱 1.12、油船 0.95、多用途 1.05）×（0.34 × 载重吨 + 载货吨）^0.63 ×（对水航速 / 14）^2.15 × 航程。
- 再乘：船底 1 + 0.19 × (1 − e^(−天数/260))；风力大于 3 级 1 + 0.028 × (级 − 3)^1.35；水位低于 4 米且装载超过七成 1 + 0.115 × (4 − 水位)；船龄超过 10 年每年 +0.4%；
  主机：国二 0.965，混动在对水航速低于 13 时 0.80、否则 0.96。
- 再加：等闸每小时 13.5 公斤，航行每小时 4 公斤。
- 噪声：倍数噪声 5.5%，风力大于 4 级后每级再加 1.2 个百分点。
- 没用的列：加油商、船员人数、航次编号；月份只通过水位起作用。录入错误：0.8% 的水位写成厘米；开发数据 0.3% 的油耗多写一个零。缺失：清船底天数 3.5%，风力 2%。
- oracle：缺失的列按它们的真实分布重抽，2000 次取中位数；水位写成厘米的能认出来。
"""))
    return name, None


# ------------------------------------------------------------------ 4 大棚霜霉病
def mildew():
    name = "greenhouse_mildew"; rng = np.random.default_rng(SEED + 4)
    G, D, T0 = 20, 1240, 992
    dates = pd.date_range("2023-03-01", periods=D); doy = dates.day_of_year.values
    park = np.repeat(np.arange(4), 5); var = rng.choice(["津优", "中农", "博新"], G, p=[.4, .35, .25])
    vf = pd.Series(var).map({"津优": 1.5, "中农": 0.8, "博新": 0.3}).values
    dens = np.round(rng.uniform(2600, 4200, G), -1); film = rng.choice(["PO膜", "PE膜", "EVA膜"], G)
    vent = rng.uniform(-1.6, 1.6, G); cyc = rng.integers(105, 140, G); off = rng.integers(0, 100, G)
    rain = np.array([rain_process(rng, dates, .30, .10, 8.) for _ in range(4)]).T
    rain = np.where(rng.random((D, 4)) < .7, rain[:, [0]], rain)            # 园区之间天气大体一致
    tout = temp_process(rng, dates, 15.5, 11.5, 2.6)
    tin_m = np.clip(0.55 * tout[:, None] + 9.5 + 0.25 * vent[None, :], 8, 33)
    cool = 0.5 + 0.5 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    wm = 5.0 + 3.2 * cool[:, None] + 4.0 * (1 - np.exp(-rain[:, park] / 5)) - 0.9 * vent[None, :]
    SDW = 1.7
    tin = np.round(tin_m + rng.normal(0, 1.0, (D, G)), 1); wet = np.round(np.clip(wm + rng.normal(0, SDW, (D, G)), 0, 20), 1)
    miss = rng.random((D, G)) < .012
    lagw = {2: .5, 3: 1.0, 4: .9, 5: .4}

    def pressure(t, W):
        """W(k)->(M,G) t-k 天的叶面湿润小时"""
        ip = 0
        for k, w in lagw.items():
            if t - k >= 0:
                ip = ip + w * np.maximum(W(k) - 6.0, 0) * np.exp(-((tin[t - k] - 18.5) / 4.6) ** 2)
        return ip

    def prob(t, ip, age, since, own, nb):
        prot = 1 - 0.92 * np.exp(-since / 8.0)
        agef = np.where(age < 18, 0.20, np.where(age < 45, 1.0, 1.35))
        haz = 0.015 + 0.21 * ip * prot * vf * agef * (dens / 3400.) ** 1.6 + 0.45 * own * prot + 0.55 * np.maximum(nb - 0.2, 0)
        return 1 - np.exp(-haz)
    Y = np.zeros((D, G), int); AGE = np.zeros((D, G), int); SINCE = np.zeros((D, G), int); SPR = np.zeros((D, G), int); P = np.zeros((D, G))
    since = rng.integers(0, 12, G); plan = rng.integers(11, 18, G)
    g2 = np.random.default_rng(SEED + 104); MO = 1000
    dr = np.zeros((D - T0, G, ND), int); orc = np.zeros((D - T0, G))
    for t in range(D):
        age = (t + off) % cyc + 1
        since = since + 1
        two = (Y[t - 1] + Y[t - 2] == 2) if t >= 2 else np.zeros(G, bool)
        sp = ((since >= plan) | (two & (since >= 6))) & (rng.random(G) < .85)
        plan = np.where(sp, rng.integers(11, 18, G), plan)
        own = Y[t - 1] if t > 0 else np.zeros(G, int)
        nb = np.array([own[(park == park[i]) & (np.arange(G) != i)].mean() for i in range(G)])
        AGE[t] = age; SINCE[t] = since; SPR[t] = sp      # 当天打的药从第二天起才算
        P[t] = prob(t, pressure(t, lambda k: wet[t - k][None, :]), age, since, own, nb)[0]
        if t >= T0:
            M = ND + MO
            cache = {}
            def W(k):
                if k not in cache:
                    re = np.round(np.clip(wm[t - k] + g2.normal(0, SDW, (M, G)), 0, 20), 1)
                    cache[k] = np.where(miss[t - k], re, wet[t - k])
                return cache[k]
            pm = prob(t, pressure(t, W), age, since, own, nb)
            dr[t - T0] = (g2.random((ND, G)) < pm[:ND]).astype(int).T; orc[t - T0] = pm[ND:].mean(0)
        Y[t] = rng.random(G) < P[t]
        since = np.where(sp, 0, since)
    n = D * G; tt = np.repeat(np.arange(D), G); gg = np.tile(np.arange(G), D)
    fcr = np.round(rain * np.exp(rng.normal(0, .3, rain.shape)), 1)
    df = pd.DataFrame({"t": tt, "g": gg, "日期": dates[tt].strftime("%Y-%m-%d"), "大棚编号": ["P%d-%02d" % (park[g] + 1, g + 1) for g in gg],
                       "园区": ["%s园" % "东南西北"[park[g]] for g in gg], "品种": var[gg], "种植密度": dens[gg], "棚膜": film[gg], "苗龄天数": AGE.ravel(),
                       "距上次打药天数": SINCE.ravel(), "当天计划打药": SPR.ravel(), "预报室外气温": np.round(tout[tt] + rng.normal(0, 1.2, D)[tt], 1),
                       "预报降雨毫米": fcr[tt, park[gg]], "棚内均温": tin.ravel(), "叶面湿润小时": np.where(miss, np.nan, wet).ravel(), "是否发现新病斑": Y.ravel()})
    df["棚内均湿度"] = np.round(np.clip(58 + 2.3 * wet.ravel() + rng.normal(0, 4, n), 30, 99))
    df["灌水方"] = np.round(np.clip(rng.gamma(3, 1.1, n), 0, None), 1)
    dev = df.t.values < T0
    df.loc[rng.random(n) < .01, "灌水方"] = np.nan
    bad = dev & (rng.random(n) < .002); df.loc[bad, "棚内均温"] = np.round(df.loc[bad, "棚内均温"] * 10, 1)
    drop = dev & (rng.random(n) < .004); df = df[~drop].reset_index(drop=True)
    te = (df.t >= T0).values; rid = np.where(te)[0]; i = df.t.values[te] - T0; j = df.g.values[te]
    p = np.clip(orc[i, j], 1e-6, 1 - 1e-6); y = df["是否发现新病斑"].values[te]; draws = dr[i, j]
    rate = df.loc[~te, "是否发现新病斑"].mean()
    ll = lambda yy, q: -(yy * np.log(q) + (1 - yy) * np.log(1 - q))
    out = df[["日期", "大棚编号", "园区", "品种", "种植密度", "棚膜", "苗龄天数", "距上次打药天数", "当天计划打药", "预报室外气温", "预报降雨毫米",
              "棚内均温", "棚内均湿度", "叶面湿润小时", "灌水方", "是否发现新病斑"]]
    save(out, name); save_draws(name, rid, draws.astype("U1")); save_oracle(name, rid, {"oracle": np.round(p, 6)})
    ps = dates[T0] - pd.Timedelta(days=365); pe = ps + pd.Timedelta(days=D - T0)
    task = base_task(name=name, problem="我们有二十个黄瓜大棚，每天傍晚想知道明天早上巡棚时每个棚发现霜霉病新病斑的可能性有多大，好决定先去哪几个棚防治。",
                     target="是否发现新病斑", time="日期", keys=["大棚编号"], kind="class", lead=1, span=1, late=["棚内均温", "棚内均湿度", "叶面湿润小时", "灌水方"])
    task["loss"] = "log loss: mean of -[y ln p + (1-y) ln(1-p)], natural log"
    task["eval"] = dict(split="last 20% of dates, one day at a time", test_start=str(dates[T0].date()), test_end=str(dates[-1].date()),
                        practice_start=str(ps.date()), practice_end=str(pe.date()), n_rows=int(te.sum()),
                        note="each day is predicted with data up to the day before")
    task["naive_rule"] = "每天每棚都报历史平均发病率"
    finish(task, len(out), ll(y, rate).mean(), ll(y, p).mean(), ll(draws, p[:, None]).mean())
    README.append(("greenhouse_mildew 大棚霜霉病（class 两类，按天，一次报一天）", """
写法：看最近几天的状态，概率 = 1 − e^(−风险)。类别是 0/1。
- 感染压力 = 前 2、3、4、5 天的 权重（0.5、1、0.9、0.4）× max(叶面湿润小时 − 6, 0) × 温度适宜度 e^(−((棚内均温 − 18.5)/4.6)^2) 之和。
- 风险 = 0.015 + 0.21 × 压力 × 药效 × 品种 × 苗龄 × (密度/3400)^1.6 + 0.45 × 昨天本棚有新病斑 × 药效 + 0.55 × max(同园区其他棚昨天发病比例 − 0.2, 0)。
- 药效 = 1 − 0.92 × e^(−距上次打药天数/8)；品种：津优 1.5、中农 0.8、博新 0.3；苗龄：不到 18 天 0.20，18 到 44 天 1.0，45 天以上 1.35。
- 叶面湿润时间冷季更长，下雨更长。预报两列、棚膜、灌水方对结果没有直接作用；当天计划打药从第二天起才起作用。
- 录入错误：开发期 0.2% 的棚内均温少了小数点；叶面湿润小时缺 1.2%；少量缺行。
- 结果当天的概率在前一晚已经完全确定（缺失的湿润小时除外，按真实分布重抽），draws 是按这个概率抽的 0/1。
- oracle：上述真实概率。
"""))
    def lab(m): return ["热" if x >= 22 else "冷" if x < 8 else "中" for x in tout[m]]
    pa = (dates >= ps) & (dates < pe)
    return name, share(lab(pa), lab(np.arange(D) >= T0))


# ------------------------------------------------------------------ 5 配镜选镜片
def lens():
    name = "lens_choice"; rng = np.random.default_rng(SEED + 5); n = 22000
    cls = ["普通单光", "防蓝光", "超薄高折射", "渐进多焦点", "变色"]
    age = np.round(np.clip(np.where(rng.random(n) < .55, rng.normal(27, 8, n), rng.normal(50, 11, n)), 8, 82))
    occ = np.where(age < 19, "学生", np.where(age > 61, "退休", rng.choice(["办公室", "司机", "教师", "工人", "自由职业"], n, p=[.42, .12, .13, .20, .13])))
    deg = np.where(rng.random(n) < .10, 0, np.clip(rng.gamma(3.2, 105, n) + np.where(age < 35, 40, 0), 25, 1200)); deg = np.round(deg / 25) * 25
    ast = np.where(rng.random(n) < .45, 0, np.round(rng.gamma(1.8, 45, n) / 25) * 25)
    scr = np.round(np.clip(pd.Series(occ).map({"学生": 5, "退休": 3, "办公室": 8.2, "司机": 3.2, "教师": 6, "工人": 3.5, "自由职业": 6.5}).values + rng.normal(0, 1.9, n), 0, 15), 1)
    outd = np.round(np.clip(rng.gamma(2.0, pd.Series(occ).map({"学生": 4, "退休": 6, "办公室": 3, "司机": 4, "教师": 3, "工人": 6.5, "自由职业": 5}).values), 0, 60), 1)
    drive = (rng.random(n) < np.where(occ == "司机", .97, np.where((age < 19) | (age > 70), .02, .38))).astype(int)
    frame = rng.choice(["全框", "半框", "无框"], n, p=[.62, .25, .13])
    bm = pd.Series(occ).map({"学生": 560, "退休": 620, "办公室": 900, "司机": 640, "教师": 780, "工人": 520, "自由职业": 820}).values

    def gen_budget(g, ix): return np.round(np.clip(bm[ix] * np.exp(g.normal(0, .5, len(ix))), 120, 6000), -1)
    allix = np.arange(n); bud = gen_budget(rng, allix)
    prev = rng.choice(["首次配镜"] + cls, n, p=[.24, .30, .19, .12, .07, .08])
    prev = np.where((age < 38) & (prev == "渐进多焦点"), "普通单光", prev)
    member = (rng.random(n) < .4).astype(int)

    def logits(b, ix):
        a, dg, sc, od, dv, fr, pv, oc = age[ix], deg[ix], scr[ix], outd[ix], drive[ix], frame[ix], prev[ix], occ[ix]
        U = np.zeros((len(ix), 5))
        U[:, 0] = 1.15 - 0.75 * np.log(b / 600.) + np.where(sc < 4, .4, 0) + np.where(a >= 55, -.3, 0)
        U[:, 1] = -0.7 + 2.3 / (1 + np.exp(-(sc - 6.2) * 1.15)) + np.where(a < 19, .7, 0)
        thick = np.maximum(dg + 0.6 * ast[ix] - 420, 0) / 100.
        U[:, 2] = -1.7 + 1.15 * np.minimum(thick, 4) * np.where(fr == "全框", .75, 1.25) + 0.75 * np.log(b / 600.)
        presb = 1 / (1 + np.exp(-(a - 45.5) / 2.1))
        U[:, 3] = -4.2 + 5.6 * presb + np.where((b < 600), -1.7, 0) * presb + np.where(np.isin(oc, ["教师", "办公室"]), .55, 0) * presb
        U[:, 4] = -1.9 + 1.7 * np.minimum(od / 9., 2) * np.where(dv == 1, .35, 1.0) + 0.4 * np.log(b / 600.)
        for k, c in enumerate(cls):
            U[:, k] += np.where(pv == c, 1.35 if c != "普通单光" else .8, 0)
        return 1.25 * U

    def soft(U): e = np.exp(U - U.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

    def pick(g, P): return (g.random(len(P))[:, None] > np.cumsum(P, 1)).sum(1).clip(0, 4)
    y = pick(rng, soft(logits(bud, allix)))
    mb = rng.random(n) < .07; ms = rng.random(n) < .012
    df = pd.DataFrame({"顾客编号": ["K%06d" % k for k in rng.permutation(n) + 100000], "年龄": age.astype(int), "职业": occ, "近视度数": deg, "散光度数": ast,
                       "每天看屏幕小时": scr, "每周户外小时": outd, "是否经常开车": drive, "镜框": frame, "预算元": np.where(mb, np.nan, bud), "上一副镜片": prev,
                       "是否会员": member, "到店星期": rng.choice(list("一二三四五六日"), n, p=[.1, .1, .1, .11, .15, .23, .21]),
                       "验光师": rng.choice(["甲", "乙", "丙", "丁"], n), "成交镜片": np.array(cls, dtype=object)[y]})
    dp = (rng.random(n) < .01) & (deg > 0); df.loc[dp, "近视度数"] = deg[dp] / 100.     # 写成了屈光度
    rid = np.sort(rng.choice(n, n // 5, replace=False)); tm = np.zeros(n, bool); tm[rid] = True
    g2 = np.random.default_rng(SEED + 105); m0 = mb[rid]; D_ = np.zeros((len(rid), ND), int)
    for m in range(ND):
        b = np.where(m0, gen_budget(g2, rid), bud[rid]); D_[:, m] = pick(g2, soft(logits(b, rid)))
    P = soft(logits(bud[rid], rid)); r0 = rid[m0]; acc = 0; K = 1500
    for m in range(K): acc = acc + soft(logits(gen_budget(g2, r0), r0))
    P[m0] = acc / K; P = np.clip(P, 1e-6, 1)
    fr = np.bincount(y[~tm], minlength=5) / (~tm).sum(); R = np.arange(len(rid))
    LP = -np.log(P)
    draws = np.array(cls)[D_]
    save(df, name); save_draws(name, rid, draws); save_oracle(name, rid, {c: np.round(P[:, k], 6) for k, c in enumerate(cls)})
    task = base_task(name=name, problem="顾客来配眼镜，我想在他坐下验完光的时候就知道他最可能买五种镜片里的哪一种，好让店员先把对的样片拿出来。",
                     target="成交镜片", keys=["顾客编号"], kind="class", lead=0, span=1)
    task = {**{k: v for k, v in list(task.items())[:7]}, "classes": cls, **{k: v for k, v in list(task.items())[7:]}}
    task["loss"] = "log loss: mean of -ln(probability given to the true class), natural log, probabilities clipped at 1e-6"
    task["eval"] = dict(split="random 20% of rows; row_ids are 0-based data-row positions in the CSV", n_rows=len(rid), row_ids=[int(x) for x in rid])
    task["naive_rule"] = "每位顾客都报五种镜片的历史占比"
    finish(task, n, -np.log(fr[y[rid]]).mean(), LP[R, y[rid]].mean(), np.mean([LP[R, D_[:, m]].mean() for m in range(ND)]))
    README.append(("lens_choice 配镜选镜片（class 五类，没有时间）", """
写法：每种镜片算一个吸引力分，乘 1.25 后按指数占比变成概率；分数里有门槛、饱和和相互影响。
- 普通单光：1.15 − 0.75 ln(预算/600)；看屏幕少于 4 小时 +0.4；55 岁以上 −0.3。
- 防蓝光：−0.7 + 2.3 × 屏幕时间的 S 形曲线（中点 6.2 小时）；19 岁以下 +0.7。
- 超薄高折射：−1.7 + 1.15 × min((近视 + 0.6 × 散光 − 420)/100, 4)（不为负）×（全框 0.75，半框/无框 1.25）+ 0.75 ln(预算/600)。
- 渐进多焦点：−4.2 + 5.6 × 老花 S 形曲线（中点 45.5 岁）；预算不到 600 时 −1.7 × 老花；教师、办公室 +0.55 × 老花。
- 变色：−1.9 + 1.7 × min(户外小时/9, 2) ×（经常开车 0.35，否则 1）+ 0.4 ln(预算/600)。
- 上一副是同种镜片：+1.35（普通单光 +0.8）。
- 没用的列：是否会员、到店星期、验光师、顾客编号。预算缺 7%；1% 的近视度数写成屈光度（5.25 代替 525）。
- oracle：上述真实概率；预算缺失时按该职业的预算分布取平均。
"""))
    return name, None


# ------------------------------------------------------------------ 6 直播选品
def live():
    name = "live_pick"; rng = np.random.default_rng(SEED + 6)
    W, T0, N, K = 230, 184, 80, 10
    dates = pd.date_range("2022-04-06", periods=W, freq="7D"); doy = dates.day_of_year.values; mon = dates.month.values
    cats = ["羽绒外套", "防晒美妆", "零食", "家清", "小家电", "母婴", "酒水", "床品", "文具", "户外"]
    cp = np.array([.09, .11, .16, .12, .10, .10, .07, .08, .07, .10])
    amp = np.array([1.15, .95, .15, .05, .15, 0, .45, .40, .30, .55]); peak = np.array([345, 170, 10, 0, 330, 0, 15, 300, 235, 125])
    cb = np.array([.1, .25, .35, .15, 0, .1, -.2, -.1, -.5, -.1]); pm = np.array([420, 95, 45, 38, 260, 110, 210, 230, 30, 180])
    hosts = ["阿岚", "小周", "老贾"]
    hc = np.zeros((3, 10)); hc[0, [1, 5]] = .55; hc[0, 6] = -.5; hc[1, [2, 3]] = .30; hc[1, 9] = .4; hc[2, [4, 6]] = .60; hc[2, 1] = -.6
    Q = 1100
    pc = rng.choice(10, Q, p=cp); brand = rng.random(Q) < .38
    lp = np.round(np.clip(pm[pc] * np.exp(rng.normal(0, .5, Q)) * np.where(brand, 1.45, .85), 9, 2500), 1)
    rate = np.round(np.clip(rng.normal(4.68, .17, Q), 3.9, 5.0), 1); newshop = rng.random(Q) < .04
    pop = rng.normal(0, 1.0, Q); start = rng.integers(-30, W, Q); life = rng.integers(20, 90, Q)
    host = rng.choice(3, W, p=[.4, .35, .25]); promo = np.isin(np.arange(W), [w for w in range(W) if (mon[w] == 11 and dates[w].day <= 14) or (mon[w] == 6 and 8 <= dates[w].day <= 21)])
    hist = np.zeros((W, Q), bool); cols = []
    for w in range(W):
        act = np.where((start <= w) & (w < start + life))[0]
        if len(act) < N: act = np.union1d(act, rng.choice(Q, N * 2, replace=False))
        ch = np.sort(rng.choice(act, N, replace=False)); cnt = hist[max(0, w - 8):w][:, ch].sum(0); hist[w, ch] = True
        d = np.clip(rng.beta(5, 2.2, N) - np.where(promo[w], .07, 0) + .08, .28, 1.0)
        price = np.round(lp[ch] * d, 1)
        ext = np.round(np.exp(5.6 + 1.0 * pop[ch] + rng.normal(0, .55, N)))
        stock = np.round(np.clip(np.exp(rng.normal(6.5, .9, N)), 30, 20000), -1)
        cols.append(pd.DataFrame({"w": w, "q": ch, "c": pc[ch], "b": brand[ch], "lp": lp[ch], "price": price, "ext": ext, "stock": stock, "cnt": cnt,
                                  "rate": np.where(newshop[ch], np.nan, rate[ch]), "gift": (rng.random(N) < .3).astype(int), "h": host[w]}))
    A = pd.concat(cols, ignore_index=True); n = len(A); w = A.w.values; c = A.c.values
    disc = (A.price / A.lp).values; b = A.b.values; r = A.rate.values
    lg = cb[c] + amp[c] * np.cos(2 * np.pi * (doy[w] - peak[c]) / 365.25) + hc[A.h.values, c]
    lg += np.select([disc <= .5, disc <= .7, disc <= .85], [np.where(b, 1.05, .25), .75, .30], 0.0)
    lg += np.where(np.isnan(r), -.15, np.select([r < 4.5, r >= 4.8], [-.75, .22], 0.0))
    lg += .52 * np.log1p(A.ext.values / 100.) + np.where(A.cnt.values == 0, .25, -.20 * A.cnt.values)
    lg += np.where(b, -.62, -.95) * np.log(A.price.values / 100.)
    lg += np.where((A.gift.values == 1) & (A.price.values < 120), .28, 0)
    lg += np.where(promo[w], .55 + np.where(b, .35, 0), 0) + .0016 * w + 3.55

    def sim(g, ix, M, wk):
        """M 次重抽：整场流量、单品波动、计数噪声；库存封顶"""
        uw = {k: g.normal(0, .18, M) for k in np.unique(wk)}; U = np.stack([uw[k] for k in wk])
        lam = np.exp(lg[ix][:, None] + U + g.normal(-.12, .5, (len(ix), M)))
        q = np.minimum(g.poisson(np.minimum(lam, 1e6)), A.stock.values[ix][:, None])
        return np.round(q * A.price.values[ix][:, None], 1), U
    m1, U1 = sim(rng, np.arange(n), 1, w); y = m1[:, 0]
    te = w >= T0; rid = np.where(te)[0]; g2 = np.random.default_rng(SEED + 106)
    draws, _ = sim(g2, rid, ND, w[rid]); ex = np.zeros(len(rid))
    for _ in range(20): ex += sim(g2, rid, 200, w[rid])[0].mean(1) / 20
    lpx = A.lp.values.copy(); fen = rng.random(n) < .005; lpx[fen] = np.round(lpx[fen] * 100)
    yy = y.copy(); bad = ~te & (rng.random(n) < .001); yy[bad] = np.round(yy[bad] * 10, 1)
    df = pd.DataFrame({"场次日期": dates[w].strftime("%Y-%m-%d"), "主播": np.array(hosts, dtype=object)[A.h.values], "是否大促场": promo[w].astype(int),
                       "商品编号": ["SP%05d" % (q + 20001) for q in A.q.values], "类目": np.array(cats, dtype=object)[c], "品牌类型": np.where(b, "大牌", "白牌"),
                       "日常价": lpx, "直播价": A.price.values, "近30天站外销量": A.ext.values.astype(int), "店铺评分": r, "库存件数": A.stock.values.astype(int),
                       "近8场上播次数": A.cnt.values, "是否送赠品": A.gift.values, "佣金比例": np.round(rng.uniform(.08, .35, n), 2),
                       "主图张数": rng.integers(3, 10, n), "本场观看人数": np.round(42000 * np.exp(U1[:, 0] + .0016 * w + np.where(promo[w], .6, 0))).astype(int),
                       "讲解时长秒": np.round(np.clip(rng.normal(170, 45, n) + 18 * np.log1p(y / 1000.), 40, 600)).astype(int), "成交额": yy})

    def lossof(score, money):
        s = np.zeros(0)
        for k in np.unique(w[rid]):
            m = np.where(w[rid] == k)[0]; top = m[np.argsort(-score[m], kind="stable")[:K]]
            s = np.append(s, (money[top].sum(0) / money[m].sum(0)).mean())
        return 1 - s.mean()
    save(df, name); save_draws(name, rid, draws.astype(np.float64)); save_oracle(name, rid, {"oracle": np.round(ex, 3)})
    ps = dates[T0 - 52]; pe = dates[T0 - 52 + W - T0]
    task = base_task(name=name, problem="我们每周做一场带货直播，每场有八十个候选商品，黄金讲解位只有十个，请告诉我把哪十个放进去，成交额才最多。",
                     target="成交额", time="场次日期", keys=["商品编号"], kind="rank", lead=1, span=1, late=["本场观看人数", "讲解时长秒"], capacity=K, pool=N)
    task["group"] = "场次日期"
    task["loss"] = "1 - money captured share: per batch, money of the chosen 10 / money of all 80; averaged over batches, subtracted from 1"
    task["eval"] = dict(split="last 20% of batches", test_start=str(dates[T0].date()), test_end=str(dates[-1].date()), practice_start=str(ps.date()),
                        practice_end=str(pe.date()), batches=W - T0, n_rows=len(rid))
    task["naive_rule"] = "随便挑十个（期望值）"
    finish(task, n, 1 - K / N, lossof(ex, y[rid][:, None]), lossof(ex, draws),
           dict(oracle_loss_expected=round(float(lossof(ex, ex[:, None])), 5),
                expected_note="*_expected: same formula with each item's true expected money instead of the realised money (less noisy)"))
    README.append(("live_pick 直播选品（rank，每周一场，80 选 10）", """
写法：件数的对数是各项相加（也就是倍数关系），件数受库存封顶，成交额 = 件数 × 直播价。
- 类目 × 季节：每个类目有自己的旺季和幅度（羽绒外套 12 月、防晒美妆 6 月、户外 5 月、文具 8 月下旬、床品 10 月……）。
- 主播 × 类目：阿岚 美妆/母婴 +0.55、酒水 −0.5；小周 零食/家清 +0.30、户外 +0.4；老贾 小家电/酒水 +0.60、美妆 −0.6。
- 折扣（直播价/日常价）门槛：≤0.85 +0.30；≤0.7 +0.75；≤0.5 大牌 +1.05，白牌只有 +0.25。
- 店铺评分：低于 4.5 −0.75；4.8 以上 +0.22；空白（新店）−0.15。站外销量：0.52 × ln(1 + 销量/100)。
- 近 8 场上播次数：0 次 +0.25，否则每次 −0.20。价格弹性：大牌 −0.62，白牌 −0.95。赠品只对 120 元以下的商品 +0.28。
- 大促场 +0.55，大牌再 +0.35；每周增长 0.16%。
- 噪声：整场流量 18%，单品 50%（对数），再加计数噪声。
- 没用的列：佣金比例、主图张数。录入错误：0.5% 的日常价写成了分；开发期 0.1% 的成交额多写一个零。
- oracle：按真实的期望成交额排序（重抽 4000 次平均，含库存封顶）。
"""))
    def lab(m): return ["春夏" if 4 <= x <= 9 else "秋冬" for x in mon[m]]
    ix = np.arange(W)
    return name, share(lab((ix >= T0 - 52) & (ix < T0 - 52 + W - T0)), lab(ix >= T0))


# ------------------------------------------------------------------ 7 加油站
def petrol():
    name = "petrol_station"; rng = np.random.default_rng(SEED + 7)
    D, T0 = 1240, 992; dates = pd.date_range("2023-04-01", periods=D); wd = dates.day_of_week.values; doy = dates.day_of_year.values
    hol = holiday_names(dates); co = cny_offset(dates)
    st = ["高速东站", "高速西站", "城东站", "城中站", "国道北站", "国道南站"]; stype = ["高速", "高速", "城区", "城区", "国道", "国道"]
    oils = ["92号", "95号", "柴油"]; S = 18; si = np.repeat(np.arange(6), 3); oi = np.tile(np.arange(3), 6); ty = np.array(stype)[si]
    lv = np.array([[9200, 6400, 8800], [7600, 5100, 7400], [11800, 6900, 1500], [10400, 8200, 900], [6100, 2300, 9600], [5200, 1900, 8100]], float)
    base = lv[si, oi]; diesel = oi == 2
    wf = {"高速": [.93, .88, .90, .97, 1.20, 1.10, 1.17], "城区": [1.08, 1.02, 1.0, 1.02, 1.12, .92, .84], "国道": [1.03, 1.02, 1.02, 1.02, 1.03, .97, .91]}
    wfd = [1.05, 1.06, 1.06, 1.05, 1.02, .94, .82]
    fc_r = rain_process(rng, dates); fc_t = np.round(temp_process(rng, dates), 1)
    nxt = np.zeros(D, int); lastd = np.zeros(D, int); amp = np.zeros(D); lasta = np.zeros(D); price = np.zeros((D, 3)); p = np.array([7.55, 8.05, 7.20])
    adj = np.arange(9, D + 20, 14); av = np.round(rng.normal(0, 190, len(adj)) / 5) * 5; av[np.abs(av) < 50] = 0; k = 0
    for t in range(D):
        if t > adj[k]: p = np.clip(p + av[k] * .00077, 6.2, 9.3); k += 1
        nxt[t] = adj[k] - t; amp[t] = av[k]; lastd[t] = t - adj[k - 1] if k else 99; lasta[t] = av[k - 1] if k else 0; price[t] = np.round(p, 2)
    est = np.where(nxt > 2, np.round((amp + rng.normal(0, 1, D) * 16 * nxt) / 5) * 5, amp)   # 离调价越远，媒体预计越不准；最后两天与实际一致
    comp = np.ones((D, 6), int); comp[:, 3] = 2; comp[:, 0] = 0; comp[:, 1] = 0
    comp[dates >= "2025-03-15", 2] = 2; comp[dates >= "2024-02-20", 5] = 2
    road = np.zeros((D, 6), int); road[(dates >= "2024-04-08") & (dates < "2024-08-20"), 5] = 1; road[(dates >= "2025-10-09") & (dates < "2026-04-01"), 4] = 1
    M0 = np.zeros((D, S))
    for t in range(D):
        f = base.copy()
        f *= np.where(diesel, wfd[wd[t]], np.array([wf[x][wd[t]] for x in ty]))
        h = hol[t]; c = co[t]
        if h in ("国庆", "五一", "清明", "端午"):
            big = {"国庆": 1.65, "五一": 1.60, "清明": 1.30, "端午": 1.25}[h]
            f *= np.where(diesel, .80, np.where(ty == "高速", big, np.where(ty == "城区", .85, 1.08)))
        if -8 <= c <= 8:
            f *= np.where(diesel, .35 if c >= -2 else .75, np.where(ty == "高速", 1.7 if (c <= -1 or c >= 4) else 1.15, np.where(ty == "城区", .70 if c >= -1 else 1.12, 1.35)))
        if nxt[t] <= 1 and amp[t] != 0:                       # 今晚或明晚调价
            z = min(abs(amp[t]) / 200., 1.6); w = 1.0 if nxt[t] == 0 else .35
            f *= 1 + w * (np.where(diesel, .30, .24) * z if amp[t] > 0 else -np.where(diesel, .20, .13) * z)
        if 1 <= lastd[t] <= 2 and lasta[t] > 0: f *= 1 - .11 * min(lasta[t] / 200., 1.6)
        f *= np.where(diesel & (fc_r[t] > 10), .84, np.where(fc_r[t] > 10, .95, 1.0))
        farm = (152 <= doy[t] <= 171) or (281 <= doy[t] <= 300)
        if farm: f *= np.where(diesel & (ty == "国道"), 1.45, 1.0)
        f *= np.where(oi == 1, 1 + .006 * max(fc_t[t] - 26, 0), 1.0)
        yr = t / 365.25; f *= np.exp(np.where(oi == 0, -.075, np.where(oi == 1, .02, 0.)) * yr)
        f *= np.where((si == 2) & (comp[t, 2] == 2), .77, 1.0) * np.where((si == 5) & (comp[t, 5] == 2), .82, 1.0)
        f *= np.where(road[t][si] == 1, np.where(diesel, .60, .72), 1.0)
        M0[t] = f

    def noise(g, m, M):
        sh = g.normal(0, .025, (M, 1))
        return np.round(m[None, :] * np.exp(sh + g.normal(0, 1, (M, S)) * np.where(diesel, .15, .105)))
    Dm = np.zeros((D, S)); Sale = np.zeros((D, S)); Out = np.zeros((D, S), int)
    for t in range(D):
        Dm[t] = noise(rng, M0[t], 1)[0]
        ref = np.mean([Sale[t - 7], Sale[t - 14]], 0) if t >= 14 else M0[t]
        sup = np.round(ref * rng.uniform(1.06, 1.55, S), -2)
        Out[t] = Dm[t] > sup; Sale[t] = np.minimum(Dm[t], sup)
    g2 = np.random.default_rng(SEED + 107); cu, cov = 5., 1.
    dr = np.zeros((D - T0, S, ND)); orc = np.zeros((D - T0, S))
    for t in range(T0, D):
        dr[t - T0] = noise(g2, M0[t], ND).T; orc[t - T0] = np.quantile(noise(g2, M0[t], 4000), cu / (cu + cov), axis=0)
    n = D * S; tt = np.repeat(np.arange(D), S); ss = np.tile(np.arange(S), D)
    df = pd.DataFrame({"t": tt, "s": ss, "日期": dates[tt], "油站": np.array(st, dtype=object)[si[ss]], "油品": np.array(oils, dtype=object)[oi[ss]], "站点类型": ty[ss],
                       "当日油价": price[tt, oi[ss]], "距下次调价天数": nxt[tt], "预计调幅元每吨": est[tt].astype(int), "距上次调价天数": np.where(lastd[tt] == 99, np.nan, lastd[tt]),
                       "上次调幅元每吨": lasta[tt].astype(int), "节假日": hol[tt], "预报气温": fc_t[tt], "预报降雨毫米": fc_r[tt], "附近竞品站数": comp[tt, si[ss]],
                       "门前施工": road[tt, si[ss]], "便利店促销档数": rng.integers(0, 6, n), "进站车辆数": 0, "是否断油": Out.ravel(), "实际销量升": Sale.ravel(), "dem": Dm.ravel()})
    df["进站车辆数"] = rng.poisson(np.maximum(df["实际销量升"] / np.where(df["油品"] == "柴油", 120, 34), 1))
    dev = df.t.values < T0
    df.loc[rng.random(n) < .006, "预报气温"] = np.nan
    bad = dev & (rng.random(n) < .001); df.loc[bad, "实际销量升"] = np.round(df.loc[bad, "实际销量升"] / 10)
    drop = dev & (rng.random(n) < .005); df = df[~drop].reset_index(drop=True)
    te = (df.t >= T0).values; rid = np.where(te)[0]; i = df.t.values[te] - T0; j = df.s.values[te]
    d = df.dem.values[te]; o = orc[i, j]; draws = dr[i, j]
    nv = lag_naive(df, ["油站", "油品"], "日期", "实际销量升", te, pd.Timedelta(days=7))
    pd.DataFrame({"row_id": np.arange(len(df)), "真实需求": df.dem.astype(int)}).to_csv(os.path.join(ANS, name + "_true_demand.csv"), index=False)
    out = df.drop(columns=["t", "s", "dem"]); out["日期"] = out["日期"].dt.strftime("%Y-%m-%d"); out["实际销量升"] = out["实际销量升"].astype(int)
    save(out, name); save_draws(name, rid, draws.astype(np.int32)); save_oracle(name, rid, {"oracle": np.round(o, 1)})
    ps = dates[T0] - pd.Timedelta(days=365); pe = ps + pd.Timedelta(days=D - T0)
    task = base_task(name=name, problem="我管六个加油站，每天晚上要定好明天每个站每种油配多少升，断油丢的生意和口碑比油罐里多压一点油要亏得多，请告诉我该配多少。",
                     target="实际销量升", time="日期", keys=["油站", "油品"], kind="stock", lead=1, span=1, late=["是否断油", "进站车辆数"],
                     under_cost=5, over_cost=1, sold_out="是否断油")
    task["true_target_file"] = "data/answers/petrol_station_true_demand.csv"
    task["loss"] = "cost: mean over rows of 5*max(d-q,0) + 1*max(q-d,0), d = TRUE uncapped demand from the answers file"
    task["eval"] = dict(split="last 20% of dates", test_start=str(dates[T0].date()), test_end=str(dates[-1].date()), practice_start=str(ps.date()),
                        practice_end=str(pe.date()), n_rows=int(te.sum()))
    task["naive_rule"] = "同站同油品上周同一天的实际销量"
    finish(task, len(out), pinball(d, nv, cu, cov).mean(), pinball(d, o, cu, cov).mean(), pinball(draws, o[:, None], cu, cov).mean())
    README.append(("petrol_station 加油站配油（stock，按天，有断油标记）", """
写法：全部是倍数，没有要靠最近状态推的东西。
- 六站三油各有基数；星期规律按站点类型不同（高速周五、周日高；城区工作日高、周日低；柴油周日最低）。
- 假日：高速站汽油 国庆 1.65、五一 1.60、清明 1.30、端午 1.25 倍；城区 0.85；国道 1.08；柴油 0.80。春节前后 8 天：高速站出行和返程 1.7 倍，城区节中 0.70，国道 1.35，柴油节中 0.35。
- 调价（每 14 天一次）：当晚要涨价，汽油 +24% × min(调幅/200, 1.6)，柴油 +30%；要降价，汽油 −13%、柴油 −20%；提前一天效果是 35%。表里的预计调幅离调价越远越不准，最后两天与实际一致。涨价后两天内 −11% × 同样的比例。
- 预报降雨超过 10 毫米：柴油 0.84，汽油 0.95。农忙（6 月 1 到 20 日、10 月 8 到 27 日左右）国道站柴油 1.45 倍。95 号在 26 度以上每度 +0.6%。
- 趋势：92 号每年 −7.5%，95 号每年 +2%。竞品：城东站 2025-03-15 起 0.77 倍，国道南站 2024-02-20 起 0.82 倍。门前施工：汽油 0.72，柴油 0.60（国道南站 2024 年，国道北站 2025-10-09 到 2026-03-31）。
- 噪声：汽油 10.5%，柴油 15%，全体每天共同 2.5%。历史配油量按前两周同一天的平均乘 1.06 到 1.55，超过就断油，表里只记到卖出去的量。
- 没用的列：便利店促销档数。录入错误：开发期 0.1% 的销量少写一位；少量缺行。
- oracle：真实需求分布的 5/6 分位数。按 true_demand 文件打分。
"""))
    def lab(m): return ["热" if x >= 24 else "冷" if x < 9 else "中" for x in fc_t[m]]
    pa = (dates >= ps) & (dates < pe)
    return name, share(lab(pa), lab(np.arange(D) >= T0))


# ------------------------------------------------------------------ 8 渔港制冰
def ice():
    name = "harbor_ice"; rng = np.random.default_rng(SEED + 8)
    H, D, T0 = 18, 1360, 1088; dates = pd.date_range("2022-12-01", periods=D); doy = dates.day_of_year.values; wd = dates.day_of_week.values
    co = cny_offset(dates); hol = holiday_names(dates)
    typ = np.array(["拖网", "灯光围网", "近海小船"] * 6, dtype=object); reg = np.repeat(np.arange(6), 3)
    fleet0 = np.where(typ == "近海小船", rng.uniform(90, 190, H), rng.uniform(22, 75, H))
    per = np.where(typ == "拖网", 1.55, np.where(typ == "灯光围网", 1.2, .24)) * rng.uniform(.9, 1.1, H)
    wb = rng.uniform(4, 11, H)
    moon = ((dates - pd.Timestamp("2000-01-06 10:14")).total_seconds().values / 86400.) % 29.530589; moon = np.round(moon, 1)
    ban = np.array([(d.month in (5, 6, 7)) or (d.month == 8 and d.day < 16) for d in dates])
    since_open = np.array([(d - pd.Timestamp(d.year, 8, 16)).days if (d.month, d.day) >= (8, 16) else 999 for d in dates])
    fc_t = np.round(temp_process(rng, dates, 19, 9.5, 2.0), 1)
    fw = np.zeros((D, 6), int); x = np.zeros(6)
    for t in range(D):
        x = .62 * x + rng.normal(0, 1.05, 1) * .8 + rng.normal(0, .75, 6) * .8
        m = 4.35 + .85 * np.cos(2 * np.pi * (doy[t] - 5) / 365.25)
        fw[t] = np.clip(np.round(m + x), 1, 10)
    typhoon = [t for t in range(D) if dates[t].month in (7, 8, 9, 10) and rng.random() < .022]
    for t in typhoon: fw[t:t + 3] = np.maximum(fw[t:t + 3], np.array([[8], [10], [7]])[:max(0, min(3, D - t))])

    def act_wind(g, f, M): return np.clip(f[None, :] + g.choice([-1, 0, 1], (M, 6), p=[.15, .70, .15]), 0, 12)
    aw = np.concatenate([act_wind(rng, fw[t], 1) for t in range(D)])
    tab = np.zeros((3, 13))
    tab[0] = [1, 1, 1, 1, 1, 1, .95, .55, .08, 0, 0, 0, 0]; tab[1] = [1, 1, 1, 1, 1, .95, .55, .06, 0, 0, 0, 0, 0]; tab[2] = [1, 1, 1, 1, .92, .65, .2, 0, 0, 0, 0, 0, 0]
    ti = pd.Series(typ).map({"拖网": 0, "灯光围网": 1, "近海小船": 2}).values
    fleet = np.zeros((D, H)); cur = fleet0.copy(); mkey = dates.year.values * 12 + dates.month.values
    for t in range(D):
        if t and mkey[t] != mkey[t - 1]: cur = cur * rng.normal(.9975, .012, H)
        fleet[t] = np.round(cur)
    cold = np.zeros((D, H), int); cold[:, [4, 9]] = 1; cold[dates >= "2024-03-01", 1] = 1; cold[dates >= "2025-02-10", 6] = 1

    def mean(t, w):
        """w (M,6) 当天实际风力；返回 出海用冰、常年用冰 (M,H)"""
        f = tab[ti[None, :], w[:, reg]]
        if t >= 2:
            stuck = (tab[ti, aw[t - 1][reg]] < .3) & (tab[ti, aw[t - 2][reg]] < .3)
            f = f * np.where(stuck[None, :] & (f > .5), 1.45, 1.0)
        z = fleet[t] * per * (1 + .021 * max(fc_t[t] - 18, 0))
        z = z * np.where(typ == "灯光围网", 1 - .68 * np.exp(-((moon[t] - 14.8) / 3.0) ** 2), 1.0)
        if ban[t]: z = z * np.where(typ == "近海小船", .10, .03)
        elif since_open[t] <= 3: z = z * 1.7
        c = co[t]
        if -4 <= c <= 8: z = z * .15
        elif -15 <= c <= -5: z = z * 1.25
        b = wb * np.array([1.05, .95, .95, 1.0, 1.1, 1.15, .8])[wd[t]] * (1 + .018 * max(fc_t[t] - 18, 0)) + 6.5 * cold[t]
        if -10 <= c <= -1: b = b * 1.6
        return f * z[None, :], np.repeat(b[None, :], len(w), 0)

    def noise(g, a, b): return np.round(a * g.gamma(32, 1 / 32., a.shape) + b * g.gamma(45, 1 / 45., b.shape), 1)
    Y = np.zeros((D, H))
    for t in range(D): Y[t] = noise(rng, *mean(t, aw[t:t + 1]))[0]
    g2 = np.random.default_rng(SEED + 108); cu, cov = 2., 1.
    dr = np.zeros((D - T0, H, ND)); orc = np.zeros((D - T0, H))
    for t in range(T0, D):
        q = noise(g2, *mean(t, act_wind(g2, fw[t], ND + 4000))); dr[t - T0] = q[:ND].T; orc[t - T0] = np.quantile(q[ND:], cu / (cu + cov), axis=0)
    n = D * H; tt = np.repeat(np.arange(D), H); hh = np.tile(np.arange(H), D)
    df = pd.DataFrame({"t": tt, "h": hh, "日期": dates[tt], "码头": np.array(["%s湾%d号码头" % ("东南西北内外"[reg[k]], k + 1) for k in range(H)], dtype=object)[hh], "海区": np.array(["东湾", "南湾", "西湾", "北湾", "内湾", "外湾"], dtype=object)[reg[hh]],
                       "主要船型": typ[hh], "登记船数": fleet[tt, hh].astype(int), "有无冷库": cold[tt, hh], "是否休渔期": ban[tt].astype(int), "节假日": hol[tt], "月龄天数": moon[tt],
                       "预报风力级": fw[tt, reg[hh]].astype(float), "预报气温": fc_t[tt], "实际风力级": aw[tt, reg[hh]], "用冰吨数": Y.ravel()})
    df["出冰单数"] = rng.poisson(np.maximum(df["用冰吨数"] / 1.8, .5)); df["盐度"] = np.round(rng.normal(31.2, .7, n), 1)
    dev = df.t.values < T0
    df.loc[rng.random(n) < .006, "预报风力级"] = np.nan; df.loc[rng.random(n) < .015, "盐度"] = np.nan
    bad = dev & (rng.random(n) < .0012); df.loc[bad, "用冰吨数"] = np.round(df.loc[bad, "用冰吨数"] * 10, 1)
    drop = dev & (rng.random(n) < .005); df = df[~drop].reset_index(drop=True)
    te = (df.t >= T0).values; rid = np.where(te)[0]; i = df.t.values[te] - T0; j = df.h.values[te]
    d = df["用冰吨数"].values[te]; o = orc[i, j]; draws = dr[i, j]
    nv = lag_naive(df, ["码头"], "日期", "用冰吨数", te, pd.Timedelta(days=7))
    out = df[["日期", "码头", "海区", "主要船型", "登记船数", "有无冷库", "是否休渔期", "节假日", "月龄天数", "预报风力级", "预报气温", "盐度", "实际风力级", "出冰单数", "用冰吨数"]].copy()
    out["日期"] = out["日期"].dt.strftime("%Y-%m-%d")
    save(out, name); save_draws(name, rid, draws.astype(np.float32)); save_oracle(name, rid, {"oracle": np.round(o, 2)})
    ps = dates[T0] - pd.Timedelta(days=365); pe = ps + pd.Timedelta(days=D - T0)
    task = base_task(name=name, problem="我们制冰厂给十八个渔港码头供冰，每天晚上要定好明天每个码头做多少吨冰，不够要高价从外面调，做多了化掉也是亏，请告诉我该做多少。",
                     target="用冰吨数", time="日期", keys=["码头"], kind="stock", lead=1, span=1, late=["实际风力级", "出冰单数", "盐度"], under_cost=2, over_cost=1)
    task["loss"] = "cost: mean over rows of 2*max(d-q,0) + 1*max(q-d,0), d = the target column (demand is fully recorded, never capped)"
    task["eval"] = dict(split="last 20% of dates", test_start=str(dates[T0].date()), test_end=str(dates[-1].date()), practice_start=str(ps.date()),
                        practice_end=str(pe.date()), n_rows=int(te.sum()))
    task["naive_rule"] = "同一码头上周同一天的用冰吨数"
    finish(task, len(out), pinball(d, nv, cu, cov).mean(), pinball(d, o, cu, cov).mean(), pinball(draws, o[:, None], cu, cov).mean())
    README.append(("harbor_ice 渔港制冰（stock，按天，需求全记录、没有卖断货标记）", """
写法：门槛和开关为主。用冰 = 出海用冰 + 常年用冰。
- 出海用冰 = 登记船数 × 每船用冰 × 出海比例（看当天实际风力，按船型有不同门槛）× 其他。
  出海比例：拖网 6 级 0.95、7 级 0.55、8 级 0.08；灯光围网 5 级 0.95、6 级 0.55、7 级 0.06；近海小船 4 级 0.92、5 级 0.65、6 级 0.2、7 级 0。
- 实际风力 = 预报 −1/0/+1 级，概率 15%/70%/15%；做决定时只知道预报。
- 前两天都因大风出不去、今天能出去：1.45 倍（看最近两天的实际风力）。
- 灯光围网避开满月：1 − 0.68 × e^(−((月龄 − 14.8)/3)^2)。气温高于 18 度每度 +2.1%。
- 休渔期 5 月 1 日到 8 月 15 日：近海小船剩 10%，其他剩 3%；开渔头 4 天 1.7 倍。春节前 4 天到后 8 天剩 15%，再往前 10 天左右 1.25 倍。
- 常年用冰：每个码头 4 到 11 吨 × 星期系数（周六 1.15，周日 0.8）× 气温；有冷库再加 6.5 吨（5 号、10 号码头一直有；2 号 2024-03-01 起、7 号 2025-02-10 起新建）；春节前 10 天 1.6 倍。
- 噪声：出海部分约 17.7%，常年部分约 15%。没用的列：盐度；出冰单数是事后的。
- 录入错误：开发期 0.12% 的吨数多写一个零；预报风力缺 0.6%（同海区别的码头能查到）；少量缺行。
- oracle：真实分布（含风力不确定）的 2/3 分位数。
"""))
    pa = (dates >= ps) & (dates < pe); ix = np.arange(D) >= T0
    def lab(m): return ["休渔" if a else ("大风" if b >= 6 else "平常") for a, b in zip(ban[m], np.median(fw[m], 1))]
    return name, share(lab(pa), lab(ix))


if __name__ == "__main__":
    only = sys.argv[1:]
    fs = [garbage, hotline, ship, mildew, lens, live, petrol, ice]
    if only: fs = [f for f in fs if f.__name__ in only]
    shares = dict(f() for f in fs)
    print("状态占比最大差（百分点）:", {k: None if v is None else round(v, 1) for k, v in shares.items()})
    if not only:
        with open(os.path.join(DATA, "tasks.json"), "w", encoding="utf-8") as f: json.dump(TASKS, f, ensure_ascii=False, indent=1)
        with open(os.path.join(DATA, "README.md"), "w", encoding="utf-8") as f:
            f.write("# 第六套盲测题：内部规律与打分办法（只供赛后查阅）\n\n")
            f.write("随机种子 %d。test_end 这一刻算在测试期内；practice_end 不算在内。测试期的真实结果没有录入错误，错误只放在开发期；特征的小错误两段都有，但都能认出来。\n\n" % SEED)
            f.write("打分：number 用平均绝对误差；class 用对数损失；rank 用 1 − 选中 10 个的成交额占全场的比例（每场算完再平均）；stock 用 少一单位的亏 × 缺口 + 多一单位的亏 × 剩余。\n")
            f.write("draws：站在做决定的那一刻，已知条件不变，重抽 200 次真实结果。oracle 用另外独立的重抽算出。tasks.json 里的 oracle_loss 是对实际结果的成绩；下表另列对 200 次重抽的平均成绩。\n\n")
            f.write("| 题名 | 类型 | 行数 | 测试行数 | naive | oracle（实际） | oracle（draws） | 相差 | 练习段与测试期状态占比最大差 |\n|---|---|---|---|---|---|---|---|---|\n")
            for r in REPORT:
                v = shares[r[0]]
                f.write("| %s | %s | %d | %d | %.5f | %.5f | %.5f | %.2f%% | %s |\n" % (r + ("—" if v is None else "%.1f 个百分点" % v,)))
            for a, b in README: f.write("\n## %s\n%s" % (a, b))
