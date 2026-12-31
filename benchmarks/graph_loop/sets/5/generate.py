# -*- coding: utf-8 -*-
"""第五套盲测题：生成全部数据、答案、参考损失，并自查。固定种子，可重复。
用法：PYTHONDONTWRITEBYTECODE=1 python generate.py [题名 ...]   （不写题名就全部生成）
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
ANS = os.path.join(DATA, "answers")
os.makedirs(ANS, exist_ok=True)
ND = 200      # 存盘的重抽次数
NO = 2000     # 算 oracle 用的另一批重抽（和存盘的互相独立）

BASE = dict(under_cost=None, over_cost=None, capacity=None, pool=None, sold_out=None)
MAE_TXT = "absolute error: mean over rows of |y - prediction|"


# ---------------------------------------------------------------- 打分
def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def cost(d, q, cu, co):
    d, q = np.asarray(d, float), np.asarray(q, float)
    return float(np.mean(cu * np.maximum(d - q, 0) + co * np.maximum(q - d, 0)))


def logloss(idx, P):
    P = np.clip(P, 1e-6, 1)
    return float(np.mean(-np.log(P[np.arange(len(idx)), idx])))


def rank_loss(y, score, group, k):
    y = np.asarray(y, float); out = []
    for g in pd.unique(group):
        m = np.where(group == g)[0]
        top = m[np.argsort(-score[m], kind="stable")[:k]]
        out.append(y[top].sum() / y[m].sum())
    return float(1 - np.mean(out))


def summarize(name, real, per_draw):
    per_draw = np.asarray(per_draw)
    m, s = per_draw.mean(), per_draw.std()
    print(f"  {name}: oracle实际={real:.5f} 重抽均值={m:.5f} 相差={abs(real-m)/m*100:.2f}% "
          f"单次波动={s/m*100:.2f}%")
    return float(m)


def save_draws(name, row_id, draws):
    np.savez_compressed(os.path.join(ANS, f"{name}_draws.npz"),
                        row_id=np.asarray(row_id, dtype=np.int64), draws=draws)


def save_csv(name, df):
    df.to_csv(os.path.join(DATA, f"{name}.csv"), index=False)


def save_oracle(name, df):
    df.to_csv(os.path.join(ANS, f"{name}_oracle.csv"), index=False)


def ds(d):
    return pd.Timestamp(d).strftime("%Y-%m-%d")


# ================================================================ 1 光伏电站
def solar_farm():
    rng = np.random.default_rng(50111)
    nd, nt = 1040, 220
    days = pd.date_range("2022-10-01", periods=nd)
    doy = days.day_of_year.values; mon = days.month.values; wd = days.day_of_week.values
    t0 = nd - nt
    H = np.arange(24)
    phi = np.radians(36.5)
    dec = np.radians(23.45 * np.sin(2 * np.pi * (284 + doy) / 365))
    ha = np.radians(15 * (H + 0.5 - 12))
    sinel = np.sin(phi) * np.sin(dec)[:, None] + np.cos(phi) * np.cos(dec)[:, None] * np.cos(ha)[None]
    G0 = 1050 * np.maximum(sinel, 0) ** 1.2
    summer = 0.5 - 0.5 * np.cos(2 * np.pi * (doy - 15) / 365)
    z = np.zeros(nd)
    for i in range(1, nd):
        z[i] = 0.55 * z[i - 1] + rng.normal(0, 0.84)
    base_c = 1 / (1 + np.exp(-(1.5 * z - 0.7 + 0.8 * summer)))
    aft = np.exp(-((H - 15) / 2.8) ** 2)
    fc_c = base_c[:, None] + 0.22 * (summer[:, None] * aft[None]) * rng.uniform(0, 1.5, nd)[:, None]
    fc_c = np.clip(fc_c + rng.normal(0, 0.06, (nd, 24)), 0, 1)
    fc_c = np.round(fc_c * 100) / 100
    ta = np.zeros(nd)
    for i in range(1, nd):
        ta[i] = 0.7 * ta[i - 1] + rng.normal(0, 2.4)
    fc_t = (13 - 14 * np.cos(2 * np.pi * (doy - 18) / 365) + ta)[:, None] \
        + 5.5 * np.cos(2 * np.pi * (H - 14.5) / 24)[None] * (1.2 - 0.6 * base_c[:, None]) + rng.normal(0, .4, (nd, 24))
    fc_t = np.round(fc_t, 1)
    fc_w = np.round(np.clip(rng.gamma(3.2, 0.95, nd)[:, None] * (0.8 + 0.4 * aft[None]) + rng.normal(0, .3, (nd, 24)), 0.1, None), 1)
    # 能见度：冬天早上、风小时容易有雾
    pf = np.where((mon >= 11) | (mon <= 2), 0.30, 0.05) * (fc_w[:, 7] < 2.8)
    fog = rng.random(nd) < pf
    vis = np.clip(rng.normal(14, 4, (nd, 24)), 4, 30)
    fh = (H >= 4) & (H <= 10)
    vis[np.ix_(fog, fh)] = rng.uniform(0.2, 1.9, (fog.sum(), fh.sum()))
    vis = np.round(vis, 1)
    # 雨（事后）
    rp = 0.02 + 0.55 * np.clip(base_c - 0.45, 0, 1) * (0.5 + summer)
    rain = np.zeros((nd, 24))
    for i in np.where(rng.random(nd) < rp)[0]:
        L = rng.integers(2, 9); s = rng.integers(0, 24 - L)
        rain[i, s:s + L] = np.round(rng.gamma(1.1, 1.9, L), 1)
    wash = np.zeros(nd, int)
    d = 25
    while d < nd:
        wash[d] = 1; d += int(rng.integers(55, 95))
    soil = np.zeros(nd); s = 0.03
    for i in range(nd):
        if wash[i] or (i > 0 and rain[i - 1].sum() >= 5):
            s = 0.008
        else:
            s = min(0.22, s + 0.0032 * (2.0 if 3 <= mon[i] <= 5 else 1.0))
        soil[i] = s
    exp_day = 410
    kwp = np.where(np.arange(nd) < exp_day, 3200, 4200)
    lim = np.where(np.arange(nd) < exp_day, 2350, 3050)
    pc = np.where((mon >= 2) & (mon <= 5), 0.16, 0.05) + 0.13 * (wd >= 5)
    cd = rng.random(nd) < pc
    curtail = np.zeros((nd, 24), int)
    curtail[np.ix_(cd, (H >= 11) & (H <= 14))] = 1

    def sim(r, ix, m):
        """ix 天，m 次；返回 (m, len(ix), 24) 的发电量和辐照、组件温度"""
        n = len(ix)
        e = r.normal(0, .015, (m, n, 1)) + r.normal(0, .095, (m, n, 24)) * (1 + 0.4 * summer[ix][None, :, None] * aft[None, None])
        c = np.clip(fc_c[ix][None] + e, 0, 1)
        G = G0[ix][None] * (1 - 0.76 * c ** 1.9)
        G = np.where(vis[ix][None] < 2, G * 0.58, G)
        T = fc_t[ix][None] + r.normal(0, 1.2, (m, n, 24))
        Tm = T + 0.030 * G - 0.9 * np.minimum(fc_w[ix][None], 8)
        der = 1 - 0.0043 * np.maximum(Tm - 25, -15)
        ac = 0.97 * kwp[ix][None, :, None] * G / 1000 * der * (1 - soil[ix][None, :, None])
        cap = lim[ix][None, :, None] * np.where(curtail[ix][None] == 1, 0.5, 1.0)
        y = np.minimum(ac, cap) * (1 + r.normal(0, .055, (m, n, 24)))
        y = y - (3.2 + .16 * np.maximum(5 - T, 0) + r.normal(0, .7, (m, n, 24)))      # 减去站用电
        return np.round(y, 1), G, Tm

    y, G, Tm = (a[0] for a in sim(rng, np.arange(nd), 1))
    te = np.arange(t0, nd)
    draws = sim(np.random.default_rng(50102), te, ND)[0].reshape(ND, -1).T
    orc = np.median(sim(np.random.default_rng(50103), te, NO)[0].reshape(NO, -1), axis=0)
    truth = y[te].reshape(-1)
    naive = y[te - 1].reshape(-1)
    df = pd.DataFrame({
        "timestamp": (days.values[:, None] + H[None].astype("timedelta64[h]")).reshape(-1),
        "installed_kwp": np.repeat(kwp, 24),
        "fc_cloud_pct": np.round(fc_c * 100).astype(int).reshape(-1),
        "fc_temp_c": fc_t.reshape(-1), "fc_wind_ms": fc_w.reshape(-1), "fc_visibility_km": vis.reshape(-1),
        "panel_wash": np.repeat(wash, 24), "curtail_notice": curtail.reshape(-1),
        "duty_crew": np.repeat(rng.choice(["A", "B", "C", "D"], nd), 24),
        "irradiance_wm2": np.round(np.maximum(G * (1 + rng.normal(0, .02, G.shape)), 0), 0).reshape(-1),
        "module_temp_c": np.round(Tm, 1).reshape(-1),
        "rain_mm": rain.reshape(-1),
        "grid_voltage_kv": np.round(rng.normal(35.2, .35, nd * 24), 2),
        "output_kwh": y.reshape(-1)})
    dev = np.arange((t0 - 3) * 24)
    noon = dev[(dev % 24 >= 10) & (dev % 24 <= 14)]
    df.loc[rng.choice(noon, 28, replace=False), "output_kwh"] = 0.0
    k = rng.choice(noon, 12, replace=False); df.loc[k, "output_kwh"] = np.round(df.loc[k, "output_kwh"] * 10, 1)
    df.loc[rng.choice(len(df), 130, replace=False), "fc_temp_c"] = np.nan
    df.loc[rng.choice(len(df), 90, replace=False), "fc_visibility_km"] = np.nan
    drop = []
    for s in rng.choice(np.arange(200, t0 * 24 - 200), 6, replace=False):
        drop += list(range(s, s + int(rng.integers(5, 19))))
    df = df.drop(index=sorted(set(drop))).reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    rid = np.arange(len(df) - nt * 24, len(df))
    save_csv("solar_farm", df); save_draws("solar_farm", rid, draws.astype(np.float32))
    save_oracle("solar_farm", pd.DataFrame({"row_id": rid, "timestamp": df["timestamp"].values[rid], "prediction": np.round(orc, 2)}))
    orc = np.round(orc, 2)
    real = mae(truth, orc)
    em = summarize("solar_farm", real, np.abs(draws - orc[:, None]).mean(0))
    return dict(name="solar_farm", file="data/solar_farm.csv",
                problem="我们有个光伏电站，每天半夜前要把第二天24小时每小时能发多少电报给电网，报不准要扣钱，请帮我一次报出24个数。",
                target="output_kwh", time="timestamp", keys=[], kind="number", lead=1, span=24,
                late=["irradiance_wm2", "module_temp_c", "rain_mm", "grid_voltage_kv"], **BASE,
                loss="absolute error: mean over hours of |y - prediction|",
                eval=dict(split="last 20% of time, one block per calendar day 00:00-23:00",
                          test_start=df["timestamp"].iloc[rid[0]], test_end=df["timestamp"].iloc[rid[-1]],
                          blocks=nt, n_rows=len(rid),
                          practice_start=ds(days[t0 - 365]) + " 00:00:00", practice_end=ds(days[nd - 365]) + " 00:00:00",
                          note="each day is predicted with data up to 23:00 the day before; fc_* columns are forecasts issued before the day starts"),
                naive_rule="昨天同一小时的发电量", naive_loss=mae(truth, naive), oracle_loss=real,
                oracle_file="data/answers/solar_farm_oracle.csv", rows=len(df)), em


# ================================================================ 2 奶牛场
def dairy_milk():
    rng = np.random.default_rng(50201)
    nd, nt, B, blk = 1505, 301, 12, 7
    days = pd.date_range("2022-01-01", periods=nd); t0 = nd - nt
    doy = days.day_of_year.values; wd = days.day_of_week.values
    a = np.zeros(nd)
    for i in range(1, nd):
        a[i] = 0.75 * a[i - 1] + rng.normal(0, 2.0)
    fc = np.round(14 - 13.5 * np.cos(2 * np.pi * (doy - 18) / 365.25) + a, 1)
    SDT = 1.6
    act = np.round(fc + rng.normal(0, SDT, nd), 1)
    N = np.zeros((nd, B), int); DIM = np.zeros((nd, B)); PAR = np.zeros((nd, B))
    feed = np.zeros((nd, B), int); spray = np.zeros((nd, B), int); times = np.zeros((nd, B), int)
    for b in range(B):
        d = 0; size = int(rng.integers(90, 210))
        while d < nd:
            L = int(rng.integers(70, 190)); e = min(nd, d + L)
            n0 = int(np.clip(size * rng.uniform(.85, 1.15), 70, 240)); start = rng.uniform(55, 170); p = round(rng.uniform(1.0, 3.4), 1)
            k = np.arange(e - d)
            N[d:e, b] = n0 - np.floor(k * rng.uniform(0, .06)).astype(int)
            DIM[d:e, b] = np.round(start + k * 0.93); PAR[d:e, b] = p
            d = e
        d = 0; f = int(rng.integers(0, 2))
        while d < nd:
            L = int(rng.integers(110, 320)); feed[d:d + L, b] = f; d += L
            opts = [0, 1] if d < 700 else [0, 1, 2]
            f = int(rng.choice([o for o in opts if o != f]))
        spray[:, b] = 1 if b in (1, 4, 6, 9) else 0
        if b in (0, 7, 10):
            spray[int(rng.integers(480, 800)):, b] = 1
        times[:, b] = 3 if b in (2, 6) else 2
        if b in (1, 5, 8, 11):
            times[int(rng.integers(500, 1000)):, b] = 3
    ftar = np.array([0.0, 0.9, 2.6])[feed]
    fe = ftar.copy()
    for i in range(1, nd):
        fe[i] = fe[i - 1] + (ftar[i] - fe[i - 1]) / 8
    barn = rng.normal(0, 1.1, B)
    first = np.clip((2.0 - PAR), 0, 1)                      # 头胎牛占比的近似
    peak = 35.5 - 6.0 * first
    slope = 0.0031 - 0.0016 * first                         # 头胎牛奶量低但更持久
    wood = (DIM / 60) ** 0.16 * np.exp(-slope * (DIM - 60))
    fixed = peak * wood + fe + 3.4 * (times == 3) + barn[None] + 0.75 * (np.arange(nd) / 365)[:, None] \
        - 0.55 * ((wd == 6)[:, None] & (times == 2))

    def heat(T3, sp):
        return -0.42 * np.maximum(T3 - 20.5, 0) * (1 - 0.6 * sp)

    aa = np.concatenate([np.repeat(fc[0], 3), act])
    T3 = np.stack([aa[2 - j: 2 - j + nd] for j in range(3)]).mean(0)   # 前 1~3 天实测均温
    mu = fixed + heat(T3[:, None], spray)
    RHO, SU, SE = 0.94, 0.25, 0.50
    u = np.zeros((nd, B)); u[0] = rng.normal(0, SU / np.sqrt(1 - RHO ** 2), B)
    for i in range(1, nd):
        u[i] = RHO * u[i - 1] + rng.normal(0, SU, B)
    pc = mu + u + rng.normal(0, SE, (nd, B))
    y = np.round(N * pc)
    # 卡尔曼滤波：知道规律的人从历史里能推出的当前状态
    r = y / N - mu
    m = np.zeros(B); P = np.full(B, SU ** 2 / (1 - RHO ** 2)); post = {}
    for i in range(nd):
        if i > 0:
            m, P = RHO * m, RHO ** 2 * P + SU ** 2
        K = P / (P + SE ** 2); m = m + K * (r[i] - m); P = (1 - K) * P
        post[i] = (m.copy(), P.copy())

    def sim(rg, M):
        out = np.zeros((M, nt, B))
        for o in range(t0, nd, blk):
            m, P = post[o - 1]
            uu = m + np.sqrt(P) * rg.normal(size=(M, B))
            tt = np.empty((M, 3 + blk)); tt[:, :3] = act[o - 3:o]
            tt[:, 3:] = fc[o:o + blk] + rg.normal(0, SDT, (M, blk))
            for h in range(blk):
                i = o + h
                uu = RHO * uu + rg.normal(0, SU, (M, B))
                T = tt[:, h:h + 3].mean(1)
                v = fixed[i] + heat(T[:, None], spray[i][None]) + uu + rg.normal(0, SE, (M, B))
                out[:, i - t0] = np.round(N[i] * v)
        return out

    draws = sim(np.random.default_rng(50202), ND).reshape(ND, -1).T
    orc = np.round(np.median(sim(np.random.default_rng(50203), NO).reshape(NO, -1), axis=0), 1)
    truth = y[t0:].reshape(-1); naive = y[t0 - 7:nd - 7].reshape(-1)
    nm = np.array([f"{i+1}号舍" for i in range(B)])
    face = np.array(["南北", "东西"])[rng.integers(0, 2, B)]
    rep = lambda v: np.repeat(v, B)
    df = pd.DataFrame({
        "日期": rep(days.strftime("%Y-%m-%d").values), "牛舍": np.tile(nm, nd), "牛舍朝向": np.tile(face, nd),
        "在栏头数": N.reshape(-1), "平均泌乳天数": DIM.reshape(-1).astype(int), "平均胎次": PAR.reshape(-1),
        "日粮配方": np.array(["甲", "乙", "丙"])[feed.reshape(-1)], "喷淋降温": spray.reshape(-1), "每天挤奶次数": times.reshape(-1),
        "预报平均气温": rep(fc), "值班组长": rng.choice(["老周", "小郑", "阿梅"], nd * B),
        "实测平均气温": rep(act),
        "采食量_公斤每头": np.round(9.5 + 0.42 * pc + rng.normal(0, .7, (nd, B)), 1).reshape(-1),
        "乳脂率": np.round(rng.normal(3.85, .14, nd * B), 2),
        "产奶量_公斤": y.reshape(-1).astype(int)})
    dev = (t0 - 14) * B
    k = rng.choice(dev, 26, replace=False)
    df.loc[k[:14], "产奶量_公斤"] = (df.loc[k[:14], "产奶量_公斤"] // 10)
    df.loc[k[14:], "产奶量_公斤"] = df.loc[k[14:], "产奶量_公斤"] + rng.choice([-2000, 3000, 2000], 12)
    df["产奶量_公斤"] = df["产奶量_公斤"].clip(lower=0)
    df.loc[rng.choice(len(df), 150, replace=False), "平均胎次"] = np.nan
    df = df.drop(index=rng.choice(dev, 40, replace=False)).reset_index(drop=True)
    rid = np.arange(len(df) - nt * B, len(df))
    save_csv("dairy_milk", df); save_draws("dairy_milk", rid, draws.astype(np.float32))
    save_oracle("dairy_milk", pd.DataFrame({"row_id": rid, "日期": df["日期"].values[rid], "牛舍": df["牛舍"].values[rid], "prediction": orc}))
    real = mae(truth, orc)
    em = summarize("dairy_milk", real, np.abs(draws - orc[:, None]).mean(0))
    return dict(name="dairy_milk", file="data/dairy_milk.csv",
                problem="我开了个奶牛场，十二个牛舍，每周要提前告诉乳品厂接下来七天每个舍每天大概能挤多少公斤奶，好让他们派奶罐车。",
                target="产奶量_公斤", time="日期", keys=["牛舍"], kind="number", lead=1, span=7,
                late=["实测平均气温", "采食量_公斤每头", "乳脂率"], **BASE, loss=MAE_TXT,
                eval=dict(split="last 20% of dates, consecutive non-overlapping 7-day blocks",
                          test_start=ds(days[t0]), test_end=ds(days[-1]), blocks=nt // 7, n_rows=len(rid),
                          practice_start=ds(days[t0 - 364]), practice_end=ds(days[nd - 364]),
                          note="each block is predicted with data up to the day before the block starts; herd, ration and milking columns are the plan for that day"),
                naive_rule="同牛舍上周同一天的产奶量", naive_loss=mae(truth, naive), oracle_loss=real,
                oracle_file="data/answers/dairy_milk_oracle.csv", rows=len(df)), em


# ================================================================ 3 刀具寿命
def tool_life():
    rng = np.random.default_rng(50301)
    n, nt = 25000, 6000
    mats = np.array(["45号钢", "不锈钢304", "灰铸铁", "钛合金", "铝合金"])
    m = rng.choice(5, n, p=[.34, .22, .20, .09, .15])
    coats = np.array(["无涂层", "TiN", "TiAlN", "陶瓷"])
    pcoat = np.array([[.15, .35, .4, .1], [.05, .25, .65, .05], [.1, .3, .25, .35], [.1, .1, .75, .05], [.6, .3, .08, .02]])
    c = np.array([rng.choice(4, p=pcoat[i]) for i in m])
    V0m = np.array([190, 135, 170, 58, 520.])[m]
    V0c = np.array([0.78, 1.0, 1.25, 1.6])[c]
    V0c = np.where((m == 4) & (c == 2), 0.85, V0c)          # 铝配含铝涂层会粘刀
    v = np.round(V0m * np.array([0.85, 1.0, 1.15, 1.35])[c] * np.exp(rng.normal(0.02, .19, n)), 0)
    f = np.round(np.clip(rng.gamma(9, .024, n), .05, .5), 2)
    ap = np.round(np.clip(rng.gamma(3.5, .55, n), .2, 6), 1)
    hb = np.array([205, 175, 200, 330, 95.])[m] + rng.normal(0, 1, n) * np.array([24, 14, 20, 16, 11.])[m]
    hb = np.round(hb)
    cool = rng.choice(3, n, p=[.2, .55, .25])               # 0 干切 1 浇注 2 高压内冷
    grind = rng.choice(5, n, p=[.45, .25, .16, .09, .05])
    over = np.round(np.clip(rng.normal(3.4, .9, n), 1.5, 7), 1)
    mach = rng.integers(0, 14, n)
    mw = np.zeros(14); mw[[3, 11]] = [-.28, -.20]; mw[6] = .12
    expo = np.array([3.1, 3.6, 3.9, 2.4])[c]
    x = np.log(v / (V0m * V0c))
    lg = np.log(62) - expo * np.maximum(x, -.42) \
        - 0.62 * np.log(f / .2) - 0.28 * np.log(ap / 1.8)
    lg += np.where((x < -.42) & np.isin(m, [0, 1]), 2.2 * (x + .42) - .1, 0)      # 太慢会起积屑瘤
    ref = np.array([205, 175, 200, 330, 95.])[m]
    lg += -0.011 * np.maximum(hb - ref, 0) - 0.002 * np.minimum(hb - ref, 0)
    lg += np.select([(m == 3) | (m == 1), m == 2, m == 4], [np.array([-.45, 0, .38])[cool], np.array([.05, 0, -.02])[cool], np.array([-.3, 0, .1])[cool]],
                    np.array([-.18, 0, .12])[cool])
    lg += np.where((c == 3) & (cool > 0), -.35, 0)           # 陶瓷刀怕激冷
    lg += -0.13 * grind - np.where(grind >= 3, .15, 0)
    lg += -0.17 * np.maximum(over - 4, 0) * (1 + .25 * (ap - 1.8).clip(0, 3))
    lg += mw[mach]
    lg = np.clip(lg, np.log(2.5), np.log(240))
    SD = .23
    y = np.round(np.exp(lg + rng.normal(0, SD, n)), 1)
    med = np.round(np.exp(lg), 2)
    te = np.sort(rng.choice(n, nt, replace=False)); istest = np.zeros(n, bool); istest[te] = True
    draws = np.round(np.exp(lg[te][:, None] + np.random.default_rng(50302).normal(0, SD, (nt, ND))), 1)
    df = pd.DataFrame({
        "刀具编号": [f"DJ{v:06d}" for v in rng.choice(np.arange(100000, 999999), n, replace=False)],
        "机床": [f"CNC-{i+1:02d}" for i in mach], "工件材料": mats[m], "工件硬度HB": hb, "刀具涂层": coats[c],
        "切削速度_米每分": v, "进给量_毫米每转": f, "切深_毫米": ap,
        "冷却方式": np.array(["干切", "浇注", "高压内冷"])[cool], "已刃磨次数": grind, "悬伸比": over,
        "班次": rng.choice(["早", "中", "晚"], n), "操作员工号": rng.integers(1001, 1041, n),
        "寿命_分钟": y})
    df.loc[rng.choice(n, 480, replace=False), "工件硬度HB"] = np.nan
    df.loc[rng.choice(n, 200, replace=False), "悬伸比"] = np.nan
    k = rng.choice(n, 45, replace=False); df.loc[k, "进给量_毫米每转"] = np.round(df.loc[k, "进给量_毫米每转"] * 100, 0)
    k = rng.choice(np.where(~istest)[0], 40, replace=False); df.loc[k, "寿命_分钟"] = np.round(df.loc[k, "寿命_分钟"] * 60, 0)
    naive = pd.Series(mats[m][te]).map(df[~istest].groupby("工件材料")["寿命_分钟"].median()).values
    save_csv("tool_life", df); save_draws("tool_life", te, draws.astype(np.float32))
    save_oracle("tool_life", pd.DataFrame({"row_id": te, "prediction": med[te]}))
    real = mae(y[te], med[te])
    em = summarize("tool_life", real, np.abs(draws - med[te][:, None]).mean(0))
    return dict(name="tool_life", file="data/tool_life.csv",
                problem="我们是机加工车间，每把刀上机前想知道按这次的材料和参数它大概能切多少分钟，好定换刀时间，别切坏了工件。",
                target="寿命_分钟", time=None, keys=["刀具编号"], kind="number", lead=0, span=1, late=[], **BASE, loss=MAE_TXT,
                eval=dict(split="random 24% of rows; row_ids are 0-based data-row positions in the CSV", n_rows=nt, row_ids=te.tolist()),
                naive_rule="同一种工件材料的寿命中位数", naive_loss=mae(y[te], naive), oracle_loss=real,
                oracle_file="data/answers/tool_life_oracle.csv", rows=n), em


# ================================================================ 4 货车迟到（两类）
def freight_late():
    rng = np.random.default_rng(50401)
    n, nt = 25000, 6000
    truck = rng.choice(3, n, p=[.3, .4, .3])
    dist = np.round(np.clip(np.exp(rng.normal(np.array([5.2, 5.9, 6.4])[truck], .55)), 30, 2400))
    hour = rng.choice(24, n, p=(lambda w: w / w.sum())(np.array([2, 1, 1, 1, 2, 4, 6, 6, 5, 4, 4, 3, 3, 4, 5, 5, 5, 6, 8, 9, 8, 6, 4, 3.])))
    wd = rng.integers(0, 7, n)
    stops = np.minimum(rng.poisson(np.array([1.6, 1.0, .4])[truck]), 6)
    mtn = np.round(np.clip(rng.beta(.8, 2.4, n), 0, 1), 2)
    alert = rng.choice(4, n, p=[.72, .16, .08, .04])
    cargo = rng.choice(4, n, p=[.45, .2, .2, .15])           # general cold_chain hazmat furniture
    two = (rng.random(n) < np.where(dist > 700, .55, .08)).astype(int)
    exper = np.round(np.exp(rng.normal(4.3, 1.1, n))).astype(int)
    carrier = rng.integers(0, 9, n)
    ceff = np.array([0, .02, -.03, .07, 0, -.01, .03, 0, -.04])[carrier]
    hol = (rng.random(n) < .06).astype(int)
    speed = np.array([74, 68, 62.])[truck] * (1 - .22 * mtn) * np.where(cargo == 2, .92, 1)
    drive = dist / speed * (1 + np.array([0, .04, .11, .24])[alert] * (1 + 1.1 * mtn)) * (1 + .10 * hol * (dist > 150))
    drive = drive * (1 + .07 * np.exp(-exper / 45))
    rest = np.where(two == 1, 0, np.floor(drive / 4) * .4)
    rest = rest + np.where((two == 0) & (drive > 11), 5.0, 0)
    handle = stops * (.55 + .35 * (cargo == 3) + .2 * (cargo == 1)) + .5
    T = drive + rest + handle
    eta = (hour + T) % 24
    ban = (truck == 2) & (((eta >= 6.5) & (eta < 9)) | ((eta >= 16.5) & (eta < 19.5))) & (wd < 5)
    T = T + 1.6 * ban
    T = T * np.exp(ceff)
    plan = dist / 60 + stops * .6 + 1.0 + np.where((two == 0) & (dist > 700), 5.0, 0)
    plan = plan * np.exp(rng.normal(.10, .13, n)) + rng.gamma(1.5, .4, n)
    plan = np.round(np.maximum(plan, 1) * 2) / 2
    sig = .11 + .05 * (alert >= 2) + .03 * (dist < 150)
    p = 1 - norm.cdf(np.log((plan + .5) / T) / sig)
    p = .05 + .92 * p
    y = (rng.random(n) < p).astype(int)
    te = np.sort(rng.choice(n, nt, replace=False)); istest = np.zeros(n, bool); istest[te] = True
    draws = (np.random.default_rng(50402).random((nt, ND)) < p[te][:, None])
    df = pd.DataFrame({
        "trip_id": [f"T{v}" for v in rng.choice(np.arange(1000000, 9999999), n, replace=False)],
        "carrier": [f"C{i+1}" for i in carrier], "truck_type": np.array(["van", "box", "semi"])[truck],
        "cargo_type": np.array(["general", "cold_chain", "hazmat", "furniture"])[cargo],
        "weekday": wd + 1, "depart_hour": hour, "distance_km": dist, "mountain_share": mtn, "stops": stops,
        "co_driver": two, "driver_past_trips": exper.astype(float), "weather_alert": alert, "pre_holiday": hol,
        "promised_hours": plan, "diesel_price": np.round(rng.normal(7.45, .18, n), 2), "plate_tail": rng.integers(0, 10, n),
        "is_late": y})
    df.loc[rng.choice(n, 600, replace=False), "driver_past_trips"] = np.nan
    df.loc[rng.choice(n, 260, replace=False), "mountain_share"] = np.nan
    k = rng.choice(n, 40, replace=False); df.loc[k, "distance_km"] = df.loc[k, "distance_km"] * 10
    k = rng.choice(np.where(~istest)[0], 60, replace=False); df.loc[k, "is_late"] = 1 - df.loc[k, "is_late"]
    rate = df.loc[~istest, "is_late"].mean()
    P = np.c_[1 - p, p]
    pt = np.round(P[te], 6)
    save_csv("freight_late", df); save_draws("freight_late", te, np.where(draws, "1", "0").astype("<U1"))
    save_oracle("freight_late", pd.DataFrame({"row_id": te, "p_late": pt[:, 1]}))
    real = logloss(y[te], pt)
    em = summarize("freight_late", real, [logloss(draws[:, j].astype(int), pt) for j in range(ND)])
    print("   迟到率", round(rate, 3))
    return dict(name="freight_late", file="data/freight_late.csv",
                problem="我们调度货车，每趟车发车前想知道它有多大可能不能按答应客户的时间送到，好提前跟客户打招呼或者换车。",
                target="is_late", time=None, keys=["trip_id"], kind="class", lead=0, span=1, late=[], **BASE,
                loss="log loss: mean of -[y ln p + (1-y) ln(1-p)], natural log",
                eval=dict(split="random 24% of rows; row_ids are 0-based data-row positions in the CSV", n_rows=nt, row_ids=te.tolist()),
                naive_rule="每趟都报历史平均迟到率", naive_loss=logloss(y[te], np.tile([1 - rate, rate], (nt, 1))), oracle_loss=real,
                oracle_file="data/answers/freight_late_oracle.csv", rows=n), em


# ================================================================ 5 苹果分级（多类）
def apple_grade():
    rng = np.random.default_rng(50501)
    n, nt = 25000, 5000
    CL = ["特级", "一级", "二级", "加工果"]
    var = rng.choice(4, n, p=[.45, .22, .18, .15]); vn = np.array(["富士", "嘎啦", "花牛", "王林"])
    org = rng.choice(5, n); on = np.array(["烟台", "洛川", "静宁", "阿克苏", "灵宝"])
    q = rng.normal(0, 1, n)
    wt = np.round(np.clip(np.array([252, 192, 236, 244.])[var] + 14 * q + rng.normal(0, 36, n), 70, 460))
    dia = np.round(12.95 * np.cbrt(wt) + rng.normal(0, 1.8, n), 1)
    col = np.round(np.clip(np.array([76, 72, 88, 12.])[var] + 6 * (org == 3) + 5 * (org == 1) + 6 * q + rng.normal(0, 14, n), 0, 100))
    brix = np.round(np.clip(13.3 + np.array([.5, -.5, -.1, .4])[var] + .9 * (org == 3) + .45 * q + rng.normal(0, 1.05, n), 7, 19), 1)
    rust = np.round(np.clip(rng.gamma(1.0, 1.7, n) * np.array([1.2, .7, .8, 1.3])[var], 0, 40), 1)
    bru = np.minimum(rng.poisson(.42, n), 6)
    dayz = np.round(rng.gamma(1.6, 11, n)).astype(int)
    firm = np.round(np.clip(8.3 + np.array([.3, -.7, -.2, 0])[var] - .035 * dayz + rng.normal(0, .55, n), 2.5, 11), 1)
    line = rng.integers(0, 5, n); lb = np.array([0, .14, -.22, 0, .05])[line]
    t2 = np.array([170, 125, 160, 165.])[var]; stp = np.array([32, 25, 30, 31.])[var]
    mw = (wt - t2) / stp
    mw = np.where(wt > t2 + 5.4 * stp, 3.0 - (wt - t2 - 5.4 * stp) / stp * 1.1, np.minimum(mw, 3.0))   # 过大反而降级
    mc = np.where(var == 3, 3.0, np.minimum((col - np.array([38, 34, 55, 0])[var]) / 16, 3.0))          # 王林不看着色
    mb = np.minimum((brix - 10.0) / 1.15, 3.0)
    mr = np.minimum((7.5 - rust) / 2.3, 3.0)
    mx = 2.85 - .95 * bru
    M = np.stack([mw, mc, mb, mr, mx], 1)
    tau = .12
    s = -tau * np.log(np.exp(-M / tau).sum(1))
    s = s - np.where((firm < 6.6), .75, 0) + lb
    ge = 1 / (1 + np.exp(-(s[:, None] - np.array([1.75, .95, .05])[None]) / .17))   # ≥特级 ≥一级 ≥二级
    P = np.c_[ge[:, 0], ge[:, 1] - ge[:, 0], ge[:, 2] - ge[:, 1], 1 - ge[:, 2]]
    P = .965 * P + .035 * np.array([.2, .35, .3, .15])[None]
    P = P / P.sum(1, keepdims=True)
    cum = P.cumsum(1)
    y = np.minimum((rng.random(n)[:, None] > cum).sum(1), 3)
    te = np.sort(rng.choice(n, nt, replace=False)); istest = np.zeros(n, bool); istest[te] = True
    U = np.random.default_rng(50502).random((nt, ND))
    D = np.minimum((U[:, :, None] > cum[te][:, None, :]).sum(2), 3)
    df = pd.DataFrame({
        "果号": [f"G{v}" for v in rng.choice(np.arange(1000000, 9999999), n, replace=False)],
        "品种": vn[var], "产地": on[org], "分选线": [f"{i+1}线" for i in line], "单果重_克": wt, "果径_毫米": dia,
        "着色面积_百分比": col, "糖度": brix, "硬度_公斤": firm, "果锈面积_百分比": rust, "碰压伤处数": bru,
        "采后天数": dayz, "果筐颜色": rng.choice(["蓝", "绿", "黄"], n), "车间湿度": np.round(rng.normal(61, 5, n)),
        "等级": np.array(CL)[y]})
    df.loc[rng.choice(n, 420, replace=False), "糖度"] = np.nan
    df.loc[rng.choice(n, 180, replace=False), "硬度_公斤"] = np.nan
    k = rng.choice(n, 40, replace=False); df.loc[k, "单果重_克"] = np.round(df.loc[k, "单果重_克"] / 1000, 3)
    k = rng.choice(np.where(~istest)[0], 50, replace=False); df.loc[k, "等级"] = rng.choice(CL, 50)
    fr = df.loc[~istest, "等级"].value_counts(normalize=True).reindex(CL).values
    pt = np.round(P[te], 6)
    save_csv("apple_grade", df); save_draws("apple_grade", te, np.array(CL)[D])
    o = pd.DataFrame(pt, columns=[f"p_{c}" for c in CL]); o.insert(0, "row_id", te); save_oracle("apple_grade", o)
    real = logloss(y[te], pt)
    em = summarize("apple_grade", real, [logloss(D[:, j], pt) for j in range(ND)])
    print("   占比", dict(zip(CL, fr.round(3))))
    return dict(name="apple_grade", file="data/apple_grade.csv",
                problem="苹果过分选机量完尺寸、颜色、糖度这些数以后，我想马上知道这个果子该算四个等级里的哪一级，好自动分到对应的箱子。",
                target="等级", time=None, keys=["果号"], kind="class", classes=CL, lead=0, span=1, late=[], **BASE,
                loss="log loss: mean of -ln(probability given to the true class), natural log, probabilities clipped at 1e-6",
                eval=dict(split="random 20% of rows; row_ids are 0-based data-row positions in the CSV", n_rows=nt, row_ids=te.tolist()),
                naive_rule="每个果子都报四个等级的历史占比", naive_loss=logloss(y[te], np.tile(fr, (nt, 1))), oracle_loss=real,
                oracle_file="data/answers/apple_grade_oracle.csv", rows=n), em


# ================================================================ 6 道路坑洞（排序）
def road_potholes():
    rng = np.random.default_rng(50601)
    W, S, wt, cap = 260, 90, 52, 15
    wk = pd.date_range("2020-09-07", periods=W, freq="7D"); t0 = W - wt
    doy = wk.day_of_year.values
    typ = rng.choice(3, S, p=[.55, .2, .25]); tn = np.array(["普通沥青", "水泥", "改性沥青"]); tf = np.array([1.0, .75, .6])[typ]
    truck0 = np.exp(rng.normal(6.9, .5, S)); lanes = rng.choice([2, 4, 6], S, p=[.4, .4, .2])
    drain = rng.choice(3, S, p=[.3, .45, .25]); dn = np.array(["好", "一般", "差"]); df_ = np.array([.55, 1.0, 1.7])[drain]
    speed = rng.choice([40, 50, 60, 80], S); area = rng.choice(["东片", "西片", "南片", "北片"], S)
    trees = rng.integers(0, 120, S)
    age = rng.uniform(.5, 13, S)
    # 天气（都是派工前已经发生的）
    tm = 12 - 15 * np.cos(2 * np.pi * (doy - 18) / 365.25) + rng.normal(0, 2.2, W)
    ft = np.clip(np.round(13 * np.exp(-((tm - 0.0) / 4.0) ** 2) + rng.normal(0, 1.2, W)), 0, 14); ft[tm > 9] = 0
    rainm = 4 + 38 * np.clip(-np.cos(2 * np.pi * (doy - 18) / 365.25), 0, 1) ** 1.4
    rain = np.round(rng.gamma(1.0, 1.0, W) * rainm, 1)
    divert = 118                                            # 某周起新货运通道开通，部分路段重车转移
    dfac = np.ones(S); ix = rng.choice(S, 26, replace=False); dfac[ix[:13]] = .5; dfac[ix[13:]] = 1.75
    detour = (rng.random((W, S)) < .10).astype(int)         # 本周有工地车辆绕行，周一前就通知
    sealed = np.full(S, 99); SL = np.zeros((W, S), int)
    A = np.zeros((W, S)); TR = np.zeros((W, S)); CR = np.zeros((W, S)); LAM = np.zeros((W, S)); Y = np.zeros((W, S), int); RP = np.zeros((W, S), int)
    R = 5.0; crack = np.clip(1.2 * age + rng.normal(0, 1.5, S), .3, None); last = rng.integers(20, 400, S)
    yprev = rng.poisson(1.0, S)
    for w in range(W):
        redo = rng.random(S) < .0045 * (age > 8) + .0004
        age = np.where(redo, .05, age + 7 / 365); last = np.where(redo, 0, last + 1)
        crack = np.where(redo, .2, crack)
        if w % 13 == 0:
            crack = np.where(age < .3, .3, np.clip(.35 * crack + .65 * (.12 * age ** 1.9 + .8) * (truck0 * dfac ** (w >= divert) / 1000) ** .25 + rng.normal(0, .8, S), .2, 35))
        tr = truck0 * dfac ** (w >= divert) * (1 + .03 * w / 52)
        tr_show = np.round(tr * np.exp(rng.normal(0, .04, S)) / 10) * 10
        yp = np.where(redo, 0, yprev)
        newseal = (rng.random(S) < .022) & (crack > 2)
        sealed = np.where(redo, 99, np.where(newseal, 0, np.minimum(sealed + 1, 99))); SL[w] = sealed
        guard = np.where(sealed <= 12, .30, 1.0)            # 灌缝后约一个季度水不容易渗进去
        lam = .36 * tf * np.clip(age / 6, .06, None) ** .85 * (tr_show / 1000) ** 1.05 \
            * (1 + 2.1 * detour[w]) * (1 + guard * (.17 * ft[w] * df_ + rain[w] / 28 * np.minimum(crack, 14) / 7 * df_)) + .15 * yp
        lam = np.where(lam > 0, lam, .01) + .04
        A[w], TR[w], CR[w], LAM[w], RP[w] = age, tr_show, crack, lam, last
        Y[w] = rng.poisson(lam * rng.gamma(R, 1 / R, S)); yprev = Y[w]
    r2 = np.random.default_rng(50602)
    Lt = LAM[t0:].reshape(-1)
    draws = r2.poisson(Lt[:, None] * r2.gamma(R, 1 / R, (len(Lt), ND)))
    sid = np.array([f"L{v}" for v in np.sort(rng.choice(np.arange(100, 999), S, replace=False))])
    dates = np.repeat(wk.strftime("%Y-%m-%d").values, S)
    df = pd.DataFrame({
        "周一日期": dates, "路段编号": np.tile(sid, W), "片区": np.tile(area, W), "路面类型": np.tile(tn[typ], W),
        "车道数": np.tile(lanes, W), "限速": np.tile(speed, W), "排水状况": np.tile(dn[drain], W), "行道树数量": np.tile(trees, W),
        "距上次铺面年数": np.round(A, 2).reshape(-1), "日均重车辆次": TR.reshape(-1).astype(int), "裂缝率_最近检测": np.round(CR, 1).reshape(-1),
        "本周有绕行": detour.reshape(-1), "距上次灌缝周数": SL.reshape(-1), "前两周冻融次数": np.repeat(ft, S).astype(int), "上周降雨毫米": np.repeat(rain, S),
        "本周市民投诉件数": rng.poisson(.45 * Y + .3).reshape(-1), "本周巡查公里": np.round(rng.gamma(6, 3, W * S), 1),
        "新增坑洞处数": Y.reshape(-1)})
    dev = t0 * S
    df.loc[rng.choice(len(df), 260, replace=False), "裂缝率_最近检测"] = np.nan
    k = rng.choice(len(df), 40, replace=False); df.loc[k, "日均重车辆次"] = df.loc[k, "日均重车辆次"] * 10
    k = rng.choice(dev, 18, replace=False); df.loc[k, "新增坑洞处数"] = df.loc[k, "新增坑洞处数"] * 10 + 10
    df = df.reset_index(drop=True)
    rid = np.arange(dev, len(df)); g = df["周一日期"].values[rid]; yt = Y[t0:].reshape(-1)
    save_csv("road_potholes", df); save_draws("road_potholes", rid, draws.astype(np.int32))
    sc = np.round(Lt, 5)
    save_oracle("road_potholes", pd.DataFrame({"row_id": rid, "周一日期": g, "路段编号": df["路段编号"].values[rid], "score": sc}))
    real = rank_loss(yt, sc, g, cap)
    em = summarize("road_potholes", real, [rank_loss(draws[:, j], sc, g, cap) for j in range(ND)])
    print("   每周总数最小", Y.sum(1).min(), "中位", np.median(Y.sum(1)), "上周排名法", round(rank_loss(yt, Y[t0 - 1:W - 1].reshape(-1).astype(float), g, cap), 4))
    return dict(name="road_potholes", file="data/road_potholes.csv",
                problem="我们管九十个路段，每周一只能派出十五个补路小组，每组守一个路段，请告诉我这周先守哪十五个，能赶上的新坑洞才最多。",
                target="新增坑洞处数", time="周一日期", keys=["路段编号"], kind="rank", lead=1, span=1,
                late=["本周市民投诉件数", "本周巡查公里"], **{**BASE, "capacity": cap, "pool": S}, group="周一日期",
                loss="1 - potholes captured share: per batch, potholes of the chosen 15 / potholes of all 90; averaged over batches, subtracted from 1",
                eval=dict(split="last 20% of batches", test_start=ds(wk[t0]), test_end=ds(wk[-1]), batches=wt, n_rows=len(rid),
                          practice_start=ds(wk[t0 - 52]), practice_end=ds(wk[t0 - 1]),
                          note="each week is decided on Monday morning with data up to the week before"),
                naive_rule="随便挑十五个路段（期望值）", naive_loss=1 - cap / S, oracle_loss=real,
                oracle_file="data/answers/road_potholes_oracle.csv", oracle_loss_expected=rank_loss(Lt, sc, g, cap),
                expected_note="*_expected: same formula with each segment's true expected count instead of the realised count (less noisy)",
                rows=len(df)), em


# ================================================================ 7 药店感冒药（备货，有卖断货）
def pharmacy_cold():
    rng = np.random.default_rng(50701)
    W, wt, S, C = 260, 52, 20, 4
    wk = pd.date_range("2021-01-04", periods=W, freq="7D"); t0 = W - wt
    mid = wk + pd.Timedelta(days=3); doy = mid.day_of_year.values
    cat = np.array(["感冒药", "退烧药", "止咳药", "儿童感冒药"])
    kind = rng.choice(4, S, p=[.4, .2, .25, .15]); kn = np.array(["居民区", "写字楼", "学校旁", "医院旁"])
    size = np.exp(rng.normal(3.15, .42, S)); ins = (rng.random(S) < .55).astype(int)
    mixk = np.array([[1, 1, 1, 1], [1.15, .9, .95, .35], [.95, .95, .9, 1.7], [.9, 1.45, 1.25, 1.1]])
    cb = np.array([1.35, .95, 1.0, .75])
    ny = {2021: "2021-02-12", 2022: "2022-02-01", 2023: "2023-01-22", 2024: "2024-02-10", 2025: "2025-01-29"}
    spring = np.zeros(W, int)
    for v in ny.values():
        spring[int((pd.Timestamp(v) - wk[0]).days // 7)] = 1
    vac = np.array([(d.month in (7, 8)) or (d.month == 1 and d.day > 18) or (d.month == 2 and d.day < 20) for d in mid])
    # 流感指数：季节 + 会持续的偏离；这周的数要到周末才公布
    seas = np.log(2.6) + .62 * np.cos(2 * np.pi * (doy - 8) / 365.25) + .22 * np.cos(4 * np.pi * (doy - 20) / 365.25)
    RH, SX = .88, .09
    x = np.zeros(W)
    for i in range(1, W):
        x[i] = RH * x[i - 1] + rng.normal(0, SX)
    F = np.exp(seas + x)
    drop = np.round(np.clip(rng.gamma(1.6, 2.4, W) * (1 + .5 * np.cos(2 * np.pi * (doy - 340) / 365.25)), 0, 18), 1)
    promo = np.zeros((W, S, C), int)
    for s in range(S):
        for w in range(int(rng.integers(0, 9)), W, 9):
            for c in rng.choice(C, 2, replace=False):
                promo[min(W - 1, w + int(rng.integers(0, 4))), s, c] = 1
    pprev = np.concatenate([np.zeros((1, S, C), int), promo[:-1]])
    pol = int((pd.Timestamp("2023-06-05") - wk[0]).days // 7)          # 医保改报销
    rival = int((pd.Timestamp("2022-10-03") - wk[0]).days // 7); rs = rng.choice(S, 4, replace=False)
    dist = np.round(rng.uniform(.4, 3.0, S), 1); rivald = np.tile(dist, (W, 1)); rivald[rival:, rs] = .1
    price = np.round(np.array([19.8, 16.5, 23.9, 28.0])[None, None] * (1 - .2 * promo), 1)
    base = size[None, :, None] * cb[None, None] * mixk[kind][None]
    base = base * (1 + .04 * np.arange(W) / 52)[:, None, None]
    base = base * np.where(promo == 1, np.array([1.45, 1.15, 1.35, 1.3])[None, None], 1) * np.where((pprev == 1) & (promo == 0), .82, 1)
    base = base * (1 + .035 * np.maximum(drop - 6, 0))[:, None, None]
    base = base * np.where(spring == 1, .58, 1)[:, None, None]
    base = base * np.where((np.arange(W) >= pol)[:, None, None] & (ins == 1)[None, :, None] & np.isin(np.arange(C), [0, 1])[None, None], 1.28, 1)
    base = base * np.where(rivald < .3, .72, 1)[:, :, None]
    el = np.array([.55, .95, .45, .85])
    EL = np.tile(el[None, None], (W, S, 1))
    EL[:, :, 3] = np.where(vac[:, None], .35, np.where(kind[None] == 2, 1.1, .8))
    R = 14.0

    def sim(r, ws, m):
        f = np.exp(seas[ws] + RH * x[ws - 1] + r.normal(0, SX, (m, len(ws))))
        lam = base[ws][None] * (f[:, :, None, None] / 2.6) ** EL[ws][None]
        return r.poisson(lam * r.gamma(R, 1 / R, lam.shape))

    lam = base * (F[:, None, None] / 2.6) ** EL
    D = rng.poisson(lam * rng.gamma(R, 1 / R, lam.shape))
    sales = np.zeros_like(D); so = np.zeros_like(D)
    for w in range(W):
        h = sales[max(0, w - 3):w].mean(0) if w > 0 else base[0]
        stock = np.maximum(3, np.round((h * rng.uniform(1.05, 1.75, h.shape) + 2)))
        stock = np.where(so[w - 1] == 1, np.round(stock * 1.25), stock) if w > 0 else stock
        sales[w] = np.minimum(D[w], stock); so[w] = (D[w] >= stock).astype(int)
    CU, CO = 3, 1
    te = np.arange(t0, W)
    draws = sim(np.random.default_rng(50702), te, ND).reshape(ND, -1).T
    orc = np.quantile(sim(np.random.default_rng(50703), te, NO).reshape(NO, -1), CU / (CU + CO), axis=0, method="inverted_cdf")
    truth = D[te].reshape(-1); naive = sales[te - 1].reshape(-1)
    n = W * S * C; bw = lambda a: np.repeat(a, S * C); bs = lambda a: np.tile(np.repeat(a, C), W)
    names = np.array([f"{v}店" for v in ["人民路", "建设街", "和平里", "东湖", "文昌", "新城", "北苑", "学府", "滨江", "长虹", "幸福", "中山", "光明", "解放路", "南门", "西站", "花园", "银杏", "百合", "松林"]])
    hol = np.where(spring == 1, "春节", np.where((mid.month == 10) & (mid.day <= 7), "国庆", "无"))
    df = pd.DataFrame({
        "周一日期": bw(wk.strftime("%Y-%m-%d").values), "门店": bs(names), "品类": np.tile(cat, W * S), "商圈": bs(kn[kind]), "医保定点": bs(ins),
        "最近竞争药店_公里": np.repeat(rivald.reshape(-1), C), "节日": bw(hol), "是否促销": promo.reshape(-1), "售价": price.reshape(-1),
        "预报降温幅度": bw(drop), "店长星座": bs(rng.choice(["白羊", "金牛", "双子", "天秤", "射手"], S)),
        "流感指数": bw(np.round(F, 2)), "进店人数": np.repeat(np.round(D.sum(2) * 3.1 * np.exp(rng.normal(0, .18, (W, S))) + 160).reshape(-1), C).astype(int),
        "是否售罄": so.reshape(-1), "实际销量": sales.reshape(-1)})
    dev = (t0 - 2) * S * C
    td = D.reshape(-1).copy()
    k = rng.choice(dev, 24, replace=False); df.loc[k, "实际销量"] = df.loc[k, "实际销量"] * 10
    df.loc[rng.choice(len(df), 160, replace=False), "售价"] = np.nan
    keep = np.ones(n, bool); keep[rng.choice(dev, 70, replace=False)] = False
    df = df[keep].reset_index(drop=True); td = td[keep]
    rid = np.arange(len(df) - len(te) * S * C, len(df))
    save_csv("pharmacy_cold", df); save_draws("pharmacy_cold", rid, draws.astype(np.int32))
    pd.DataFrame({"row_id": np.arange(len(df)), "周一日期": df["周一日期"], "门店": df["门店"], "品类": df["品类"], "真实需求": td}).to_csv(
        os.path.join(ANS, "pharmacy_cold_true_demand.csv"), index=False)
    save_oracle("pharmacy_cold", pd.DataFrame({"row_id": rid, "周一日期": df["周一日期"].values[rid], "门店": df["门店"].values[rid], "品类": df["品类"].values[rid], "prediction": orc}))
    real = cost(truth, orc, CU, CO)
    em = summarize("pharmacy_cold", real, [cost(draws[:, j], orc, CU, CO) for j in range(ND)])
    print("   售罄占比", so.mean().round(3), "测试期", so[t0:].mean().round(3), "平均需求", D.mean().round(1))
    return dict(name="pharmacy_cold", file="data/pharmacy_cold.csv",
                problem="我有二十家药店，每周日晚上要定好下一周每家店每类感冒用药备多少盒，备少了丢生意，一盒顶得上多备三盒的损失，请告诉我该备多少。",
                target="实际销量", time="周一日期", keys=["门店", "品类"], kind="stock", lead=1, span=1,
                late=["是否售罄", "进店人数", "流感指数"], **{**BASE, "under_cost": CU, "over_cost": CO, "sold_out": "是否售罄"},
                true_target_file="data/answers/pharmacy_cold_true_demand.csv",
                loss="cost: mean over rows of 3*max(d-q,0) + 1*max(q-d,0), d = TRUE uncapped demand from the answers file",
                eval=dict(split="last 20% of weeks", test_start=ds(wk[t0]), test_end=ds(wk[-1]), n_rows=len(rid),
                          practice_start=ds(wk[t0 - 52]), practice_end=ds(wk[t0 - 1]),
                          note="each week is decided on Sunday night with data up to the week before"),
                naive_rule="同店同品类上周的实际销量", naive_loss=cost(truth, naive, CU, CO), oracle_loss=real,
                oracle_file="data/answers/pharmacy_cold_oracle.csv", rows=len(df)), em


# ================================================================ 8 血小板（备货，无卖断货）
def platelets():
    rng = np.random.default_rng(50801)
    nd, nt, Hn, blk = 1000, 203, 6, 7
    warm = 12
    days = pd.date_range("2023-03-01", periods=nd); t0 = nd - nt
    ad = pd.date_range(days[0] - pd.Timedelta(days=warm), periods=nd + warm); awd = ad.day_of_week.values
    wd = days.day_of_week.values; doy = days.day_of_year.values
    hd = set()
    for a, b in [("2023-04-29", 5), ("2023-06-22", 3), ("2023-09-29", 8), ("2023-12-30", 3), ("2024-02-10", 8), ("2024-04-04", 3), ("2024-05-01", 5), ("2024-06-08", 3),
                 ("2024-09-15", 3), ("2024-10-01", 7), ("2025-01-01", 1), ("2025-01-28", 8), ("2025-04-04", 3), ("2025-05-01", 5), ("2025-05-31", 3), ("2025-10-01", 8)]:
        hd |= set(pd.date_range(a, periods=b))
    ahol = np.array([d in hd for d in ad]).astype(int); hol = ahol[warm:]
    hn = np.array(["市一院", "市二院", "肿瘤医院", "中心医院", "儿童医院", "开发区医院"])
    chb = np.array([11, 7, 20, 13, 8, 4.]); sgb = np.array([46, 30, 22, 52, 14, 18.]); trb = np.array([9, 5, .5, 11, 3, 6.])
    wdc = np.array([1.55, 1.35, 1.2, 1.05, .95, .5, .3]); wds = np.array([1.2, 1.25, 1.25, 1.2, 1.05, .35, .2])
    grow = 1 + np.array([.05, .02, .08, .04, 0, .22])[None] * (np.arange(nd + warm) / 365)[:, None]
    wave = np.zeros((nd + warm, Hn))
    for i in range(1, nd + warm):
        wave[i] = .94 * wave[i - 1] + rng.normal(0, .15, Hn)
    chemo = rng.poisson(np.exp(wave) * chb[None] * wdc[awd][:, None] * np.where(ahol, .35, 1)[:, None] * grow)
    surg = rng.poisson(sgb[None] * wds[wd][:, None] * np.where(hol, .3, 1)[:, None] * grow[warm:])
    bmt = np.zeros((nd, Hn), int); bmt[:, [0, 2]] = 1
    bmt[int((pd.Timestamp("2024-01-15") - days[0]).days):, 3] = 1         # 中心医院新开移植仓
    lagm = np.stack([chemo[warm - j: warm - j + nd] for j in (7, 8, 9, 10)]).mean(0)   # 化疗后 7~10 天血小板最低
    guide = np.where(days >= pd.Timestamp("2023-12-01"), .84, 1.0)        # 输注标准收紧
    bt = np.array(["A", "B", "O", "AB"]); sh = np.array([.28, .28, .34, .10])
    rainf = np.round(np.where(rng.random(nd) < .22 + .16 * np.clip(-np.cos(2 * np.pi * (doy - 15) / 365), 0, 1), rng.gamma(1.0, 13, nd), 0), 1)
    summ = np.clip(-np.cos(2 * np.pi * (doy - 15) / 365), 0, 1)
    proph = .82 * lagm * (1 + .75 * bmt) * guide[:, None]
    proph = proph[:, :, None] * sh[None, None]
    surgm = (.075 * surg)[:, :, None] * sh[None, None]
    tau = trb[None] * (1 + .35 * (wd >= 5) + .5 * hol + .55 * (rainf >= 10) + .25 * summ)[:, None]
    RG = 9.0; PU = .13

    def sim(r, ix, m):
        shp = (m, len(ix), Hn, 4)
        a = r.poisson(np.broadcast_to(proph[ix][None], shp) * r.gamma(RG, 1 / RG, shp))
        b = r.poisson(np.broadcast_to(surgm[ix][None], shp))
        lam = np.broadcast_to((tau[ix] * PU)[None, :, :, None] * sh[None, None, None], shp)
        ks = [r.poisson(lam / 4) for _ in range(4)]
        return a + b + sum((i + 1) * ks[i] for i in range(4)), sum(ks)

    d, users = sim(rng, np.arange(nd), 1); d = d[0]; users = users[0].sum(2)
    trauma = users + rng.poisson(tau * (1 - PU))
    CU, CO = 5, 1
    te = np.arange(t0, nd)
    draws = sim(np.random.default_rng(50802), te, ND)[0].reshape(ND, -1).T
    orc = np.quantile(sim(np.random.default_rng(50803), te, NO)[0].reshape(NO, -1), CU / (CU + CO), axis=0, method="inverted_cdf")
    truth = d[te].reshape(-1); naive = d[te - 7].reshape(-1)
    bd = lambda a: np.repeat(a, Hn * 4); bh = lambda a: np.repeat(a.reshape(-1), 4)
    df = pd.DataFrame({
        "日期": bd(days.strftime("%Y-%m-%d").values), "医院": np.tile(np.repeat(hn, 4), nd), "血型": np.tile(bt, nd * Hn),
        "是否节假日": bd(hol), "计划手术台数": bh(surg), "计划新开化疗人数": bh(chemo[warm:]), "有移植仓": bh(bmt), "预报降雨毫米": bd(rainf),
        "送血司机编号": rng.integers(1, 8, nd * Hn * 4),
        "创伤急诊人数": bh(trauma), "过期报废袋数": rng.poisson(.5, nd * Hn * 4),
        "血小板用量": d.reshape(-1)})
    dev = (t0 - 14) * Hn * 4
    k = rng.choice(dev, 30, replace=False); df.loc[k, "血小板用量"] = df.loc[k, "血小板用量"] * 10 + rng.integers(0, 10, 30)
    df.loc[rng.choice(len(df), 170, replace=False), "计划手术台数"] = np.nan
    df = df.drop(index=rng.choice(dev, 55, replace=False)).reset_index(drop=True)
    rid = np.arange(len(df) - nt * Hn * 4, len(df))
    save_csv("platelets", df); save_draws("platelets", rid, draws.astype(np.int32))
    save_oracle("platelets", pd.DataFrame({"row_id": rid, "日期": df["日期"].values[rid], "医院": df["医院"].values[rid], "血型": df["血型"].values[rid], "prediction": orc}))
    real = cost(truth, orc, CU, CO)
    em = summarize("platelets", real, [cost(draws[:, j], orc, CU, CO) for j in range(ND)])
    print("   平均用量", d.mean().round(2), "最大", d.max())
    return dict(name="platelets", file="data/platelets.csv",
                problem="我们血站每周要一次定好接下来七天每天给每家医院每种血型备多少份血小板，血小板放不住，多备一份要报废，少备一份临时调血的代价是报废的五倍，请告诉我该备多少。",
                target="血小板用量", time="日期", keys=["医院", "血型"], kind="stock", lead=1, span=7,
                late=["创伤急诊人数", "过期报废袋数"], **{**BASE, "under_cost": CU, "over_cost": CO},
                loss="cost: mean over rows of 5*max(d-q,0) + 1*max(q-d,0), d = actual demand (the target column; demand is always fully recorded)",
                eval=dict(split="last 20% of dates, consecutive non-overlapping 7-day blocks",
                          test_start=ds(days[t0]), test_end=ds(days[-1]), blocks=nt // 7, n_rows=len(rid),
                          practice_start=ds(days[t0 - 364]), practice_end=ds(days[nd - 364]),
                          note="each block is decided with data up to the day before the block starts; planned surgery and chemo columns are the plan for that day"),
                naive_rule="同医院同血型上周同一天的用量", naive_loss=cost(truth, naive, CU, CO), oracle_loss=real,
                oracle_file="data/answers/platelets_oracle.csv", rows=len(df)), em


TASKS = [solar_farm, dairy_milk, tool_life, freight_late, apple_grade, road_potholes, pharmacy_cold, platelets]


# ================================================================ 从磁盘读回来自查
def verify():
    tasks = json.load(open(os.path.join(DATA, "tasks.json"), encoding="utf-8"))
    bad = []

    def ck(c, msg):
        if not c:
            bad.append(msg)

    lag = dict(solar_farm=pd.Timedelta(days=1), dairy_milk=pd.Timedelta(days=7), pharmacy_cold=pd.Timedelta(days=7), platelets=pd.Timedelta(days=7))
    for t in tasks:
        n = t["name"]; e = t["eval"]
        df = pd.read_csv(os.path.join(ROOT, t["file"]))
        z = np.load(os.path.join(ANS, f"{n}_draws.npz"), allow_pickle=False); rid, D = z["row_id"], z["draws"]
        o = pd.read_csv(os.path.join(ROOT, t["oracle_file"]))
        ck(len(df) == t["rows"] and 2500 <= len(df) <= 25000, n + " 行数")
        ck(set(t["late"] + t["keys"] + [t["target"]]) <= set(df.columns), n + " 列名")
        ck(D.shape == (e["n_rows"], ND) and len(rid) == e["n_rows"] >= 1000, n + " draws 形状")
        ck((o["row_id"].values == rid).all(), n + " oracle 行号")
        ck(df[t["target"]].notna().all() and not df.duplicated(([t["time"]] if t["time"] else []) + t["keys"]).any(), n + " 目标缺失或键重复")
        if t["time"]:
            tm = pd.to_datetime(df[t["time"]]); te = np.where(tm >= pd.Timestamp(e["test_start"]))[0]
            ck((te == rid).all() and tm.is_monotonic_increasing, n + " 测试行")
            ck(tm.max() == pd.Timestamp(e["test_end"]) and t["lead"] == 1, n + " test_end")
            ps, pe = pd.Timestamp(e["practice_start"]), pd.Timestamp(e["practice_end"])
            ck(ps < pe < pd.Timestamp(e["test_start"]) and (ps - tm.min()).days >= 365, n + " 练习段")
            pm = (tm >= ps) & (tm < pe); cold = lambda q: q.dt.month.isin([11, 12, 1, 2, 3]).mean()
            ck(abs(cold(tm[pm]) - cold(tm.iloc[rid])) < .2, n + " 季节占比")
            per = tm.iloc[rid].drop_duplicates()
            ck(len(per) % t["span"] == 0, n + " 整段"); share = len(per) / tm.nunique()
            ck(.17 < share < .23, n + " 测试占比")
            print(f"  {n}: 时间占比 {share:.3f} 冷季占比 练习 {cold(tm[pm]):.2f} 测试 {cold(tm.iloc[rid]):.2f} 练习行数 {int(pm.sum())}")
        else:
            ck(e["row_ids"] == rid.tolist() and t["lead"] == 0 and t["span"] == 1, n + " row_ids")
        y = df[t["target"]].values
        if n in lag:
            key = pd.DataFrame({"_t": pd.to_datetime(df[t["time"]]), "v": y}); k = df[t["keys"]].copy()
            a = pd.concat([key, k], axis=1); b = a.copy(); b["_t"] = b["_t"] + lag[n]
            nv = a.iloc[rid].merge(b, on=["_t"] + t["keys"], how="left")["v_y"].values
            ck(not np.isnan(nv).any(), n + " naive 查不到")
        if t["kind"] == "number":
            if n == "tool_life":
                dv = np.ones(len(df), bool); dv[rid] = False
                nv = df["工件材料"].iloc[rid].map(df[dv].groupby("工件材料")[t["target"]].median()).values
            f = lambda yy, p: mae(yy, p)
            q = o["prediction"].values; real = f(y[rid], q); dr = np.mean([f(D[:, j], q) for j in range(ND)]); nl = f(y[rid], nv)
        elif t["kind"] == "stock":
            truth = y[rid]
            if t["sold_out"]:
                td = pd.read_csv(os.path.join(ROOT, t["true_target_file"])); ck((td["row_id"].values == np.arange(len(df))).all(), n + " 真实需求行号")
                truth = td["真实需求"].values[rid]; so = df[t["sold_out"]].values[rid] == 1
                ck((truth[~so] == y[rid][~so]).all() and (truth[so] >= y[rid][so]).all(), n + " 售罄逻辑")
            cu, co = t["under_cost"], t["over_cost"]; q = o["prediction"].values
            real = cost(truth, q, cu, co); dr = np.mean([cost(D[:, j], q, cu, co) for j in range(ND)]); nl = cost(truth, nv, cu, co)
        elif t["kind"] == "rank":
            g = df[t["group"]].values[rid]; q = o["score"].values
            ck(len(pd.unique(g)) == e["batches"] >= 40 and (pd.Series(g).value_counts() == t["pool"]).all(), n + " 批次")
            real = rank_loss(y[rid], q, g, t["capacity"]); dr = np.mean([rank_loss(D[:, j], q, g, t["capacity"]) for j in range(ND)]); nl = 1 - t["capacity"] / t["pool"]
        else:
            cl = t.get("classes", ["0", "1"]); ix = {c: i for i, c in enumerate(cl)}
            P = np.c_[1 - o["p_late"], o["p_late"]] if "p_late" in o else o[[f"p_{c}" for c in cl]].values
            ck(D.dtype.kind == "U" and set(np.unique(D)) == set(cl), n + " draws 类别")
            ti = np.array([ix[str(v)] for v in y]); dv = np.ones(len(df), bool); dv[rid] = False
            fr = np.bincount(ti[dv], minlength=len(cl)) / dv.sum()
            real = logloss(ti[rid], P); dr = np.mean([logloss(np.vectorize(ix.get)(D[:, j]), P) for j in range(ND)]); nl = logloss(ti[rid], np.tile(fr, (len(rid), 1)))
        ck(abs(real - t["oracle_loss"]) < 2e-4 and abs(nl - t["naive_loss"]) < 2e-4, f"{n} 参考损失对不上 {real} {nl}")
        ck(abs(real - dr) / dr <= .03, f"{n} 实际与重抽相差 {abs(real-dr)/dr:.3%}")
        ck(real < .75 * nl, n + " oracle 不够好")
        print(f"  {n}: naive {nl:.5f} oracle {real:.5f} 重抽 {dr:.5f} 相差 {abs(real-dr)/dr:.2%}")
    print("自查：" + ("全部通过" if not bad else "有问题 " + "；".join(bad)))
    return not bad


def write_readme(res, exp):
    L = ["# 第五套盲测题：内部规律和打分（仅供赛后查阅，比赛结束前不要给参赛方看）", "",
         "由 `generate.py` 生成，固定随机种子，可重复。`answers/` 里每题有：", "",
         "- `<题名>_draws.npz`：`row_id`（测试行在 csv 里的行号，从 0 起）和 `draws`（行数 × 200）。保持真实规律和做决定时已知的条件不变，只重抽随机噪声。",
         "- `<题名>_oracle.csv`：知道规律、不知道噪声的人给出的最好答案。由另一批 2000 次重抽或公式算出，和存盘的 200 次互相独立。",
         "- `pharmacy_cold_true_demand.csv`：没有被卖断货截住的真实需求。", "",
         "共同约定：目标列的录入错误只放在开发期，测试期的目标是干净的；说明列的缺失和录入错误各期都有，比例很小，oracle 用的是没出错的原值，所以 oracle 比实际能达到的略好一点。",
         "时间题的 oracle 只用到每段开始前一刻为止的历史，事后列（late）在重抽里按预报误差重新抽。",
         "光伏题第一次生成时，实际噪声和重抽均值的差超过 3%，加大测试期后仍略超，于是换了该题的随机种子。换种子只看了这一项差距，没有看任何模型的成绩。", "",
         "| 题 | 类型 | 行数 | 测试行 | naive | oracle（实际） | oracle（重抽均值） |", "|---|---|---|---|---|---|---|"]
    for t in res:
        L.append(f"| {t['name']} | {t['kind']} | {t['rows']} | {t['eval']['n_rows']} | {t['naive_loss']} | {t['oracle_loss']} | {exp[t['name']]:.5f} |")
    L += ["", README_RULES]
    with open(os.path.join(DATA, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


README_RULES = """## 打分

- number：绝对误差的平均。
- class：对数损失，概率截在 1e-6 以上。freight_late 的 draws 写 "0"/"1"，对应 is_late。
- rank：每批选中的 15 个路段的坑洞数 ÷ 全部 90 个的坑洞数，对各批取平均，再用 1 减。naive 是随便挑的期望值；参考：按上周坑洞数排名约 0.62。
- stock：少备一份 × under_cost + 多备一份 × over_cost 的平均。pharmacy_cold 用真实需求，platelets 用目标列。
- 可以用 draws 逐列打分再取平均，得到运气更少的成绩。

## 各题规律

### solar_farm（光伏，倍数 + 封顶）
晴天辐照由日期、钟点和纬度 36.5° 决定；乘以 1 − 0.76 × 云量^1.9，云量 = 预报 + 误差（夏天午后误差更大）；预报能见度低于 2 公里再乘 0.58。组件温度 = 气温 + 0.030 × 辐照 − 0.9 × 风速，比 25 度每高 1 度少发 0.43%，低于 25 度则多发（最多按低 15 度算）。积灰每天加 0.32%（3 到 5 月翻倍，最多 22%），清洗当天或前一天降雨 ≥5 毫米后归到 0.8%。装机第 411 天从 3200 扩到 4200，逆变器上限从 2350 升到 3050，超过就封顶；有限电通知时上限减半。减去 3 到 6 度左右的站用电，所以夜里是很小的负数。噪声约 5.5%。没用的列：duty_crew、grid_voltage_kv。

### dairy_milk（奶牛场，加法 + 滞后 + 最近状态）
每头奶量 = 泌乳曲线（头胎牛峰值低、下降慢）+ 配方效果（甲 0、乙 0.9、丙 2.6，换方后约 8 天逐步到位）+ 每天挤 3 次多 3.4 + 牛舍固有差别 + 每年涨 0.75 − 周日（挤 2 次的舍）0.55 − 热应激。热应激看前 1 到 3 天的实测均温，超过 20.5 度每度少 0.42，有喷淋只受 40% 影响。另有每舍自己的慢变状态（日自相关 0.94，每日变动 0.25）和独立噪声 0.50。总量 = 头数 × 每头奶量。oracle 用卡尔曼滤波推当前状态，再往后推 7 天。没用的列：牛舍朝向、值班组长、乳脂率。

### tool_life（刀具寿命，幂律倍数 + 门槛）
寿命随切削速度 ÷（材料基准速度 × 涂层系数）按幂次下降，指数随涂层变（2.4 到 3.9）；铝配 TiAlN 基准反而低；钢和不锈钢速度过低会缩短。进给 −0.62 次方，切深 −0.28 次方；硬度高于该材料常值每度 −1.1%；冷却方式的作用随材料变，陶瓷刀遇冷却液 −0.35；每次刃磨 −0.13，第 3 次起再 −0.15；悬伸比超过 4 开始振动，切深越大越严重；机床 CNC-04、CNC-12 偏差（−0.28、−0.20），CNC-07 偏好（+0.12）。以上都在对数上相加，截在 2.5 到 240 分钟，噪声为对数正态 0.23。没用的列：班次、操作员工号。

### freight_late（货车迟到，按时间链条推算）
预计用时 = 路程 ÷ 车速（随车型、山路、危化品变）× 天气预警（和山路相乘）× 节前 × 新手 + 休息（单人驾驶每 4 小时停 0.4 小时，超过 11 小时加 5 小时）+ 每站装卸 + 半挂车工作日早晚高峰进城限行多等 1.6 小时（看推算的到达钟点），再乘承运商系数。实际用时带对数正态噪声 0.11（短途和恶劣天气更大），超过承诺时间 + 0.5 小时算迟到；另有约 5% 无规律迟到。没用的列：diesel_price、plate_tail。

### apple_grade（苹果分级，最差一项说了算）
重量、着色、糖度、果锈、碰伤各算一个余量，取最小的一个；重量过大反而降级，王林不看着色，各品种重量和着色标准不同；硬度低于 6.6 再降 0.75；2 线偏松、3 线偏严。余量过 1.75 / 0.95 / 0.05 三道线分四级，带逻辑噪声 0.17，另有 3.5% 随手分错。没用的列：果筐颜色、车间湿度、产地（只通过糖度和着色起作用）。

### road_potholes（道路坑洞，倍数 + 当周条件 + 惯性）
期望坑洞 = 路面类型 × 铺面年数^0.85 × 重车^1.05 × 绕行（× 3.1）×（1 + 冻融项 + 降雨 × 裂缝率项），冻融和降雨项都随排水状况放大，灌缝后 12 周内只剩 30%；再加上周坑洞数 × 0.15（刚重铺则不加）。计数带过度离散。第 119 周新货运通道开通，26 个路段重车量改变，列里看得到。事后列：市民投诉。没用的列：限速、车道数、行道树数量、片区、本周巡查公里。

### pharmacy_cold（药店，流感状态 + 倍数，有卖断货）
需求 = 门店规模 × 品类 × 商圈搭配 × 促销（下一周回落到 0.82）× 春节周 0.58 × 降温超过 6 度每度 +3.5% × 每年 +4% ×（流感指数 ÷ 2.6）的幂。幂次随品类变，儿童药上学时高、放假时低，学校旁最高。流感指数 = 季节 + 自相关 0.88 的偏离，当周数事后才有。2023-06 起医保店的感冒药和退烧药 × 1.28；2022-10 起 4 家店旁边开了竞争药店 × 0.72。负二项噪声。店长按近 3 周销量乘随机余量备货，约 18% 的行卖断货。没用的列：店长星座。

### platelets（血小板，几个来源相加 + 滞后）
用量 = 化疗预防用量 + 手术用量 + 创伤用量。化疗部分看 7 到 10 天前新开化疗人数的平均，有移植仓 × 1.75，2023-12 起标准收紧 × 0.84；手术部分和当天计划台数成正比；创伤部分随周末、节假日、降雨 ≥10 毫米、夏天增加，每人用 1 到 4 份。按血型占比 28/28/34/10 分。中心医院 2024-01-15 新开移植仓。没用的列：送血司机编号、过期报废袋数。
"""

if __name__ == "__main__":
    want = sys.argv[1:]
    res, exp = [], {}
    for fn in TASKS:
        if want and fn.__name__ not in want:
            continue
        t, em = fn()
        for k in ("naive_loss", "oracle_loss", "oracle_loss_expected"):
            if k in t:
                t[k] = round(float(t[k]), 5)
        res.append(t); exp[t["name"]] = em
        print(f"   {t['kind']} rows={t['rows']} test={t['eval']['n_rows']} naive={t['naive_loss']} oracle={t['oracle_loss']} 比={t['oracle_loss']/t['naive_loss']:.3f}")
    if not want:
        with open(os.path.join(DATA, "tasks.json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
        write_readme(res, exp)
        sys.exit(0 if verify() else 1)
