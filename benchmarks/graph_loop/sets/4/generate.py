# -*- coding: utf-8 -*-
"""第四套盲测题生成脚本。固定种子，可重复。赛前不要给参赛程序或其作者看。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ANS = DATA / "answers"
ANS.mkdir(parents=True, exist_ok=True)
SEED = 20261226
TASKS = []

HOLIDAYS = [  # (起, 止) 含首尾
    ("2023-09-29", "2023-10-06"), ("2023-12-30", "2024-01-01"), ("2024-02-10", "2024-02-17"),
    ("2024-04-04", "2024-04-06"), ("2024-05-01", "2024-05-05"), ("2024-06-08", "2024-06-10"),
    ("2024-09-15", "2024-09-17"), ("2024-10-01", "2024-10-07"), ("2025-01-01", "2025-01-01"),
    ("2025-01-28", "2025-02-04"), ("2025-04-04", "2025-04-06"), ("2025-05-01", "2025-05-05"),
    ("2025-05-31", "2025-06-02"), ("2025-10-01", "2025-10-08"), ("2026-01-01", "2026-01-03"),
    ("2026-02-15", "2026-02-23"),
    ("2023-01-21", "2023-01-27"), ("2023-04-05", "2023-04-05"), ("2023-04-29", "2023-05-03"),
    ("2023-06-22", "2023-06-24"),
]
HOL = set()
for a, b in HOLIDAYS:
    HOL |= set(pd.date_range(a, b))
LONG_STARTS = sorted(pd.Timestamp(a) for a, b in HOLIDAYS
                     if (pd.Timestamp(b) - pd.Timestamp(a)).days >= 4)


def is_hol(dates):
    return np.array([d in HOL for d in dates], dtype=int)


def ar1(rng, n, rho, sd, size=None):
    """平稳 AR(1)，sd 为平稳标准差。返回 (n, size)。"""
    m = 1 if size is None else size
    x = np.zeros((n, m))
    x[0] = rng.normal(0, sd, m)
    s = sd * np.sqrt(1 - rho ** 2)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + rng.normal(0, s, m)
    return x[:, 0] if size is None else x


def r5(x):
    return round(float(x), 5)


def task(**kw):
    base = dict(name=None, file=None, problem=None, target=None, time=None, keys=[], kind=None)
    if "classes" in kw:
        base["classes"] = kw["classes"]
    base.update(lead=0, span=1, late=[], under_cost=None, over_cost=None, capacity=None,
                pool=None, sold_out=None)
    base.update(kw)
    base["file"] = f"data/{kw['name']}.csv"
    TASKS.append(base)


def save(df, name):
    df.to_csv(DATA / f"{name}.csv", index=False, encoding="utf-8")


def save_oracle(name, row_ids, pred, col="oracle_prediction"):
    out = pd.DataFrame({"row_id": row_ids})
    if isinstance(pred, pd.DataFrame):
        out = pd.concat([out, pred.reset_index(drop=True)], axis=1)
    else:
        out[col] = np.round(pred, 5)
    out.to_csv(ANS / f"{name}_oracle.csv", index=False, encoding="utf-8")


def lag_naive(tab, target, time, keys, step, test_mask, block_start=None):
    """按 step 往回找最近一个有记录的值；block_start 给定时从块开始前一期起往回找（step=1 期）。"""
    look = {}
    for row in tab[keys + [time, target]].itertuples(index=False):
        look[tuple(row)[:-1]] = row[-1]
    te = tab[test_mask]
    out = np.zeros(len(te))
    for i, row in enumerate(te[keys + [time]].itertuples(index=False)):
        k, t = tuple(row)[:-1], row[-1]
        t = (t if block_start is None else block_start[t]) - step
        for _ in range(60):
            v = look.get(k + (t,), np.nan)
            if v == v:
                out[i] = v
                break
            t = t - step
        else:
            raise RuntimeError("naive 找不到历史值")
    return out


# ---------------------------------------------------------------- 1 供热
def heat_supply():
    rng = np.random.default_rng([SEED, 1])
    name = "heat_supply"
    dates = pd.date_range("2023-09-01", "2026-02-28")
    D, S = len(dates), 16
    n_test = int(round(D * 0.2 / 3)) * 3
    t0 = D - n_test
    doy = dates.day_of_year.values
    F = 11.5 - 14.5 * np.cos(2 * np.pi * (doy - 18) / 365.25) + ar1(rng, D, 0.78, 3.4)
    terr = 1.2
    T = F + rng.normal(0, terr, D)
    wind = np.clip(rng.gamma(4.0, 0.8, D), 0.3, None).round(1)
    on = ((dates.month >= 11) | (dates.month <= 3)).astype(int)
    rest = ((dates.day_of_week >= 5) | (is_hol(dates) == 1)).astype(int)
    sch = np.zeros(D, int)
    for a, b in [("2024-01-20", "2024-02-24"), ("2024-07-06", "2024-08-31"), ("2025-01-15", "2025-02-15"),
                 ("2025-07-05", "2025-08-31"), ("2026-01-24", "2026-02-28")]:
        sch[(dates >= a) & (dates <= b)] = 1
    types = np.array(["住宅"] * 8 + ["写字楼"] * 4 + ["学校"] * 2 + ["医院"] * 2)
    types = types[rng.permutation(S)]
    area0 = np.round(rng.uniform(5, 24, S), 1)
    area = np.tile(area0, (D, 1))
    area[dates >= "2024-10-15", 3] = np.round(area0[3] * 1.32, 1)
    area[dates >= "2025-10-20", 9] = np.round(area0[9] * 1.25, 1)
    retro = np.zeros((D, S), int)
    for s, d in [(1, "2024-06-20"), (6, "2024-08-10"), (11, "2024-09-05"), (13, "2025-07-15")]:
        retro[dates >= d, s] = 1
    k = 1.55 * np.exp(rng.normal(0, 0.13, S))
    hw = 2.4 * np.exp(rng.normal(0, 0.2, S)) * np.where(types == "医院", 2.2, 1) * np.where(types == "写字楼", 0.45, 1)
    capm = rng.uniform(24, 36, S)  # GJ/天/万平米 上限

    def mean_heat(teff, di):
        """teff: (..., len(di)) -> (..., len(di), S)"""
        dd = np.maximum(0, 16.5 - teff)[..., None]
        rw = 1 + 0.025 * np.maximum(0, wind[di] - 3.5)
        fsp = np.ones((len(di), S))
        r, h = rest[di][:, None], sch[di][:, None]
        fsp = np.where((types == "写字楼") & (r == 1), 0.68, fsp)
        fsp = np.where((types == "学校"), np.where(h == 1, 0.38, np.where(r == 1, 0.72, 1.0)), fsp)
        fsp = fsp * np.where(retro[di] == 1, 0.76, 1.0)
        fhw = np.where((types == "住宅") & (r == 1), 1.12, 1.0) * np.where((types == "学校") & (h == 1), 0.3, 1.0)
        space = k * dd * rw[:, None] * fsp * on[di][:, None]
        return area[di] * np.minimum(space + hw * fhw, capm)

    def teff_of(Tm):
        a = Tm.copy()
        return 0.5 * a[..., 2:] + 0.3 * a[..., 1:-1] + 0.2 * a[..., :-2]

    Tpad = np.concatenate([[T[0], T[0]], T])
    mu = mean_heat(teff_of(Tpad), np.arange(D))
    rho, su, se = 0.8, 0.055, 0.03
    U = ar1(rng, D, rho, su, S)
    y = np.round(mu * np.exp(U + rng.normal(0, se, (D, S))), 1)

    # 知道规律的最好成绩：块开始前的真实气温与站点状态已知，块内只知道预报
    M, orng = 1500, np.random.default_rng([SEED, 101])
    pred = np.zeros((n_test, S))
    for b in range(t0, D, 3):
        di = np.arange(b, b + 3)
        Ts = np.concatenate([np.tile(T[b - 2:b], (M, 1)), F[di] + orng.normal(0, terr, (M, 3))], axis=1)
        u = np.tile(U[b - 1], (M, 1))
        paths = []
        for _ in range(3):
            u = rho * u + orng.normal(0, su * np.sqrt(1 - rho ** 2), (M, S))
            paths.append(u + orng.normal(0, se, (M, S)))
        sim = mean_heat(teff_of(Ts), di) * np.exp(np.stack(paths, axis=1))
        pred[di - t0] = np.median(sim, axis=0)

    sid = [f"站{i + 1:02d}" for i in range(S)]
    di, si = np.repeat(np.arange(D), S), np.tile(np.arange(S), D)
    ret_temp = 38 + 0.35 * mu / area + rng.normal(0, 1.5, (D, S))
    team = np.array(["甲班", "乙班", "丙班"])[(np.arange(D)[:, None] + rng.integers(0, 3, S)) % 3]
    since = (np.arange(D)[:, None] + rng.integers(0, 90, S)) % rng.integers(60, 120, S)
    df = pd.DataFrame({
        "日期": dates[di], "换热站": np.array(sid)[si], "建筑类型": types[si], "供热面积万平米": area[di, si],
        "是否供暖季": on[di], "预报平均气温": F[di].round(1), "预报风速": wind[di], "是否休息日": rest[di],
        "学校是否放假": sch[di], "是否已做保温改造": retro[di, si], "当值班组": team[di, si],
        "距上次检修天数": since[di, si],
        "实际平均气温": T[di].round(1), "平均回水温度": ret_temp[di, si].round(1),
        "报修电话数": rng.poisson(1.2 + 0.05 * np.maximum(0, 5 - T[di])), "供热量GJ": y[di, si]})
    df["_o"] = np.nan
    tr = di < t0
    df.loc[~tr, "_o"] = pred.reshape(-1)
    n = len(df)
    df.loc[rng.random(n) < 0.012, "预报平均气温"] = np.nan
    df.loc[rng.random(n) < 0.008, "预报风速"] = np.nan
    df.loc[tr & (rng.random(n) < 0.01), "供热面积万平米"] = np.nan
    df.loc[(di < t0 - 14) & (rng.random(n) < 0.002), "供热量GJ"] *= 10
    df.loc[tr & (rng.random(n) < 0.004), "供热量GJ"] = np.nan
    df = df[~(tr & (rng.random(n) < 0.008))].reset_index(drop=True)
    te = (df["日期"] >= dates[t0]).values
    nv = lag_naive(df, "供热量GJ", "日期", ["换热站"], pd.Timedelta(days=7), te)
    yt, o = df.loc[te, "供热量GJ"].values, df.loc[te, "_o"].values
    save_oracle(name, np.flatnonzero(te), o)
    df = df.drop(columns="_o")
    df["日期"] = df["日期"].dt.strftime("%Y-%m-%d")
    save(df, name)
    task(name=name,
         problem="我们公司管着十几个换热站，每三天排一次计划，要提前定好接下来三天每个站每天供多少热，供多了浪费供少了挨投诉，请帮我报准一点。",
         target="供热量GJ", time="日期", keys=["换热站"], kind="number", lead=1, span=3,
         late=["实际平均气温", "平均回水温度", "报修电话数"],
         loss="absolute error: mean over rows of |y - prediction|",
         eval={"split": "last 20% of dates, consecutive non-overlapping 3-day blocks",
               "test_start": str(dates[t0].date()), "test_end": str(dates[-1].date()),
               "blocks": n_test // 3, "n_rows": int(te.sum()),
               "note": "each block is predicted with data up to the day before the block starts"},
         naive_rule="同一个站上周同一天的供热量", naive_loss=r5(np.abs(yt - nv).mean()),
         oracle_loss=r5(np.abs(yt - o).mean()), oracle_file=f"data/answers/{name}_oracle.csv", rows=len(df))


# ---------------------------------------------------------------- 2 充电站（英文列名）
def ev_charging():
    rng = np.random.default_rng([SEED, 2])
    name = "ev_charging"
    weeks = pd.date_range("2023-01-02", periods=156, freq="7D")
    W, S = len(weeks), 44
    n_test, t0 = 32, 156 - 32
    types = rng.choice(["mall", "residential", "office", "highway"], S, p=[0.3, 0.32, 0.2, 0.18])
    age0 = np.where(np.arange(S) < 27, rng.integers(5, 120, S), -rng.integers(3, 98, S))  # 第0周时的站龄（周）
    piles0 = rng.integers(6, 31, S)
    piles = np.tile(piles0, (W, 1))
    for s in rng.choice(S, 9, replace=False):
        w = rng.integers(40, 140)
        piles[w:, s] += rng.integers(3, 10)
    down = rng.binomial(3, 0.05, (W, S))
    ev = 118 + 95 / (1 + np.exp(-(np.arange(W) - 70) / 28)) + np.cumsum(rng.normal(0.02, 0.15, W))
    price = np.tile(np.round(rng.uniform(1.15, 1.65, S), 2), (W, 1))
    for s in range(S):
        for w in np.sort(rng.integers(8, W, 3)):
            price[w:, s] = np.round(np.clip(price[w, s] * rng.uniform(0.86, 1.14), 0.9, 2.1), 2)
    price[weeks >= "2024-09-02"] = np.round(price[weeks >= "2024-09-02"] * 1.12, 2)
    comp = np.tile(rng.binomial(2, 0.25, S), (W, 1))
    for s in rng.choice(S, 18, replace=False):
        comp[rng.integers(20, 145):, s] += 1
    holdays = np.array([sum((w + pd.Timedelta(days=j)) in HOL for j in range(7)) for w in weeks])
    doy = weeks.day_of_year.values + 3
    clim = 16.5 - 12.5 * np.cos(2 * np.pi * (doy - 20) / 365.25)
    trho, tsd = 0.4, 2.2
    dT = ar1(rng, W, trho, tsd)
    temp = clim + dT
    base = 470 * np.exp(rng.normal(0, 0.28, S)) * pd.Series(types).map(
        {"mall": 1.05, "residential": 0.95, "office": 0.9, "highway": 1.25}).values
    elas = np.where(types == "highway", -0.45, -1.35)
    hfx = pd.Series(types).map({"mall": 0.035, "residential": -0.01, "office": -0.075, "highway": 0.105}).values

    def mean_kwh(tp, w):
        """tp: (...,) 第 w 周气温 -> (..., S)"""
        tp = np.asarray(tp)[..., None]
        age = np.maximum(w + age0, 0)
        eff = np.maximum(piles[w] - down[w], 1)
        lg = (np.log(base) + np.log(1 - 0.72 * np.exp(-age / 16)) + 0.95 * np.log(ev[w] / 160)
              + 0.013 * np.maximum(0, 9 - tp) + 0.022 * np.maximum(0, tp - 25)
              + elas * np.log(price[w] / 1.4) - 0.19 * np.minimum(comp[w], 3) + hfx * holdays[w])
        raw = np.exp(lg) * eff ** 0.92 * 1.28
        cap = eff * 1500.0
        return cap * (1 - np.exp(-raw / cap))

    mu = np.stack([mean_kwh(temp[w], w) for w in range(W)])
    rho, su, se = 0.85, 0.085, 0.045
    U = ar1(rng, W, rho, su, S)
    y = np.round(mu * np.exp(U + rng.normal(0, se, (W, S))), 0)

    M, orng = 2000, np.random.default_rng([SEED, 102])
    pred = np.zeros((n_test, S))
    for b in range(t0, W, 4):
        u, d = np.tile(U[b - 1], (M, 1)), np.full(M, dT[b - 1])
        for w in range(b, b + 4):
            u = rho * u + orng.normal(0, su * np.sqrt(1 - rho ** 2), (M, S))
            d = trho * d + orng.normal(0, tsd * np.sqrt(1 - trho ** 2), M)
            pred[w - t0] = np.median(mean_kwh(clim[w] + d, w) * np.exp(u + orng.normal(0, se, (M, S))), axis=0)

    wi, si = np.repeat(np.arange(W), S), np.tile(np.arange(S), W)
    opened = [(weeks[0] - pd.Timedelta(weeks=int(a))).strftime("%Y-%m-%d") for a in age0]
    vendor = rng.choice(["V1", "V2", "V3"], S)
    df = pd.DataFrame({
        "week_start": weeks[wi], "site_id": [f"S{i + 1:03d}" for i in si], "site_type": types[si],
        "opened_on": np.array(opened)[si], "n_piles": piles[wi, si].astype(float),
        "piles_in_maintenance": down[wi, si], "price_per_kwh": price[wi, si],
        "nearby_competitors": comp[wi, si], "city_ev_thousand": ev[wi].round(1),
        "holiday_days": holdays[wi], "meter_vendor": vendor[si],
        "avg_temp_c": temp[wi].round(1),
        "sessions": np.maximum(1, np.round(y[wi, si] / rng.normal(27, 2.0, W * S))).astype(int),
        "app_complaints": rng.poisson(0.8 + 0.6 * down[wi, si]),
        "energy_kwh": y[wi, si]})
    df["_o"] = np.nan
    tr = wi < t0
    df.loc[~tr, "_o"] = pred.reshape(-1)
    df = df[wi + age0[si] >= 0]
    tr = (df["week_start"] < weeks[t0]).values
    n = len(df)
    df.loc[rng.random(n) < 0.01, "n_piles"] = np.nan
    df.loc[tr & (rng.random(n) < 0.004), "price_per_kwh"] *= 100
    df.loc[(df["week_start"] < weeks[t0 - 4]).values & (rng.random(n) < 0.005), "energy_kwh"] = 0
    df.loc[tr & (rng.random(n) < 0.006), "energy_kwh"] = np.nan
    df = df[~(tr & (rng.random(n) < 0.006))].reset_index(drop=True)
    te = (df["week_start"] >= weeks[t0]).values
    bs = {w: weeks[t0 + (i // 4) * 4] for i, w in enumerate(weeks[t0:])}
    nv = lag_naive(df, "energy_kwh", "week_start", ["site_id"], pd.Timedelta(days=7), te, bs)
    yt, o = df.loc[te, "energy_kwh"].values, df.loc[te, "_o"].values
    save_oracle(name, np.flatnonzero(te), o)
    df = df.drop(columns="_o")
    df["week_start"] = df["week_start"].dt.strftime("%Y-%m-%d")
    save(df, name)
    task(name=name,
         problem="我们在市里开了四十多个充电站，每四周跟电网签一次购电量，要一次报出接下来四周每个站每周大概充出去多少度电，请帮我算。",
         target="energy_kwh", time="week_start", keys=["site_id"], kind="number", lead=1, span=4,
         late=["avg_temp_c", "sessions", "app_complaints"],
         loss="absolute error: mean over rows of |y - prediction|",
         eval={"split": "last 20% of weeks, consecutive non-overlapping 4-week blocks",
               "test_start": str(weeks[t0].date()), "test_end": str(weeks[-1].date()),
               "blocks": n_test // 4, "n_rows": int(te.sum()),
               "note": "each block is predicted with data up to the week before the block starts"},
         naive_rule="同一个站在这四周开始之前最后一周的充电量", naive_loss=r5(np.abs(yt - nv).mean()),
         oracle_loss=r5(np.abs(yt - o).mean()), oracle_file=f"data/answers/{name}_oracle.csv", rows=len(df))


# ---------------------------------------------------------------- 3 拣货时长（英文列名，无时间）
def pick_time():
    rng = np.random.default_rng([SEED, 3])
    name = "pick_time"
    N = 3200
    zone = rng.choice(["A", "B", "C", "D"], N, p=[0.38, 0.27, 0.22, 0.13])
    lines = 1 + rng.negative_binomial(2, 0.16, N)
    units = lines + rng.poisson(lines * rng.gamma(2, 0.8, N))
    aisles = np.minimum(1 + rng.binomial(np.maximum(lines - 1, 0), 0.62), 18)
    unit_w = np.exp(rng.normal(-0.1, 0.75, N)) * np.where(zone == "D", 2.6, 1.0)
    weight = np.round(units * unit_w, 1)
    high = rng.binomial(lines, np.where(zone == "C", 0.42, 0.14))
    equip = np.where(rng.random(N) < np.where(weight > 80, 0.55, 0.12), "forklift",
                     np.where(rng.random(N) < 0.6, "cart", "tote"))
    months = np.round(rng.gamma(1.3, 11, N), 0)
    cold = np.where(zone == "B", rng.binomial(lines, 0.45), 0)
    shift = rng.choice(["day", "evening", "night"], N, p=[0.5, 0.32, 0.18])
    waiting = rng.poisson(pd.Series(shift).map({"day": 24, "evening": 31, "night": 10}).values * rng.gamma(6, 1 / 6, N))
    walk = pd.Series(zone).map({"A": 0.75, "B": 0.9, "C": 1.15, "D": 1.5}).values
    lift = equip == "forklift"
    carry = pd.Series(equip).map({"tote": 25.0, "cart": 70.0, "forklift": 400.0}).values
    trips = np.floor(weight / carry)
    skill = 1 + 0.75 * np.exp(-months / 6)
    core = (3.0 + 2.5 * lift + walk * aisles + (0.62 * lines + 0.07 * units) * skill
            + np.where(lift, 0.55, 1.5) * high + trips * (1.8 + 1.4 * walk)
            + np.where(cold > 0, 4.5 + 0.35 * cold, 0))
    jam = 1 + 0.018 * np.maximum(0, waiting - 26) * np.where(np.isin(zone, ["A", "B"]), 1.0, 0.35)
    med0 = core * jam
    stop = rng.random(N) < 0.06
    y = np.round(med0 * np.exp(rng.normal(0, 0.11, N)) + stop * rng.exponential(9, N), 1)
    orng = np.random.default_rng([SEED, 103])
    z = np.exp(orng.normal(0, 0.11, 6000))
    ex = (orng.random(6000) < 0.06) * orng.exponential(9, 6000)
    o = np.array([np.median(m * z + ex) for m in med0])
    df = pd.DataFrame({
        "order_id": [f"P{100000 + i}" for i in range(N)], "zone": zone, "shift": shift, "order_lines": lines,
        "units": units, "total_weight_kg": weight, "aisles_visited": aisles, "high_shelf_lines": high,
        "cold_room_lines": cold, "equipment": equip, "picker_months": months, "orders_waiting": waiting,
        "printer_no": rng.integers(1, 7, N), "label_batch": rng.choice(list("KLMNP"), N), "pick_minutes": y})
    ids = np.sort(rng.choice(N, int(N * 0.2), replace=False))
    te = np.zeros(N, bool)
    te[ids] = True
    df.loc[rng.random(N) < 0.025, "picker_months"] = np.nan
    df.loc[rng.random(N) < 0.012, "total_weight_kg"] = np.nan
    df.loc[~te & (rng.random(N) < 0.006), "total_weight_kg"] *= 1000
    df.loc[rng.random(N) < 0.01, "equipment"] = np.nan
    bad = ~te & (rng.random(N) < 0.004)
    df.loc[bad, "pick_minutes"] = (df.loc[bad, "pick_minutes"] * 60).round(0)
    med = df[~te].groupby("zone")["pick_minutes"].median()
    nv = df.loc[te, "zone"].map(med).values
    save(df, name)
    save_oracle(name, ids, o[te])
    task(name=name, problem="仓库每张拣货单派下去之前，我想先知道大概要拣多少分钟，好安排人手和发车时间。",
         target="pick_minutes", time=None, keys=["order_id"], kind="number", lead=0, span=1, late=[],
         loss="absolute error: mean over rows of |y - prediction|",
         eval={"split": "random 20% of rows; row_ids are 0-based data-row positions in the CSV",
               "n_rows": len(ids), "row_ids": ids.tolist()},
         naive_rule="同一个库区的拣货分钟数中位数", naive_loss=r5(np.abs(y[te] - nv).mean()),
         oracle_loss=r5(np.abs(y[te] - o[te]).mean()), oracle_file=f"data/answers/{name}_oracle.csv", rows=N)


# ---------------------------------------------------------------- 4 健身房爽约（两类）
def gym_noshow():
    rng = np.random.default_rng([SEED, 4])
    name = "gym_noshow"
    N = 5200
    lead = np.minimum(rng.geometric(0.24, N) - 1, 14)
    cls = rng.choice(["瑜伽", "动感单车", "搏击", "普拉提", "杠铃操"], N, p=[0.3, 0.25, 0.13, 0.14, 0.18])
    slot = rng.choice(["早课", "午课", "晚课"], N, p=[0.2, 0.22, 0.58])
    card = rng.choice(["次卡", "月卡", "年卡"], N, p=[0.24, 0.31, 0.45])
    tenure = np.minimum(np.round(rng.gamma(1.4, 11, N)), 90)
    lat = rng.beta(1.3, 4.2, N)
    tot = rng.poisson(7 * rng.gamma(2, 0.5, N))
    miss = rng.binomial(tot, lat)
    att = tot - miss
    dist = np.round(np.exp(rng.normal(0.9, 0.7, N)), 1)
    rain = np.where(rng.random(N) < 0.33, np.round(rng.gamma(1.3, 8, N), 1), 0.0)
    wk = (rng.random(N) < 0.3).astype(int)
    coach = rng.choice(["普通", "资深", "明星"], N, p=[0.55, 0.32, 0.13])
    remind = (rng.random(N) < 0.55).astype(int)
    wait = rng.poisson(1.6, N)
    hr = (miss + 0.8) / (tot + 4.0)
    z = (-2.75 + 0.62 * np.log1p(lead) + 5.2 * (hr - 0.2)
         - 0.95 * remind * (lead >= 3)
         + np.where(rain >= 6, 0.24 * np.minimum(dist, 9), 0.05 * np.minimum(dist, 9))
         + pd.Series(card).map({"次卡": -0.85, "月卡": 0.0, "年卡": 0.45}).values
         + np.where((slot == "早课") & (lead >= 1), 0.75, 0) + np.where((slot == "晚课") & (wk == 1), 0.5, 0)
         + np.where((att == 0) & (tenure >= 6), 1.25, 0) - np.where(tenure < 2, 0.7, 0)
         - np.where(coach == "明星", 0.65, 0))
    p = 1 / (1 + np.exp(-z))
    y = (rng.random(N) < p).astype(int)
    df = pd.DataFrame({
        "预约编号": [f"Y{500000 + i}" for i in range(N)], "课程类型": cls, "上课时段": slot, "是否周末": wk,
        "提前预约天数": lead, "会员卡类型": card, "入会月数": tenure, "近30天到课次数": att.astype(float),
        "近30天爽约次数": miss, "住处距离公里": dist, "上课时预报降雨毫米": rain, "教练级别": coach,
        "是否发了提醒": remind, "候补人数": wait, "储物柜号": rng.integers(1, 201, N), "是否爽约": y})
    ids = np.sort(rng.choice(N, int(N * 0.2), replace=False))
    te = np.zeros(N, bool)
    te[ids] = True
    df.loc[rng.random(N) < 0.03, "住处距离公里"] = np.nan
    df.loc[~te & (rng.random(N) < 0.004), "住处距离公里"] = 999
    df.loc[rng.random(N) < 0.01, "近30天到课次数"] = np.nan
    df.loc[~te & (rng.random(N) < 0.003), "入会月数"] = -1

    def ll(q):
        q = np.clip(q, 1e-6, 1 - 1e-6)
        return -(y[te] * np.log(q) + (1 - y[te]) * np.log(1 - q)).mean()

    save(df, name)
    save_oracle(name, ids, p[te], "oracle_probability")
    task(name=name, problem="会员约了团课经常不来，位子白白空着，我想知道每个预约到时候不来的可能性有多大，好决定放几个候补进来。",
         target="是否爽约", time=None, keys=["预约编号"], kind="class", lead=0, span=1, late=[],
         loss="log loss: mean of -[y ln p + (1-y) ln(1-p)], natural log",
         eval={"split": "random 20% of rows; row_ids are 0-based data-row positions in the CSV",
               "n_rows": len(ids), "row_ids": ids.tolist()},
         naive_rule="每个预约都报历史平均爽约率", naive_loss=r5(ll(np.full(te.sum(), y[~te].mean()))),
         oracle_loss=r5(ll(p[te])), oracle_file=f"data/answers/{name}_oracle.csv", rows=N)


# ---------------------------------------------------------------- 5 宠物医院分诊（五类）
def pet_triage():
    rng = np.random.default_rng([SEED, 5])
    name = "pet_triage"
    N = 2600
    C = ["肠胃病", "皮肤病", "泌尿病", "呼吸道感染", "外伤"]
    sp = rng.choice(["猫", "狗", "兔"], N, p=[0.5, 0.42, 0.08])
    age = np.minimum(np.round(rng.gamma(1.4, 34, N)) + 2, 200)
    month = rng.integers(1, 13, N)
    neu = (rng.random(N) < np.where(age > 10, 0.62, 0.08)).astype(int)
    out = (rng.random(N) < np.where(sp == "狗", 0.85, 0.2)).astype(int)
    food = (rng.random(N) < 0.18).astype(int)
    pri = pd.DataFrame({"猫": [.28, .18, .26, .17, .11], "狗": [.34, .28, .07, .14, .17],
                        "兔": [.42, .20, .08, .20, .10]}, index=C)
    P = pri[sp].values.T.copy()
    P[:, 1] *= np.where((month >= 5) & (month <= 9), 1.9, 1.0)
    P[:, 3] *= np.where((month >= 11) | (month <= 2), 2.1, 1.0)
    P[:, 0] *= np.where(food == 1, 2.8, 1.0) * np.where(age < 12, 1.4, 1.0)
    P[:, 2] *= np.where(age < 12, 0.25, np.where(age > 96, 1.7, 1.0)) * np.where((sp == "猫") & (neu == 1), 1.9, 1.0)
    P[:, 4] *= np.where(out == 1, 1.9, 0.7)
    P /= P.sum(1, keepdims=True)
    c = (rng.random(N)[:, None] > P.cumsum(1)).sum(1)
    t0 = np.where(sp == "兔", 39.1, 38.6)
    tmu, tsd = np.array([0.35, 0.05, 0.25, 0.85, 0.15]), np.array([0.55, 0.35, 0.5, 0.6, 0.5])
    temp = t0 + rng.normal(tmu[c], tsd[c])
    b0 = np.where(sp == "兔", 46.0, np.where(sp == "猫", 28.0, 23.0))
    bmu, bsd = np.array([0.02, 0.0, 0.05, 0.28, 0.12]), 0.2
    breath = np.maximum(8, np.round(b0 * np.exp(rng.normal(bmu[c] + 0.12 * (temp - t0), bsd))))
    vl = np.array([1.9, 0.15, 0.7, 0.3, 0.2])
    vomit = np.where(sp == "兔", 0, rng.poisson(vl[c]))
    ip = np.array([0.15, 0.58, 0.17, 0.14, 0.24])
    itch = rng.binomial(5, ip[c])
    wmu, wsd = np.array([-8.0, 0.0, 22.0, -12.0, -5.0]), np.array([20.0, 14.0, 30.0, 18.0, 16.0])
    water = np.round(rng.normal(wmu[c], wsd[c]) / 5) * 5
    ul = np.array([3.0, 3.2, 6.0, 3.0, 2.8])
    urine = rng.poisson(ul[c])
    lp = np.array([0.03, 0.05, 0.06, 0.03, 0.52])
    limp = (rng.random(N) < lp[c]).astype(int)
    mp = np.array([0.42, 0.75, 0.48, 0.38, 0.5])
    mood = 1 + rng.binomial(4, mp[c])
    # 真实后验（特征在给定病类时按上面方式生成）
    from scipy.stats import binom, norm, poisson
    L = np.log(P)
    for j in range(5):
        L[:, j] += norm.logpdf(temp, t0 + tmu[j], tsd[j])
        L[:, j] += norm.logpdf(np.log(breath / b0), bmu[j] + 0.12 * (temp - t0), bsd)
        L[:, j] += np.where(sp == "兔", 0, poisson.logpmf(vomit, vl[j]))
        L[:, j] += binom.logpmf(itch, 5, ip[j]) + norm.logpdf(water, wmu[j], wsd[j])
        L[:, j] += poisson.logpmf(urine, ul[j]) + np.where(limp == 1, np.log(lp[j]), np.log(1 - lp[j]))
        L[:, j] += binom.logpmf(mood - 1, 4, mp[j])
    Q = np.exp(L - L.max(1, keepdims=True))
    Q /= Q.sum(1, keepdims=True)
    wt = np.where(sp == "猫", rng.normal(4.4, 0.9, N), np.where(sp == "狗", np.exp(rng.normal(2.3, 0.7, N)), rng.normal(2.1, 0.4, N)))
    df = pd.DataFrame({
        "病历号": [f"B{20000 + i}" for i in range(N)], "物种": sp, "月龄": age, "体重公斤": np.maximum(wt, 0.6).round(1),
        "是否绝育": neu, "就诊月份": month, "平时是否外出": out, "近两周是否换粮": food, "体温": temp.round(1),
        "每分钟呼吸次数": breath, "一天呕吐次数": vomit, "抓挠程度": itch, "饮水变化百分比": water,
        "一天排尿次数": urine, "是否跛行": limp, "精神评分": mood.astype(float),
        "挂号窗口": rng.integers(1, 5, N), "毛色": rng.choice(["黑", "白", "黄", "灰", "花"], N),
        "病因大类": np.array(C)[c]})
    ids = np.sort(rng.choice(N, int(N * 0.2), replace=False))
    te = np.zeros(N, bool)
    te[ids] = True
    df.loc[rng.random(N) < 0.02, "体温"] = np.nan
    f = ~te & (rng.random(N) < 0.008)
    df.loc[f, "体温"] = (df.loc[f, "体温"] * 1.8 + 32).round(1)
    df.loc[rng.random(N) < 0.03, "饮水变化百分比"] = np.nan
    df.loc[rng.random(N) < 0.015, "精神评分"] = np.nan
    fr = np.bincount(c[~te], minlength=5) / (~te).sum()
    ll = lambda q: -np.log(np.clip(q, 1e-6, 1)).mean()
    save(df, name)
    save_oracle(name, ids, pd.DataFrame(Q[te].round(6), columns=C))
    task(name=name, problem="宠物送来的时候，我想根据前台登记的情况马上判断最可能是哪一大类毛病，好直接分给对应的医生。",
         target="病因大类", time=None, keys=["病历号"], kind="class", classes=C, lead=0, span=1, late=[],
         loss="log loss: mean of -ln(probability given to the true class), natural log, probabilities clipped at 1e-6",
         eval={"split": "random 20% of rows; row_ids are 0-based data-row positions in the CSV",
               "n_rows": len(ids), "row_ids": ids.tolist()},
         naive_rule="每次都报五类毛病的历史占比", naive_loss=r5(ll(fr[c[te]])),
         oracle_loss=r5(ll(Q[te, c[te]])), oracle_file=f"data/answers/{name}_oracle.csv", rows=N)


# ---------------------------------------------------------------- 6 简历筛选（排序）
def resume_screen():
    rng = np.random.default_rng([SEED, 6])
    name = "resume_screen"
    B, K, CAP = 64, 250, 25
    weeks = pd.date_range("2024-09-02", periods=B, freq="7D")
    n_test = int(round(B * 0.2))
    t0 = B - n_test
    N = B * K
    b = np.repeat(np.arange(B), K)
    job = rng.choice(["销售", "客户经理", "运营", "技术支持", "门店店长"], N, p=[0.34, 0.2, 0.18, 0.16, 0.12])
    ch = rng.choice(["招聘网站甲", "招聘网站乙", "内部推荐", "校园招聘", "猎头"], N, p=[0.36, 0.32, 0.1, 0.16, 0.06])
    yrs = np.where(ch == "校园招聘", rng.binomial(2, 0.25, N), np.minimum(np.round(rng.gamma(1.9, 3.4, N)), 30)).astype(float)
    edu = rng.choice(["大专", "本科", "硕士"], N, p=[0.38, 0.5, 0.12])
    true_fit = np.clip(rng.normal(52, 17, N) + 4 * (ch == "内部推荐") + 7 * (ch == "猎头"), 3, 99)
    after = weeks[b] >= pd.Timestamp("2025-04-07")
    fake = after & (ch == "招聘网站乙")
    fit = np.where(fake, np.clip(rng.normal(78, 9, N), 3, 99), np.clip(true_fit + rng.normal(0, 5, N), 1, 100)).round(0)
    ten = np.where(yrs >= 1, np.clip(np.round(np.exp(rng.normal(3.0, 0.6, N))), 2, 150), 0)
    budget = pd.Series(job).map({"销售": 9.0, "客户经理": 11.0, "运营": 9.5, "技术支持": 10.0, "门店店长": 12.0}).values
    ask = np.round(budget * np.exp(rng.normal(-0.06, 0.2, N)) * (1 + 0.012 * np.minimum(yrs, 12)), 1)
    gap = np.where(rng.random(N) < 0.35, np.round(rng.gamma(1.4, 4, N)), 0)
    dist = np.round(np.exp(rng.normal(2.1, 0.7, N)), 1)
    # 真实胜任度：网站乙后期相似度失效，oracle 只能用平均水平
    f_known = np.where(fake, 38.0, fit)
    z = (-3.55 + 0.062 * (f_known - 50) + 1.25 * np.exp(-((yrs - 5.5) / 3.2) ** 2)
         - np.where((ten < 10) & (yrs >= 2), 0.95, 0) - 0.055 * np.minimum(gap, 15)
         + np.where(ch == "内部推荐", 0.85, 0) + np.where(ch == "猎头", 0.45, 0)
         - np.where(ask > budget * 1.1, 1.5, 0) - np.where(dist > 25, 0.7, 0)
         + np.where((job == "技术支持") & (edu != "大专"), 0.6, 0)
         + 0.25 * np.cos(2 * np.pi * (weeks[b].day_of_year.values - 75) / 365.25))
    p = 1 / (1 + np.exp(-z))
    amt = (pd.Series(job).map({"销售": 42.0, "客户经理": 55.0, "运营": 20.0, "技术支持": 18.0, "门店店长": 48.0}).values
           * (0.65 + 0.085 * np.minimum(yrs, 9)) * np.where((job == "销售") & (yrs >= 3) & (ten >= 24), 1.55, 1.0))
    sig = np.where(job == "销售", 0.6, 0.38)
    hired = rng.random(N) < p
    y = np.where(hired, np.round(amt * np.exp(rng.normal(-sig ** 2 / 2, sig)), 1), 0.0)
    ev = p * amt
    score = np.clip(np.round(58 + 18 * hired + rng.normal(0, 8, N)), 20, 100)
    df = pd.DataFrame({
        "批次日期": weeks[b].strftime("%Y-%m-%d"), "简历编号": [f"R{300000 + i}" for i in range(N)], "应聘岗位": job,
        "来源渠道": ch, "学历": edu, "相关工作年限": yrs, "上份工作做了几个月": ten, "空窗月数": gap,
        "岗位匹配分": fit, "期望月薪千元": ask, "岗位预算千元": budget, "通勤公里": dist,
        "简历页数": rng.integers(1, 6, N), "投递钟点": rng.integers(0, 24, N),
        "面试评分": score, "面试时长分钟": np.round(np.clip(rng.normal(35, 9, N) + 8 * hired, 8, 90)),
        "首年业绩万元": y})
    tr = b < t0
    df.loc[rng.random(N) < 0.015, "通勤公里"] = np.nan
    df.loc[rng.random(N) < 0.01, "期望月薪千元"] = np.nan
    df.loc[tr & (rng.random(N) < 0.003), "期望月薪千元"] *= 1000
    m = tr & (rng.random(N) < 0.002)
    df.loc[m, "相关工作年限"] = 2024 - df.loc[m, "相关工作年限"]
    lo, le = [], []
    for w in range(t0, B):
        i = np.flatnonzero(b == w)
        top = i[np.argsort(-ev[i], kind="stable")[:CAP]]
        lo.append(1 - y[top].sum() / y[i].sum())
        le.append(1 - ev[top].sum() / ev[i].sum())
    save(df, name)
    save_oracle(name, np.flatnonzero(~tr), ev[~tr], "expected_value")
    task(name=name, problem="每周收到两百五十份简历，面试官只约得过来二十五个人，请告诉我先约谁，招进来的人一年里做出的业绩才最多。",
         target="首年业绩万元", time="批次日期", keys=["简历编号"], kind="rank", lead=1, span=1,
         late=["面试评分", "面试时长分钟"], capacity=CAP, pool=K, group="批次日期",
         loss="1 - value captured share: per batch, 首年业绩万元 of the chosen 25 / 首年业绩万元 of all 250; averaged over batches, subtracted from 1",
         eval={"split": "last 20% of batches", "test_start": str(weeks[t0].date()), "test_end": str(weeks[-1].date()),
               "batches": n_test, "n_rows": int((~tr).sum())},
         naive_rule="随便约二十五个（期望值）", naive_loss=r5(1 - CAP / K), oracle_loss=r5(np.mean(lo)),
         oracle_file=f"data/answers/{name}_oracle.csv", oracle_loss_expected=r5(np.mean(le)),
         expected_note="*_expected: same formula with each candidate's true expected value instead of the realised value (less noisy)",
         rows=N)


# ---------------------------------------------------------------- 7 奶茶店原料（备货，有断货标记）
def milk_tea():
    rng = np.random.default_rng([SEED, 7])
    name = "milk_tea"
    UC, OC = 5, 2
    dates = pd.date_range("2024-05-01", periods=440)
    D, S, I = 440, 8, 5
    n_test, t0 = 88, 352
    items = np.array(["鲜奶", "珍珠", "芋圆", "草莓", "柠檬"])
    st = np.array(["学校店", "商场店", "写字楼店", "学校店", "商场店", "社区店", "写字楼店", "社区店"])
    base_s = np.exp(rng.normal(0, 0.28, S))
    base_i = np.array([62.0, 48.0, 22.0, 18.0, 30.0])
    base = base_s[:, None] * base_i * np.exp(rng.normal(0, 0.15, (S, I)))
    doy = dates.day_of_year.values
    fT = 20.5 - 11.5 * np.cos(2 * np.pi * (doy - 25) / 365.25) + ar1(rng, D, 0.7, 2.8)
    rain = (rng.random(D) < np.where((doy > 130) & (doy < 200), 0.42, 0.24)).astype(int)
    dow = dates.day_of_week.values
    hol = is_hol(dates)
    sch = np.zeros(D, int)
    for a, b in [("2024-07-01", "2024-08-31"), ("2025-01-14", "2025-02-16"), ("2025-07-01", "2025-07-31")]:
        sch[(dates >= a) & (dates <= b)] = 1
    promo = np.full((D, S), "无", dtype=object)
    for s in range(S):
        for _ in range(11):
            a = rng.integers(0, D - 4)
            promo[a:a + rng.integers(2, 6), s] = rng.choice(["第二杯半价", "新品试饮"])
    lg = np.zeros((D, S, I))
    wkend = (dow >= 5) | (hol == 1)
    for s in range(S):
        if st[s] == "学校店":
            f = np.where(sch == 1, 0.42, np.where(wkend, 0.78, 1.0))
        elif st[s] == "商场店":
            f = np.where(wkend, 1.55, np.where(dow == 4, 1.2, 1.0)) * np.where(sch == 1, 1.08, 1)
        elif st[s] == "写字楼店":
            f = np.where(wkend, 0.4, np.where(dow == 4, 1.15, 1.0))
        else:
            f = np.where(wkend, 1.18, 1.0)
        lg[:, s, :] += np.log(f)[:, None]
        if st[s] != "商场店":
            lg[:, s, :] += np.where(rain == 1, np.log(0.83), 0)[:, None]
    lg[:, :, 0] += 0.006 * (fT - 20)[:, None]
    lg[:, :, 1] += 0.014 * np.maximum(0, 18 - fT)[:, None]
    lg[:, :, 2] += 0.034 * np.maximum(0, 20 - fT)[:, None]
    lg[:, :, 3] += np.log(np.where(np.isin(dates.month, [12, 1, 2, 3, 4]), 1.75, 0.8))[:, None]
    lg[:, :, 4] += 0.062 * np.maximum(0, fT - 23)[:, None] - 0.02 * np.maximum(0, 12 - fT)[:, None]
    lg += np.where(promo == "第二杯半价", 1, 0)[:, :, None] * np.log([1.45, 1.5, 1.35, 1.2, 1.25])
    lg += np.where(promo == "新品试饮", 1, 0)[:, :, None] * np.log([1.05, 1.0, 1.0, 1.5, 1.3])
    lg[:, 5, :] += (0.45 * np.arange(D) / D)[:, None]          # 社区新盘入住，慢慢涨
    lg[dates >= "2025-02-20", 4, :] += np.log(0.72)            # 对面开了竞争店
    plan = base * np.exp(lg)
    rho, su = 0.75, 0.13
    U = ar1(rng, D, rho, su, S)
    disp = 45.0
    mu = plan * np.exp(U)[:, :, None]
    dem = rng.poisson(mu * rng.gamma(disp, 1 / disp, mu.shape))
    stock = np.maximum(1, np.round(plan * np.exp(rng.normal(0.17, 0.2, plan.shape)))).astype(int)
    sold = (dem > stock).astype(float)
    sales = np.minimum(dem, stock).astype(float)

    M, orng = 4000, np.random.default_rng([SEED, 107])
    pred = np.zeros((n_test, S, I))
    for d in range(t0, D):
        u = rho * U[d - 1] + orng.normal(0, su * np.sqrt(1 - rho ** 2), (M, S))
        m = plan[d] * np.exp(u)[:, :, None]
        pred[d - t0] = np.quantile(orng.poisson(m * orng.gamma(disp, 1 / disp, m.shape)), UC / (UC + OC), axis=0)

    di, si, ii = [a.ravel() for a in np.meshgrid(np.arange(D), np.arange(S), np.arange(I), indexing="ij")]
    aT = (fT + rng.normal(0, 1.3, D)).round(1)
    deliv = np.round(dem.sum(2) * rng.normal(0.55, 0.05, (D, S))).astype(int)
    boss = rng.choice(["甲", "乙", "丙"], (D, S))
    df = pd.DataFrame({
        "日期": dates[di], "门店": [f"{i + 1}号店" for i in si], "原料": items[ii], "门店类型": st[si],
        "是否节假日": hol[di], "学校是否放假": sch[di], "预报最高气温": fT[di].round(1), "预报是否下雨": rain[di],
        "当天活动": promo[di, si], "当班店长": boss[di, si], "实际最高气温": aT[di], "外卖单量": deliv[di, si],
        "是否断货": sold[di, si, ii], "实际用量份": sales[di, si, ii], "_d": dem[di, si, ii]})
    df["_o"] = np.nan
    tr = di < t0
    df.loc[~tr, "_o"] = pred.reshape(-1)
    n = len(df)
    df.loc[rng.random(n) < 0.01, "预报最高气温"] = np.nan
    df.loc[tr & (rng.random(n) < 0.004), "是否断货"] = np.nan
    df.loc[(di < t0 - 14) & (rng.random(n) < 0.0015), "实际用量份"] *= 10
    df.loc[tr & (rng.random(n) < 0.004), "实际用量份"] = np.nan
    df = df[~(tr & (rng.random(n) < 0.007))].reset_index(drop=True)
    te = (df["日期"] >= dates[t0]).values
    nv = lag_naive(df, "实际用量份", "日期", ["门店", "原料"], pd.Timedelta(days=7), te)
    d, o = df.loc[te, "_d"].values, df.loc[te, "_o"].values
    cost = lambda q: (UC * np.maximum(d - q, 0) + OC * np.maximum(q - d, 0)).mean()
    save_oracle(name, np.flatnonzero(te), o)
    df["日期"] = df["日期"].dt.strftime("%Y-%m-%d")
    td = df[["日期", "门店", "原料"]].copy()
    td.insert(0, "row_id", np.arange(len(df)))
    td["真实需求"] = df["_d"].astype(int)
    td.to_csv(ANS / f"{name}_true_demand.csv", index=False, encoding="utf-8")
    save(df.drop(columns=["_d", "_o"]), name)
    task(name=name,
         problem="我开了几家奶茶店，每天打烊前要定好明天每家店每样原料备几份，备少了客人点不到，备多了第二天就得倒掉，备少比备多更亏，请告诉我各备多少。",
         target="实际用量份", time="日期", keys=["门店", "原料"], kind="stock", lead=1, span=1,
         late=["是否断货", "实际最高气温", "外卖单量"], under_cost=UC, over_cost=OC, sold_out="是否断货",
         true_target_file=f"data/answers/{name}_true_demand.csv",
         loss="cost: mean over rows of 5*max(d-q,0) + 2*max(q-d,0), d = TRUE uncapped demand from the answers file",
         eval={"split": "last 20% of dates", "test_start": str(dates[t0].date()), "test_end": str(dates[-1].date()),
               "n_rows": int(te.sum())},
         naive_rule="同店同原料上周同一天的实际用量", naive_loss=r5(cost(nv)), oracle_loss=r5(cost(o)),
         oracle_file=f"data/answers/{name}_oracle.csv", rows=len(df))


# ---------------------------------------------------------------- 8 银行网点备钞（备货，无断货标记）
def bank_cash():
    rng = np.random.default_rng([SEED, 8])
    name = "bank_cash"
    UC, OC = 6, 1
    dates = pd.date_range("2024-04-01", periods=600)
    D, S = 600, 24
    n_test, t0 = 120, 480
    typ = np.array(["社区"] * 9 + ["商圈"] * 6 + ["工业区"] * 5 + ["乡镇"] * 4)[rng.permutation(S)]
    base = np.exp(rng.normal(3.55, 0.4, S)) * np.where(typ == "工业区", 1.15, 1.0)
    atms = np.clip(np.round(base / 12 + rng.normal(1, 0.8, S)), 1, 9)
    dow, dom = dates.day_of_week.values, dates.day.values
    hol = is_hol(dates)
    nxt = np.array([min([(h - d).days for h in LONG_STARTS if h > d] + [60]) for d in dates])
    nxt = np.minimum(nxt, 60)
    payday = np.zeros((D, S), int)
    pd_dom = np.where(typ == "工业区", rng.choice([8, 10], S), np.where(typ == "商圈", 5, rng.choice([5, 10, 25], S)))
    for s in range(S):
        for i, d in enumerate(dates):
            if d.day == pd_dom[s]:
                j = i
                while j > 0 and (dates[j].day_of_week >= 5 or hol[j]):
                    j -= 1
                payday[j, s] = 1
    market = np.where((typ == "乡镇") & np.isin(dom % 10, [2, 5, 8])[:, None], 1, 0)
    lg = np.zeros((D, S))
    amp = pd.Series(typ).map({"社区": 0.3, "商圈": 0.35, "工业区": 1.0, "乡镇": 0.3}).values
    for h, e in enumerate([0.85, 0.55, 0.28]):
        lg[h:] += amp * e * payday[:D - h]
    old = np.isin(typ, ["社区", "乡镇"])
    lg += np.where(old & (dom == 15)[:, None], 0.6, 0) + np.where(old & (dom == 16)[:, None], 0.32, 0)
    lg += np.where((dow >= 5)[:, None], np.where(typ == "商圈", 0.24, np.where(typ == "工业区", -0.4, -0.12)), 0)
    lg += np.where((dow == 0)[:, None], 0.09, 0)
    lg += np.log(1 + 0.75 * np.exp(-(nxt - 1) / 1.8))[:, None]
    lg += np.where((hol == 1)[:, None], np.where(typ == "商圈", 0.15, -0.35), 0)
    lg += 0.36 * market
    lg += (-0.13 * np.arange(D) / 365)[:, None]
    lg[np.ix_(dates >= "2025-03-10", [2, 7, 16])] += np.log(1.38)  # 邻近网点撤并
    walk = base * np.exp(lg)
    book = np.where(rng.random((D, S)) < np.where(dow < 5, 0.2, 0.05)[:, None],
                    np.maximum(5, np.round(base * rng.gamma(2.0, 0.28, (D, S)))), 0.0)
    rho, su, se = 0.93, 0.12, 0.17
    U = ar1(rng, D, rho, su, S)

    def draw(r, w, bk, u):
        big = (r.random(u.shape) < 0.025) * r.gamma(2.0, 0.4, u.shape) * base
        return w * np.exp(u + r.normal(0, se, u.shape)) + bk * np.clip(r.normal(0.92, 0.06, u.shape), 0, 1) + big

    y = np.round(draw(rng, walk, book, U), 1)
    M, orng = 5000, np.random.default_rng([SEED, 108])
    pred = np.zeros((n_test, S))
    for d in range(t0, D):
        u = rho * U[d - 1] + orng.normal(0, su * np.sqrt(1 - rho ** 2), (M, S))
        pred[d - t0] = np.quantile(draw(orng, walk[d], book[d], u), UC / (UC + OC), axis=0)
    di, si = np.repeat(np.arange(D), S), np.tile(np.arange(S), D)
    df = pd.DataFrame({
        "日期": dates[di], "网点编号": [f"网点{i + 1:02d}" for i in si], "网点类型": typ[si], "取款机台数": atms[si],
        "是否节假日": hol[di], "距下个长假天数": nxt[di], "周边单位是否发薪": payday[di, si], "当地是否赶集": market[di, si],
        "客户预约大额取现万元": book[di, si], "当日押运车号": rng.choice(["01车", "02车", "03车", "04车"], D * S),
        "大堂绿植盆数": rng.integers(2, 9, S)[si],
        "当天叫号人数": rng.poisson(y[di, si] * 1.6 + 8), "当天存入现金万元": np.round(base[si] * np.exp(rng.normal(-0.3, 0.35, D * S)), 1),
        "取现金额万元": y[di, si]})
    df["_o"] = np.nan
    tr = di < t0
    df.loc[~tr, "_o"] = pred.reshape(-1)
    n = len(df)
    df.loc[rng.random(n) < 0.01, "取款机台数"] = np.nan
    df.loc[tr & (rng.random(n) < 0.006), "客户预约大额取现万元"] = np.nan
    df.loc[(di < t0 - 14) & (rng.random(n) < 0.0012), "取现金额万元"] *= 10000
    df.loc[tr & (rng.random(n) < 0.005), "取现金额万元"] = np.nan
    df = df[~(tr & (rng.random(n) < 0.006))].reset_index(drop=True)
    te = (df["日期"] >= dates[t0]).values
    nv = lag_naive(df, "取现金额万元", "日期", ["网点编号"], pd.Timedelta(days=7), te)
    d, o = df.loc[te, "取现金额万元"].values, df.loc[te, "_o"].values
    cost = lambda q: (UC * np.maximum(d - q, 0) + OC * np.maximum(q - d, 0)).mean()
    save_oracle(name, np.flatnonzero(te), o)
    df = df.drop(columns="_o")
    df["日期"] = df["日期"].dt.strftime("%Y-%m-%d")
    save(df, name)
    task(name=name,
         problem="我们银行有二十多个网点，每天下班前要定好明天每个网点备多少现金，不够了要临时叫押运车很贵，多了钱就闲在那里，请告诉我每个网点备多少。",
         target="取现金额万元", time="日期", keys=["网点编号"], kind="stock", lead=1, span=1,
         late=["当天叫号人数", "当天存入现金万元"], under_cost=UC, over_cost=OC,
         loss="cost: mean over rows of 6*max(d-q,0) + 1*max(q-d,0), d = 取现金额万元 in the table (withdrawals are always met, never cut off)",
         eval={"split": "last 20% of dates", "test_start": str(dates[t0].date()), "test_end": str(dates[-1].date()),
               "n_rows": int(te.sum())},
         naive_rule="同一个网点上周同一天的取现金额", naive_loss=r5(cost(nv)), oracle_loss=r5(cost(o)),
         oracle_file=f"data/answers/{name}_oracle.csv", rows=len(df))


if __name__ == "__main__":
    milk_tea()
    heat_supply()
    ev_charging()
    gym_noshow()
    resume_screen()
    pet_triage()
    pick_time()
    bank_cash()
    (DATA / "tasks.json").write_text(json.dumps(TASKS, ensure_ascii=False, indent=1), encoding="utf-8")
    for t in TASKS:
        print(t["name"], t["kind"], t["rows"], t["eval"]["n_rows"], t["naive_loss"], t["oracle_loss"],
              round(t["oracle_loss"] / t["naive_loss"], 3))
