"""内置例子。全部是模拟数据，只用来体验流程。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _shop():
    rng = np.random.default_rng(20)
    days = pd.date_range("2024-01-01", periods=540)
    plan = pd.DataFrame({"日期": days, "促销": (rng.random(len(days)) < 0.09).astype(int)})
    temp = 16 + 11 * np.sin((np.arange(len(days)) - 100) / 58) + rng.normal(0, 2.5, len(days))
    rows = []
    for shop, size in (("人民路店", 1.3), ("学院路店", 0.9), ("火车站店", 1.1), ("新城店", 0.6)):
        for item, base, heat, weekend in (("面包", 42, 0, 1.25), ("冷饮", 30, 0.05, 1.4), ("便当", 55, 0, 0.7)):
            growth = np.linspace(1, 1.5 if shop == "新城店" else 1.05, len(days))
            mean = base * size * growth * np.where(days.day_of_week >= 5, weekend, 1) * np.exp(heat * (temp - 16) * 0.6)
            mean *= 1 + plan["促销"].to_numpy() * (0.75 if item != "便当" else 0.3)
            need = rng.negative_binomial(18, 18 / (18 + mean))
            stock = np.round(mean * rng.uniform(0.9, 1.5, len(days)))
            rows.append(pd.DataFrame({"日期": days.strftime("%Y-%m-%d"), "门店": shop, "商品": item, "促销": plan["促销"], "当天气温": temp.round(1),
                                      "备货量": stock.astype(int), "销量": np.minimum(need, stock).astype(int), "卖断货": np.where(need > stock, "是", "否")}))
    return pd.concat(rows).sort_values(["日期", "门店", "商品"]).reset_index(drop=True)


def _members():
    rng = np.random.default_rng(21)
    n = 3000
    months, visits = rng.integers(1, 60, n), rng.poisson(6, n)
    gap, complaints = rng.exponential(18, n).round(), rng.poisson(0.35, n)
    card = rng.choice(["普通", "银卡", "金卡"], n, p=[0.6, 0.28, 0.12])
    score = -2.6 + 0.035 * gap - 0.16 * visits + 0.7 * complaints - 0.012 * months + np.where(card == "金卡", -0.8, 0)
    score += np.where((months < 6) & (visits < 4), 1.3, 0)
    left = rng.random(n) < 1 / (1 + np.exp(-score))
    return pd.DataFrame({"会员编号": [f"M{i:05d}" for i in range(n)], "入会月数": months, "近三月到店": visits, "距上次到店天数": gap.astype(int), "投诉次数": complaints,
                         "会员等级": card, "平均消费": rng.gamma(4, 28, n).round(1), "是否流失": np.where(left, "是", "否")})


SAMPLES = {
    "shop": {"title": "门店备货", "sentence": "我们门店总是断货又积压，想知道每家店每种商品明天该备多少货。", "table": _shop},
    "members": {"title": "会员流失", "sentence": "最近会员流失得厉害，想提前知道哪些会员会不会流失。", "table": _members},
}
