"""UCI Bike Sharing 的滚动 24 小时需求预测。所有方案使用同一组目标小时。"""

import csv
import hashlib
import io
from datetime import date
from functools import cached_property
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from lib.array_program import ProgramError, run_array_program


DATA_FILE = Path(__file__).with_name("bike_sharing_uci.zip")
DATA_SHA256 = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
SIGNATURE = ("hour", "weekday", "working", "lag", "worked")
HEADER = "def forecast(hour, weekday, working, lag, worked):\n"
SEED = HEADER + "    return lag(24)\n"
BASELINES = {
    "previous_day": SEED,
    "previous_week": HEADER + "    return lag(168)\n",
    "four_week_mean": HEADER + "    return (lag(168) + lag(336) + lag(504) + lag(672)) / 4\n",
}
START = date(2011, 1, 1)


def _hour(day):
    return (date.fromisoformat(day) - START).days * 24


def _scores(y, prediction, hour, working):
    errors = prediction - y
    absolute = np.abs(errors)
    return {
        "loss": round(float(absolute.mean()), 6),
        "rmse": round(float(np.sqrt(np.mean(errors**2))), 6),
        "bias": round(float(errors.mean()), 6),
        "workday_mae": round(float(absolute[working == 1].mean()), 6),
        "rest_day_mae": round(float(absolute[working == 0].mean()), 6),
        "commute_mae": round(float(absolute[(working == 1) & np.isin(hour, [7, 8, 9, 16, 17, 18])].mean()), 6),
        "hours": len(y),
    }


class BikeDemand:
    name = "bike-demand-24h"
    seed_source = SEED
    instructions = (
        "预测目标小时的租借次数，提前 24 小时，最小化开发集逐小时平均绝对误差。"
        "提交完整 Python 函数 def forecast(hour, weekday, working, lag, worked): 。"
        "hour 取 0..23，weekday 周一为 0，working 是目标日是否工作日。"
        "lag(k) 返回 k 小时前的需求，worked(k) 返回当时的工作日标志；k 为 24..672 的整数字面量。"
        "可用局部赋值、+ - * /、abs/min/max、比较、and/or/not、a if cond else b 和最终 return。"
        "预测截为非负。不得使用导入、循环或外部数据。工作日、休息日和通勤时段误差供诊断。"
    )

    @cached_property
    def fingerprint(self):
        from lib import array_program
        data_hash = hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()
        if data_hash != DATA_SHA256:
            raise ValueError("UCI 数据包校验失败")
        digest = hashlib.sha256(data_hash.encode())
        for path in (Path(__file__), Path(array_program.__file__)):
            digest.update(path.read_bytes())
        return digest.hexdigest()

    @cached_property
    def series(self):
        n = _hour("2013-01-01")
        counts = np.full(n, np.nan)
        working = np.zeros(n, dtype=int)
        with ZipFile(DATA_FILE) as archive:
            with archive.open("day.csv") as raw:
                for row in csv.DictReader(io.TextIOWrapper(raw, encoding="ascii")):
                    i = _hour(row["dteday"])
                    working[i:i + 24] = int(row["workingday"])
            with archive.open("hour.csv") as raw:
                for row in csv.DictReader(io.TextIOWrapper(raw, encoding="ascii")):
                    i = _hour(row["dteday"]) + int(row["hr"])
                    if np.isfinite(counts[i]):
                        raise ValueError("数据包含重复的日期与小时")
                    counts[i] = int(row["cnt"])
        # 只为历史输入填补缺失时刻。计分始终使用原始记录。
        filled = counts.copy()
        for i in np.flatnonzero(~np.isfinite(filled)):
            filled[i] = filled[i - 24] if i >= 24 else 0.0
        return counts, filled, working

    def _rows(self, start, stop):
        rows = np.arange(_hour(start), _hour(stop))
        return rows[np.isfinite(self.series[0][rows])]

    @cached_property
    def development(self):
        return self._rows("2012-01-01", "2012-09-30")

    def _predict(self, source, rows):
        _, filled, working = self.series

        def past(values, offset):
            if type(offset) is not int or not 24 <= offset <= 672:
                raise ProgramError("历史输入只能使用 24 到 672 小时前的观测")
            return values[rows - offset]

        inputs = {"hour": rows % 24, "weekday": (rows // 24 + START.weekday()) % 7,
                  "working": working[rows]}
        result = run_array_program(source, "forecast", SIGNATURE, inputs, {
            "lag": lambda offset: past(filled, offset),
            "worked": lambda offset: past(working, offset),
        })
        prediction = np.broadcast_to(np.asarray(result, dtype=float), rows.shape)
        if not np.isfinite(prediction).all() or np.abs(prediction).max() > 1e9:
            raise ProgramError("预测含非有限值或绝对值超过十亿")
        return np.maximum(prediction, 0)

    def _metrics(self, rows, prediction):
        y, _, working = self.series
        return _scores(y[rows], prediction, rows % 24, working[rows])

    def evaluate(self, source):
        return self._metrics(self.development, self._predict(source, self.development))

    def _ridge(self, train, test):
        _, filled, working = self.series

        def features(rows):
            lags = np.column_stack([filled[rows - k] for k in (24, 48, 72, 168, 336, 504, 672)])
            hours = np.eye(48)[rows % 24 + 24 * working[rows]]
            return np.column_stack((lags, hours))

        x = features(train)
        mean, scale = x.mean(0), x.std(0)
        scale[scale == 0] = 1
        x = (x - mean) / scale
        y = self.series[0][train]
        weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - y.mean()))
        return np.maximum(0, (features(test) - mean) / scale @ weights + y.mean())

    def final_evaluation(self, winner_source):
        holdout = self._rows("2012-10-01", "2013-01-01")
        training_dev = self._rows("2011-02-01", "2011-12-31")
        training_final = self._rows("2011-02-01", "2012-09-30")
        sources = {**BASELINES, "winner": winner_source}
        dev = {name: self.evaluate(source) for name, source in sources.items()}
        predictions = {name: self._predict(source, holdout) for name, source in sources.items()}
        dev["ridge"] = self._metrics(self.development, self._ridge(training_dev, self.development))
        predictions["ridge"] = self._ridge(training_final, holdout)
        reference = min((name for name in dev if name != "winner"), key=lambda k: dev[k]["loss"])
        y = self.series[0][holdout]
        gain = np.abs(predictions[reference] - y) - np.abs(predictions["winner"] - y)
        return {
            "development": dev, "holdout": {k: self._metrics(holdout, v) for k, v in predictions.items()},
            "reference_selected_on_development": reference,
            "paired_mae_gain_vs_reference": round(float(gain.mean()), 6),
            "paired_mae_gain_95pct_week_block": _block_interval(holdout, gain),
            "data_sha256": DATA_SHA256, "observed_hours": int(np.isfinite(self.series[0]).sum()),
            "development_dates": ["2012-01-01", "2012-09-29"],
            "holdout_dates": ["2012-10-01", "2012-12-31"], "horizon_hours": 24,
        }


def _block_interval(rows, gains):
    """按天汇总、循环抽取连续 7 天，配对重抽 2000 次以反映误差自相关。"""
    days = rows // 24 - rows[0] // 24
    sums = np.bincount(days, weights=gains)
    counts = np.bincount(days)
    n = len(counts)
    rng = np.random.default_rng(20261130)
    starts = rng.integers(n, size=(2000, (n + 6) // 7))
    blocks = ((starts[:, :, None] + np.arange(7)) % n).reshape(2000, -1)[:, :n]
    means = sums[blocks].sum(1) / counts[blocks].sum(1)
    return np.round(np.quantile(means, [0.025, 0.975]), 6).tolist()
