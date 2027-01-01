"""对照实验的公共部分：准备题目、藏起答案、统一打分。

每道题分两份：开发数据（参赛者能看）和考题（结果列已清空，只有这里的打分代码能看到真值）。
参赛者交的是一个程序，两边用同一段代码打分：

    fit(dev) -> model               只训练一次，只给开发数据
    predict(model, history, rows)   history 是做决定那一刻之前的全部记录，rows 是要回答的行
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


def tasks(folder):
    got = json.loads((Path(folder) / "tasks.json").read_text(encoding="utf-8"))
    return {t["name"]: t for t in (got if isinstance(got, list) else got["tasks"])}


def split(folder, task):
    """返回完整的表和考题所在的行。"""
    frame = pd.read_csv(Path(folder) / f"{task['name']}.csv")
    if task["time"]:
        stamp = pd.to_datetime(frame[task["time"]])
        mask = (stamp >= pd.Timestamp(task["eval"]["test_start"])).to_numpy()
    else:
        mask = np.zeros(len(frame), bool)
        mask[task["eval"]["row_ids"]] = True
    assert mask.sum() == task["eval"]["n_rows"], (task["name"], mask.sum())
    return frame, mask


def ripe(task, frame, when):
    """站在 when 这一刻，还没揭晓的结果清空，其余照给。

    题面写了 wait 的题，结果要再过 wait 期才知道，例如“30 天内会不会坏”要等 30 天；slow 是和结果一起揭晓的列。
    读数当天就有，不清空。没写 wait 的题原样返回。
    """
    if not task.get("wait") or when is None:
        return frame
    stamp = pd.to_datetime(frame[task["time"]])
    unit = pd.Series(np.sort(stamp.unique())).diff().median()
    out, early = frame.copy(), (stamp + task["wait"] * unit >= pd.Timestamp(when)).to_numpy()
    for c in [task["target"], *(task.get("slow") or [])]:
        out[c] = out[c].where(~early, np.nan if pd.api.types.is_numeric_dtype(out[c]) else None)
    return out


def known(task, frame, mask):
    """开发数据：考题以前的记录，开考时还没揭晓的结果已经清空。"""
    return ripe(task, frame[~mask].reset_index(drop=True), task["eval"].get("test_start"))


def blocks(task, frame, rows, start):
    """按“一次定几期”把行分成一批一批。"""
    if not task["time"]:
        return [(None, rows)]
    stamp = pd.to_datetime(frame[task["time"]])
    if task["kind"] == "rank" or task["span"] == 1:
        key = stamp
    else:
        unit = pd.Series(np.sort(stamp.unique())).diff().median()  # 一期有多长，看数据本身
        key = pd.Timestamp(start) + ((stamp - pd.Timestamp(start)) // unit // task["span"]) * task["span"] * unit
    return [(when, rows[(key.iloc[rows] == when).to_numpy()]) for when in sorted(key.iloc[rows].unique())]


def hide(task, frame):
    """做决定时看不到的列全部清空。"""
    out = frame.copy()
    for c in [task["target"], *task["late"]]:
        out[c] = np.nan if pd.api.types.is_numeric_dtype(out[c]) else None
    return out


def answer(task, program, dev, frame, rows, start):
    """按真实使用的顺序一批一批作答。每批只能看到之前的记录。"""
    model, out = program.fit(dev.copy()), None
    stamp = pd.to_datetime(frame[task["time"]]) if task["time"] else None
    for when, part in blocks(task, frame, rows, start):
        history = dev if when is None else ripe(task, frame[(stamp < when).to_numpy()], when)
        got = np.asarray(program.predict(model, history.copy(), hide(task, frame.iloc[part])), float)
        if out is None:
            out = np.full((len(frame), *got.shape[1:]), np.nan)
        out[part] = got
    return out[rows]


def loss(task, frame, rows, pred, truth=None):
    """和题目写明的计分办法一致。truth 用于卖断货时的真实需求。"""
    raw = frame[task["target"]].iloc[rows]
    if not np.isfinite(pred).all():
        return float("inf")
    if task["kind"] == "class":
        names = classes(task, frame)
        code = raw.astype(str).map({n: i for i, n in enumerate(names)}).to_numpy(int)
        p = np.clip(pred, 1e-6, 1)
        return float(-np.log((p / p.sum(1, keepdims=True))[np.arange(len(code)), code]).mean())
    y = raw.to_numpy(float) if truth is None else np.asarray(truth, float)
    if task["kind"] == "stock":
        return float((task["under_cost"] * np.maximum(y - pred, 0) + task["over_cost"] * np.maximum(pred - y, 0)).mean())
    if task["kind"] == "number":
        return float(np.abs(y - pred).mean())
    lost, group = [], frame[task["group"]].iloc[rows].to_numpy()
    for g in pd.unique(group):
        own = group == g
        if not y[own].sum():
            continue  # 这一期一个都没有，挑谁都一样
        take = np.argsort(-pred[own], kind="stable")[: int(round(task["capacity"] * own.sum() / task["pool"]))]
        lost.append(1 - y[own][take].sum() / y[own].sum())
    return float(np.mean(lost))


def classes(task, frame):
    return task.get("classes") or sorted(frame[task["target"]].dropna().astype(str).unique())


def truth(folder, task, rows):
    if not task.get("true_target_file"):
        return None
    table = pd.read_csv(Path(folder).parent / task["true_target_file"]).set_index("row_id")["真实需求"]
    return table.loc[rows].to_numpy(float)


def fair(folder, task, frame, rows, pred):
    """去掉运气的成绩：出题人按真实规律把每道考题的结果重抽很多次，这里对每次都打分再平均。没有重抽的题返回 None。"""
    path = Path(folder) / "answers" / f"{task['name']}_draws.npz"
    if not path.exists():
        return None
    with np.load(path) as got:
        place = {int(r): i for i, r in enumerate(got["row_id"])}
        draws = got["draws"][[place[int(r)] for r in rows]]
    if task["kind"] != "class":
        return float(np.mean([loss(task, frame, rows, pred, d) for d in draws.T]))
    task, frame, spot = {**task, "classes": classes(task, frame)}, frame.copy(), frame.columns.get_loc(task["target"])
    frame[task["target"]] = frame[task["target"]].astype(str)
    score = []
    for d in draws.T:
        frame.iloc[rows, spot] = d.astype(str)
        score.append(loss(task, frame, rows, pred))
    return float(np.mean(score))


def rehearsal(task, dev):
    """开发阶段给参赛程序的成绩：把开发数据最后 20% 当作模拟考。考题不参与。

    最后一段的季节和考题不同时，题面会用 practice_start、practice_end 指定更像考题的一段。
    """
    if task["time"]:
        stamp = pd.to_datetime(dev[task["time"]])
        if task["eval"].get("practice_start"):
            start, end = (pd.Timestamp(task["eval"][k]) for k in ("practice_start", "practice_end"))
            return [(ripe(task, dev[(stamp < start).to_numpy()], start), np.flatnonzero(((stamp >= start) & (stamp < end)).to_numpy()), start)]
        periods = np.sort(stamp.unique())
        start = periods[int(0.8 * len(periods))]
        if task["span"] == 24:
            start = pd.Timestamp(start).normalize()
        late = (stamp >= start).to_numpy()
        return [(ripe(task, dev[~late], start), np.flatnonzero(late), start)]
    order = np.random.default_rng(17).permutation(len(dev)) % 5
    return [(dev[order != f], np.flatnonzero(order == f), None) for f in range(5)]


def practice(task, program, dev):
    """参赛程序在开发数据上的成绩。卖断货的行只有记录的销量，按没断货的行计分。"""
    score = []
    for train, rows, start in rehearsal(task, dev):
        pred = answer(task, program, train.reset_index(drop=True), dev, rows, start)
        if task.get("sold_out"):
            keep = dev[task["sold_out"]].iloc[rows].to_numpy() == 0
            rows, pred = rows[keep], pred[keep]
        known = dev[task["target"]].iloc[rows].notna().to_numpy()  # 结果空缺的行不计分
        score.append(loss(task, dev, rows[known], pred[known]))
    return float(np.mean(score))


def load(path):
    spec = importlib.util.spec_from_file_location("contestant", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
