"""把 scikit-learn 自带的真实公开数据做成同样格式的题目，每份数据随机切分若干次。

用法：python benchmarks/graph_loop/public.py <输出文件夹> [切分次数]
之后用 ours.py 照常参赛。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn import datasets

SETS = {
    "diabetes": ("想知道病人一年后病情会到什么程度", "number", datasets.load_diabetes),
    "breast_cancer": ("根据检查数据判断肿块是哪一种", "class", datasets.load_breast_cancer),
    "wine": ("根据化验结果判断酒来自哪个产区", "class", datasets.load_wine),
    "iris": ("根据花的尺寸判断是哪个品种", "class", datasets.load_iris),
    "digits": ("根据扫描的像素判断写的是哪个数字", "class", datasets.load_digits),
}


def main():
    folder, times = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 5
    folder.mkdir(parents=True, exist_ok=True)
    tasks = []
    for name, (sentence, kind, load) in SETS.items():
        got = load(as_frame=True)
        frame = got.frame.rename(columns={"target": "结果"})
        if kind == "class":
            frame["结果"] = "类" + frame["结果"].astype(str)
        for k in range(times):
            title = f"{name}_{k}"
            frame.to_csv(folder / f"{title}.csv", index=False)
            rows = np.sort(np.random.default_rng(1000 + k).choice(len(frame), len(frame) // 5, replace=False)).tolist()
            tasks.append({"name": title, "problem": sentence, "target": "结果", "time": None, "keys": [], "kind": kind, "lead": 0, "span": 1, "late": [],
                          "sold_out": None, "eval": {"n_rows": len(rows), "row_ids": rows}})
    (folder / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
