"""真实对手：开源的 OpenEvolve。拿到的信息、评分程序、可用的库和循环对手（rival.py）完全一样。

    python rival_openevolve.py prepare 题目文件夹 工作文件夹 [轮数]
    python rival_openevolve.py run     工作文件夹/题名 装了openevolve的python

OpenEvolve 要另装在单独的环境里。它用自带的人工模式提问：run 把每份提问原样写成 desk/ask-N.txt，等 desk/answer-N.txt 出现再交还给它。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.graph_loop import rival  # noqa: E402

RULES = """你要写的程序是一个 .py 文件，含两个函数：
- fit(dev) -> model：只训练一次，dev 是 DataFrame。
- predict(model, history, rows) -> 数组：history 是做决定那一刻之前的全部记录（含结果），rows 是要回答的行（结果列和 late 里的列已清空）。number/stock 返回一维数量；class 返回每一类的概率，列的顺序是类别名排序后的顺序（题目里有 classes 时按它的顺序）；rank 返回分数，越大越先挑。

要求：
1. 可用 numpy、pandas、scipy、scikit-learn，不能联网，不能读写文件。
2. 单次评分限 15 分钟，请让程序在几分钟内跑完。
3. 程序自己在 fit 里可以做内部验证、自动选参数，但不能打印数据内容。
4. 目标是在没见过的后续数据上误差最小。开发成绩是用开发数据里的一段模拟考得到的误差，越小越好。"""


START = '''"""起点：把每一列原样交给梯度提升树，时间拆成星期、月份和先后。"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

TASK = {task}


def features(df, names):
    out = pd.DataFrame(index=df.index)
    for c in names["columns"]:
        if c in names["codes"]:
            out[c] = df[c].astype(str).map(names["codes"][c])
        else:
            out[c] = pd.to_numeric(df[c], errors="coerce")
    if TASK["time"]:
        t = pd.to_datetime(df[TASK["time"]])
        out["_week"], out["_month"], out["_hour"], out["_order"] = t.dt.dayofweek, t.dt.month, t.dt.hour, (t - names["start"]).dt.days
    return out.to_numpy(float)


def fit(dev):
    dev = dev[dev[TASK["target"]].notna()].reset_index(drop=True)
    skip = {{TASK["target"], TASK["time"], *TASK["late"]}}
    columns = [c for c in dev.columns if c not in skip and (pd.api.types.is_numeric_dtype(dev[c]) or dev[c].nunique() <= 200)]
    codes = {{c: {{v: i for i, v in enumerate(sorted(dev[c].dropna().astype(str).unique()))}} for c in columns if not pd.api.types.is_numeric_dtype(dev[c])}}
    names = {{"columns": columns, "codes": codes, "start": pd.to_datetime(dev[TASK["time"]]).min() if TASK["time"] else None}}
    X = features(dev, names)
    if TASK["kind"] == "class":
        order = TASK.get("classes") or sorted(dev[TASK["target"]].astype(str).unique())
        model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, random_state=0).fit(X, dev[TASK["target"]].astype(str))
        return names, model, order
    y = dev[TASK["target"]].to_numpy(float)
    if TASK["kind"] == "stock":
        how = {{"loss": "quantile", "quantile": TASK["under_cost"] / (TASK["under_cost"] + TASK["over_cost"])}}
    else:
        how = {{"loss": "absolute_error" if TASK["kind"] == "number" else "squared_error"}}
    return names, HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, random_state=0, **how).fit(X, y), None


def predict(model, history, rows):
    names, tree, order = model
    X = features(rows.reset_index(drop=True), names)
    if order is None:
        return tree.predict(X)
    p = tree.predict_proba(X)
    return p[:, [list(tree.classes_).index(c) for c in order]]
'''

GATE = '''"""OpenEvolve 的评分程序：交给和循环对手一样的 evaluate.py，在同一个解释器里跑。"""
import json, subprocess
from pathlib import Path
from openevolve.evaluation_result import EvaluationResult
ROOM, PYTHON, START = Path({room!r}), {python!r}, {start!r}


def evaluate(program_path):
    said = subprocess.run([PYTHON, "-W", "ignore", "evaluate.py", str(program_path)], cwd=ROOM, capture_output=True, text=True)
    last = sorted((ROOM / "log").glob("*.json"))
    if not last or said.returncode:
        return EvaluationResult(metrics={{"combined_score": 0.0}}, artifacts={{"error": (said.stdout + said.stderr)[-800:]}})
    got = json.loads(last[-1].read_text())
    if got["error"] or not 0 < got["score"] < float("inf"):
        return EvaluationResult(metrics={{"combined_score": 0.0}}, artifacts={{"error": got["error"] or "没有得到有效的误差"}})
    # 分数越大越好：起点程序的误差除以这个程序的误差
    return EvaluationResult(metrics={{"combined_score": (START or got["score"]) / got["score"], "practice_loss": got["score"]}}, artifacts={{"feedback": f"开发成绩（误差，越小越好）{{got['score']:.5f}}，用时 {{got['seconds']:.0f}} 秒"}})
'''


def prepare(folder, work, rounds=25):
    """种群等设置照官方 Claude 示例（examples/claude_code_quickstart），只改和题目长短、交接方式有关的几项。"""
    rival.prepare(folder, work, "循环", limit=rounds + 5)
    for home in sorted(p.parent for p in Path(work).resolve().glob("*/task.json")):
        _dress(home, json.loads((home / "task.json").read_text(encoding="utf-8")), rounds)


def _dress(out, task, rounds):
    (out / "initial_program.py").write_text(START.format(task=repr(task)), encoding="utf-8")
    # 起点先评一次，只为定分数的尺子，不占它的机会
    said = subprocess.run([sys.executable, "-W", "ignore", "evaluate.py", "initial_program.py"], cwd=out, capture_output=True, text=True)
    first = json.loads((out / "log/01.json").read_text())
    if first["error"]:
        raise SystemExit("起点程序跑不通：" + said.stdout)
    shutil.rmtree(out / "log")
    (out / "evaluator.py").write_text(GATE.format(room=str(out), python=sys.executable, start=first["score"]), encoding="utf-8")
    words = ("You are an expert data scientist iteratively improving a forecasting program. Your goal is to maximize the FITNESS SCORE "
             "(baseline error divided by this program's error) while exploring diverse solutions.\n\n"
             f"# 题目\n{json.dumps(task, ensure_ascii=False, indent=1)}\n\n# 每一列的说明\n{(out / 'columns.txt').read_text(encoding='utf-8')}\n\n"
             f"# 40 行样例\n{(out / 'sample.csv').read_text(encoding='utf-8')}\n\n# 程序怎么写\n{RULES}{rival.waiting(task)}")
    config = {
        "max_iterations": rounds, "checkpoint_interval": 10, "random_seed": 42, "language": "python",
        "diff_based_evolution": True, "max_code_length": 80000,
        "llm": {"primary_model": "claude-opus-5-6", "manual_mode": True, "api_key": "not-used", "temperature": None, "max_tokens": 32000, "timeout": 5400, "retries": 0},
        "prompt": {"system_message": words},
        "database": {"population_size": 50, "archive_size": 20, "num_islands": 3, "elite_selection_ratio": 0.2, "exploitation_ratio": 0.7, "similarity_threshold": 0.99},
        "evaluator": {"timeout": 1000, "cascade_evaluation": False, "parallel_evaluations": 1, "max_retries": 0, "result_timeout": 9000.0},
    }
    (out / "config.yaml").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")  # JSON 也是合法的 YAML


def run(out, python):
    """开跑，并在 OpenEvolve 的人工模式和 ask-N.txt / answer-N.txt 之间传话。提问原样转交，一个字不改。"""
    out = Path(out).resolve()
    desk, queue = out / "desk", out / "result/manual_tasks_queue"
    desk.mkdir()
    rounds = json.loads((out / "config.yaml").read_text(encoding="utf-8"))["max_iterations"]
    with (out / "run.log").open("w") as log:
        proc = subprocess.Popen([python, "-m", "openevolve.cli", "initial_program.py", "evaluator.py", "--config", "config.yaml", "--output", "result", "--iterations", str(rounds)], cwd=out, stdout=log, stderr=log)
        seen, waiting = set(), {}
        while proc.poll() is None:
            for p in sorted(queue.glob("*.json"), key=lambda p: p.stat().st_mtime) if queue.exists() else []:
                if p.name.endswith(".answer.json") or p.stem in seen:
                    continue
                seen.add(p.stem)
                waiting[len(seen)] = p.stem
                part = desk / f"ask-{len(seen)}.part"
                part.write_text(json.loads(p.read_text(encoding="utf-8"))["display_prompt"], encoding="utf-8")
                part.rename(desk / f"ask-{len(seen)}.txt")
            for n, task in list(waiting.items()):
                reply = desk / f"answer-{n}.txt"
                if reply.exists() and time.time() - reply.stat().st_mtime > 1:
                    part = queue / f"{task}.part"
                    part.write_text(json.dumps({"id": task, "answer": reply.read_text(encoding="utf-8")}, ensure_ascii=False), encoding="utf-8")
                    part.rename(queue / f"{task}.answer.json")
                    del waiting[n]
            time.sleep(1)
    (desk / "done").write_text(str(proc.returncode))
    return proc.returncode


def main():
    what, *rest = sys.argv[1:]
    if what == "prepare":
        prepare(*rest[:2], int(rest[2]) if len(rest) > 2 else 25)
    elif what == "run":
        sys.exit(run(*rest[:2]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
