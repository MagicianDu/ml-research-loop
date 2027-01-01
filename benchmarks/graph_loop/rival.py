"""对照组：AlphaEvolve 式循环，由大模型反复改写整段程序。

AlphaEvolve 是闭源的云服务，要有 Google Cloud 账号和许可证才能用，还没有直接比过。这里按它公开的思路搭一个同类做法：
评分程序给分，保留全部历史程序，每次挑高分的旧程序当底稿，由大模型改写，再评分。

有两种对手：
- 循环：和 AlphaEvolve 公开的做法一致，大模型只看题目、列的说明、几十行样例、历次程序和分数，不能自己翻数据。
- 自由：大模型是一个完整的编程代理，还可以随意翻开发数据、自己做离线实验。比前一种强。

    python benchmarks/graph_loop/rival.py prepare <题目文件夹> <工作文件夹> [循环|自由]
    python benchmarks/graph_loop/rival.py score   <题目文件夹> <工作文件夹> <输出文件>
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.graph_loop import arena  # noqa: E402

EVALUATE = '''"""python evaluate.py 程序文件.py  -> 打印开发成绩（越小越好），并把程序存进 log/"""
import json, shutil, signal, sys, time
from pathlib import Path
import pandas as pd
import arena
here = Path(__file__).parent
log = here / "log"; log.mkdir(exist_ok=True)
done = sorted(log.glob("*.py"))
if len(done) >= LIMIT:
    sys.exit("已经评了 LIMIT 次，机会用完了")
task = json.loads((here / "task.json").read_text(encoding="utf-8"))
name = f"{len(done) + 1:02d}"
shutil.copy(sys.argv[1], log / f"{name}.py")
signal.alarm(900)
begin, wrong = time.time(), ""
try:
    score = arena.practice(task, arena.load(log / f"{name}.py"), pd.read_csv(here / "DATA"))
except Exception as exc:
    score, wrong = float("inf"), f"{type(exc).__name__} {exc}"[:600]; print("出错：", wrong)
(log / f"{name}.json").write_text(json.dumps({"score": score, "seconds": time.time() - begin, "error": wrong}))
print(f"第 {name} 个程序，开发成绩 {score:.5f}，用时 {time.time() - begin:.0f} 秒，剩 {LIMIT - 1 - len(done)} 次机会")
'''


def columns(frame):
    """列的说明：类型、空缺、取值范围。相当于使用者写给 AlphaEvolve 的背景介绍。"""
    lines = [f"共 {len(frame)} 行"]
    for c in frame:
        v = frame[c]
        if v.dtype.kind in "biuf":
            detail = "数字，最小 {:.4g}，中间 {:.4g}，最大 {:.4g}".format(v.min(), v.median(), v.max())
        else:
            few = v.dropna().astype(str)
            detail = f"文字，{few.nunique()} 种" + (f"：{'、'.join(sorted(few.unique()))}" if few.nunique() <= 20 else f"，从 {few.min()} 到 {few.max()}")
        lines.append(f"- {c}：{detail}，空缺 {v.isna().mean():.1%}")
    return "\n".join(lines)


def waiting(task):
    """结果要等的题，给对手补一段说明：哪些列会空着，哪些照给。"""
    if not task.get("wait"):
        return ""
    n, slow = task["wait"], "、".join(task.get("slow") or [])
    return (f"\n\n# 结果要等 {n} 期才揭晓\n第 t 期那一行的“{task['target']}”，到第 t+{n} 期结束才知道。所以 dev 和 history 里，最近 {n} 期的结果是空的"
            + (f"，“{slow}”同样要等，也是空的" if slow else "") + "；late 里的其余列是当期就记下来的读数，history 里照给到作答的前一期，可以直接用。训练时请先去掉结果为空的行。")


def prepare(folder, work, mode="自由", limit=16):
    """搭考场：题面、列说明、样例、评分程序。考题、答案和参考成绩都不放进来。"""
    for name, task in arena.tasks(folder).items():
        frame, mask = arena.split(folder, task)
        home = Path(work) / name
        home.mkdir(parents=True)
        dev, place = arena.known(task, frame, mask), "dev.csv" if mode == "自由" else "grader/dev.csv"
        (home / place).parent.mkdir(exist_ok=True)
        dev.to_csv(home / place, index=False)
        if mode != "自由":
            dev.sample(40, random_state=0).sort_index().to_csv(home / "sample.csv", index=False)
            (home / "columns.txt").write_text(columns(dev), encoding="utf-8")
        shown = {k: task.get(k) for k in ("name", "problem", "target", "time", "keys", "kind", "lead", "span", "late", "under_cost", "over_cost", "capacity",
                                          "pool", "sold_out", "group", "classes")}
        shown.update({k: task[k] for k in ("wait", "slow") if task.get(k)})
        shown["eval"] = {k: v for k, v in task["eval"].items() if k.startswith("practice_")}  # 练习用哪一段，两边都看得到
        shown["loss"] = task["loss"].replace("from the answers file", "")
        (home / "task.json").write_text(json.dumps(shown, ensure_ascii=False, indent=1), encoding="utf-8")
        if task.get("wait"):
            (home / "waiting.txt").write_text(waiting(task).strip(), encoding="utf-8")
        shutil.copy(Path(__file__).with_name("arena.py"), home / "arena.py")
        (home / "evaluate.py").write_text(EVALUATE.replace("DATA", place).replace("LIMIT", str(limit)), encoding="utf-8")


def score(folder, work, target):
    """每个被评过的程序都用考题打一次分，但“交卷”的只认开发成绩最好的那个。"""
    out = {}
    for name, task in arena.tasks(folder).items():
        home = Path(work) / name / "log"
        if not home.exists():
            continue
        frame, mask = arena.split(folder, task)
        dev, rows = arena.known(task, frame, mask), np.flatnonzero(mask)
        real, path = arena.truth(folder, task, rows), []
        for file in sorted(home.glob("*.py")):
            info = json.loads(file.with_suffix(".json").read_text())
            begin = time.time()
            try:
                test = arena.loss(task, frame, rows, arena.answer(task, arena.load(file), dev, frame, rows, task["eval"].get("test_start")), real)
            except Exception as exc:  # noqa: BLE001 参赛程序出错算没交卷
                print(name, file.name, exc)
                test = float("inf")
            path.append({"dev": info["score"], "test": test, "seconds": info["seconds"], "final_seconds": time.time() - begin})
        best = int(np.argmin([p["dev"] for p in path]))
        out[name] = {"path": path, "best": best, "score": path[best]["test"]}
        print(name, "交卷的是第", best + 1, "个，成绩", round(path[best]["test"], 4), "历次最好", round(min(p["test"] for p in path), 4), flush=True)
        Path(target).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"prepare": prepare, "score": score}[sys.argv[1]](*sys.argv[2:])
