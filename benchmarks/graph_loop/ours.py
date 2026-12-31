"""本项目参赛：只给一句话和题面上的业务回答，其余全部自动。

用法：python benchmarks/graph_loop/ours.py <题目文件夹> <输出文件> [题名,题名] [版本,版本]
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.graph_loop import arena  # noqa: E402
from lib.graph_loop.advisor import Handoff  # noqa: E402
from lib.graph_loop.board import Board  # noqa: E402
from lib.graph_loop.evolve import Evolution, Options  # noqa: E402
from lib.graph_loop.judge import Judge  # noqa: E402
from lib.graph_loop.newpart import PartError, roomy  # noqa: E402
from lib.graph_loop.parts import fit, leaves, make  # noqa: E402
from lib.graph_loop.problem import confirm, understand  # noqa: E402
from lib.graph_loop.profile import analyze  # noqa: E402
from lib.graph_loop.propose import candidates  # noqa: E402
from lib.graph_loop.workers import shared  # noqa: E402

ARMS = {"完整": {}, "请大模型写办法": {}, "只写不改": {"programs": 1, "propose": False, "rounds": 0}, "多写多改": {"programs": 2, "reviews": 4, "propose": False, "rounds": 0},
        "只问一次": {"looks": 0, "programs": 1, "propose": False, "rounds": 0}, "去掉错误分析": {"diagnose": False}, "去掉合并": {"merge": False}, "去掉互相借鉴": {"cross": False}, "去掉验收后更新": {"renew": False}}


def define(task, dev):
    """只用题面写明的内容回答确认页上的问题。"""
    draft, _ = understand(task["problem"], dev)
    said = {"kind": task["kind"], "target": task["target"], "late": task["late"]}
    if task["time"]:
        said.update(lead=max(1, task["lead"]), span=task["span"], keys=task["keys"])
        if task.get("wait"):
            said.update(wait=task["wait"], slow=task.get("slow") or [])
    if task["kind"] == "stock":
        said.update(under=task["under_cost"] / task["over_cost"], soldout=task["sold_out"])
    if task["kind"] == "rank":
        said.update(capacity=task["capacity"], pool=task["pool"])
    return confirm(draft, said, dev)


def _answer(recipe, board, known, ask, jobs=1):
    if isinstance(board, tuple):
        table, problem, vocab, parts = board
        board = Board(table, problem, vocab=vocab, parts=parts)
    with roomy(jobs):
        return fit(recipe, board, known).predict(board, ask)


def deliver(judge, recipe, frame, mask, start, rounds=8, jobs=1):
    """和实际使用时一样回答考题：每隔一段时间，用到那时为止的全部记录重学一遍。

    时间题的考期分成几段，每段开始前重学一次，只用那一刻已经知道的结果。对手的程序同样可以在每次作答前
    用当时的全部历史重新估计。没有时间的题只学一次。
    """
    p = judge.problem
    full = frame.assign(**{"\0row": np.arange(len(frame))})
    vocab = dict(judge.vocab)
    if p.time:
        probe = Board(full, p, vocab=vocab)
        first = probe.t[mask[probe.frame["\0row"].to_numpy(int)]].min()
        vocab["anchor"] = int(first)
    board = Board(full, p, vocab=vocab, parts=judge.parts)
    row = board.frame["\0row"].to_numpy(int)
    test, out = mask[row], None
    if board.t is None:
        parts = [(~test, test)]
    else:
        # 段的边界对齐到每次一起作答的那几期
        last, span = int(board.t[test].max()), max(1, p.span)
        width = max(1, int(np.ceil((last - vocab["anchor"] + 1) / span / rounds))) * span
        parts = []
        for begin in range(vocab["anchor"], last + 1, width):
            parts.append((board.t <= begin - p.lead, test & (board.t >= begin) & (board.t < begin + width)))
    todo = [(np.flatnonzero(known & np.isfinite(board.y)), np.flatnonzero(ask)) for known, ask in parts if ask.any()]
    if jobs > 1 and len(todo) > 1:
        # 各段互不相干，分给几个进程同时算，答案和一段一段算完全一样
        if any(x["model"] == "program" for x in leaves(recipe)):
            jobs = min(jobs, 3)  # 大模型写的办法作答时更吃内存，少开几个
        with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
            made = list(pool.map(_answer, *zip(*[(recipe, (full, p, vocab, judge.parts), known, ask, jobs) for known, ask in todo])))
    else:
        made = [_answer(recipe, board, known, ask) for known, ask in todo]
    for (_, ask), pred in zip(todo, made):
        if out is None:
            out = np.full((len(frame), *pred.shape[1:]), np.nan)
        out[row[ask]] = pred
    return out[np.flatnonzero(mask)]


def play(folder, task, arm, advisor=None):
    frame, mask = arena.split(folder, task)
    dev = arena.known(task, frame, mask)
    begin = time.perf_counter()
    problem = define(task, dev)
    judge = Judge(dev, problem, workers=shared())
    judge.selfcheck()
    _, info = analyze(judge)
    evolution = Evolution(judge, info, options=Options(seconds=1800, **{k: v for k, v in ARMS[arm].items() if k != "renew"}), advisor=advisor)
    champion = evolution.run(candidates(judge, info))
    checked = champion.recipe
    if ARMS[arm].get("renew", True):
        # 和产品里一样：验收做完以后，用全部记录继续改进，再交付
        whole = Judge(dev, problem, workers=shared(), parts=judge.parts, reserve=False)
        champion = evolution.renew(whole, analyze(whole)[1])
        judge = whole
    rows = np.flatnonzero(mask)
    real = arena.truth(folder, task, rows)
    ask = {"成品": champion.recipe, "验收时的版本": checked}
    if arm == "完整":
        history = [b for b in ("raw", "cal", "level") if b in judge.dev.available()]
        ask.update({"第一代最好": evolution.root.recipe, "最好的单个版本": evolution.best().recipe, "简单规则": judge.simple(),
                    "单个默认模型": make("boost", history, decide="direct" if problem.kind == "stock" else "residual")})
    out = {"score": {}, "seconds": 0, "cpu": judge.cpu, "fits": judge.fits, "versions": len(evolution.versions), "generations": evolution.gen,
           "champion": champion.recipe, "dev": champion.loss, "llm_tokens": 0}
    out["seconds"] = time.perf_counter() - begin
    for name, recipe in ask.items():
        for turn, made in enumerate((recipe, *evolution.spares())):
            try:
                pred = deliver(judge, made, frame, mask, task["eval"].get("test_start"), jobs=8)
                break
            except PartError as exc:
                # 和产品里一样：选定的办法跑不动就换备用的，并记下来
                out.setdefault("failed", {})[f"{name}{turn or ''}"] = str(exc)
        else:
            raise PartError(f"{name}和备用办法都没跑成")
        if task["kind"] == "class":
            names = judge.vocab["classes"]
            pred = pred[:, [names.index(str(c)) for c in arena.classes(task, frame)]]
        out["score"][name] = arena.loss(task, frame, rows, pred, real)
    return out


def main():
    folder, target = sys.argv[1], Path(sys.argv[2])
    everything = arena.tasks(folder)
    names = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] else list(everything)
    arms = sys.argv[4].split(",") if len(sys.argv) > 4 else ["完整"]
    results = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    shared().warm()
    for name in names:
        for arm in arms:
            limit = {"请大模型写办法": 30, "只写不改": 18, "多写多改": 18, "只问一次": 2}.get(arm)  # 只问一次：第二次只在代码没通过检验时用来改正
            advisor = Handoff(Path(sys.argv[5]) / name, limit=limit) if limit else None
            results.setdefault(name, {})[arm] = got = play(folder, everything[name], arm, advisor)
            print(name, arm, {k: round(v, 4) for k, v in got["score"].items()}, f"{got['seconds']:.0f}秒 处理器{got['cpu']:.0f}秒 {got['versions']}个版本", flush=True)
            target.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
