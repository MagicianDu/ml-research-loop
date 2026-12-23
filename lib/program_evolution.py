"""由客户端模型提出程序，任务评测器评分。程序库、血缘和留出评测一起事务提交。"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Protocol


class EvolutionTask(Protocol):
    name: str
    fingerprint: str
    instructions: str
    seed_source: str

    def evaluate(self, source: str) -> dict: ...
    def final_evaluation(self, winner_source: str) -> dict: ...


def builtin_task(name):
    if name != "bike-demand-24h":
        raise ValueError(f"未知评测任务 {name!r}")
    from lib.benchmarks.bike_demand import DATA_FILE, BikeDemand

    if not DATA_FILE.is_file():
        raise ValueError(
            "缺少 UCI Bike Sharing 数据。请按共享单车实验说明准备 "
            "lib/benchmarks/bike_sharing_uci.zip，数据不会自动下载。"
        )
    task = BikeDemand()
    # 读取任何压缩包成员前先核对内容，保留原评测器和历史回放指纹。
    _ = task.fingerprint
    return task


def _digest(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _describe(source):
    tree = ast.parse(source)
    features = {type(node).__name__ for node in ast.walk(tree)}
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    for call in calls:
        features.add("call:" + ast.unparse(call.func))
        if len(call.args) == 1 and isinstance(call.args[0], ast.Constant):
            features.add("call:" + ast.unparse(call))
    niche = f"{'branch' if 'IfExp' in features or 'If' in features else 'straight'}-{min(4, len(calls) // 3)}"
    # ast.dump 在不同 Python 小版本间会增删空字段。只散列实际语法。
    def syntax(node):
        if isinstance(node, ast.AST):
            return [type(node).__name__, {k: syntax(v) for k, v in ast.iter_fields(node)
                                          if v is not None and v != []}]
        if isinstance(node, list):
            return [syntax(child) for child in node]
        return node if isinstance(node, (str, int, float)) else repr(node)

    return _digest(syntax(tree)), sorted(features), niche


def _valid(state):
    return sorted((p for p in state["programs"] if p["status"] == "evaluated"),
                  key=lambda p: (p["development"]["loss"], p["generation"], p["id"]))


def _view(program):
    return {k: program[k] for k in ("id", "source", "reason", "development", "niche")}


def _overview(state):
    best = _valid(state)[0]
    return {"run_id": state["run_id"], "generation": len(state["batches"]),
            "generations": state["generations"], "width": state["width"],
            "best_id": best["id"], "best_development": best["development"],
            "finished": state["final"] is not None}


def _next_batch(state, task):
    generation = len(state["batches"]) + 1
    if generation > state["generations"]:
        raise ValueError("代数预算已用完，可以执行 finish")
    ranked = _valid(state)
    elites = {}
    for p in ranked:
        elites.setdefault(p["niche"], p)
    rng = random.Random(f"{state['seed']}:{generation}")
    parents = [ranked[0]]
    others = [p for p in elites.values() if p["id"] != ranked[0]["id"]]
    rng.shuffle(others)
    parents.extend(others)
    chosen = {p["id"] for p in parents}
    parents.extend(p for p in ranked if p["id"] not in chosen)
    slots = []
    for i in range(state["width"]):
        parent = parents[i % len(parents)]
        inspirations = []
        remaining = [p for p in ranked if p["id"] != parent["id"]]
        # 在已评测程序中挑结构差异大的参考版本，距离相同时优先低误差。
        anchor = set(parent["features"])
        for _ in range(min(2, len(remaining))):
            ref = max(remaining, key=lambda p: len(set(p["features"]) - anchor)
                      / max(1, len(set(p["features"]) | anchor)))
            inspirations.append(_view(ref))
            anchor.update(ref["features"])
            remaining.remove(ref)
        slots.append({"slot": i + 1, "parent": _view(parent), "inspirations": inspirations})
    ticket = _digest([state["run_id"], state["fingerprint"], state["seed"], generation, slots])
    return {"generation": generation, "ticket": ticket, "instructions": task.instructions,
            "slots": slots, "recent_feedback": [
                {k: p[k] for k in ("id", "reason", "status", "development", "error") if k in p}
                for p in state["programs"][-state["width"]:]
            ]}


def _candidate(task, item, known):
    from lib.array_program import ProgramError
    try:
        code_hash, features, niche = _describe(item["source"])
        item["code_hash"] = code_hash
        if code_hash in known:
            item.update(status="duplicate", duplicate_of=known[code_hash])
            return
        scores = task.evaluate(item["source"])
        if not math.isfinite(scores["loss"]):
            raise ProgramError("评测结果不是有限数值")
        item.update(status="evaluated", development=scores, features=features, niche=niche)
        known[code_hash] = item["id"]
    except (ProgramError, SyntaxError, UnicodeError, RecursionError) as exc:
        item.update(status="invalid", error=str(exc)[:400])


def _start(task, run_id, generations, width, seed, seed_source=None):
    for value, lower, upper, field in [(generations, 1, 40, "generations"),
                                       (width, 1, 8, "width"), (seed, 0, 2**31 - 1, "seed")]:
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"{field} 要求 {lower}..{upper} 的整数")
    initial = task.seed_source if seed_source is None else seed_source
    if not isinstance(initial, str) or not 1 <= len(initial) <= 6000:
        raise ValueError("初始程序长度应为 1..6000 字符")
    base = {"id": "g00-seed", "generation": 0, "parent": None, "inspirations": [],
            "source": initial, "reason": "任务初始程序",
            "proposer": "task" if initial == task.seed_source else "client-seed"}
    _candidate(task, base, {})
    if base["status"] != "evaluated":
        raise ValueError(f"任务初始程序评测失败：{base.get('error', '')}")
    return {"schema": 1, "task": task.name, "fingerprint": task.fingerprint, "run_id": run_id,
            "generations": generations, "width": width, "seed": seed, "programs": [base],
            "batches": [], "final": None}


def _tell(state, task, ticket, candidates, proposer):
    if not isinstance(proposer, str) or not 1 <= len(proposer.strip()) <= 100:
        raise ValueError("请记录实际提案人或模型")
    if not isinstance(candidates, list) or len(candidates) != state["width"]:
        raise ValueError("每一代必须提交本次 ask 的全部槽位")
    for p in candidates:
        if (not isinstance(p, dict) or set(p) != {"slot", "source", "reason"}
                or type(p["slot"]) is not int or not isinstance(p["source"], str)
                or not 1 <= len(p["source"]) <= 6000 or not isinstance(p["reason"], str)
                or not 1 <= len(p["reason"].strip()) <= 600):
            raise ValueError("候选格式为 slot、source（1..6000 字符）和 reason（1..600 字符）")
    candidates = sorted(candidates, key=lambda p: p["slot"])
    if [p["slot"] for p in candidates] != list(range(1, state["width"] + 1)):
        raise ValueError("候选槽位缺失或重复")
    receipt = _digest([candidates, proposer])
    for batch in state["batches"]:
        if batch["ticket"] == ticket:
            if batch["receipt"] == receipt:
                return batch
            raise ValueError("该代已接受不同的提交")
    request = _next_batch(state, task)
    if request["ticket"] != ticket:
        raise ValueError("提案对应的 ask 已过期或不属于本次运行")
    generation = request["generation"]
    known = {p["code_hash"]: p["id"] for p in _valid(state)}
    results = []
    for p, slot in zip(candidates, request["slots"]):
        child = {"id": f"g{generation:02d}-s{p['slot']}", "generation": generation,
                 "parent": slot["parent"]["id"], "inspirations": [r["id"] for r in slot["inspirations"]],
                 "source": p["source"], "reason": p["reason"], "proposer": proposer}
        _candidate(task, child, known)
        state["programs"].append(child)
        results.append({k: child[k] for k in ("id", "parent", "status", "development", "error",
                                              "duplicate_of") if k in child})
    best = _valid(state)[0]
    batch = {"generation": generation, "ticket": ticket, "receipt": receipt, "results": results,
             "best_id": best["id"], "best_loss": best["development"]["loss"]}
    state["batches"].append(batch)
    return batch


def _archive_path(root, run_id):
    if not isinstance(run_id, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_id):
        raise ValueError("run_id 必须为 1..64 个字母、数字、下划线或连字符")
    parent = Path(root).expanduser().resolve() / "program-evolution"
    path = parent / (run_id + ".sqlite3")
    if parent.is_symlink() or any(Path(str(path) + ext).is_symlink()
                                  for ext in ("", "-journal", "-wal", "-shm")):
        raise ValueError("运行目录与程序库文件必须是普通路径")
    return path


def evolve(root: Path, run_id: str, stage: str, *, task: EvolutionTask | None = None,
           generations=6, width=3, seed=42, seed_source=None, ticket=None, candidates=None,
           proposer=None):
    """start/ask/tell/finish/report；开销受限的每代评测与状态更新一起提交或回滚。"""
    task = task if task is not None else builtin_task("bike-demand-24h")
    path = _archive_path(root, run_id)
    if stage not in ("start", "ask", "tell", "finish", "report"):
        raise ValueError(f"未知程序进化阶段 {stage!r}")
    if stage == "start":
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.is_file():
        raise ValueError("找不到程序库，请先 start")
    mode = "rwc" if stage == "start" else "rw"
    with closing(sqlite3.connect(f"{path.as_uri()}?mode={mode}", uri=True, timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE" if stage in ("start", "tell", "finish") else "BEGIN")
        if stage == "start":
            db.execute("CREATE TABLE IF NOT EXISTS archive (id INTEGER PRIMARY KEY, state TEXT NOT NULL)")
        row = db.execute("SELECT state FROM archive WHERE id = 1").fetchone()
        if row is None:
            if stage != "start":
                raise ValueError("程序库尚未初始化")
            state = _start(task, run_id, generations, width, seed, seed_source)
        else:
            state = json.loads(row[0])
        if state["task"] != task.name or state["fingerprint"] != task.fingerprint:
            raise ValueError("任务、数据或评测器版本已改变，请使用新的运行编号")
        if stage == "ask":
            return _next_batch(state, task)
        if stage == "report":
            return state
        if stage == "start":
            if (state["generations"], state["width"], state["seed"]) != (generations, width, seed):
                raise ValueError("现有运行的预算或随机种子不同")
            initial = task.seed_source if seed_source is None else seed_source
            if state["programs"][0]["source"] != initial:
                raise ValueError("现有运行采用了不同的初始程序")
            result = _overview(state)
        elif stage == "tell":
            result = _tell(state, task, ticket, candidates, proposer)
        else:
            if len(state["batches"]) != state["generations"]:
                raise ValueError("必须先完成已登记的代数，再开启留出集")
            if state["final"] is None:
                winner = _valid(state)[0]
                state["final"] = {"winner_id": winner["id"], **task.final_evaluation(winner["source"])}
            result = state["final"]
        db.execute("INSERT OR REPLACE INTO archive VALUES (1, ?)",
                   (json.dumps(state, ensure_ascii=False, allow_nan=False),))
        return result


def replay(archive: dict, *, task: EvolutionTask | None = None):
    """用冻结的模型输出重算全部代次；重新选择冠军后才评测留出集。"""
    task = builtin_task(archive["task"]) if task is None else task
    if (archive["task"] != task.name or archive["fingerprint"] != task.fingerprint
            or archive["schema"] != 1):
        raise ValueError("归档与当前评测器不匹配")
    state = _start(task, archive["run_id"], archive["generations"], archive["width"],
                   archive["seed"], archive["programs"][0]["source"])
    for generation in range(1, state["generations"] + 1):
        request = _next_batch(state, task)
        rows = [p for p in archive["programs"] if p["generation"] == generation]
        candidates = [{"slot": i, "source": p["source"], "reason": p["reason"]}
                      for i, p in enumerate(rows, 1)]
        if not rows:
            raise ValueError(f"缺少第 {generation} 代")
        _tell(state, task, request["ticket"], candidates, rows[0]["proposer"])
    best = _valid(state)[0]
    state["final"] = {"winner_id": best["id"], **task.final_evaluation(best["source"])}
    if state != archive:
        raise ValueError("重放与归档的源码、谱系、逐代结果或最终评测不一致")
    return {**_overview(state), "verified": True, "program_count": len(state["programs"]),
            "final": state["final"]}
