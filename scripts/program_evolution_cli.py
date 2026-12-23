"""程序进化的命令行入口。默认沿用当前 Codex/Claude 会话作为提案模型。"""

import json
import sqlite3
import sys
from pathlib import Path

from lib.program_evolution import builtin_task, evolve, replay


def add_commands(commands):
    parser = commands.add_parser("evolve", help="演化可执行程序并评测保留集")
    stages = parser.add_subparsers(dest="evolution_stage", required=True)
    for name in ("start", "ask", "tell", "finish", "report", "drive", "replay"):
        stage = stages.add_parser(name)
        if name == "replay":
            stage.add_argument("--archive", type=Path, required=True)
            continue
        stage.add_argument("--runtime-root", type=Path, required=True)
        stage.add_argument("--run-id", required=True)
        if name == "start":
            stage.add_argument("--generations", type=int, default=6)
            stage.add_argument("--width", type=int, default=3)
            stage.add_argument("--seed", type=int, default=42)
            stage.add_argument("--seed-file", type=Path, help="可选的初始预测函数源码")
        if name == "tell":
            stage.add_argument("--batch-file", required=True, help="提交 JSON 文件，- 表示标准输入")
        if name == "drive":
            stage.add_argument("--provider", choices=("openai", "minimax"), required=True)
            stage.add_argument("--model", help="默认沿用该提供方在项目中的模型设置")


def _drive(args):
    from lib.llm_providers import MiniMaxProvider, OpenAIProvider
    cls = {"minimax": MiniMaxProvider, "openai": OpenAIProvider}[args.provider]
    provider = cls(model=args.model) if args.model else cls()
    task = builtin_task("bike-demand-24h")
    run = (args.runtime_root, args.run_id)
    state = evolve(*run, "report", task=task)
    for _ in range(len(state["batches"]), state["generations"]):
        request = evolve(*run, "ask", task=task)
        prompt = (json.dumps(request, ensure_ascii=False) +
                  '\n每个槽位从其父程序出发，参考提供的其他程序和误差反馈。'
                  '只返回 JSON 数组，每项含 slot、完整函数 source 和改动理由 reason。')
        response = provider.generate(prompt, system="你负责给可执行程序提出下一代源码。",
                                     max_tokens=min(8000, 1500 * state["width"])).strip()
        if response.startswith("```") and response.endswith("```"):
            response = response.split("\n", 1)[-1].rsplit("```", 1)[0]
        evolve(*run, "tell", task=task, ticket=request["ticket"],
               candidates=json.loads(response), proposer=provider.name)
    return evolve(*run, "finish", task=task)


def run_command(args):
    try:
        stage = args.evolution_stage
        if stage == "replay":
            result = replay(json.loads(args.archive.read_text(encoding="utf-8")))
        elif stage == "drive":
            result = _drive(args)
        else:
            extra = {}
            if stage == "start":
                extra = {key: getattr(args, key) for key in ("generations", "width", "seed")}
                if args.seed_file is not None:
                    extra["seed_source"] = args.seed_file.read_text(encoding="utf-8")
            if stage == "tell":
                raw = sys.stdin.read() if args.batch_file == "-" else Path(args.batch_file).read_text(encoding="utf-8")
                batch = json.loads(raw)
                extra = {key: batch[key] for key in ("ticket", "candidates", "proposer")}
            result = evolve(args.runtime_root, args.run_id, stage, **extra)
    except (ValueError, KeyError, OSError, RuntimeError, sqlite3.Error) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0
