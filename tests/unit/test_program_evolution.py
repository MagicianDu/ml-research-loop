import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from lib.array_program import ProgramError
from lib.benchmarks import bike_demand
from lib.benchmarks.bike_demand import BikeDemand, HEADER, SEED
from lib.mcp_service import MCPToolError, program_evolution_tool, tool_definitions
from lib.program_evolution import evolve, replay
from scripts import cli


ARCHIVE = Path(__file__).resolve().parents[2] / "docs/evidence/program-evolution-bike-20261130/archive.json"


@pytest.fixture
def bike_fixture(tmp_path, monkeypatch):
    """使用规则生成的时序覆盖工作日和周末，常规测试不读取实验原始数据。"""
    from datetime import date, timedelta
    from zipfile import ZipFile

    path = tmp_path / "synthetic.zip"
    start = date(2011, 1, 1)
    days = [start + timedelta(days=i) for i in range(731)]
    with ZipFile(path, "x") as z:
        z.writestr("day.csv", "dteday,workingday\n" + "".join(
            f"{d},{int(d.weekday() < 5)}\n" for d in days
        ))
        z.writestr("hour.csv", "dteday,hr,cnt\n" + "".join(
            f"{d},{h},{10 + h + 50 * d.weekday() + (d.toordinal() % 13)}\n"
            for d in days for h in range(24)
        ))
    monkeypatch.setattr(bike_demand, "DATA_FILE", path)
    monkeypatch.setattr(bike_demand, "DATA_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())


def test_missing_or_changed_data_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / "missing.zip"
    monkeypatch.setattr(bike_demand, "DATA_FILE", path)
    with pytest.raises(ValueError, match="缺少 UCI"):
        evolve(tmp_path, "no-data", "start")
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="校验失败"):
        evolve(tmp_path, "no-data", "start")
    assert not (tmp_path / "program-evolution").exists()


def candidate(slot, body):
    return {"slot": slot, "source": HEADER + "    return " + body + "\n", "reason": "测试候选"}


def test_batch_is_atomic_and_idempotent_across_workers(bike_fixture, tmp_path):
    run = (tmp_path, "test-run")
    evolve(*run, "start", generations=2, width=3)
    first = evolve(*run, "ask")
    assert first == evolve(*run, "ask")
    with pytest.raises(ValueError, match="留出集"):
        evolve(*run, "finish")
    payload = dict(ticket=first["ticket"], proposer="test",
                   candidates=[candidate(1, "lag(168)"), candidate(2, "lag(24)"),
                               candidate(3, "lag(0)")])
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(lambda _: evolve(*run, "tell", **payload), range(2))
    assert a == b
    assert [p["status"] for p in a["results"]] == ["evaluated", "duplicate", "invalid"]
    assert "24" in a["results"][2]["error"]
    with pytest.raises(ValueError, match="不同的提交"):
        evolve(*run, "tell", **{**payload, "proposer": "conflict"})
    second = evolve(*run, "ask")
    assert second["slots"][0]["parent"]["id"] == "g01-s1"
    assert second["slots"][0]["inspirations"][0]["id"] == "g00-seed"
    assert "holdout" not in json.dumps(second)
    with pytest.raises(ValueError, match="过期"):
        evolve(*run, "tell", **{**payload, "ticket": "stale"})
    state = evolve(*run, "report")
    assert len(state["batches"]) == 1 and len(state["programs"]) == 4


def test_evaluator_failure_rolls_back_partial_batch(bike_fixture, tmp_path):
    class Interrupted(BikeDemand):
        def evaluate(self, source):
            if "lag(48)" in source:
                raise RuntimeError("interrupted")
            return super().evaluate(source)

    run = (tmp_path, "resume")
    evolve(*run, "start", width=2)
    request = evolve(*run, "ask")
    payload = dict(ticket=request["ticket"], proposer="test",
                   candidates=[candidate(1, "lag(168)"), candidate(2, "lag(48)")])
    with pytest.raises(RuntimeError, match="interrupted"):
        evolve(*run, "tell", task=Interrupted(), **payload)
    assert evolve(*run, "ask") == request
    assert len(evolve(*run, "report")["programs"]) == 1
    assert evolve(*run, "tell", **payload)["generation"] == 1


@pytest.mark.parametrize("body", ["lag(23)", "lag(673)", "lag(hour)", "worked(0)", "missing",
                                 "lag(24) / 0", "complex(2)", "lag(24)[0]"])
def test_invalid_programs_cannot_read_unavailable_features(bike_fixture, body):
    with pytest.raises(ProgramError):
        BikeDemand().evaluate(candidate(1, body)["source"])


def test_forecast_uses_clock_time_and_only_history(bike_fixture, tmp_path):
    task = BikeDemand()
    rows = task.development[:1]
    i = rows[0]
    original = task._predict(SEED, rows).copy()
    _, filled, _ = task.series
    filled[i-23:] = 9999
    np.testing.assert_array_equal(task._predict(SEED, rows), original)
    filled[i-24] = 4321
    assert task._predict(SEED, rows)[0] == 4321
    seed = candidate(1, "lag(168)")["source"]
    evolve(tmp_path, "custom", "start", seed_source=seed)
    assert evolve(tmp_path, "custom", "ask")["slots"][0]["parent"]["source"] == seed
    with pytest.raises(ValueError, match="初始程序"):
        evolve(tmp_path, "custom", "start", seed_source=SEED)


def test_cli_and_mcp_share_archive_and_frozen_winner(bike_fixture, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ML_RESEARCH_LOOP_ALLOWED_ROOTS", str(tmp_path))
    run = ["--runtime-root", str(tmp_path), "--run-id", "cross-client"]
    assert cli.main(["evolve", "start", *run, "--width", "1", "--generations", "1"]) == 0
    capsys.readouterr()
    common = {"runtime_root": str(tmp_path), "run_id": "cross-client"}
    assert "program_evolution" in {p["name"] for p in tool_definitions()}
    request = program_evolution_tool({**common, "stage": "ask"})
    payload = {"ticket": request["ticket"], "proposer": "fixture", "candidates": [candidate(1, "lag(168)")]}
    batch = tmp_path / "submit.json"
    batch.write_text(json.dumps(payload))
    assert cli.main(["evolve", "tell", *run, "--batch-file", str(batch)]) == 0
    finished = program_evolution_tool({**common, "stage": "finish"})
    assert finished["winner_id"] == "g01-s1"
    assert "holdout" in finished
    assert finished == program_evolution_tool({**common, "stage": "finish"})
    with pytest.raises(MCPToolError):
        program_evolution_tool({**common, "stage": "ask"})
    with pytest.raises(MCPToolError):
        program_evolution_tool({**common, "run_id": "../outside", "stage": "start"})


def test_provider_driver_uses_the_sampled_programs(bike_fixture, tmp_path, monkeypatch):
    from lib.llm_providers import OpenAIProvider
    prompts = []

    def generate(self, prompt, **kwargs):
        prompts.append(prompt)
        return json.dumps([candidate(1, "lag(168)" if len(prompts) == 1 else "lag(336)")])

    monkeypatch.setattr(OpenAIProvider, "generate", generate)
    run = (tmp_path, "provider")
    evolve(*run, "start", width=1, generations=2)
    assert cli.main(["evolve", "drive", "--runtime-root", str(tmp_path), "--run-id", "provider",
                     "--provider", "openai", "--model", "test-model"]) == 0
    assert len(prompts) == 2 and "g01-s1" in prompts[1]
    assert evolve(*run, "report")["programs"][-1]["proposer"] == "OpenAIProvider(test-model)"


def test_custom_task_can_replay_without_the_builtin_evaluator(tmp_path):
    class Task:
        name, fingerprint, instructions = "custom", "v1", "返回更小的常数"
        seed_source = "def score():\n    return 3\n"

        def evaluate(self, source):
            return {"loss": {"def score():\n    return 2\n": 2, self.seed_source: 3}[source]}

        def final_evaluation(self, source):
            return {"heldout_loss": self.evaluate(source)["loss"] + 1}

    task = Task()
    run = (tmp_path, "custom-task")
    evolve(*run, "start", task=task, width=1, generations=1)
    ask = evolve(*run, "ask", task=task)
    evolve(*run, "tell", task=task, ticket=ask["ticket"], proposer="fixture",
           candidates=[{"slot": 1, "source": "def score():\n    return 2\n", "reason": "减一"}])
    evolve(*run, "finish", task=task)
    assert replay(evolve(*run, "report", task=task), task=task)["final"]["heldout_loss"] == 3


@pytest.mark.skipif(not bike_demand.DATA_FILE.exists(), reason="真实数据回放需要单独准备 UCI 压缩包")
def test_archived_model_outputs_reproduce_all_scores_and_lineage():
    saved = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    result = replay(saved)
    assert result["verified"] and result["program_count"] == 19
    assert result["final"]["winner_id"] == "g06-s1"
    saved["programs"][-1]["parent"] = "wrong"
    with pytest.raises(ValueError, match="不一致"):
        replay(saved)
