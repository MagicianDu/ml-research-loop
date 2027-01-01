"""对照实验考场的测试：答案藏得住，两边用同一把尺子。"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from benchmarks.graph_loop import arena  # noqa: E402

BASE = {"time": "日期", "late": [], "keys": [], "lead": 1, "under_cost": None, "over_cost": None, "capacity": None, "pool": None, "sold_out": None}


@pytest.fixture()
def daily(tmp_path):
    days = pd.date_range("2024-01-01", periods=60)
    frame = pd.DataFrame({"日期": days.strftime("%Y-%m-%d"), "雨": np.arange(60) % 7, "量": np.arange(60.0)})
    frame.to_csv(tmp_path / "d.csv", index=False)
    task = {**BASE, "name": "d", "target": "量", "kind": "number", "span": 7, "late": ["雨"], "eval": {"test_start": "2024-02-19", "n_rows": 11}}
    (tmp_path / "tasks.json").write_text(json.dumps([task], ensure_ascii=False), encoding="utf-8")
    return tmp_path, arena.tasks(tmp_path)["d"]


def test_contestants_never_see_the_answers(daily):
    folder, task = daily
    frame, mask = arena.split(folder, task)
    rows, seen = np.flatnonzero(mask), []

    def predict(model, history, ask):
        assert ask["量"].isna().all() and ask["雨"].isna().all()
        assert history["日期"].max() < ask["日期"].min()
        seen.append((len(history), len(ask)))
        return np.full(len(ask), history["量"].iloc[-1])

    program = SimpleNamespace(fit=lambda dev: len(dev), predict=predict)
    pred = arena.answer(task, program, frame[~mask], frame, rows, task["eval"]["test_start"])
    assert seen == [(49, 7), (56, 4)]
    assert arena.loss(task, frame, rows, pred) == pytest.approx(np.mean([*range(1, 8), *range(1, 5)]))


def test_results_that_take_days_are_hidden_but_readings_are_not(daily):
    """结果要等 5 天才知道的题：作答时最近 5 天的结果是空的，读数照给；几方拿到的开发数据也一样。"""
    folder, task = daily
    task = {**task, "wait": 5, "slow": ["倒计时"], "span": 1}
    frame, mask = arena.split(folder, task)
    frame["倒计时"], rows, seen = np.arange(60.0), np.flatnonzero(mask), []

    def predict(model, history, ask):
        assert history["量"].isna().tolist() == history["倒计时"].isna().tolist() == [False] * (len(history) - 5) + [True] * 5
        assert history["雨"].notna().all() and ask["量"].isna().all() and pd.Timestamp(history["日期"].max()) + pd.Timedelta(days=1) == pd.Timestamp(ask["日期"].iloc[0])
        seen.append(len(ask))
        return np.zeros(len(ask))
    dev = arena.known(task, frame, mask)
    assert dev["量"].isna().sum() == 5 and dev["雨"].notna().all() and frame["量"].notna().all()
    arena.answer(task, SimpleNamespace(fit=lambda dev: None, predict=predict), dev, frame, rows, task["eval"]["test_start"])
    assert seen == [1] * 11
    (train, late, start), = arena.rehearsal(task, dev)
    assert train["量"].isna().sum() == 5
    plain = {k: v for k, v in task.items() if k not in ("wait", "slow")}
    assert arena.known(plain, frame, mask)["量"].notna().all()


def test_our_side_gets_the_same_terms_when_results_take_days(tmp_path):
    from benchmarks.graph_loop import ours

    days, rng = pd.date_range("2024-01-01", periods=200), np.random.default_rng(0)
    frame = pd.concat([pd.DataFrame({"日期": days.strftime("%Y-%m-%d"), "设备": k, "振动": rng.normal(size=200), "十天内坏": rng.choice(["是", "否"], 200)}) for k in "甲乙丙丁"], ignore_index=True)
    task = {**BASE, "name": "m", "problem": "哪些设备快坏了", "target": "十天内坏", "kind": "rank", "keys": ["设备"], "span": 1, "wait": 10, "late": ["振动"], "capacity": 1, "pool": 4, "group": "日期"}
    problem = ours.define(task, frame)
    assert (problem.lead, problem.wait, problem.soon) == (11, 10, ("振动",))


def test_our_side_is_told_whose_record_each_row_is():
    """题面写明每一行说的是谁，几方都看得到，我方也照样填在确认页上。床位换了人就是另一份记录。"""
    from benchmarks.graph_loop import ours

    days, rng = pd.date_range("2024-01-01", periods=120), np.random.default_rng(0)
    frame = pd.concat([pd.DataFrame({"日期": days.strftime("%Y-%m-%d"), "床位": bed, "住客": [f"{bed}{i // 40}" for i in range(120)], "饭量": rng.normal(size=120).round(2)}) for bed in "甲乙丙"], ignore_index=True)
    task = {**BASE, "name": "k", "problem": "预测每位住客明天的饭量", "target": "饭量", "kind": "number", "keys": ["住客"], "span": 1}
    assert ours.define(task, frame).keys == ("住客",)
    assert ours.define({**task, "keys": ["床位", "住客"]}, frame).keys == ("床位", "住客")


def test_losses_match_their_definitions():
    frame = pd.DataFrame({"组": [1, 1, 1, 1, 2, 2, 2, 2], "量": [0, 10, 0, 30, 5, 0, 15, 0], "类": list("甲乙甲乙甲乙甲乙")})
    rows = np.arange(8)
    stock = {**BASE, "kind": "stock", "target": "量", "under_cost": 4, "over_cost": 1}
    assert arena.loss(stock, frame, np.array([0, 1]), np.array([3.0, 8.0])) == pytest.approx((3 + 4 * 2) / 2)
    assert arena.loss(stock, frame, np.array([0, 1]), np.array([3.0, 8.0]), truth=[3, 8]) == 0
    rank = {**BASE, "kind": "rank", "target": "量", "group": "组", "capacity": 1, "pool": 4}
    assert arena.loss(rank, frame, rows, frame["量"].to_numpy(float)) == pytest.approx((1 - 30 / 40 + 1 - 15 / 20) / 2)
    label = {**BASE, "kind": "class", "target": "类"}
    assert arena.loss(label, frame, rows, np.tile([0.5, 0.5], (8, 1))) == pytest.approx(np.log(2))
    assert arena.loss(stock, frame, np.array([0]), np.array([np.nan])) == float("inf")


def test_rehearsal_only_uses_the_past(daily):
    folder, task = daily
    frame, mask = arena.split(folder, task)
    dev = frame[~mask].reset_index(drop=True)
    for train, rows, start in arena.rehearsal(task, dev):
        assert train["日期"].max() < dev["日期"].iloc[rows].min() and pd.Timestamp(start) == pd.Timestamp(dev["日期"].iloc[rows[0]])


def test_batches_follow_the_data_interval():
    """每小时一条、一次定 4 小时，就该每 4 小时给一次最新记录，不是每 4 天。"""
    stamps = pd.date_range("2024-01-01", periods=48, freq="h")
    frame = pd.DataFrame({"时刻": np.repeat(stamps, 2), "量": 1.0})
    task = {**BASE, "kind": "number", "target": "量", "time": "时刻", "span": 4}
    got = arena.blocks(task, frame, np.arange(48, 96), "2024-01-02")
    assert [len(part) for _, part in got] == [8] * 6 and got[1][0] - got[0][0] == pd.Timedelta(hours=4)
    task["span"] = 24
    assert len(arena.blocks(task, frame, np.arange(96), "2024-01-01")) == 2


def test_rehearsal_skips_rows_without_a_result(daily):
    folder, task = daily
    frame, mask = arena.split(folder, task)
    dev = frame[~mask].reset_index(drop=True)
    program = SimpleNamespace(fit=lambda d: 0, predict=lambda m, h, ask: np.full(len(ask), h["量"].max()))
    whole = arena.practice(task, program, dev)
    dev.loc[len(dev) - 3, "量"] = np.nan
    assert np.isfinite(whole) and np.isfinite(arena.practice(task, program, dev))


def test_rehearsal_can_use_a_named_season(daily):
    folder, task = daily
    frame, mask = arena.split(folder, task)
    dev = frame[~mask].reset_index(drop=True)
    task["eval"].update(practice_start="2024-01-20", practice_end="2024-01-27")
    [(train, rows, _)] = arena.rehearsal(task, dev)
    assert train["日期"].max() == "2024-01-19" and list(dev["日期"].iloc[rows])[::6] == ["2024-01-20", "2024-01-26"]


def test_fair_score_averages_over_redrawn_results(tmp_path):
    (tmp_path / "answers").mkdir()
    frame = pd.DataFrame({"组": [1, 1, 2, 2], "量": [1.0, 2.0, 3.0, 4.0], "类": ["乙", "甲", "乙", "甲"]})
    rows, pred = np.array([1, 3]), np.array([2.0, 5.0])
    task = {**BASE, "name": "n", "kind": "number", "target": "量"}
    assert arena.fair(tmp_path, task, frame, rows, pred) is None
    np.savez(tmp_path / "answers" / "n_draws.npz", row_id=[3, 1], draws=np.array([[5.0, 7.0], [2.0, 0.0]]))
    assert arena.fair(tmp_path, task, frame, rows, pred) == pytest.approx(1.0)
    label = {**BASE, "name": "c", "kind": "class", "target": "类"}
    np.savez(tmp_path / "answers" / "c_draws.npz", row_id=[1, 3], draws=np.array([["甲", "乙"], ["甲", "甲"]]))
    sure = np.tile([0.2, 0.8], (2, 1))
    names = arena.classes(label, frame)
    hit = {"甲": sure[0][names.index("甲")], "乙": sure[0][names.index("乙")]}
    assert arena.fair(tmp_path, label, frame, rows, sure) == pytest.approx(-(3 * np.log(hit["甲"]) + np.log(hit["乙"])) / 4)
    assert frame["类"].tolist() == ["乙", "甲", "乙", "甲"]


def test_rival_rooms_hold_no_exam_rows_and_start_from_a_working_program(daily, tmp_path):
    from benchmarks.graph_loop import rival_openevolve

    folder, task = daily
    book = json.loads((folder / "tasks.json").read_text(encoding="utf-8"))
    book[0].update(loss="absolute error", oracle_loss=0.123, naive_loss=4.56, true_target_file="data/answers/secret.csv", naive_rule="同一天")
    book[0]["eval"]["practice_start"], book[0]["eval"]["practice_end"] = "2024-02-05", "2024-02-12"
    (folder / "tasks.json").write_text(json.dumps(book, ensure_ascii=False), encoding="utf-8")
    rival_openevolve.prepare(folder, tmp_path / "rooms", 3)
    out = tmp_path / "rooms/d"
    text = "".join(p.read_text(encoding="utf-8", errors="ignore") for p in out.rglob("*") if p.is_file())  # 里面可能有 Python 自己存的编译缓存，不是文字
    assert "2024-02-19" not in text and "2024-02-18" in text  # 考题从 2 月 19 日开始
    assert not any(w in text for w in ("0.123", "4.56", "secret", "oracle_loss\"", "test_start\": \"2024"))
    assert len(pd.read_csv(out / "grader/dev.csv")) == 49 and "2024-02-05" in (out / "task.json").read_text(encoding="utf-8")
    config = json.loads((out / "config.yaml").read_text(encoding="utf-8"))
    assert "雨" in config["prompt"]["system_message"] and config["max_iterations"] == 3
    assert not (out / "log").exists()  # 定尺子的那一次不占它的机会
    space = {}
    exec((out / "initial_program.py").read_text(encoding="utf-8"), space)
    dev = pd.read_csv(out / "grader/dev.csv")
    assert np.isfinite(space["predict"](space["fit"](dev), dev, dev.tail(3))).all()


def test_rivals_are_told_which_results_are_still_open(daily, tmp_path):
    """结果要等的题：对手拿到的开发数据里最近几期的结果是空的，题面也说清楚为什么空、哪些列照给。"""
    from benchmarks.graph_loop import rival_openevolve

    folder, _ = daily
    book = json.loads((folder / "tasks.json").read_text(encoding="utf-8"))
    book[0].update(loss="absolute error", wait=5, span=1)
    (folder / "tasks.json").write_text(json.dumps(book, ensure_ascii=False), encoding="utf-8")
    rival_openevolve.prepare(folder, tmp_path / "rooms", 3)
    out = tmp_path / "rooms/d"
    dev = pd.read_csv(out / "grader/dev.csv")
    assert dev["量"].isna().tolist() == [False] * 44 + [True] * 5 and dev["雨"].notna().all()
    assert "最近 5 期的结果是空的" in json.loads((out / "config.yaml").read_text(encoding="utf-8"))["prompt"]["system_message"]
    assert "最近 5 期的结果是空的" in (out / "waiting.txt").read_text(encoding="utf-8")
