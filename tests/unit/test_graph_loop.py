"""图引擎的单元测试。只用很小的模拟数据，不联网，不调用大模型。"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from lib.graph_loop import newpart  # noqa: E402
from lib.graph_loop.advisor import Advisor, context, parse  # noqa: E402
from lib.graph_loop.board import Board  # noqa: E402
from lib.graph_loop.evolve import Evolution, Options  # noqa: E402
from lib.graph_loop.experience import Experience  # noqa: E402
from lib.graph_loop.graph import Graph  # noqa: E402
from lib.graph_loop.judge import Judge, JudgeError, Register  # noqa: E402
from lib.graph_loop.parts import Fitted, change, digest, fit, make  # noqa: E402
from lib.graph_loop.problem import Problem, confirm, understand  # noqa: E402
from lib.graph_loop.profile import analyze  # noqa: E402
from lib.graph_loop.project import Project  # noqa: E402
from lib.graph_loop.propose import candidates  # noqa: E402
from lib.graph_loop.table import TableError, as_time, read_table  # noqa: E402


def shop(days=150, seed=0, capped=False):
    rng, rows = np.random.default_rng(seed), []
    for name, level in (("东店", 30), ("西店", 60)):
        for i, day in enumerate(pd.date_range("2024-01-01", periods=days)):
            promo = int(rng.random() < 0.12)
            need = rng.poisson(level * (1.4 if day.day_of_week >= 5 else 1) * (1.7 if promo else 1))
            stock = int(level * 1.3) if capped else 10**6
            rows.append((day.strftime("%Y-%m-%d"), name, promo, round(rng.normal(20, 4), 1), min(need, stock), "是" if need > stock else "否"))
    return pd.DataFrame(rows, columns=["日期", "门店", "促销", "实际气温", "销量", "卖断货"])


def people(n=700, seed=1):
    rng = np.random.default_rng(seed)
    visits, gap = rng.poisson(5, n), rng.exponential(20, n).round()
    left = rng.random(n) < 1 / (1 + np.exp(1.2 + 0.4 * visits - 0.07 * gap))
    return pd.DataFrame({"会员编号": [f"M{i}" for i in range(n)], "到店次数": visits, "多久没来": gap, "是否流失": np.where(left, "是", "否")})


def number(**more):
    return Problem(**{"sentence": "", "kind": "number", "target": "销量", "time": "日期", "keys": ("门店",), "late": ("实际气温", "卖断货"), **more})


FAST = Options(seconds=60, generations=3, width=4, workers=2)
WRITE = replace(FAST, programs=1, propose=False, rounds=0)  # 只写一个办法，不提方案、不育种


# ---- 读表 ----
def test_reads_gbk_csv_and_thousands():
    frame = read_table("日期,销量\n2024/1/1,\"1,200\"\n2024/1/2,900\n".encode("gb18030"))
    assert frame["销量"].tolist() == [1200, 900]
    assert as_time(frame["日期"]).dt.day.tolist() == [1, 2]


def test_reads_minimal_xlsx_with_excel_dates():
    cells = '<row><c r="A1" t="inlineStr"><is><t>日期</t></is></c><c r="B1" t="inlineStr"><is><t>销量</t></is></c></row>'
    cells += "".join(f'<row><c r="A{i}"><v>{45290 + i}</v></c><c r="B{i}"><v>{i}</v></c></row>' for i in range(2, 6))
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as book:
        book.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>{cells}</sheetData></worksheet>')
    frame = read_table(raw.getvalue())
    assert str(frame["日期"].iloc[0].date()) == "2024-01-01" and frame["销量"].sum() == 14


@pytest.mark.parametrize("raw, word", [(b"", "没有数据"), (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1xx", "xlsx"), (b"PK\x03\x04broken", "打不开")])
def test_bad_tables_explain_themselves(raw, word):
    with pytest.raises((TableError, ValueError)) as err:
        read_table(raw)
    assert word in str(err.value) or raw == b""


def test_repeated_column_names_are_kept_apart():
    assert read_table("甲,甲\n1,2\n".encode()).columns.is_unique


def test_plain_ids_are_not_dates():
    assert as_time(pd.Series(["A01", "B02"])) is None and as_time(pd.Series([1.5, 2.5])) is None
    assert as_time(pd.Series([20240131, 20240201])).dt.month.tolist() == [1, 2]


# ---- 理解问题 ----
def test_understands_stock_sentence():
    draft, asks = understand("我们门店总是断货又积压，想知道明天该备多少货", shop(capped=True))
    assert (draft.kind, draft.target, draft.time, draft.keys, draft.soldout) == ("stock", "销量", "日期", ("门店",), "卖断货")
    assert "实际气温" in draft.late and "促销" not in draft.late
    assert {"lead", "span", "late", "under", "soldout"} <= {q["id"] for q in asks} and all(q["why"] for q in asks)


def test_understands_churn_and_list():
    draft, _ = understand("想知道哪些会员会不会流失", people())
    assert (draft.kind, draft.target, draft.positive) == ("class", "是否流失", "是") and "会员编号" in draft.drop
    ranked, _ = understand("只能打 50 个电话，先打给谁", people())
    assert ranked.kind == "rank" and ranked.capacity == 50


def test_rare_cases_are_not_silently_ignored():
    frame = people().assign(是否流失=lambda d: ["是" if i % 12 == 0 else "否" for i in range(len(d))])
    draft, asks = understand("会不会流失", frame)
    assert draft.under == 11 and "late" in {q["id"] for q in asks}


def test_changing_the_target_hides_the_old_one():
    frame = shop().assign(客流=100)
    draft, _ = understand("明天销量多少", frame)
    assert "销量" in confirm(draft, {"target": "实际气温"}, frame).late


def test_unknown_columns_default_to_unknown():
    frame = shop().assign(神秘数=1.0 * np.arange(300))
    assert "神秘数" in understand("明天卖多少", frame)[0].late


@pytest.mark.parametrize("answers", [{"lead": 0}, {"lead": "很多"}, {"under": -1}, {"target": "没有这列"}, {"oops": 1}, {"kind": "magic"}])
def test_bad_answers_are_refused(answers):
    frame = shop()
    with pytest.raises(TableError):
        confirm(understand("明天卖多少", frame)[0], answers, frame)


# ---- 不偷看 ----
@pytest.mark.parametrize("lead, span", [(1, 1), (3, 1), (1, 7), (2, 5)])
def test_history_never_crosses_the_decision_moment(lead, span):
    frame, p = shop(), number(lead=lead, span=span)
    board = Board(frame, p)
    assert board.gap.min() == lead and board.gap.max() == lead + span - 1
    row = int(np.flatnonzero(board.gap == lead + span - 1)[-1])
    changed = board.frame.copy()
    after = board.t > board.t[row] - board.gap[row]
    changed.loc[after, "销量"] = 10**6
    changed.loc[after, "实际气温"] = -999
    other = Board(changed, p, vocab=board.vocab)
    for name in board.available():
        np.testing.assert_array_equal(board.block(name)[1][row], other.block(name)[1][row])


def test_peeking_lag_raises():
    board = Board(shop(), number(lead=3))
    with pytest.raises(ValueError):
        board._at(board._main(), board.series, 2)


def test_training_stops_before_the_decision_moment():
    judge = Judge(shop(), number(lead=2, span=7))
    for train, val in judge.folds:
        assert judge.dev.t[train].max() <= judge.dev.t[val].min() - 2
    assert judge.dev.t.max() < judge.cut and judge.final_mask.sum() > 0


def test_final_rows_never_enter_the_development_board():
    judge = Judge(people(), Problem("", "class", "是否流失", drop=("会员编号",), positive="是"))
    used = set(judge.dev.frame["会员编号"])
    assert not used & set(judge._all.loc[judge.final_mask, "会员编号"])


def test_same_entity_stays_together():
    frame = people().assign(客户=lambda d: "K" + (np.arange(len(d)) // 7).astype(str)).drop(columns="会员编号")
    judge = Judge(frame, Problem("", "class", "是否流失", drop=("客户",), positive="是"))
    for train, val in judge.folds:
        assert not set(judge.dev.frame["客户"].iloc[train]) & set(judge.dev.frame["客户"].iloc[val])


# ---- 裁判 ----
def test_selfcheck_catches_a_broken_scorer(monkeypatch):
    judge = Judge(shop(), number())
    assert all(r["ok"] for r in judge.selfcheck())
    monkeypatch.setattr(judge, "rows", lambda pred, board, idx, fold=None: -np.abs(board.y[idx] - pred))
    with pytest.raises(JudgeError):
        judge.selfcheck()


def test_selfcheck_catches_a_leaking_feature(monkeypatch):
    judge = Judge(shop(), number())
    monkeypatch.setattr(Board, "_b_cal", lambda self: [("偷看", np.roll(self.y, -1))])
    judge.dev._cache.clear()
    judge.vocab.get("shape", {}).clear()
    with pytest.raises(JudgeError):
        judge.selfcheck()


def test_answer_hidden_in_two_columns_is_flagged():
    rng = np.random.default_rng(0)
    price, sold = rng.uniform(5, 50, 900), rng.integers(1, 60, 900)
    frame = pd.DataFrame({"价格": price, "收入": price * sold, "面积": rng.random(900), "件数": sold})
    judge = Judge(frame, Problem("", "number", "件数"))
    assert set(judge.suspicious()) == {"价格", "收入"}
    assert not Judge(frame.drop(columns="收入"), Problem("", "number", "件数")).suspicious()


def test_noise_rarely_passes_the_gate():
    judge, rng, wrong = Judge(shop(), number()), np.random.default_rng(0), 0
    blocks = np.repeat(np.arange(30), 8)
    for _ in range(200):
        day = np.repeat(rng.normal(size=(30, 12)), 8, axis=0)
        old = 5 + rng.normal(size=240)
        wrong += any(judge.compare(old, old + day[:, i] + rng.normal(size=240) * 0.2, blocks, tries=12)["better"] for i in range(12))
    assert wrong / 200 < 0.17


def test_final_looks_are_counted_by_row_across_projects(tmp_path):
    register = Register(tmp_path / "finals.sqlite3")
    first = Judge(shop(), number(), register=register)
    recipe = make("linear", ["raw", "cal"])
    assert first.accept(recipe, {}, "a")["seen"]["times"] == 0
    assert first.accept(recipe, {}, "a")["seen"]["times"] == 0
    again = Judge(shop().iloc[4:], number(), register=Register(tmp_path / "finals.sqlite3"))
    assert again.accept(recipe, {}, "b")["seen"]["times"] == 1


def test_sold_out_days_raise_the_estimate_of_demand():
    p = number(kind="stock", late=("实际气温", "卖断货"), under=3.0)
    blind, aware = Judge(shop(capped=True), p), Judge(shop(capped=True), replace(p, soldout="卖断货"))
    assert aware.dev.y[aware.dev.capped].mean() > blind.dev.y[aware.dev.capped].mean() * 1.05
    assert np.array_equal(aware.dev.y[~aware.dev.capped], blind.dev.y[~aware.dev.capped])


def test_list_length_scales_with_the_group():
    judge = Judge(people(1500), Problem("", "rank", "是否流失", drop=("会员编号",), positive="是", capacity=200, pool=2000))
    val = judge.folds[0][1]
    y = judge.dev.y[val]
    best = 1 - judge.rows(y, judge.dev, val).mean()
    assert judge.share() == 0.1 and best == pytest.approx(min(1, 0.1 / y.mean()), abs=0.12)


# ---- 配方 ----
def test_recipe_identity_and_unknown_fields():
    a = make("boost", ["raw"])
    assert digest(a) == digest(change(a)) != digest(change(a, y="log"))
    with pytest.raises(ValueError):
        make("boost", ["raw"], magic=1)


@pytest.mark.parametrize("model", ["rule", "linear", "curve", "near", "forest", "boost", "kernel"])
@pytest.mark.parametrize("kind", ["number", "stock", "class", "rank"])
def test_every_model_runs_on_every_kind(model, kind):
    if kind in ("number", "stock"):
        p, frame = number(kind=kind, under=3.0 if kind == "stock" else 1.0), shop(100)
    else:
        p, frame = Problem("", kind, "是否流失", drop=("会员编号",), positive="是", capacity=30, pool=300), people(400)
    judge = Judge(frame, p)
    train, val = judge.folds[-1]
    pred = fit(make(model, [] if model == "rule" else ["raw"]), judge.dev, train).predict(judge.dev, val)
    assert np.isfinite(pred).all() and len(pred) == len(val)
    if kind == "class":
        np.testing.assert_allclose(pred.sum(1), 1)


def test_unseen_categories_and_blanks_do_not_crash():
    judge = Judge(shop(), number())
    model = fit(make("boost", ["raw", "cal", "level"]), judge.dev, judge.folds[-1][0])
    odd = shop(20).assign(门店="新店", 促销=np.nan)
    assert np.isfinite(model.predict(Board(odd, judge.problem, vocab=judge.vocab), np.arange(5))).all()


# ---- 演化 ----
def run(judge, **more):
    events = []
    _, info = analyze(judge)
    evolution = Evolution(judge, info, options=FAST, sink=lambda e, v: events.append((e, v)), **more)
    evolution.run(candidates(judge, info))
    return evolution, events


def test_evolution_forks_merges_and_records_reasons():
    judge = Judge(shop(260), number())
    evolution, events = run(judge)
    versions = evolution.versions.values()
    assert evolution.champion.loss < evolution.rule.loss
    assert max(v.gen for v in versions) >= 2 and len({v.line for v in versions}) >= 4
    assert all(v.status != "测试中" and v.reason for v in versions)
    assert any(v.status == "停" for v in versions) and any(len(v.parents) > 1 for v in versions)
    assert {"version", "decision", "diagnosis", "generation"} <= {e for e, _ in events}
    parents = {p for v in versions for p in v.parents}
    assert parents <= set(evolution.versions)


def test_pure_noise_does_not_look_like_a_discovery():
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(rng.normal(size=(500, 5)), columns=list("甲乙丙丁戊")).assign(结果=rng.normal(size=500))
    judge = Judge(frame, Problem("", "number", "结果"))
    evolution, _ = run(judge)
    accepted = judge.accept(evolution.champion.recipe, {"rule": judge.simple()}, "x")
    assert not accepted["versus"]["rule"]["better"]


def test_experience_changes_the_order_but_ignores_own_project(tmp_path):
    book = Experience(tmp_path / "e.sqlite3")
    where = {"kind": "number", "time": 1, "size": "少"}
    for i in range(6):
        book.learn(f"p{i}", where, "boost", "变换:log", True, 0.1 + i / 100)
        book.learn(f"p{i}", where, "boost", "近期加权", False, -0.1 - i / 100)
    good, text = book.prior("new", where, "boost", "变换:log")
    assert good > 1.5 > 0.6 > book.prior("new", where, "boost", "近期加权")[0] and "100%" in text
    assert book.prior("new", where, "boost", "没试过")[0] == 1
    frozen = Experience(tmp_path / "e.sqlite3", frozen=True)
    frozen.learn("z", where, "boost", "变换:log", True, 0.5)
    assert frozen.size()[0] == 6


# ---- 图和回退 ----
@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    home = tmp_path_factory.mktemp("home")
    raw = shop(200, capped=True).to_csv(index=False).encode()
    project = Project.create(home, "门店总是断货又积压，想知道明天该备多少货", raw, "门店.csv")
    project.start({"under": 4}, options=FAST, wait=True)
    assert project.state["branches"]["第一次"]["status"] == "完成", project.state["branches"]["第一次"]["message"]
    return home, project


def test_project_result_is_explained(finished):
    _, project = finished
    r = project.state["branches"]["第一次"]["result"]
    assert r["headline"] and r["path"] and r["how"] and "现在" in "".join(r["lines"])
    view = project.graph.view()
    ids = {n["id"] for n in view["nodes"]}
    assert all(e["from"] in ids and e["to"] in ids for e in view["edges"])
    assert {"描述问题", "定义问题", "分析数据", "测试办法", "候选方案", "版本", "验收", "可用的结果"} == {n["step"] for n in view["nodes"]}
    assert "recipe" not in json.dumps([n["data"] for n in view["nodes"] if n["step"] == "版本"]) and project.graph.check()


def test_accepted_score_is_kept_apart_from_the_later_update(finished):
    """验收成绩是更新之前测的，要写明白；图上先有验收，再有加入最新数据后的版本，最后才是可用的结果。"""
    _, project = finished
    branch = project.state["branches"]["第一次"]
    nodes = {n["step"]: n for n in project.graph.view()["nodes"]}
    assert "最新记录" in branch["result"]["lines"][-1] and branch["whole"] is True
    assert branch["result"]["loss"] == nodes["验收"]["data"]["loss"]
    late = [n for n in project.graph.view()["nodes"] if n["step"] == "版本" and n["data"]["move"] == "加入最新数据"]
    assert late and min(n["data"]["gen"] for n in late) == nodes["验收"]["data"]["gen"] + 1
    assert nodes["可用的结果"]["seq"] == max(n["seq"] for n in project.graph.view()["nodes"])
    into = {e["to"]: e["from"] for e in project.graph.view()["edges"]}
    assert into[nodes["可用的结果"]["id"]] == branch["champion"] != into[nodes["验收"]["id"]], "终点要连到真正交付的那个版本"


def test_update_that_fails_leaves_the_accepted_version(tmp_path, monkeypatch):
    from lib.graph_loop import project as home

    def broken(self, judge, info):
        raise ValueError("坏了")
    monkeypatch.setattr(home.Evolution, "renew", broken)
    project = Project.create(tmp_path, "预测明天每个门店的销量", shop(150).to_csv(index=False).encode(), "店.csv")
    project.start({"late": ["实际气温", "卖断货"], "kind": "number", "target": "销量"}, options=replace(FAST, generations=1), wait=True)
    now = project.state["branches"]["第一次"]
    assert now["status"] == "完成" and now["champion"] and now["whole"] is False and any("验收过的版本" in w for w in now["result"]["warnings"])
    step = {n["id"]: n["step"] for n in project.graph.view()["nodes"]}
    assert [step[e["from"]] for e in project.graph.view()["edges"] if step[e["to"]] == "可用的结果"] == ["验收"]


def test_going_back_keeps_the_old_branch(finished):
    home, project = finished
    before = dict(project.state["branches"]["第一次"]["result"])
    old = [n for n in project.graph.view()["nodes"] if n["step"] == "版本" and n["data"]["gen"] == 1 and n["data"]["line"] == "linear"][0]
    name = project.back(old["id"], "use", options=FAST, wait=True)
    assert project.state["branches"][name]["status"] == "完成", project.state["branches"][name]["message"]
    champion = project.graph.nodes[project.state["branches"][name]["champion"]]
    assert old["id"] in champion["parents"] and champion["data"]["recipe"]["model"] == "linear"
    assert project.state["branches"]["第一次"]["result"] == before
    assert project.state["branches"][name]["result"]["seen"]["times"] >= 1
    define = next(r for r in project.graph.order if project.graph.nodes[r]["step"] == "定义问题")
    other = project.back(define, "redefine", answers={"span": 7}, options=FAST, wait=True)
    fresh = project.state["branches"][other]
    assert fresh["status"] == "完成" and fresh["refs"]["P"] != project.state["branches"]["第一次"]["refs"]["P"]
    assert define in project.graph.nodes[fresh["refs"]["P"]]["parents"]
    assert Project(home, project.name).graph.check()


def test_changing_the_problem_invalidates_everything_after_it(finished):
    _, project = finished
    refs = project.state["branches"]["第一次"]["refs"]
    hit = project.graph.affected(refs["P"])
    assert refs["D"] in hit and refs["X"] in hit and project.state["branches"]["第一次"]["champion"] in hit


def test_scoring_a_new_table(finished):
    _, project = finished
    last = pd.Timestamp("2024-01-01") + pd.Timedelta(days=199)
    new = pd.DataFrame({"日期": [last + pd.Timedelta(days=1), last + pd.Timedelta(days=9)], "门店": ["东店", "西店"], "促销": [1, 0]})
    out, notes = project.score(new.to_csv(index=False).encode(), "新.csv", branch="第一次")
    front = project.answers(out)
    assert front == ["日期", "门店", "建议数量", "备注"]
    assert out["建议数量"].iloc[0] > 20 and out["建议数量"].isna().iloc[1] and "超出" in out["备注"].iloc[1] and notes
    assert project.asked(out).all(), "算不了但写了原因的行，也要让用户看到"
    past = new.assign(**{project.state["branches"]["第一次"]["problem"]["target"]: [30, None], "日期": [last + pd.Timedelta(days=1), last + pd.Timedelta(days=2)]})
    mixed, _ = project.score(past.to_csv(index=False).encode(), branch="第一次")
    assert project.asked(mixed).tolist() == [False, True], "已经有结果的行不用算，不占屏幕"
    out, notes, sheet = project.ahead("第一次")
    assert set(out["日期"]) == {"2024-07-19"} and out["建议数量"].notna().all() and "促销" in notes[0] and sheet["促销"].isna().all()
    assert not project.state["branches"]["第一次"]["result"]["versus"].get("one"), "只看一列的对照只用在挑名单上"
    with pytest.raises(TableError, match="促销"):
        project.score(new.drop(columns="促销").to_csv(index=False).encode(), branch="第一次")


def test_a_first_answer_is_ready_while_it_is_still_evolving(tmp_path, monkeypatch):
    """急用的人不用等到演化完：第一代跑出来就能先算一份，说明还没验收；验收以后不再提。"""
    project = Project.create(tmp_path, "门店总是断货又积压，想知道明天该备多少货", shop(200, capped=True).to_csv(index=False).encode(), "门店.csv")
    with pytest.raises(TableError, match="还没有可用的结果"):
        project.ahead()
    seen, stage = {}, project._stage

    def watch(branch, text):
        stage(branch, text)
        state = project.state["branches"][branch]
        if text == "最后验收" and not seen:
            assert not state.get("champion") and state["early"]["gain"] > 0.03
            seen["got"] = project.ahead()

    monkeypatch.setattr(project, "_stage", watch)
    project.start({"under": 4}, options=FAST, wait=True)
    out, notes, _ = seen["got"]
    assert out["建议数量"].notna().all() and any("还没有用没见过的记录验收" in n for n in notes)
    assert project.state["branches"]["第一次"]["champion"] and not any("途中" in n for n in project.ahead()[1])


@pytest.mark.skipif(not newpart.available(), reason="没有隔离环境")
def test_a_program_stops_by_itself_when_the_main_program_is_killed(tmp_path):
    """主程序被强行关掉时，正在试的死循环程序不能一直占着用户的电脑。"""
    script = "import sys; sys.path.insert(0, sys.argv[1]); from lib.graph_loop import newpart; newpart._spawn({}, 'while True: pass')"
    root = str(Path(newpart.__file__).resolve().parents[2])
    main = subprocess.Popen([sys.executable, "-c", script, root], env={**os.environ, "TMPDIR": str(tmp_path)})
    def running():
        return subprocess.run(["pgrep", "-f", str(tmp_path.resolve())], capture_output=True, text=True).stdout.split()
    try:
        until = time.time() + 60
        while not running() and time.time() < until:
            time.sleep(0.2)
        time.sleep(1.5)
        assert running()
    finally:
        main.kill()
        main.wait()
    until = time.time() + 30
    while running() and time.time() < until:
        time.sleep(0.5)
    assert not running()


def test_closing_the_program_does_not_lose_what_is_already_usable(tmp_path, monkeypatch):
    """合上电脑、关掉程序再打开：验收过的结果照样能用；没到验收的，也能用当时最好的版本先算一份。"""
    project = Project.create(tmp_path, "门店总是断货又积压，想知道明天该备多少货", shop(200, capped=True).to_csv(index=False).encode(), "门店.csv")
    seen, stage = {}, project._stage

    def watch(branch, text):
        stage(branch, text)
        if text in ("最后验收", "加入最新数据") and text not in seen:
            again = Project(tmp_path, project.name)  # 这一刻断电，重新打开
            seen[text] = (again.state["branches"][branch], again.ahead(branch))

    monkeypatch.setattr(project, "_stage", watch)
    project.start({"under": 4}, options=FAST, wait=True)
    state, (out, notes, _) = seen["最后验收"]
    assert state["status"] == "中断" and out["建议数量"].notna().all() and any("还没有用没见过的记录验收" in n for n in notes)
    state, (out, notes, _) = seen["加入最新数据"]
    assert state["status"] == "完成" and state["result"]["headline"] and "不影响使用" in state["result"]["lines"][-1]
    assert out["建议数量"].notna().all() and not any("途中" in n for n in notes)
    # 正常跑完的，再打开时没有这句话
    assert not any("程序关掉" in x for x in Project(tmp_path, project.name).state["branches"]["第一次"]["result"]["lines"])


def test_a_method_that_breaks_on_the_new_table_is_replaced_and_told(finished, monkeypatch):
    """选定的办法以后万一跑不动，用户仍要拿到答案，并知道换了什么。"""
    from lib.graph_loop import project as home

    _, project = finished
    last = pd.Timestamp("2024-01-01") + pd.Timedelta(days=199)
    new = pd.DataFrame({"日期": [last + pd.Timedelta(days=1)], "门店": ["东店"], "促销": [1]}).to_csv(index=False).encode()
    state, real, tried = project.state["branches"]["第一次"], home.fit, []
    assert state["spares"] and all(x["model"] != "program" for r in state["spares"] for x in home.leaves(r))

    def broken(recipe, board, train):
        tried.append(recipe)
        if len(tried) == 1:
            raise newpart.PartError("占用内存过多")
        return real(recipe, board, train)
    monkeypatch.setattr(home, "fit", broken)
    out, notes = project.score(new, "新.csv", branch="第一次")
    assert out["建议数量"].iloc[0] > 20 and len(tried) >= 2 and any("占用内存过多" in n and "备用" in n for n in notes)

    def dead(recipe, board, train):
        raise newpart.PartError("占用内存过多")
    monkeypatch.setattr(home, "fit", dead)
    with pytest.raises(TableError, match="换一个版本"):
        project.score(new, "新.csv", branch="第一次")


def test_dates_come_back_as_the_user_wrote_them(finished):
    _, project = finished
    for day in ("2024-07-19", "2024/7/19", "2024年7月19日"):
        new = pd.DataFrame({"日期": [day], "门店": ["东店"], "促销": [1]})
        out, _ = project.score(new.to_csv(index=False).encode(), "新.csv", branch="第一次")
        assert list(out["日期"]) == [day] and out["建议数量"].iloc[0] > 20


def test_ledger_tampering_is_detected(tmp_path):
    import sqlite3

    graph = Graph(tmp_path / "g.sqlite3")
    ref = graph.put("P", "描述问题", "原话")
    with sqlite3.connect(tmp_path / "g.sqlite3") as db:
        db.execute("UPDATE versions SET body=replace(body,'原话','改过') WHERE id=?", (ref,))
    with pytest.raises(ValueError):
        Graph(tmp_path / "g.sqlite3").check()


# ---- 新部件 ----
GOOD = """
import numpy as np
def part(history, rows):
    if history is None or not len(history):
        return {"m": np.full(len(rows), np.nan)}
    return {"m": rows["门店"].map(history.groupby("门店")["销量"].mean()).to_numpy(float)}
"""


@pytest.mark.parametrize("source", ["import os\ndef part(history, rows):\n    return {}", "def part(a, b):\n    return {}", "x = 1", "def part(history, rows):\n    return ().__class__",
                                    "def part(history, rows):\n    return open('/etc/passwd')", "def part(history, rows):\n    return eval('1')", "def part(history, rows:"])
def test_static_check_refuses(source):
    with pytest.raises(newpart.PartError):
        newpart.check(source)


def test_no_sandbox_means_no_execution(monkeypatch):
    monkeypatch.setattr(newpart, "available", lambda: False)
    with pytest.raises(newpart.PartError, match="隔离"):
        newpart.admit(GOOD, "平均", "", Judge(shop(), number()))


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
def test_sandbox_blocks_files_network_and_processes(tmp_path):
    head = "import numpy as np\ndef part(history, rows):\n"
    bad = [f"    open({str(tmp_path / 'x')!r}, 'w')", "    __import__('os').listdir('/Users')", "    import socket; socket.create_connection(('127.0.0.1', 9), 1)",
           "    import subprocess; subprocess.run(['/bin/ls'], check=True)", "    x = np.ones(400_000_000); import time; time.sleep(9)"]
    for line in bad:
        with pytest.raises(newpart.PartError, match="运行出错|内存"):
            newpart._spawn({"source": head + line + "\n    return {'a': [1]}", "history": None, "rows": pd.DataFrame({"a": [1]}), "cuts": [(0, np.arange(1))]})
    assert not (tmp_path / "x").exists()


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
def test_admitted_part_joins_the_library_and_cheats_do_not():
    judge = Judge(shop(), number())
    part = newpart.admit(GOOD, "门店平均", "各店水平不同", judge)
    judge.parts[part["id"]] = part
    assert np.isfinite(judge.trial(make("boost", ["raw", part["id"]]))["loss"])
    with pytest.raises(newpart.PartError):
        newpart.admit("def part(history, rows):\n    return {'m': rows['销量']}", "偷看", "", judge)
    static = Judge(people(), Problem("", "class", "是否流失", drop=("会员编号",), positive="是"))
    with pytest.raises(newpart.PartError, match="其他行"):
        newpart.admit("def part(history, rows):\n    return {'m': rows['到店次数'].rank()}", "同批排名", "", static)


def test_advisor_sends_no_raw_rows_and_parses_replies():
    frame = people().assign(备注=lambda d: ["绝密" + str(i % 9) for i in range(len(d))])
    judge = Judge(frame, Problem("", "class", "是否流失", drop=("会员编号",), positive="是"))
    trial = judge.trial(make("linear", ["raw"]))
    text = json.dumps(context(judge, type("V", (), {"recipe": trial["recipe"]}), [], {}), ensure_ascii=False)
    assert "绝密" not in text and "M12" not in text and "到店次数" in text
    assert parse('好的 {"title": "a", "why": "b", "source": "c"} 完')["source"] == "c"
    for bad in ("没有", '{"title": 1}', "{坏的}"):
        with pytest.raises(newpart.PartError):
            parse(bad)


def test_advisor_failure_does_not_stop_the_run():
    class Broken(Advisor):
        def ask(self, prompt):
            return "我不会"
    judge = Judge(shop(200), number())
    evolution, events = run(judge, advisor=Broken(limit=2))
    assert evolution.champion.trial is not None and not judge.parts


# ---- 网页 ----
def test_server_refuses_other_sites_and_serves_the_page(tmp_path):
    from lib.graph_loop.server import serve

    server = serve(tmp_path, port=18760)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def ask(path, body=None, **headers):
        try:
            with urllib.request.urlopen(urllib.request.Request(base + path, data=body, headers=headers)) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()
    try:
        assert ask("/")[0] == 200 and server.server_address[0] == "127.0.0.1"
        assert ask("/", Host="evil.example")[0] == 403
        assert ask("/api/new", b"a,b\n1,2")[0] == 403
        assert ask("/../../etc/passwd")[0] == 404 and ask("/api/project/..%2f..")[0] == 404
        status, reply = ask("/api/new", b"", **{"X-Research-Loop": "1", "X-Sample": "members"})
        assert status == 200
        status, asks = ask(f"/api/project/{json.loads(reply)['id']}/asks")
        assert status == 200 and any(q["id"] == "target" and q["value"] == "是否流失" for q in json.loads(asks)["asks"])
    finally:
        server.shutdown()
        server.server_close()


# ---- 独立进程 ----
def test_worker_processes_give_identical_results_and_recover():
    from lib.graph_loop.workers import Workers

    pool = Workers(2)
    try:
        near, far = Judge(shop(), number()), Judge(shop(), number(), workers=pool)
        for recipe in (make("boost", ["raw", "cal", "lag"]), make("linear", ["raw"]), make("rule", form="same")):
            np.testing.assert_array_equal(near.trial(recipe)["pred"], far.trial(recipe)["pred"])
        assert near.call("useless", recipe := make("boost", ["raw", "cal"])) == far.call("useless", recipe) and far.cpu > 0
        for child in pool.all:
            child.kill()
        again = make("boost", ["raw"])
        np.testing.assert_array_equal(near.trial(again)["pred"], far.trial(again)["pred"])
        with pytest.raises(ValueError):
            far.trial({**again, "model": "nonsense"})
        folder = pool.folder.name
    finally:
        pool.close()
    import os

    assert not os.path.exists(folder)


# ---- 新增能力 ----
def test_waiting_for_a_worker_that_died_does_not_hang_forever():
    """别的任务手里的计算进程被系统杀掉时，排队等它的任务要换一个新进程，不能一直等下去。"""
    from threading import Thread

    from lib.graph_loop.workers import WorkerDown, Workers

    crew, got = Workers(1), []
    try:
        crew.warm()
        taken = crew.idle.get()  # 另一个任务拿走了唯一的进程

        def wait():
            try:
                crew.call({"judge": "没有这个文件", "parts": {}, "task": "", "args": ()})
            except (ValueError, WorkerDown) as exc:
                got.append(exc)
        waiting = Thread(target=wait, daemon=True)
        waiting.start()
        time.sleep(0.3)
        taken.kill()
        with crew._lock:
            crew.all.remove(taken)  # 那个任务发现进程死了，把它除名
        waiting.join(20)
        assert not waiting.is_alive() and got
    finally:
        crew.close()


def test_true_demand_is_recovered_when_shelves_run_empty():
    rng, rows, truth = np.random.default_rng(8), [], []
    for name, level in (("东店", 40), ("西店", 80)):
        for day in pd.date_range("2024-01-01", periods=400):
            promo = int(rng.random() < 0.15)
            mean = level * (1.5 if day.day_of_week >= 5 else 1) * (1.8 if promo else 1)
            need, stock = rng.poisson(mean), int(mean * rng.uniform(0.85, 1.3))
            rows.append((day.strftime("%Y-%m-%d"), name, promo, min(need, stock), "是" if need > stock else "否"))
            truth.append(need)
    frame = pd.DataFrame(rows, columns=["日期", "门店", "促销", "销量", "卖断货"]).assign(真=truth).sort_values("日期", kind="stable").reset_index(drop=True)
    board = Board(frame.drop(columns="真"), Problem("", "stock", "销量", time="日期", keys=("门店",), late=("卖断货",), soldout="卖断货", under=3.0))
    real, seen = frame["真"].to_numpy(float)[board.capped], frame["销量"].to_numpy(float)[board.capped]
    assert abs(board.y[board.capped].mean() - real.mean()) < 0.35 * (real.mean() - seen.mean())
    again = Board(frame.drop(columns="真"), board.problem, vocab=board.vocab)
    np.testing.assert_array_equal(board.y, again.y)


@pytest.mark.parametrize("more", [{"own": True}, {"repeat": 3}, {"two": True}, {"decide": "median"}, {"own": True, "y": "ratio"}])
def test_new_recipe_options_run(more):
    frame = shop(120).assign(销量=lambda d: np.where(np.arange(len(d)) % 3 == 0, 0, d["销量"]))
    judge = Judge(frame, number())
    kind = "linear" if "own" in more or "decide" in more else "boost"
    assert np.isfinite(judge.trial(make(kind, ["raw", "cal", "level"], **more))["loss"])


def test_few_batches_with_many_people_are_enough():
    frame = pd.concat([people(200, s).assign(批次=f"2024-0{s + 1}-01", 金额=lambda d: d["到店次数"] * 10) for s in range(8)])
    judge = Judge(frame, Problem("", "rank", "金额", time="批次", late=("是否流失",), drop=("会员编号",), capacity=20, pool=200))
    assert len(judge.folds) >= 2 and all(judge.dev.t[a].max() < judge.dev.t[b].min() for a, b in judge.folds)


def test_a_picked_list_is_reported_in_plain_counts_and_random_means_random():
    """“随便挑”必须真是随便挑的成绩，不能拿最简单办法的成绩顶替；会不会发生的事，说清说中几个。"""
    from lib.graph_loop.explain import every_time, measure, picked, told_list

    rng = np.random.default_rng(0)
    frame = pd.concat([pd.DataFrame({"日期": day, "设备": [f"S{i:02d}" for i in range(40)], "振动": rng.normal(size=40)}) for day in pd.date_range("2025-01-01", periods=100)], ignore_index=True)
    frame["坏了"] = np.where(frame["振动"] + rng.normal(0, .5, len(frame)) > 1.3, "是", "否")
    judge = Judge(frame, Problem("", "rank", "坏了", time="日期", keys=("设备",), positive="是", capacity=4, pool=40))
    good, rule = make("boost", ["raw"]), judge.simple()
    accepted = judge.accept(good, {"rule": rule}, "看")
    got, y, day = picked(judge, accepted), accepted["board"].y[accepted["idx"]], accepted["board"].t[accepted["idx"]]
    top = pd.DataFrame({"y": y, "day": day, "p": accepted["pred"]}).sort_values("p", ascending=False, kind="stable").groupby("day").head(4)
    assert got["mine"] == pytest.approx(top.groupby("day").y.sum().mean(), abs=.05)
    assert got["dull"] == pytest.approx(4 * y.mean(), abs=.05) and got["mine"] > 2 * got["dull"]
    head, brief, lines = told_list(judge, accepted)
    assert head.startswith("名单上每 4 个，平均说中 ") and brief.startswith("每 4 个说中") and "后来真的是“是”" in lines[0]
    assert "价值" not in head + measure(judge.problem, .4) and every_time(judge, accepted)
    assert "全说中也只有" in lines[0] and accepted["versus"]["chance"]["better"]
    assert accepted["one"] == ("振动", "从高到低") and "只看一列的话，最好用的是“振动”：从高到低挑" in lines[1]
    assert not accepted["versus"]["one"]["better"] and "分不出高下" in lines[1], "只有一列有用时，不能说自己比只看这一列强"
    blind = judge.accept(rule, {}, "看")
    assert not blind["versus"]["chance"]["better"], "昨天坏没坏和今天无关，照旧例挑不该算赢过随便挑"
    frame["金额"] = np.exp(frame["振动"]) * 100
    judge = Judge(frame, Problem("", "rank", "金额", time="日期", keys=("设备",), late=("坏了",), capacity=4, pool=40))
    accepted = judge.accept(good, {"rule": judge.simple()}, "看")
    assert picked(judge, accepted)["dull"] == pytest.approx(.1, abs=.01) and "占到全部“金额”的" in told_list(judge, accepted)[0]


def test_one_column_is_a_real_first_generation_choice():
    """只看一列有时比复杂的算法还准，所以它要和别的办法一起比、一起合并，而不只是验收时的对照。"""
    from lib.graph_loop.diagnose import describe, moves
    from lib.graph_loop.parts import One

    x = np.arange(200.0)
    model = One(0, True).fit(np.column_stack([x]), (x < 60).astype(int))
    got = model.predict_proba(np.array([[10.0], [20.0], [150.0], [np.nan]]))[:, 1]
    assert got[0] > got[1] > .9 > .1 > got[2] and got[3] == pytest.approx(.3, abs=.01), "方向自己认出来；同一级里也分先后；缺数按平均算"
    table = gauges()
    judge = Judge(table, soon())
    plans = {c["key"]: c for c in candidates(judge, analyze(judge)[1])}
    assert "读数" in plans["one"]["recipe"]["form"] and "late" in plans["linear"]["recipe"]["use"] and "只看" in describe(plans["one"]["recipe"])
    trial = judge.trial(plans["one"]["recipe"])
    assert trial["loss"] < judge.trial(judge.simple())["loss"] - .1
    turns = moves(judge, trial, [], {})
    assert turns and all(judge.trial(m["recipe"])["loss"] > 0 and m["recipe"]["form"] != plans["one"]["recipe"]["form"] for m in turns)
    both = {"model": "mix", "members": [plans["one"]["recipe"], plans["linear"]["recipe"]], "weights": [.5, .5]}
    assert judge.trial(both)["loss"] < trial["loss"] + .05
    assert "one" not in {c["key"] for c in candidates(Judge(shop(200), number()), analyze(Judge(shop(200), number()))[1])}


def ward(days=360, beds=40, wait=30):
    """养老院：住民会被急送，急送那天是他的最后一行，第二天床位换新人。编号大小本来和谁会出事毫无关系。"""
    rng, rows, number = np.random.default_rng(3), [], 0
    for bed in range(beds):
        day = 0
        while day < days:
            number, stay = number + 1, int(rng.exponential(200)) + 1
            who, age, last = f"R{rng.integers(10**6):06d}-{number}", int(rng.integers(70, 95)), min(days, day + stay)
            rows += [(d, f"{bed + 1}床", who, age, round(rng.normal(70, 8), 1), "是" if d == last - 1 and day + stay <= days else "否") for d in range(day, last)]
            day = last
    frame = pd.DataFrame(rows, columns=["d", "床位", "住民编号", "年龄", "心率", "当天是否急送"]).sort_values(["d", "床位"], kind="stable").reset_index(drop=True)
    end = frame.groupby("住民编号").d.transform("max")
    sent = frame.groupby("住民编号")["当天是否急送"].transform(lambda x: x.iloc[-1]) == "是"
    frame["往后会不会急送"] = np.where(sent & (end - frame.d <= wait), "是", "否")
    frame.loc[frame.d >= days - wait, "往后会不会急送"] = None
    frame.insert(0, "日期", (pd.Timestamp("2024-01-01") + pd.to_timedelta(frame.pop("d"), unit="D")).dt.strftime("%Y-%m-%d"))
    return frame, Problem("", "rank", "往后会不会急送", time="日期", keys=("床位",), lead=wait + 1, wait=wait, late=("心率", "当天是否急送"), positive="是", capacity=5, pool=beds)


def test_category_numbers_do_not_tell_how_long_someone_will_stay(monkeypatch):
    """类别编号要是按总共出现几次排，树模型看编号大小就知道这个人以后还会待多久。"""
    frame, problem = ward()
    recipe = make("forest", ["raw"])
    judge = Judge(frame, problem)
    board, days = judge.dev, judge.dev.t
    head = days <= days.max() // 2
    early = Board(board.frame[head], problem)
    assert np.array_equal(early.code("床位"), board.code("床位")[head]) and len(board.vocab["columns"]["住民编号"]) <= 200
    assert np.array_equal(early.code("住民编号"), board.code("住民编号")[head])
    old, new = judge.replay(recipe)
    assert abs(new / old - 1) < 0.02
    # 换回按次数排的老办法：成绩虚高，重演能抓出来
    monkeypatch.setattr(Board, "_kinds", staticmethod(lambda col, when, most=200: [str(v) for v in col.value_counts().index[:most]]))
    peeking = Judge(frame, problem)
    old, new = peeking.replay(recipe)
    assert new > 1.2 * old and peeking.trial(recipe)["loss"] < 0.9 * judge.trial(recipe)["loss"]


def test_a_version_that_peeks_is_dropped_before_delivery(monkeypatch):
    frame, problem = ward()
    judge = Judge(frame, problem)
    evolution = Evolution(judge, analyze(judge)[1], options=FAST)
    real, marked = judge.replay, []

    def replay(recipe):
        """假装第一个来定稿的版本是靠偷看的。"""
        marked.append(digest(recipe))
        return (0.3, 0.7) if digest(recipe) == marked[0] else real(recipe)

    monkeypatch.setattr(judge, "replay", replay)
    champion = evolution.run(candidates(judge, analyze(judge)[1]))
    assert digest(champion.recipe) != marked[0] and "经得起重演" in champion.reason
    assert any("重演一遍" in v.reason and v.status == "停" for v in evolution.versions.values())


def test_overlapping_results_are_not_counted_as_separate_wins():
    """“往后 20 天会不会坏”，今天和明天的答案几乎一样。两个一样好的办法，不能因为连着几天碰巧赢了就说更好。"""
    rng, days, m = np.random.default_rng(3), 400, 40
    frame = pd.DataFrame({"日期": np.repeat(pd.date_range("2024-01-01", periods=days).strftime("%Y-%m-%d"), m), "编号": np.tile([f"D{i}" for i in range(m)], days), "读数": rng.normal(size=days * m)})
    frame["结果"] = np.where(rng.random(days * m) < 0.3, "是", "否")
    frame.loc[frame.index >= (days - 20) * m, "结果"] = None
    judge = Judge(frame, Problem("", "rank", "结果", time="日期", keys=("编号",), lead=21, wait=20, late=("读数",), positive="是", capacity=5, pool=m))
    n = sum(len(np.unique(judge.dev.t[v])) for _, v in judge.folds)
    wrong = {True: 0, False: 0}
    for _ in range(300):
        noise = np.convolve(rng.normal(size=n + 20), np.ones(21), "valid") / np.sqrt(21)
        for honest in wrong:
            judge.overlap = honest
            wrong[honest] += judge.compare(5 + noise, np.full(n, 5.0), judge.blocks(judge.val, n))["better"]
    assert wrong[False] > 90 and wrong[True] < 50, wrong  # 名义上该有一成
    # 演化里挑版本从宽，验收从严：同样的两份成绩，验收给的区间更宽
    judge.overlap = True
    old, new = ({"idx": judge.val, "rows": 5 + v} for v in (rng.normal(size=n) + 0.3, rng.normal(size=n)))
    free, strict = judge.versus(old, new), judge.compare(old["rows"], new["rows"], judge.blocks(judge.val, n))
    assert free["gain"] == strict["gain"] and strict["blocks"] < free["blocks"] and free["low"] > strict["low"]


def test_past_decisions_are_not_taken_for_the_result():
    """自带示例里“备货量”是过去定的数，“销量”才是真实发生的。不请 Claude 时也要认对，并拿过去的备货量当现在的做法来比。"""
    from lib.graph_loop.samples import SAMPLES

    shop = SAMPLES["shop"]
    draft, _ = understand(shop["sentence"], shop["table"]())
    assert (draft.kind, draft.target, draft.current, draft.soldout) == ("stock", "销量", "col:备货量", "卖断货")
    only = shop["table"]().drop(columns=["销量", "卖断货"])  # 没有别的可学时，才学备货量本身
    assert understand(shop["sentence"], only)[0].target == "备货量"


def test_clues_read_like_sentences():
    from lib.graph_loop.project import _plain

    assert _plain("“温度”近期比平时高多少", -2.9) == "“温度”近期比平时低 2.9" and _plain("“温度”近期比平时高多少", 3) == "“温度”近期比平时高 3"
    assert _plain("“振动”最近在升还是在降", 0.387) == "“振动”最近在升 0.387" and _plain("“振动”最近在升还是在降", -0.1) == "“振动”最近在降 0.1"
    assert _plain("“余额”最近一次的值", -1234.5) == "“余额”最近一次的值 -1234"


def test_a_holiday_never_lived_through_is_not_extrapolated():
    """历史到 9 月 25 日为止，没经历过国庆：节前几天碰巧偏高，不能顺着推成节后高得离谱。经历过的节日照用。"""
    rng, days = np.random.default_rng(3), pd.date_range("2024-01-05", periods=300)  # 1 月 5 日到 10 月 30 日
    rise = np.where((days >= "2024-09-17") & (days <= "2024-09-25"), 4.0 * ((days - pd.Timestamp("2024-09-16")).days), 0)
    may = np.where((days >= "2024-05-01") & (days <= "2024-05-05"), 60.0, 0)
    frame = pd.DataFrame({"日期": np.tile(days, 4), "店": np.repeat(list("甲乙丙丁"), 300), "量": np.tile(100 + rise + may, 4) + rng.normal(0, 2, 1200)})
    problem = Problem("每家店明天卖多少", kind="number", target="量", time="日期", keys=("店",), lead=1, span=1).check(frame)
    board = Board(frame, problem)
    past, later = np.flatnonzero(board.stamps < pd.Timestamp("2024-09-26")), np.flatnonzero(board.stamps >= pd.Timestamp("2024-10-01"))
    for model in ("linear", "curve", "forest", "boost", "smooth", "near", "kernel"):
        got = fit(make(model, ["cal"]), board, past).predict(board, later)
        assert got.max() < 170 and got.min() > 60, (model, got.min(), got.max())
    model = Fitted(make("linear", ["cal"]), board, past)
    fresh = Board(frame[frame["日期"] >= "2024-10-01"].reset_index(drop=True), problem, vocab=board.vocab)  # 换一张只有新日期的表，照样按学习时见过的来
    assert np.allclose(np.sort(model.predict(fresh, np.arange(fresh.n))), np.sort(model.predict(board, later)))
    names, X, _ = model._columns(board)
    assert np.isnan(X[:, names.index("距国庆")]).all() and np.isfinite(X[:, names.index("距五一")]).any()
    assert X[:, names.index("月份")].max() == 9


# ---- 平滑拼合、跟踪误差、专用办法 ----
@pytest.mark.skipif(not newpart.available(), reason="没有隔离环境")
def test_time_limit_counts_work_not_waiting():
    """电脑正忙时，程序排不上队不能算它慢；真的一直在算、算不完的，才停掉。"""
    done = "import sys, numpy as np\nnp.savez(sys.argv[1] + '/out.npz', data=np.zeros(1), names=np.array(['a']))\n"
    data, names = newpart._spawn({}, runner="import time\ntime.sleep(1.5)\n" + done, seconds=1)
    assert names == ["a"] and data.shape == (1,)
    with pytest.raises(newpart.PartError, match="超时"):
        newpart._spawn({}, runner="while True: pass", seconds=1)
    with pytest.raises(newpart.PartError, match="超时"):
        newpart._spawn({}, runner="import time\ntime.sleep(60)", seconds=.5)


def test_smooth_model_finds_bends_and_ignores_typos():
    from lib.graph_loop.smooth import SmoothRegressor

    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(-3, 3, 600), rng.integers(0, 3, 600), rng.normal(size=600)]).astype(float)
    true = 100 * np.exp(0.4 * np.maximum(X[:, 0], 0) + 0.5 * (X[:, 1] == 2) * (X[:, 0] > 0))
    y = true * np.exp(rng.normal(0, 0.05, 600))
    y[:6] *= 10
    model = SmoothRegressor(cats=np.array([False, True, False])).fit(X[:400], y[:400])
    assert np.mean(np.abs(model.predict(X[400:]) - true[400:]) / true[400:]) < 0.06
    part = np.arange(400) % 4
    apart = model.apart(X[:400], y[:400], part)
    clean = np.arange(6, 400)
    assert np.mean(np.abs(apart[clean] - true[clean]) / true[clean]) < 0.05


def test_smooth_model_copes_with_blanks_and_zeros():
    from lib.graph_loop.smooth import SmoothClassifier, SmoothRegressor

    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 3))
    X[rng.random((300, 3)) < 0.1] = np.nan
    y = np.where(rng.random(300) < 0.5, 0, rng.poisson(5, 300) + 1).astype(float)
    for want in (SmoothRegressor().fit(X, y).predict(X), SmoothRegressor().fit(X, np.zeros(300)).predict(X)):
        assert np.isfinite(want).all() and len(want) == 300
    chance = SmoothClassifier().fit(X, (y > 0).astype(int)).predict_proba(X)
    assert np.allclose(chance.sum(1), 1)


def test_tracking_never_sees_results_inside_the_lead_time():
    """作答时把决定时刻之后的结果全部改掉，答案必须一模一样。"""
    table = shop(200)
    problem = number(lead=3, span=2)
    judge = Judge(table, problem)
    train, val = judge.folds[-1]
    ask = val[judge.dev.t[val] - judge.dev.gap[val] == (judge.dev.t[val] - judge.dev.gap[val]).min()]
    last = int((judge.dev.t[ask] - judge.dev.gap[ask]).min())
    for recipe in (make("smooth", ["raw", "cal", "past"], track=True), make("boost", ["raw", "cal"], base="smooth", track=True)):
        frame = judge.dev.frame.copy()
        later = judge.dev.t > last
        frame.loc[later, "销量"] = 9999
        other = Board(frame, problem, vocab=judge.vocab)
        assert np.allclose(fit(recipe, judge.dev, train).predict(judge.dev, ask), fit(recipe, other, train).predict(other, ask))


def test_tracking_follows_a_level_shift():
    table = shop(220)
    late = pd.to_datetime(table["日期"]) >= "2024-06-01"
    table.loc[late, "销量"] = (table.loc[late, "销量"] * 1.6).round()
    judge = Judge(table, number())
    use = ["raw", "cal"]
    skip = ["时间推移", "月份", "年内位置1", "年内位置2"]
    assert judge.trial(make("smooth", use, without=skip, track=True))["loss"] < 0.95 * judge.trial(make("smooth", use, without=skip))["loss"]


def test_extra_zero_is_spotted_but_still_counts_in_scoring():
    table = shop(200)
    table.loc[[40, 90, 151], "销量"] *= 10
    judge = Judge(table, number(late=("实际气温", "卖断货")))
    odd = np.flatnonzero(judge.dev.odd)
    assert set(judge.dev.frame.loc[odd, "销量"]) and all(judge.dev.y[odd] > 200)
    assert len(odd) == 3 and np.isnan(judge.dev.past[odd]).all() and np.isfinite(judge.dev.y[odd]).all()


def test_ceiling_column_is_found_and_respected():
    table = shop(200).assign(上限=lambda t: np.where(t["门店"] == "东店", 40, 80))
    table["销量"] = np.minimum(table["销量"], table["上限"])
    judge = Judge(table, number())
    assert judge.vocab["top"] == "上限"
    got = judge.trial(make("linear", ["raw", "cal"]))
    assert (got["pred"] <= judge.dev.ceiling[got["idx"]] + 1e-9).all()
    assert Judge(shop(200), number()).vocab["top"] is None


def test_answer_about_late_columns_is_final():
    """用户说了哪些列事后才知道，就只算那些。改正结果列时不能自作主张再加。"""
    table = shop().rename(columns={"销量": "load_kw"}).assign(planned_units=lambda t: t["load_kw"] // 2)
    draft, _ = understand("预测明天每个门店的用电", table)
    assert draft.target != "planned_units"
    wrong = replace(draft, target="planned_units")
    assert "planned_units" not in confirm(wrong, {"target": "load_kw", "late": ["实际气温"]}, table).late
    assert "planned_units" not in confirm(wrong, {"target": "load_kw"}, table).late


PROGRAM = """名字：分店分星期的平均
理由：每家店每个星期几都有自己的平时水平
```python
import numpy as np
import pandas as pd
warm = {"seed": 1}

def fit(history):
    day = pd.to_datetime(history["日期"]).dt.dayofweek
    return history.groupby([history["门店"], day, history["促销"]])["销量"].median()

def predict(model, history, rows):
    assert "销量" not in rows and "实际气温" not in rows
    assert len(history) == 0 or pd.to_datetime(history["日期"]).max() < pd.to_datetime(rows["日期"]).min()
    day = pd.to_datetime(rows["日期"]).dt.dayofweek
    key = list(zip(rows["门店"], day, rows["促销"]))
    return np.nan_to_num(model.reindex(key).to_numpy(float), nan=float(model.median()))
```"""


LOOK = """```python
import pandas as pd
def look(history):
    return "东店平均 " + str(round(history.loc[history["门店"] == "东店", "销量"].mean(), 1))
```"""


class Writer(Advisor):
    name = "测试代写"

    def __init__(self, *texts):
        super().__init__(limit=len(texts))
        self.texts, self.prompts = texts, []

    def ask(self, prompt):
        self.prompts.append(prompt)
        return self.texts[self.calls - 1]


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
def test_written_method_becomes_a_line_on_the_graph():
    judge = Judge(shop(), number())
    info = analyze(judge)[1]
    writer = Writer(LOOK, "够了", PROGRAM)
    evolution = Evolution(judge, info, options=WRITE, advisor=writer)
    champion = evolution.run(candidates(judge, info))
    made = [v for v in evolution.versions.values() if v.recipe["model"] == "program"]
    assert len(made) == 1 and made[0].line == "program" and np.isfinite(made[0].loss) and made[0].title == "分店分星期的平均"
    assert champion.loss <= made[0].loss * 1.02
    json.dumps(champion.recipe, ensure_ascii=False)


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
def test_a_method_that_cannot_use_all_records_is_never_delivered(monkeypatch):
    """练习时每次只用一部分记录，跑得动；用全部记录就垮。这种办法要在交付前的彩排里发现，换成跑得动的。"""
    judge = Judge(shop(), number())
    info = analyze(judge)[1]
    full = int(np.isfinite(judge.dev.y).sum())
    greedy = PROGRAM.replace("def fit(history):\n", f"def fit(history):\n    if len(history) >= {full}:\n        raise MemoryError('记录太多')\n")
    evolution = Evolution(judge, info, options=replace(WRITE, merge=False), advisor=Writer(LOOK, "够了", greedy))
    def pick():
        return next((v for v in evolution.versions.values() if v.recipe["model"] == "program"), None)
    monkeypatch.setattr(evolution, "best", lambda: pick() or min(evolution.lines.values(), key=lambda v: v.loss))
    champion = evolution.run(candidates(judge, info))
    made = pick()
    assert made is not None and np.isfinite(made.loss) and made.status == "停" and "记录太多" in made.reason and "全部记录" in made.reason
    assert champion is not made and champion.recipe["model"] != "program" and champion.status == "采用" and "跑得动" in champion.reason
    assert champion.loss == min(v.loss for v in evolution.versions.values() if v.trial and v is not made)
    json.dumps(evolution.spares(), ensure_ascii=False)


def test_answering_gets_more_memory_than_practice():
    assert newpart.ROOM.get() == newpart.MEGABYTES
    with newpart.roomy():
        assert newpart.ROOM.get() >= newpart.MEGABYTES
        with newpart.roomy(10 ** 6):
            assert newpart.ROOM.get() == newpart.MEGABYTES
    assert newpart.ROOM.get() == newpart.MEGABYTES


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
def test_code_that_only_works_until_a_fixed_date_is_sent_back():
    """第六套考试里，有一个对手的程序把日期写死成最多 1200 天，考到第 1200 天以后就报错。交付的办法要能一直用下去。"""
    judge = Judge(shop(), number())
    day = '(rows["日期"] - pd.Timestamp("2000-01-01")).dt.days.to_numpy()'
    size = (judge.dev.stamps.max() - pd.Timestamp("2000-01-01")).days + 100
    code = f"import numpy as np\nimport pandas as pd\n\ndef fit(history):\n    return 1\n\ndef predict(model, history, rows):\n    return np.arange({{size}})[{day}].astype(float)\n"
    with pytest.raises(newpart.PartError, match="以后的日期"):
        newpart.admit_program(code.replace("{size}", str(size)), "写死", "", judge)
    assert newpart.admit_program(code.replace("{size}", "40000"), "没写死", "", judge)["model"] == "program"


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
def test_user_is_told_when_a_date_list_in_the_method_has_run_out():
    """办法里的节假日清单总有写到头的一天。过了那天不会报错，只会悄悄变差，所以要主动告诉用户。"""
    from lib.graph_loop import project
    from lib.graph_loop.advisor import parse_program

    judge = Judge(shop(), number())
    title, why, source = parse_program(PROGRAM)
    recipe = newpart.admit_program('FEAST = ["2023-01-22", "2024-02-10", "2024-06-05"]\n' + source, title, why, judge)
    def ask(day):
        return pd.DataFrame({"日期": [day], "门店": ["东店"], "促销": [0], "销量": [np.nan]})
    late = project.score(judge, recipe, ask("2024-06-06"))[1]  # 数据到 2024-05-29，清单写到 2024-06-05
    assert any("2024-06-05" in n and "清单" in n for n in late)
    assert not any("清单" in n for n in project.score(judge, recipe, ask("2024-05-30"))[1])
    past = newpart.admit_program('STEP = ["2023-01-22", "2024-02-10", "2024-03-05"]\n' + source, title, why, judge)  # 都是过去的日子，多半是变动点，不是清单
    assert not any("清单" in n for n in project.score(judge, past, ask("2024-06-06"))[1])


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
def test_second_method_must_think_differently_and_bad_code_is_sent_back_once():
    judge = Judge(shop(), number())
    info = analyze(judge)[1]
    writer = Writer(LOOK, "够了", PROGRAM.replace("np.nan_to_num", "np.no_such_thing"), PROGRAM, PROGRAM.replace("median()\n\n", "mean()\n\n"))
    evolution = Evolution(judge, info, options=replace(WRITE, programs=2), advisor=writer)
    evolution.run(candidates(judge, info))
    assert "没有通过检验" in writer.prompts[3] and "换一个道理不同" in writer.prompts[4] and "分店分星期的平均" in writer.prompts[4]
    assert all("东店平均" in prompt for prompt in writer.prompts[1:]) and "东店平均" not in writer.prompts[0]
    assert {v.line for v in evolution.versions.values() if v.recipe["model"] == "program"} == {"program", "program2"}


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
def test_written_method_cannot_answer_with_the_wrong_shape_or_at_random():
    judge = Judge(shop(), number())
    bad = {"返回 .* 行": "return [1.0]", "没有给出答案": "return np.full(len(rows), np.nan)", "结果不一样": "return np.random.default_rng().random(len(rows))"}
    for reason, line in bad.items():
        with pytest.raises(newpart.PartError, match=reason if "返回" not in reason else "行数|返回"):
            newpart.admit_program(f"import numpy as np\ndef fit(history):\n    return 1\ndef predict(model, history, rows):\n    {line}\n", "坏", "", judge)


def test_digest_for_the_model_has_no_raw_records():
    """说明里只有汇总数字：没有会员编号，没有逐行的日期和结果。"""
    from lib.graph_loop.brief import brief

    table = people().rename(columns={"会员编号": "姓名"})
    judge = Judge(table, Problem(sentence="", kind="class", target="是否流失", drop=("姓名",)))
    text = brief(judge, analyze(judge)[1], judge.trial(make("linear", ["raw"])))
    assert not any(f"M{i}" in text for i in range(100, 700)) and "多久没来" in text
    judge = Judge(shop(), number())
    text = brief(judge, analyze(judge)[1], judge.trial(make("smooth", ["raw", "cal"], track=True)))
    assert "星期几" in text and "东店" in text and text.count("2024-") <= 2 and len(text) < 12000


def test_simple_rule_can_win_when_nothing_beats_it():
    """需求零零星星时，中位数往往就是最好的答案，不能因为它简单就不让它赢。"""
    rng = np.random.default_rng(5)
    table = pd.DataFrame([(str(d.date()), f"件{k}", int(rng.poisson(0.35) * rng.integers(1, 9))) for k in range(8) for d in pd.date_range("2024-01-01", periods=120)],
                         columns=["日期", "备件", "领用"])
    problem = Problem(sentence="", kind="number", target="领用", time="日期", keys=("备件",))
    judge = Judge(table, problem)
    info = analyze(judge)[1]
    evolution = Evolution(judge, info, options=FAST)
    champion = evolution.run(candidates(judge, info))
    assert champion.loss <= judge.trial(judge.simple())["loss"] + 1e-9


def test_probabilities_are_softened_only_with_two_numbers():
    from lib.graph_loop.parts import soften

    out = soften(np.array([[0.98, 0.02], [0.5, 0.5]]), (1.3, 0.05))
    assert np.allclose(out.sum(1), 1) and out[0, 0] < 0.98 and np.allclose(out[1], 0.5)


def test_digest_points_out_level_jumps_and_forecast_gaps():
    """水平从哪天起变了、预报和实际差多少，都由程序算好再告诉大模型。"""
    from lib.graph_loop.brief import _forecasts, _jumps, _over_time

    rng = np.random.default_rng(3)
    calm_days, risen = rng.normal(0, 0.1, 200), np.r_[rng.normal(0, 0.1, 120), rng.normal(0.3, 0.1, 80)]
    assert _jumps(calm_days) == []
    (when, size), = _jumps(risen)
    assert abs(when - 120) <= 3 and 0.2 < size < 0.4
    wander = np.zeros(200)
    for i in range(1, 200):
        wander[i] = 0.9 * wander[i - 1] + rng.normal(0, 0.05)
    assert len(_jumps(wander)) <= 1
    table = shop(240)
    late = (pd.to_datetime(table["日期"]) >= "2024-05-20") & (table["门店"] == "东店")
    table.loc[late, "销量"] = (table.loc[late, "销量"] * 1.5).round()
    table["预报气温"] = table["实际气温"] + np.random.default_rng(1).normal(0, 0.8, len(table))
    judge = Judge(table, number())
    lines = []
    _over_time(judge, lines)
    _forecasts(judge, lines)
    text = "\n".join(lines)
    assert "东店 从 2024-05" in text and "西店 从" not in text
    assert "“实际气温”像是“预报气温”的实际值" in text


def test_page_shows_the_table_and_what_claude_is_doing_while_waiting(tmp_path):
    """等 Claude 的时候不能是一张白纸：开始前先给看表，开始后给看它在做什么、等了多久。"""
    from lib.graph_loop import server as web

    server = web.serve(tmp_path, port=18850)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        made = server.app.create("预测明天每个门店的销量", shop().to_csv(index=False).encode(), "店.csv")
        def view():
            return json.loads(urllib.request.urlopen(f"{base}/api/project/{made.name}").read())
        got = view()
        assert got["active"] is None and "销量" in got["preview"]["columns"] and len(got["preview"]["rows"]) == 5
        made.state["branches"]["第一次"] = {"status": "进行中", "stage": "正在等", "problem": made.state["draft"]}
        made.state["active"] = "第一次"
        made._stage("第一次", "正在等 Claude 查数据、找规律")
        made._tell("第一次", "想查：周末是不是卖得更多")
        now = view()["branches"]["第一次"]
        assert now["log"][-1]["text"] == "想查：周末是不是卖得更多" and 0 <= now["waited"] < 60 and not now["stopping"]
        made.stop()
        assert view()["branches"]["第一次"]["stopping"], "按停以后要让用户看到已经在收尾"
    finally:
        server.shutdown()
        server.server_close()


def test_page_asks_before_using_claude(tmp_path, monkeypatch):
    """默认不用大模型；用户勾选过，之后在同一个问题上才一直用。"""
    from lib.graph_loop import server as web

    monkeypatch.setattr(web.ClaudeCommand, "ready", staticmethod(lambda: True))
    seen = []
    monkeypatch.setattr(web.Project, "start", lambda self, answers, options=None: seen.append(self.advisor))
    server = web.serve(tmp_path, port=18790)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def send(path, data, **more):
        return json.loads(urllib.request.urlopen(urllib.request.Request(base + path, data=data, headers={"X-Research-Loop": "1", **more})).read())
    try:
        name = send("/api/new", b"", **{"X-Sample": "members"})["id"]
        asks = json.loads(urllib.request.urlopen(f"{base}/api/project/{name}/asks").read())
        assert asks["claude"] == {"ready": True, "chosen": False}
        send(f"/api/project/{name}/start", b'{"answers": {}}')
        send(f"/api/project/{name}/start", b'{"answers": {}, "claude": true}')
        send(f"/api/project/{name}/start", b'{"answers": {}}')
        assert seen[0] is None and all(isinstance(a, web.ClaudeCommand) for a in seen[1:])
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
@pytest.mark.parametrize("works", [True, False])
def test_claude_command_works_through_the_whole_project(tmp_path, monkeypatch, works):
    """用一个假的 claude 命令走完整流程：能写就多一条路线；没登录时照常交付，并告诉用户。"""
    from lib.graph_loop.advisor import ClaudeCommand

    reply = json.dumps({"result": PROGRAM, "is_error": False, "usage": {"output_tokens": 1}}, ensure_ascii=False)
    (tmp_path / "bin").mkdir()
    (tmp_path / "reply.json").write_text(reply, encoding="utf-8")
    fake = tmp_path / "bin" / "claude"
    # 第一次是查询：回一段不是代码的话，照样要能往下走
    fake.write_text(f"#!/bin/sh\ncat > /dev/null\ncat '{tmp_path / 'reply.json'}'\n" if works else "#!/bin/sh\necho 'please log in'\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:/usr/bin:/bin")
    assert ClaudeCommand.ready()
    project = Project.create(tmp_path, "预测明天每个门店的销量", shop().to_csv(index=False).encode(), "店.csv", advisor=ClaudeCommand())
    project.start({"late": ["实际气温", "卖断货"], "kind": "number", "target": "销量"}, options=FAST, wait=True)
    now = project.state["branches"][project.state["active"]]
    assert now["status"] == "完成", now
    lines = {n["data"].get("line") for n in project.graph.view()["nodes"] if n["step"] == "版本"}
    said = "".join(now["result"]["warnings"])
    sent = [f.read_text(encoding="utf-8") for f in (project.home / "claude").glob("*-发送.txt")] if works else []
    assert not works or sum("数据说明" in t for t in sent) >= 2 and not any("2024-0" in t.split("数据说明")[0] for t in sent)
    assert ("program" in lines) == works
    assert ("Claude 没有正常回复" in said) == (not works)


def test_stop_button_does_not_wait_for_claude(tmp_path, monkeypatch):
    from lib.graph_loop.advisor import ClaudeCommand

    fake = tmp_path / "claude"
    fake.write_text("#!/bin/sh\nexec sleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    claude, begin = ClaudeCommand(), time.monotonic()
    claude.stop = lambda: time.monotonic() - begin > 1
    with pytest.raises(RuntimeError, match="不再等"):
        claude.ask("你好")
    assert time.monotonic() - begin < 5


KNOBBED = """名字：平均再乘一个数
理由：默认值故意给错，看系统能不能自己换对
```python
import numpy as np
KNOBS = {"倍数": [2.0, 1.0, 0.5], "用哪种平均": ["mean", "median"], "没用的": [True]}

def fit(history, knobs):
    how = knobs["用哪种平均"]
    return knobs, history.groupby(["门店", "促销"])["销量"].agg(how), history["销量"].agg(how)

def predict(model, history, rows):
    knobs, table, rest = model
    got = table.reindex(list(zip(rows["门店"], rows["促销"]))).to_numpy(float)
    return np.nan_to_num(got, nan=rest) * knobs["倍数"]
```"""


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
def test_graph_turns_the_knobs_without_asking_again():
    """大模型只写一次，留出选择；换选择由图来做，并写清楚换了什么。"""
    from lib.graph_loop.diagnose import describe

    judge = Judge(shop(), number())
    info = analyze(judge)[1]
    writer = Writer(LOOK, "够了", KNOBBED)
    evolution = Evolution(judge, info, options=replace(WRITE, seconds=120, workers=4), advisor=writer)
    evolution.run(candidates(judge, info))
    made = [v for v in evolution.versions.values() if v.recipe["model"] == "program" and v.trial]
    first, last = made[0], evolution.lines["program"]
    assert first.recipe["params"] == {"倍数": 2.0, "用哪种平均": "mean"} and writer.calls == 3
    assert last.recipe["params"]["倍数"] == 1.0 and last.loss < 0.6 * first.loss
    assert "倍数用 1.0" in describe(last.recipe)
    assert any("把“倍数”从 2.0 换成 1.0" == v.title for v in made)
    # 换选择的门槛低：两种写法一样复杂，测出来更准就用，但要说清楚差别大小
    small = [v for v in made if v.group.startswith("knob:") and v.versus and v.status == "留" and not v.versus["better"]]
    assert all("一样简单" in v.reason for v in small)


def test_joining_choices_keeps_every_one():
    from types import SimpleNamespace as Made

    base = {**make("program", params={"甲": 1, "乙": 1}), "knobs": {"甲": [1, 2], "乙": [1, 2]}}
    picks = [Made(group="knob:" + k, recipe=change(base, params={k: 2})) for k in ("甲", "乙")]
    assert Evolution._join(base, picks)["params"] == {"甲": 2, "乙": 2}


def test_a_query_sent_instead_of_a_method_is_explained_in_one_go():
    # 便宜模型常把“查数据”的代码又交一遍。只说缺第一个函数，它补一个就又被退回，两次机会都浪费了
    with pytest.raises(newpart.PartError) as told:
        newpart.check("def look(history):\n    return 'x'\n", form="program")
    words = str(told.value)
    assert "fit(history)" in words and "predict(model, history, rows)" in words and "查数据" in words
    with pytest.raises(newpart.PartError) as told:
        newpart.check("def fit(history):\n    return 1\n", form="program")
    assert "predict(model, history, rows)" in str(told.value) and "fit(history)" not in str(told.value) and "查数据" not in str(told.value)


def test_knobs_must_be_plain_lists():
    assert newpart.knobs_of("KNOBS = {'a': [1, 2], 'b': [3]}") == {"a": [1, 2]}
    assert newpart.knobs_of("x = 1") == {}
    for bad in ("KNOBS = {'a': open}", "KNOBS = {'a': 3}", "KNOBS = [1]", "KNOBS = {'a': [[1], 2]}"):
        with pytest.raises(newpart.PartError, match="KNOBS"):
            newpart.knobs_of(bad)


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
def test_query_hides_identifiers_and_acceptance_rows_and_is_short():
    table = people().rename(columns={"会员编号": "姓名"})
    judge = Judge(table, Problem(sentence="", kind="class", target="是否流失", drop=("姓名",)))
    out = newpart.look("def look(history):\n    return str(list(history.columns)) + str(len(history))", judge)
    assert "姓名" not in out and str(judge.dev.n) in out and judge.dev.n < len(table)
    assert len(newpart.look("def look(history):\n    return 'x' * 99999", judge)) <= newpart.WORDS
    with pytest.raises(newpart.PartError):
        newpart.look("def look(history):\n    return open('/etc/passwd').read()", judge)


def test_plain_words_are_understood():
    """中文数字、量词、说明用途的半句话，都不该让用户自己去改。"""
    from lib.graph_loop.problem import numerals

    for said, meant in {"接下来七天": "接下来7天", "两百个": "200个", "一万两千件": "12000件", "二十四小时": "24小时", "万一不够": "万一不够", "一些货": "一些货"}.items():
        assert numerals(said) == meant
    days = pd.date_range("2024-01-01", periods=120)
    visits = pd.DataFrame({"日期": days, "节假日": 0, "保洁班次": np.arange(120) % 3, "当天气温": np.arange(120.0) % 17, "来客": np.arange(120.0) % 29})
    draft, _ = understand("每周要提前知道接下来七天每天大概来多少人，好排班和安排车辆", visits)
    assert (draft.kind, draft.target, draft.span, draft.late) == ("number", "来客", 7, ("当天气温",))
    calls = pd.DataFrame({"期次": np.repeat(pd.date_range("2024-01-01", periods=6, freq="MS"), 300), "年龄": np.arange(1800) % 50,
                          "本次通话时长秒": np.arange(1800.0) % 401, "成交金额": np.arange(1800.0) % 97})
    draft, _ = understand("每一期有两千个老客户，电话员只打得完两百个，请告诉我先打给谁，成交的钱才最多", calls)
    assert (draft.kind, draft.target, draft.capacity) == ("rank", "成交金额", 200) and "本次通话时长秒" in draft.late
    parts = pd.DataFrame({"湿度": np.arange(200.0), "温度": np.arange(200.0)[::-1], "损耗率": np.arange(200.0) % 13, "备注码": np.arange(200) % 7})
    assert understand("估一估到货时会坏掉百分之几", parts)[0].target == "损耗率"


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
def test_failed_query_gets_one_more_try(monkeypatch):
    frame = shop()
    judge = Judge(frame, confirm(understand("明天卖多少", frame)[0], {}, frame), workers=None)
    asked = []

    class Slip(Advisor):
        def ask(self, prompt):
            asked.append(prompt)
            return "```python\ndef look(history):\n    return " + ("history['没有这一列']" if len(asked) == 1 else "'共' + str(len(history)) + '行'") + "\n```"

    monkeypatch.setattr(Advisor, "_task", lambda self, *a, **k: "题目")
    advisor = Slip(6)
    assert advisor.look(judge, None, None, rounds=1).startswith("共") and advisor.seen.startswith("共")
    assert len(asked) == 2 and "没有运行成功" in asked[1] and "没有这一列" in asked[1]


DIG = """```python
def look(history):
    left = history["误差"].dropna()
    assert len(left) and history["样外预测"].notna().sum() == len(left)
    return "误差平均 " + str(round(float(left.mean()), 2)) + "，考过 " + str(len(left)) + " 行"
```"""


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
def test_after_acceptance_the_newest_records_are_used_to_improve():
    """验收以后才把最新一段放进来：大模型看误差再改，另开一条路线；验收成绩不变，更准才换。"""
    table = shop()
    judge = Judge(table, number())
    info = analyze(judge)[1]
    rough = PROGRAM.replace("median()\n\n", "median() * 1.3\n\n")
    writer = Writer(LOOK, "够了", rough, DIG, PROGRAM, DIG, rough.replace("1.3", "1.6"))
    evolution = Evolution(judge, info, options=replace(WRITE, reviews=4), advisor=writer)
    before = evolution.run(candidates(judge, info))
    assert writer.calls == 3, "验收之前不看误差"
    accepted = judge.accept(before.recipe, {}, "测试")["loss"]
    whole = Judge(table, number(), reserve=False)
    assert not whole.final_mask.any() and whole.dev.n == judge.dev.n + judge.final_mask.sum() and whole.val.max() == whole.dev.n - 1
    with pytest.raises(JudgeError):
        whole.accept(before.recipe, {}, "测试")
    after = evolution.renew(whole, analyze(whole)[1])
    last = str(pd.to_datetime(table["日期"]).max().date())
    assert writer.calls == 7 and "样外预测" in writer.prompts[3] and last in writer.prompts[3] and "最新数据" in writer.prompts[3]
    assert "误差平均" in writer.prompts[4] and "你刚查过它的误差" in writer.prompts[4]
    reviewed = [v for v in evolution.versions.values() if v.group == "review"]
    assert [v.line for v in reviewed] == ["program2", "program3"] and reviewed[0].status == "留" and reviewed[1].status == "停"
    base = next(v for v in evolution.versions.values() if v.group == "renew" and v.recipe == before.recipe)
    assert after.loss <= base.loss and evolution.champion is after
    assert judge.accept(before.recipe, {}, "测试")["loss"] == accepted


def test_update_without_a_model_keeps_the_accepted_version_unless_better():
    table = people()
    problem = Problem(sentence="", kind="class", target="是否流失", drop=("会员编号",))
    judge, whole = Judge(table, problem), Judge(table, problem, reserve=False)
    info = analyze(judge)[1]
    evolution = Evolution(judge, info, options=FAST)
    before = evolution.run(candidates(judge, info))
    after = evolution.renew(whole, analyze(whole)[1])
    base = next(v for v in evolution.versions.values() if v.group == "renew" and v.recipe == before.recipe)
    assert whole.dev.n == len(table) and after.loss <= base.loss and sum(v.status == "采用" for v in evolution.versions.values()) == 2


TALK = {"said": "你想每周一定好整周每天备多少货，断货比积压更亏。", "ask": [{"ask": "断货一件亏多少？", "why": "决定多备还是少备", "options": ["和积压差不多", "是积压的 4 倍"]}],
        "define": {"kind": "stock", "target": "销量", "late": ["实际气温", "卖断货", "没有这一列"], "lead": 1, "wait": 0, "span": 7, "under": 4, "soldout": "卖断货", "make": None},
        "card": {"要做的决定": "每天备多少货"}, "risk": ["没有记录积压"]}


def talk(**more):
    return "好的：" + json.dumps({**TALK, **more, "define": {**TALK["define"], **more.get("define", {})}}, ensure_ascii=False)


def test_claude_talks_with_the_user_until_the_problem_is_clear(tmp_path):
    """问清问题：先说自己的理解，再问最要紧的；用户回答以后更新定义；用户亲手改过的以用户为准。"""
    body = shop().to_csv(index=False).encode()
    writer = Writer(talk(), talk(ask=[], define={"under": 2, "span": 1}), "看不懂")
    project = Project.create(tmp_path, "货架老是空，帮我想想办法", body, "店.csv", advisor=writer)
    project.interview()
    project.interview()
    got = {a["id"]: a["value"] for a in project.asks()}
    assert writer.calls == 1 and got["kind"] == "stock" and got["target"] == "销量" and got["span"] == 7 and got["under"] == 4 and got["soldout"] == "卖断货"
    assert set(got["late"]) == {"实际气温", "卖断货"} and project.state["card"] == TALK["card"] and project.state["talk"][-1]["ask"][0]["options"] == TALK["ask"][0]["options"]
    assert "货架老是空" in writer.prompts[0] and "东店" in writer.prompts[0] and "2024-0" not in writer.prompts[0]
    project.interview("其实每天都能补货", {"under": 3})
    got = {a["id"]: a["value"] for a in project.asks()}
    assert "他：其实每天都能补货" in writer.prompts[1] and "断货一件亏多少" in writer.prompts[1] and got["span"] == 1 and got["under"] == 3
    before = project.state["draft"]
    project.interview("再改改")
    assert project.state["draft"] == before and [t["who"] for t in project.state["talk"]] == ["claude", "user", "claude", "user", "claude"]
    assert Project(tmp_path, project.name).state["talk"] == project.state["talk"]


def test_definitions_that_do_not_fit_are_never_used(tmp_path):
    body = shop().to_csv(index=False).encode()
    for wrong in ("看不懂", talk(define={"target": "不存在"}), talk(define={"target": "门店"})):
        project = Project.create(tmp_path, "预测明天每个门店的销量", body, "店.csv", advisor=Writer(wrong, wrong))
        before = project.state["draft"]
        project.interview()
        assert project.state["draft"] == before and project.state["read"] is False


def machines(count=14, days=150, seed=3):
    """设备每天一行，坏了就换新。当天是否故障、还能用多少天（没坏过的是空的）。"""
    rng, rows = np.random.default_rng(seed), []
    for k in range(count):
        life, age = int(rng.integers(40, 80)) if k % 3 else 10 ** 6, 0
        for d, day in enumerate(pd.date_range("2024-01-01", periods=days)):
            broken = age >= life
            rows.append((str(day.date()), f"机{k}", round(40 + 30 * min(1, age / 70) ** 3 + rng.normal(0, 1), 1), "是" if broken else "否", max(0, life - age) if life < 1000 and d + life - age < days else np.nan))
            age = 0 if broken else age + 1
    return pd.DataFrame(rows, columns=["日期", "设备", "温度", "当天故障", "剩余天数"])


def test_result_column_can_be_made_from_another_and_never_peeks_ahead(tmp_path):
    """想提前安排检修：表里没有“未来 20 天会不会坏”，就从“当天故障”算出来；没坏过的设备也用上；还没到期的留空。"""
    make = {"how": "within", "column": "当天故障", "value": "是", "periods": 20, "name": "未来20天会不会坏"}
    writer = Writer(talk(define={"kind": "class", "target": "当天故障", "late": ["剩余天数"], "span": 1, "under": 5, "soldout": None, "make": make}))
    project = Project.create(tmp_path, "想提前安排检修", machines().to_csv(index=False).encode(), "机器.csv", advisor=writer)
    project.interview()
    p, table = Problem.load(project.state["draft"]), project.table
    assert p.target == "未来20天会不会坏" and p.wait == 20 and p.lead == 21 and p.positive == "会" and "机器" not in p.payload()
    one = table[table["设备"] == "机1"].reset_index(drop=True)
    broke = np.flatnonzero(one["当天故障"] == "是")
    for i, said in enumerate(one[p.target]):
        soon = ((broke > i) & (broke <= i + 20)).any()
        assert pd.isna(said) if i + 20 >= len(one) else said == ("会" if soon else "不会"), "没满 20 天的一律留空：只留下已经坏了的，会让最近这段看着全是坏的"
    assert {a["id"]: a["value"] for a in project.asks()}["wait"] == 20 and project.about()["made"].startswith("往后 20 天里")
    judge = project.judge(p)
    for train, val in judge.folds:
        assert judge.dev.t[train].max() + 20 < judge.dev.t[val].min(), "答案还没揭晓的记录不能拿来学"
    # 回到原来那一列时，算出来的列不能混进线索
    back = project._confirm(p, {"target": "当天故障", "wait": 0})
    assert back.lead == 1 and p.target in back.drop and p.target not in back.late
    assert Problem.load(p.payload()) == p and "wait" not in back.payload()


def gauges(days=260, units=20, seed=0):
    """仪表每天都有读数，“未来10天会不会坏”要等 10 天。坏之前读数会升高，所以最近几天的读数最要紧。"""
    rng, rows = np.random.default_rng(seed), []
    for k in range(units):
        left = int(rng.integers(5, 60))
        for day in pd.date_range("2024-01-01", periods=days):
            rows.append((day, f"机{k:02d}", round(10 + 8 * max(0, 1 - left / 12) + rng.normal(0, .8), 2), "是" if left == 0 else "否"))
            left = int(rng.integers(15, 60)) if left == 0 else left - 1
    out = pd.DataFrame(rows, columns=["日期", "设备", "读数", "当天坏了"]).sort_values(["日期", "设备"], ignore_index=True)
    from lib.graph_loop import derive

    return derive.add(out, SOON, "日期", ("设备",), 86400)


SOON = {"how": "within", "column": "当天坏了", "value": "是", "periods": 10, "name": "未来10天会不会坏"}


def soon(**more):
    return Problem("", "rank", "未来10天会不会坏", time="日期", keys=("设备",), late=("读数", "当天坏了"), positive="会", capacity=3, pool=20, lead=11, wait=10, **more)


def test_readings_are_used_up_to_yesterday_even_if_the_answer_takes_days():
    """结果要等 10 天才知道，读数当天就有。只能把结果藏 10 天，不能连读数一起藏。"""
    judge = Judge(gauges(), soon())
    board, names = judge.dev, judge.dev.block("late")[0]
    last = board.block("late")[1][:, names.index("“读数”最近一次的值")]
    frame = board.frame.assign(昨天=board.frame.groupby("设备")["读数"].shift(1))
    ok = frame["昨天"].notna()
    assert np.allclose(last[ok], frame["昨天"][ok], atol=1e-4), "最近一次的读数应该是昨天的"
    assert judge.selfcheck()
    since, day = board.block("late")[1][:, names.index("离上次“当天坏了”为“是”的天数")], frame["日期"].where(frame["当天坏了"] == "是")
    truth = (frame["日期"] - day.groupby(frame["设备"]).transform(lambda s: s.ffill().shift(1))).dt.days
    assert np.allclose(since, truth, equal_nan=True), "离上次出事过了几天，也要算到昨天"
    slow = Judge(gauges(), soon(slow=("读数",))).dev
    old = slow.block("late")[1][:, slow.block("late")[0].index("“读数”最近一次的值")]
    assert judge.trial(make("boost", ["raw", "late"]))["loss"] < .75 * Judge(gauges(), soon(slow=("读数", "当天坏了"))).trial(make("boost", ["raw", "late"]))["loss"]
    assert np.allclose(old[ok & np.isfinite(old)], frame.groupby("设备")["读数"].shift(11)[ok & np.isfinite(old)], atol=1e-4), "和结果一样要等的列，照旧藏满"


def test_a_countdown_column_waits_as_long_as_the_answer():
    """“剩余天数”“未来7天会不会停机”记的是以后的事，虽然也在表里，不能当成昨天就知道。"""
    table = gauges()
    broke = table["当天坏了"].eq("是")
    for _, g in table.groupby("设备"):
        hit = np.flatnonzero(broke[g.index])
        table.loc[g.index, "还能用几天"] = [float(hit[hit >= i][0] - i) if (hit >= i).any() else np.nan for i in range(len(g))]
    table["离散标记"] = table["还能用几天"]  # 名字看不出来，但每天正好少 1
    draft = Problem("", "rank", "未来10天会不会坏", time="日期", keys=("设备",), positive="会", capacity=3, pool=20, lead=11, wait=10)
    got = confirm(draft, {"late": ["读数", "当天坏了", "还能用几天", "离散标记"]}, table)
    assert set(got.slow) == {"还能用几天", "离散标记"} and got.soon == ("读数", "当天坏了")
    assert Problem.load(got.payload()) == got and "slow" not in soon().payload()
    assert confirm(draft, {"late": ["读数"], "slow": ["读数"]}, table).slow == ("读数",)


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
def test_written_program_sees_recent_readings_but_not_unripe_answers():
    judge = Judge(gauges(), soon())
    source = """
import numpy as np, pandas as pd
def fit(history, knobs):
    assert history['未来10天会不会坏'].notna().all()
    return 0
def predict(model, history, rows):
    day, blank = rows['日期'].min(), history['未来10天会不会坏'].isna()
    assert (day - history['日期'].max()).days == 1, '读数要给到昨天'
    assert (day - history.loc[~blank, '日期'].max()).days == 11, '结果只能给到 11 天前'
    assert history['读数'].notna().all() and history['当天坏了'].notna().all()
    return rows['设备'].map(history.groupby('设备')['读数'].last()).to_numpy(float)
"""
    train, val = judge.folds[-1]
    recipe = newpart.admit_program(source, "看昨天的读数", "", judge)
    assert judge.trial(recipe)["loss"] < .85 * judge.trial(judge.simple())["loss"]
    job, _ = newpart._job({"source": ""}, judge.dev)
    upto, picks, sure = job["cuts"][-1]
    assert job["history"][judge.dev.problem.time].iloc[upto - 1] > job["history"][judge.dev.problem.time].iloc[sure - 1] and "未来10天会不会坏" in job["blank"]
    peek = "def part(history, rows):\n    import pandas as pd\n    return {'最近的结果': rows['设备'].map(history.groupby('设备')['未来10天会不会坏'].last()).astype(float)}"
    assert newpart.admit(peek, "最近一次结果", "", judge), "没到期的结果是空的，取到的只会是到期的，不算偷看"


def test_days_whose_only_answers_are_the_early_ones_do_not_count():
    """用户自己的表里，最近几天只有已经坏了的才填了“会”，其余空着。拿来打分会虚高，也会教坏交付的办法。"""
    table = gauges()
    late = table["日期"] > table["日期"].max() - pd.Timedelta(days=10)
    broke = table.assign(b=table["当天坏了"].eq("是")).groupby("设备")["b"].transform(lambda s: s[::-1].cummax()[::-1].shift(-1, fill_value=False))
    table.loc[late & broke, "未来10天会不会坏"] = "会"
    judge = Judge(table, soon())
    assert judge._all["日期"].max() == table["日期"].max() - pd.Timedelta(days=10) and any("还不知道结果" in n for n in judge.notes)


def test_new_table_uses_unanswered_recent_days_and_ranks_each_day():
    """给今天的设备排队时，最近 10 天的读数虽然还没有答案，也要用上；一次交来几天，就每天各排各的。"""
    from lib.graph_loop.project import next_sheet, score

    table = gauges()
    judge, recipe = Judge(table, soon(), reserve=False), make("boost", ["raw", "late"])
    days = pd.date_range(table["日期"].max() + pd.Timedelta(days=1), periods=1)
    today = pd.DataFrame({"日期": days[0], "设备": [f"机{k:02d}" for k in range(20)]})
    calm = table.copy()
    recent = calm["日期"] > calm["日期"].max() - pd.Timedelta(days=5)
    calm.loc[recent, "读数"] = 10.0
    hot = calm.copy()
    hot.loc[recent & (hot["设备"] == "机07"), "读数"] = [12.7, 13.3, 14.0, 14.7, 15.3]  # 一天天升高，正是快坏的样子
    def place(t):
        return score(Judge(t, soon(), reserve=False), recipe, today)[0].set_index("设备")["名次"]["机07"]
    listed = score(Judge(hot, replace(soon(), capacity=6), reserve=False), recipe, today)[0].set_index("设备")
    said, on = listed["突出的线索"], listed["进名单"] == "是"
    assert on.sum() == 6 and (said[~on] == "").all() and (said[on] != "").all() and "“读数”" in said["机07"] and "20 个里第 1 高" in said["机07"], said[on].tolist()
    assert sum("“读数”" in v for v in said) == 1, "别的机器读数都一样，不能说成突出"
    assert place(hot) + 5 <= place(calm), "最近几天读数一路升高的那台，名次要明显往前"
    sheet, blank = next_sheet(Judge(table.assign(车间=table["设备"].str[-1], 用了几天=table.groupby("设备").cumcount(), 班次=np.random.default_rng(0).choice(["早", "晚"], len(table)), 休息=table["日期"].dt.dayofweek.map(lambda d: "是" if d > 4 else "否")), soon()))
    assert len(sheet) == 20 and set(sheet["日期"]) == {"2024-09-17"} and blank == ["班次"] and "读数" not in sheet and set(sheet["用了几天"]) == {260} and set(sheet["休息"]) == {"否"}
    assert (sheet["车间"] == sheet["设备"].str[-1]).all()
    assert score(judge, recipe, next_sheet(judge)[0])[0]["名次"].tolist() == score(judge, recipe, today)[0]["名次"].tolist()
    more = table[table["日期"] > table["日期"].max() - pd.Timedelta(days=3)].drop(columns="未来10天会不会坏")
    out, _ = score(judge, recipe, pd.concat([more, today]), made=SOON)
    assert out.groupby("日期")["名次"].apply(lambda s: sorted(s) == list(range(1, 21))).all() and out.groupby("日期")["进名单"].apply(lambda s: (s == "是").sum()).eq(3).all()


def test_a_column_made_for_an_earlier_definition_is_removed(tmp_path):
    """先按 20 天算，用户说要 30 天：上一轮算出来的那一列装着以后的情况，不能留在表里让人误会。已经用它跑过的，要留着。"""
    make = {"how": "within", "column": "当天故障", "value": "是", "periods": 20, "name": "未来20天会不会坏"}
    def say(n):
        return talk(define={"kind": "class", "target": "当天故障", "late": ["剩余天数"], "span": 1, "under": 5, "soldout": None, "make": {**make, "periods": n, "name": f"未来{n}天会不会坏"}})
    project = Project.create(tmp_path, "想提前安排检修", machines().to_csv(index=False).encode(), "机器.csv", advisor=Writer(say(20), say(30), say(10)))
    project.interview()
    project.interview("要提前 30 天")
    p = Problem.load(project.state["draft"])
    assert p.target == "未来30天会不会坏" and "未来20天会不会坏" not in [*project.table.columns, *p.drop, *project.preview()["columns"]]
    assert [m["name"] for m in Project(tmp_path, project.name).state["made"]] == ["未来30天会不会坏"]
    project.state["branches"]["第一次"] = {"status": "完成", "problem": p.payload()}
    project.interview("还是 10 天吧")
    p = Problem.load(project.state["draft"])
    assert p.target == "未来10天会不会坏" and "未来30天会不会坏" in project.table.columns and "未来30天会不会坏" in p.drop
    assert "未来30天会不会坏" not in project.preview()["columns"] and p.target in project.preview()["columns"]


def test_waiting_time_is_guessed_from_names_and_warned_when_missing():
    from lib.graph_loop.problem import echo

    table = machines()
    draft, asks = understand("预测每台设备的剩余天数", table)
    assert draft.target == "剩余天数" and draft.wait > 10 and draft.lead == draft.wait + 1
    assert next(a for a in asks if a["id"] == "lead")["value"] == 1
    assert not echo(draft, table) and "虚高" in echo(confirm(draft, {"wait": 0}, table), table)
    assert not echo(number(), shop())


# ---- 大模型改父代的代码 ----
def edit(old, new, name="改一处", number=1):
    return f"改动{number}：{name}\n理由：试一处改动\n<<<<<<< 原来\n{old}\n=======\n{new}\n>>>>>>> 改完"


def test_edits_must_match_the_parent_exactly_once():
    from lib.graph_loop.breed import patch

    source = "a = 1\nb = 2\nc = a + b\n"
    assert patch(source, edit("b = 2", "b = 3")) == "a = 1\nb = 3\nc = a + b\n" and patch(source, "没有改动") is None
    assert patch(source, edit("b = 2", "") + "\n" + edit("c = a + b", "c = a")) == "a = 1\n\nc = a\n"
    for wrong, why in ((edit("b = 9", "b = 3"), "0 处"), (edit("a", "x"), "2 处"), (edit("b = 2", "b = = 3"), "语法错误")):
        with pytest.raises(newpart.PartError, match=why):
            patch(source, wrong)


def test_one_reply_is_split_into_separate_edits():
    from lib.graph_loop.breed import patch, pieces

    reply = "先说两句。\n" + edit("a = 1", "a = 2  \n# 改动9：这是代码里的注释", "甲") + "\n\n**改动2：乙**\n理由：两段一起改\n" + "\n".join(edit(x, x + "0").split("\n", 2)[2] for x in ("b = 2", "c = 3")) + "\n改动3：没有代码的不算\n理由：空话"
    got = pieces(reply)
    assert [(t, w) for t, w, _ in got] == [("甲", "试一处改动"), ("乙", "两段一起改")]
    source = "a = 1\nb = 2\nc = 3\n"
    assert patch(source, got[1][2]) == "a = 1\nb = 20\nc = 30\n"
    assert patch(patch(source, got[1][2]), got[0][2]).startswith("a = 2")
    assert pieces("没有改动") == []


def breeder(room, rounds=3, gains=(0.01, 0.01, 0.01), said="剩下的看不出规律"):
    """只看收手的规矩：每一轮进步多少由 gains 给定，Claude 说没说到头由 said 给定，核对出来还有多少空间由 room 给定。"""
    from types import SimpleNamespace

    from lib.graph_loop.breed import Breeder

    told, turns = [], []
    line = SimpleNamespace(id="a", loss=1.0, recipe={"model": "program", "source": "Ridge"}, trial={"rows": np.arange(4.0)})
    e = SimpleNamespace(opt=SimpleNamespace(seed=0), advisor=SimpleNamespace(name="Claude"), lines={"program": line}, _can_ask=lambda: True, _over=lambda share=1: False, sink=lambda kind, v: told.append(v))
    b = Breeder(e, rounds)
    b.room_left = lambda: room

    def turn(n):
        turns.append(n)
        b.enough = said
        return gains[n]

    b.turn = turn
    b.run()
    return turns, told


def test_claude_may_stop_early_only_when_the_scores_agree():
    turns, told = breeder(0.0)
    assert turns == [0] and "剩下的看不出规律" in told[-1]["text"] and "提前收手" in told[-1]["title"]
    turns, told = breeder(0.02)
    assert turns == [0, 1, 2] and "2.0%" in told[0]["text"] and "接着改" in told[0]["title"]


def test_first_round_sends_small_edits_and_a_new_structure():
    """第一轮逐处改和换结构一起上；以后接着小改，有互补的才交叉。只有一条路线时，先添一条不同道理的。"""
    from types import SimpleNamespace

    from lib.graph_loop.breed import Breeder

    def head(name, loss, rows):
        return SimpleNamespace(id=name, line=name, loss=loss, recipe={"model": "program", "source": name}, trial={"rows": np.array(rows)})

    a, b = head("a", 1.0, [1.0, 2.0, 3.0, 4.0]), head("b", 1.02, [4.0, 1.0, 3.0, 2.0])
    mixed = {"loss": 0.98}
    e = SimpleNamespace(opt=SimpleNamespace(seed=0), lines={"a": a, "b": b}, judge=SimpleNamespace(trial=lambda recipe: mixed))
    breed = Breeder(e)
    assert breed.jobs(0) == [("改错", (a,)), ("换结构", (a,))]
    assert breed.jobs(1) == [("改错", (a,)), ("交叉", (a, b))]
    breed.paired.add(("a", "b"))
    assert breed.jobs(2) == [("改错", (a,))], "交叉过的一对不再重来"
    e.lines = {"a": a}
    assert Breeder(e).jobs(0) == [("改错", (a,)), ("新血", ())]


def test_one_round_without_progress_is_enough_to_stop():
    """改了一轮几乎没有更准，再改一轮也不值那份钱。停下来要告诉用户。"""
    turns, told = breeder(0.02, gains=(0.01, 0.001, 0.01), said="")
    assert turns == [0, 1] and "没有更准" in told[-1]["title"]
    turns, told = breeder(0.02, said="")
    assert turns == [0, 1, 2] and not told


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
def test_claude_can_answer_that_nothing_is_left_to_fix():
    from types import SimpleNamespace

    from lib.graph_loop.advisor import Enough, parse_program

    judge = Judge(shop(), number())
    info = analyze(judge)[1]
    title, why, source = parse_program(PROGRAM)
    recipe = newpart.admit_program(source, title, why, judge)
    trial = judge.trial(recipe)
    parent = SimpleNamespace(title="父代", loss=trial["loss"], recipe=recipe, trial=trial)
    writer = Writer("到头了：剩下的误差看不出规律", "到头了：剩下的误差看不出规律", edit("没有这一行", "x"))
    with pytest.raises(Enough, match="看不出规律"):
        writer.edits("改错", judge, info, trial, (parent,), seen="误差没有规律")
    assert "到头了" in writer.prompts[0]
    # 没查过误差就没有根据，不给这个选项，说了也不算
    with pytest.raises(RuntimeError, match="没有通过检验"):
        writer.edits("改错", judge, info, trial, (parent,))
    assert "到头了" not in writer.prompts[1].split("你上一次给的")[0]


class Breeding(Advisor):
    """按任务给出不同回答的假大模型：先写一个粗糙的办法，再一点点改好。"""
    name = "测试代写"

    def __init__(self, limit=40):
        super().__init__(limit=limit)
        self.prompts = []

    def ask(self, prompt):
        with self._lock:
            self.prompts.append(prompt)
            n = len(self.prompts)
        if "这一次的任务：改错" in prompt:
            return edit("* 1.3", "* 1.0", "去掉多乘的") if "* 1.3" in prompt.split("这一次的任务")[1] else edit("nan=float(model.median())", f"nan=float(model.median()) + {n / 1e4}", f"微调{n}")
        if "这一次的任务" in prompt:
            return PROGRAM.replace("分店分星期的平均", f"换个写法{n}").replace(".median()\n\n", f".quantile({0.45 + n / 1000})\n\n")
        if "提出解法" in prompt:
            return json.dumps({"found": ["每家店每个星期几都不同"], "library": [{"key": "near", "use": False, "why": "这里没有相似的旧例子"}],
                               "own": [{"name": "分店分星期", "idea": "各店各星期", "suits": "有规律", "plan": "分组取中位数"}]}, ensure_ascii=False)
        if "演化快结束了" in prompt:
            return json.dumps({"switch": ["门店", "没有的列"], "check": ["门店"], "why": "门店差别大"}, ensure_ascii=False)
        if "请把结果讲给他听" in prompt:
            return json.dumps({"why": "每家店都有自己的节奏。能省 987654 元。", "use": ["每天早上看一眼"], "careful": ["新店要小心"], "next": ["记下 31415 条"]}, ensure_ascii=False)
        if "样外预测" in prompt.split("数据说明")[0]:
            assert "想查：" in prompt
            return "想查：各店误差的平均\n" + DIG
        if "def look" in prompt:
            return "够了"
        return PROGRAM.replace("median()\n\n", "median() * 1.3\n\n")


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
def test_claude_leads_every_step_and_children_come_from_parent_code(tmp_path):
    """全流程：提方案、写第一代、改父代代码、定分工和检查单、写说明，每一步都有大模型，打分始终由程序来做。"""
    writer = Breeding()
    project = Project.create(tmp_path, "预测明天每个门店的销量", shop().to_csv(index=False).encode(), "店.csv", advisor=writer)
    project.start({"late": ["实际气温", "卖断货"], "kind": "number", "target": "销量"}, options=replace(FAST, seconds=150, rounds=2), wait=True)
    now = project.state["branches"][project.state["active"]]
    assert now["status"] == "完成", now
    nodes = project.graph.view()["nodes"]
    kids = [n for n in nodes if n["step"] == "版本" and n["data"]["move"] in ("改错", "交叉", "换结构", "新血")]
    first = next(n for n in nodes if n["step"] == "版本" and n["data"]["line"] == "program")
    better = next(n for n in kids if n["title"] == "去掉多乘的")
    code = [project.graph.nodes[n["id"]]["data"]["recipe"]["source"] for n in (first, better)]
    assert "* 1.3" in code[0] and "* 1.3" not in code[1]
    assert any(e["from"] == first["id"] and e["to"] == better["id"] for e in project.graph.view()["edges"])
    assert better["verdict"]["loss"] < first["verdict"]["loss"] and "比父代少错" in better["verdict"]["reason"]
    plans = next(n for n in nodes if n["step"] == "候选方案" and n["data"].get("plans"))["data"]["plans"]
    assert "没有相似的旧例子" in next(p for p in plans if p["key"] == "near")["skip"] and next(p for p in plans if p["key"] == "program")["name"] == "分店分星期"
    assert next(n for n in nodes if n["step"] == "分析数据")["data"]["found"] == ["每家店每个星期几都不同"]
    told = now["result"]["told"]
    assert told["why"] == "每家店都有自己的节奏。" and told["next"] == [], "事实里没有的数字，整句去掉"
    assert {c["where"][:4] for c in now["result"]["checked"]} == {"“门店”"} and all(c["rows"] >= 15 for c in now["result"]["checked"])
    final = next(n for n in reversed(nodes) if n["step"] == "可用的结果")["id"]
    used = {project.graph.nodes[r]["data"].get("line") for r in project.graph.ancestry(final)}
    assert not [d for d in now["result"]["dropped"] if d["id"] and project.graph.nodes[d["id"]]["data"]["line"] in used], "采用的路线不能又列在放弃里"
    # 等的时候用户看得见它在做什么
    log = [x["text"] for x in now["log"]]
    assert "想查：各店误差的平均" in log and "查到：每家店每个星期几都不同" in log and any(x.startswith("写好了“去掉多乘的”") for x in log)
    # 验收的结果从来不进提示词：只有写说明那一次在验收之后
    assert sum("验收结论" in p for p in writer.prompts) == 1 and "验收结论" in writer.prompts[-1]
    json.dumps(project.state, ensure_ascii=False)
    # 从图上任一站接着改，Claude 也照样先看数据、再改那一站的代码
    asked = len(writer.prompts)
    project.back(better["id"], "continue", options=replace(FAST, seconds=100, rounds=1), wait=True)
    again = project.state["branches"][project.state["active"]]
    assert again["status"] == "完成" and any("这一次的任务：改错" in p and "去掉多乘的" in p for p in writer.prompts[asked:])


ROUGH = """名字：粗糙的平均
理由：先有个样子
```python
import numpy as np
import pandas as pd
KNOBS = {"看几周": [8, 4]}

def fit(history, knobs):
    day = pd.to_datetime(history["日期"]).dt.dayofweek
    return history.groupby([history["门店"], day, history["促销"]])["销量"].median()

def predict(model, history, rows):
    day = pd.to_datetime(rows["日期"]).dt.dayofweek
    out = np.nan_to_num(model.reindex(list(zip(rows["门店"], day, rows["促销"]))).to_numpy(float), nan=float(model.median()))
    out = out * 1.1
    out = out + 6.0 * (day.to_numpy() >= 5)
    return out
```"""


@pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
def test_each_edit_is_tried_alone_and_the_useful_ones_are_stacked():
    """问一次，得来几处改动：有用的叠起来，没用的停掉，跑不通的说明原因；新开关的力度由本机试出来；下一轮用同一份查询重查，并把结果告诉大模型。"""
    class Many(Advisor):
        name = "测试代写"

        def __init__(self):
            super().__init__(limit=20)
            self.prompts = []

        def ask(self, prompt):
            with self._lock:
                self.prompts.append(prompt)
            if "样外预测" in prompt.split("数据说明")[0] and "这一次的任务" not in prompt:
                return "想查：平均误差\n" + DIG
            if "这一次的任务：改错" in prompt:
                if "out = out * 1.1" not in prompt.split("这一次的任务")[1]:
                    return "到头了：看不出规律"
                return "\n".join([edit("    out = out * 1.1\n", "", "去掉多乘的", 1), edit('KNOBS = {', 'KNOBS = {"周末加多少": [5.0, 0.0, 9.0], ', "周末少加一点", 2) + "\n" + edit("6.0 * (day", "MORE * (day").split("\n", 2)[2]
                                  + "\n" + edit("    day = pd.to_datetime(rows", "    model, MORE = model\n    day = pd.to_datetime(rows").split("\n", 2)[2] + "\n" + edit('["销量"].median()', '["销量"].median(), knobs["周末加多少"]').split("\n", 2)[2],
                                  edit("    return out", "    return out * 3", "翻三倍", 3), edit("没有这一行", "x", "套不上的", 4)])
            raise RuntimeError("这个测试不写整份代码")

    from lib.graph_loop.advisor import parse_program
    from lib.graph_loop.breed import Breeder

    judge = Judge(shop(), number())
    info = analyze(judge)[1]
    title, why, source = parse_program(ROUGH)
    evolution = Evolution(judge, info, options=replace(FAST, seconds=200), advisor=Many())
    evolution.begin = time.perf_counter()
    evolution.scout = judge.trial(judge.simple())
    first = evolution._version("program", newpart.admit_program(source, title, why, judge), [], title, why, "第一代")
    evolution._run([first])
    evolution.lines, evolution.history = {"program": first}, {"program": [first]}
    breed = Breeder(evolution, 2)
    breed.run()
    by = {v.title: v for v in evolution.versions.values()}
    head = evolution.lines["program"]
    assert head.loss < 0.9 * first.loss and "* 1.1" not in head.recipe["source"] and "MORE" in head.recipe["source"]
    assert by["去掉多乘的"].status == "合成" and by["翻三倍"].status == "停" and "小考" in by["翻三倍"].reason
    assert head.recipe["params"]["周末加多少"] == 0.0, "力度由本机试出来，不是照大模型猜的"
    stacked = next(v for v in evolution.versions.values() if v.title.startswith("再加上"))
    assert len(stacked.parents) == 2 and "2 处有用的改动叠在一起" in stacked.reason
    told = "\n".join(breed.tried)
    assert "套不上的：没能单独跑通" in told and "去掉多乘的：单独套上，误差少" in told and "已叠上" in told
    # 第二轮没有再请大模型查误差，是本机重跑的；逐处的结果都写进了提问
    asks = [p for p in evolution.advisor.prompts if "这一次的任务：改错" in p]
    assert sum("样外预测" in p.split("数据说明")[0] and "这一次的任务" not in p for p in evolution.advisor.prompts) == 1
    assert len(asks) == 2 and "误差平均" in asks[1] and "已叠上" in asks[1]


@pytest.mark.parametrize("reason, asked, words", [("You've hit your 5-hour limit", 1, "额度用完"),
    # 没有隔离环境就不能跑新写的代码，也就问不到连着两次没回应
    pytest.param("等待回复超时", 2, "没有回应", marks=pytest.mark.skipif(not newpart.available(), reason="没有隔离工具"))])
def test_when_claude_goes_silent_the_loop_finishes_with_what_it_has(tmp_path, reason, asked, words):
    """中途额度用完或叫不应：不再一次次干等，用已有的版本收尾，说明原因，之后还能接着改。"""
    class Gone(Breeding):
        def ask(self, prompt):
            if len(self.prompts) >= 6:
                self.silent = getattr(self, "silent", 0) + 1
                raise RuntimeError(reason)
            return super().ask(prompt)

    writer = Gone()
    project = Project.create(tmp_path, "预测明天每个门店的销量", shop().to_csv(index=False).encode(), "店.csv", advisor=writer)
    project.start({"late": ["实际气温", "卖断货"], "kind": "number", "target": "销量"}, options=replace(FAST, rounds=2), wait=True)
    now = project.state["branches"][project.state["active"]]
    assert now["status"] == "完成" and writer.silent <= asked + 1, "同时写的几个孩子可能各撞上一次"
    assert words in now["result"]["warnings"][0] and "继续改进" in now["result"]["warnings"][0]
    project.advisor = Breeding()
    project.back(now["champion"], "continue", options=replace(FAST, rounds=1), wait=True)
    assert project.state["branches"][project.state["active"]]["status"] == "完成" and project.advisor.calls > 2


def test_several_children_are_written_at_the_same_time():
    """几个孩子同时写，编号不能串。"""
    from concurrent.futures import ThreadPoolExecutor

    class Echo(Advisor):
        def ask(self, prompt):
            time.sleep(0.02)
            return f"{prompt}:{self._mine.number}"

    advisor = Echo(limit=50)
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(advisor._talk, [str(n) for n in range(24)]))
    assert [g.split(":")[0] for g in got] == [str(n) for n in range(24)] and len({g.split(":")[1] for g in got}) == 24 == advisor.calls


# ---- 规律加水平、整理列 ----
def busy(days=260, seed=5):
    """星期、促销、天气按倍数叠加，水平慢慢移动。天气有事前的预报和事后的实际值，两者有出入。"""
    rng, rows, level = np.random.default_rng(seed), [], {"东店": 60.0, "西店": 150.0, "南店": 90.0}
    for day in pd.date_range("2024-01-01", periods=days):
        rain = max(0.0, rng.normal(-3, 8))
        told = max(0.0, rain + rng.normal(0, 1.5)) if rain else 0.0
        for name in level:
            level[name] *= np.exp(rng.normal(0, 0.02))
            promo = int(rng.random() < 0.15)
            mean = level[name] * (1.5 if day.day_of_week >= 5 else 1) * (1.6 if promo else 1) * (0.6 if rain > 5 else 1)
            rows.append((day.strftime("%Y-%m-%d"), name, promo, round(told, 1), round(rain, 1), rng.poisson(mean)))
    return pd.DataFrame(rows, columns=["日期", "门店", "促销", "预报降雨", "实际降雨", "销量"])


def test_rhythm_beats_plain_history_when_effects_multiply():
    judge = Judge(busy(), number(late=("实际降雨",)))
    ours = judge.trial(make("rhythm", ["raw", "cal"]))
    assert ours["loss"] < 0.6 * judge.trial(judge.simple())["loss"]
    assert ours["loss"] < judge.trial(make("boost", ["raw", "cal", "level"]))["loss"]


@pytest.mark.parametrize("capped", [False, True])
def test_rhythm_never_sees_results_after_the_decision(capped):
    """决定时刻之后的结果和事后才知道的列全部改掉，答案必须一模一样。"""
    table = shop(200, capped=capped)
    problem = Problem("", "stock", "销量", time="日期", keys=("门店",), late=("实际气温", "卖断货"), soldout="卖断货", under=3.0, lead=3, span=2) if capped else number(lead=3, span=2)
    judge = Judge(table, problem)
    train, val = judge.folds[-1]
    start = judge.dev.t[val] - judge.dev.gap[val]
    ask, recipe = val[start == start.min()], make("rhythm", ["raw", "cal"])
    frame, later = judge.dev.frame.copy(), judge.dev.t > int(start.min())
    frame.loc[later, ["销量", "实际气温"]] = [9999, -50]
    other = Board(frame, problem, vocab=judge.vocab)
    assert np.allclose(fit(recipe, judge.dev, train).predict(judge.dev, ask), fit(recipe, other, train).predict(other, ask))


def test_rhythm_sees_through_sold_out_days():
    rng, rows, truth = np.random.default_rng(8), [], []
    for day in pd.date_range("2024-01-01", periods=400):
        for name, level in (("东店", 40), ("西店", 80)):
            mean = level * (1.5 if day.day_of_week >= 5 else 1)
            need, stock = rng.poisson(mean), int(mean * rng.uniform(0.85, 1.3))
            rows.append((day.strftime("%Y-%m-%d"), name, min(need, stock), "是" if need > stock else "否"))
            truth.append(need)
    judge = Judge(pd.DataFrame(rows, columns=["日期", "门店", "销量", "卖断货"]), Problem("", "stock", "销量", time="日期", keys=("门店",), late=("卖断货",), soldout="卖断货", under=3.0))
    train, val = judge.folds[-1]
    pred = fit(make("rhythm", ["raw", "cal"]), judge.dev, train).predict(judge.dev, val)
    enough = float((np.array(truth)[judge.dev.frame.index[val]] <= pred).mean())
    assert 0.6 < enough < 0.88  # 多备的损失是少备的三分之一，应当有七成半的日子够卖


def test_rhythm_handles_many_places():
    rng = np.random.default_rng(3)
    size, week = rng.uniform(20, 200, 120), np.array([1, 1, 1, 1, 1.1, 1.6, 1.5])
    days = pd.date_range("2024-01-01", periods=90)
    table = pd.DataFrame([(d.strftime("%Y-%m-%d"), f"点{i}", rng.poisson(size[i] * week[d.day_of_week])) for d in days for i in range(120)], columns=["日期", "门店", "销量"])
    judge = Judge(table, number(late=()))
    began = time.perf_counter()
    assert judge.trial(make("rhythm", ["raw", "cal"]))["loss"] < 1.15 * judge.trial(make("smooth", ["raw", "cal"]))["loss"]
    assert time.perf_counter() - began < 120


def test_rhythm_says_why_it_does_not_fit():
    from lib.graph_loop.rhythm import suits

    assert "没有时间" in suits(Judge(people(), Problem("", "class", "是否流失", late=(), drop=("会员编号",))).dev)
    quiet = shop(200).assign(销量=lambda d: np.where(np.arange(len(d)) % 3 == 0, d["销量"], 0))
    judge = Judge(quiet, number())
    assert "0" in suits(judge.dev)
    plan = next(c for c in candidates(judge, analyze(judge)[1]) if c["key"] == "rhythm")
    assert plan["skip"]


def test_wrong_units_are_mended_from_the_other_columns():
    from lib.graph_loop.tidy import apply, learn, mend, wrong_unit

    rng = np.random.default_rng(0)
    size = rng.lognormal(3, 0.3, 1500)
    hours = size / 10 * np.exp(rng.normal(0, 0.05, 1500))
    typed = hours.copy()
    typed[:12] *= 60
    plan = learn(["件数", "用时"], np.column_stack([size, typed]), [False, False])
    assert set(plan["unit"]) == {"用时"}
    made = dict((c[0], c[1]) for c in apply(plan, ["件数", "用时"], np.column_stack([size, typed]), [False, False]))
    assert np.allclose(made["用时"][:12], np.log(hours[:12])) or np.allclose(made["用时"][:12], hours[:12])
    height = rng.normal(170, 8, 800)
    wrong = np.where(np.arange(800) < 9, height / 100, height)
    assert np.allclose(mend(wrong, wrong_unit(wrong)), height)
    assert wrong_unit(height) is None and not learn(["甲", "乙"], np.column_stack([size, hours]), [False, False])["unit"]


def test_list_model_does_not_give_up_on_rare_big_values():
    rng = np.random.default_rng(4)
    rows = 4000
    a, b = rng.normal(size=rows), rng.normal(size=rows)
    hit = rng.random(rows) < 1 / (1 + np.exp(3.0 - 1.5 * a))
    table = pd.DataFrame({"编号": np.arange(rows), "甲": a, "乙": b, "金额": np.where(hit, np.exp(5 + 0.8 * b + rng.normal(0, 0.8, rows)), 0).round()})
    judge = Judge(table, Problem("", "rank", "金额", drop=("编号",), capacity=200, pool=rows))
    train, val = judge.folds[0]
    score = fit(make("smooth", ["raw"]), judge.dev, train).predict(judge.dev, val)
    best = np.argsort(-score)[: len(val) // 10]
    assert judge.dev.y[val][best].mean() > 2.5 * judge.dev.y[val].mean()


def test_one_easy_class_does_not_spoil_the_others():
    from sklearn.metrics import log_loss

    from lib.graph_loop.smooth import SmoothClassifier

    rng = np.random.default_rng(6)
    X = rng.normal(size=(1500, 4))
    kind = np.where(X[:, 0] > 1.2, 2, (rng.random(1500) < 1 / (1 + np.exp(-0.7 * X[:, 1]))).astype(int))
    chance = SmoothClassifier().fit(X[:1000], kind[:1000]).predict_proba(X[1000:])
    known = 1 / (1 + np.exp(-0.7 * X[1000:, 1]))
    easy = X[1000:, 0] > 1.2
    ideal = np.column_stack([np.where(easy, 1e-6, 1 - known), np.where(easy, 1e-6, known), np.where(easy, 1.0, 1e-6)])
    assert log_loss(kind[1000:], chance) < log_loss(kind[1000:], ideal / ideal.sum(1, keepdims=True)) + 0.06


def test_mended_units_are_told_and_cold_mornings_are_left_alone():
    from lib.graph_loop.tidy import wrong_unit

    rng = np.random.default_rng(2)
    cold = np.round(rng.normal(12, 7, 900), 1)
    cold[:6] = [0.1, 0.2, 0.1, -0.3, 0.1, 0.2]
    assert wrong_unit(cold) is None
    table = people(900).assign(身高=np.where(np.arange(900) < 12, 1.7, rng.normal(168, 8, 900).round(1)))
    facts = analyze(Judge(table, Problem("", "class", "是否流失", drop=("会员编号",))))[0]
    assert any("单位" in f["title"] and "身高" in f["text"] and "100 倍" in f["text"] for f in facts)


def test_queries_may_use_itertools_but_not_the_system():
    from lib.graph_loop import newpart

    body = "import {}\ndef look(history):\n    return str(len(history))\n"
    newpart.check(body.format("itertools"), "look")
    for name in ("os", "sys", "subprocess", "importlib", "pathlib", "socket"):
        with pytest.raises(newpart.PartError):
            newpart.check(body.format(name), "look")


def test_the_user_can_say_the_units_were_right_all_along(tmp_path):
    rng = np.random.default_rng(2)
    table = people(900).assign(身高=np.where(np.arange(900) < 12, 1.7, rng.normal(168, 8, 900).round(1)))
    problem = Problem("", "class", "是否流失", drop=("会员编号",))
    assert "asis" not in problem.payload()
    _, info = analyze(Judge(table, problem))
    assert info["units"] == ["身高"]
    sure = confirm(problem, {"asis": ["身高"]}, table)
    assert Problem.load(json.loads(json.dumps(sure.payload()))) == sure
    judge = Judge(table, sure)
    facts, info = analyze(judge)
    assert not info["units"] and not any("单位" in f["title"] for f in facts)
    assert np.nanmin(Board(table, sure).value("身高")) == 1.7 and np.nanmin(Board(table, problem).value("身高")) > 100


# ---- 每一行说的是谁 ----
def _points(days=120, points=30, seed=0):
    rng = np.random.default_rng(seed)
    out = pd.DataFrame([(d, f"东巷-{k:02d}") for d in pd.date_range("2024-01-01", periods=days) for k in range(points)], columns=["日期", "测点"])
    out["离层量"] = rng.normal(40, 20, len(out)).round(1)
    out["10天内是否掉块"] = (rng.random(len(out)) < 0.1).astype(int)
    return out


def test_changing_the_result_column_finds_the_object_again():
    frame = _points()
    draft, _ = understand("井下有三十个监测点，每天只能看八个点，请告诉我哪些点最可能掉块", frame)
    assert draft.keys == ("测点",) and draft.target != "测点"
    # 就算一开始把对象错当成了结果，用户把结果列改对以后，也要重新认出对象
    wrong = replace(draft, target="测点", keys=(), late=("离层量",), wait=0, lead=1, slow=())
    right = confirm(wrong, {"target": "10天内是否掉块", "kind": "rank", "late": ["离层量"], "wait": 10}, frame)
    assert right.keys == ("测点",)
    assert len(np.unique(Judge(frame, right, workers=None).dev.series)) == 30


def test_a_column_that_only_happens_to_differ_is_not_part_of_the_object():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame([(d, h, b) for d in pd.date_range("2024-01-01", periods=200) for h in ("一院", "二院", "三院") for b in ("A", "B", "O")], columns=["日期", "医院", "血型"])
    frame["司机编号"] = [f"S{v}" for v in rng.integers(0, 60, len(frame))]
    frame["用量"] = rng.poisson(20, len(frame))
    draft, _ = understand("明天每家医院各血型要备多少", frame)
    assert set(draft.keys) == {"医院", "血型"}


@pytest.mark.parametrize("person", [True, False])
def test_a_bed_changes_hands(person):
    """床位和住民都能把每天的行分开时，看换人那一刻读数断不断：断了，说的是人；不断，说的是床（机器）。"""
    rng = np.random.default_rng(2)
    rows, new = [], 0
    for bed in range(20):
        day, level = 0, rng.normal(70, 10)
        while day < 300:
            new, stay = new + 1, int(rng.integers(20, 80))
            level, age = (rng.normal(70, 10), int(rng.integers(60, 95))) if person else (level, 0)
            for d in range(day, min(300, day + stay)):
                level += rng.normal(0, 0.5)
                rows.append((pd.Timestamp("2024-01-01") + pd.Timedelta(days=d), f"{bed}床", f"R{new:04d}", round(level + rng.normal(0, 1), 1), age if person else round(rng.normal(25, 1), 1), int(rng.random() < 0.05)))
            day += stay + 2
    frame = pd.DataFrame(rows, columns=["日期", "床位", "住民编号", "心率", "年龄或室温", "7天内是否急送"])
    draft, _ = understand("每天只能重点看 5 个，哪些最可能急送医院", frame)
    assert draft.keys == (("住民编号",) if person else ("床位",))


def test_objects_numbered_with_plain_numbers_are_found():
    frame = _points()
    frame["测点"] = frame["测点"].str[-2:].astype(int) + 1
    assert understand("每天只能看八个点，请告诉我哪些点最可能掉块", frame)[0].keys == ("测点",)


def test_the_user_can_say_what_each_row_is_about():
    frame = _points()
    frame["班组"] = np.where(np.arange(len(frame)) % 2, "甲", "乙")
    draft, asks = understand("每天只能看八个点，请告诉我哪些点最可能掉块", frame)
    ask = next(a for a in asks if a["id"] == "keys")
    assert ask["value"] == ["测点"] and {"测点", "班组"} <= {o["value"] for o in ask["options"]}
    assert confirm(draft, {"keys": ["测点", "班组"]}, frame).keys == ("测点", "班组")
    with pytest.raises(TableError, match="分不开"):
        confirm(draft, {"keys": ["班组"]}, frame)
    with pytest.raises(TableError):
        confirm(draft, {"keys": [draft.target]}, frame)
    # 大模型也能改，改错了不收
    from lib.graph_loop.advisor import definition

    names = set(frame.columns)
    assert definition({"kind": "rank", "target": draft.target, "keys": ["测点", "没有这列"]}, names)["keys"] == ["测点"]
    assert "keys" not in definition({"kind": "rank", "target": draft.target}, names)


def test_a_yes_or_no_list_is_described_in_plain_words():
    from lib.graph_loop.problem import about

    frame = _points()
    draft, _ = understand("每天只能看八个点，请告诉我哪些点最可能掉块", frame)
    assert about(draft, frame)["yes"] == "是"
    assert about(confirm(draft, {"target": "离层量"}, frame), frame)["yes"] is None


def test_readings_of_the_day_are_not_assumed_known_in_advance():
    """结果要等的挑选题：读数会变的列默认当作当天还不知道，对象自己的属性不算。"""
    frame = _points()
    frame["岩性"] = np.where(frame["测点"].str[-1].astype(int) % 2, "破碎", "完整")
    draft, _ = understand("每天只能看八个点，请告诉我哪些点最可能掉块", frame)
    assert draft.wait == 10 and "离层量" in draft.late and "岩性" not in draft.late


@pytest.mark.parametrize("name,periods", [("三周内是否急送医院", 21), ("未来三十天是否故障", 30), ("两天内是否退货", 2), ("45天内是否掉块", 45), ("当天是否掉块", 0), ("一等品数量", 0), ("三班产量", 0)])
def test_waiting_time_is_read_from_chinese_numbers_too(name, periods):
    from lib.graph_loop.problem import _wait

    assert _wait(name, pd.Series([0, 1, 0, 1]), "天") == periods
