"""由大模型主持研究的单元测试。只用很小的模拟数据，不联网，不调用大模型。"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from lib.graph_loop import derive, evolve, judge as judge_module, newpart, researcher  # noqa: E402
from lib.graph_loop.advisor import Advisor, ClaudeCommand, Spent, parse_program  # noqa: E402
from lib.graph_loop.brief import brief  # noqa: E402
from lib.graph_loop.diagnose import diagnose  # noqa: E402
from lib.graph_loop.evolve import Evolution, Version  # noqa: E402
from lib.graph_loop.explain import against, dropped, ideas, percent, weak_spots  # noqa: E402
from lib.graph_loop.judge import Judge, JudgeError, Register, pick  # noqa: E402
from lib.graph_loop.parts import digest, half, leaves, make, recode, segment  # noqa: E402
from lib.graph_loop.problem import Problem, countdown  # noqa: E402
from lib.graph_loop.profile import analyze  # noqa: E402
from lib.graph_loop.project import Project, excuse, plain, score  # noqa: E402
from lib.graph_loop.propose import candidates  # noqa: E402
from lib.graph_loop.researcher import ALONE, ROUTE, Quota, Researcher, read  # noqa: E402
from lib.graph_loop.table import TableError, read_table  # noqa: E402
from tests.unit.test_graph_loop import FAST, KNOBBED, PROGRAM, SOON, Breeding, Writer, gauges, number, people, shop, soon  # noqa: E402

needs_sandbox = pytest.mark.skipif(not newpart.available(), reason="没有隔离工具")
MEMBERS = Problem("", "class", "是否流失", drop=("会员编号",), positive="是")


# ---- 公用工具 ----
class Box:
    """假命令每次收到的参数和标准输入。"""

    def __init__(self, folder):
        self.folder = folder

    def args(self, n):
        return (self.folder / f"args-{n}").read_text(encoding="utf-8").split("\0")[:-1]

    def stdin(self, n):
        return (self.folder / f"in-{n}").read_text(encoding="utf-8")


def fake_claude(tmp_path, monkeypatch, replies, version="2.1.300"):
    """放在 PATH 最前面的假 claude：问版本就报版本，其余每次记下参数和输入，依次吐出 replies（给的是字符串就原样吐）。"""
    box, bin_ = tmp_path / "box", tmp_path / "bin"
    box.mkdir()
    bin_.mkdir()
    for n, reply in enumerate(replies, 1):
        (box / f"reply-{n}").write_text(reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False), encoding="utf-8")
    fake = bin_ / "claude"
    fake.write_text(f"""#!/bin/sh
if [ "$1" = "--version" ]; then echo '{version} (Claude Code)'; exit 0; fi
n=1
while [ -e '{box}'/args-$n ]; do n=$((n+1)); done
printf '%s\\0' "$@" > '{box}'/args-$n
cat > '{box}'/in-$n
cat '{box}'/reply-$n
""", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}:/usr/bin:/bin")
    return Box(box)


def said(text, cost, **more):
    return {"result": text, "is_error": False, "subtype": "success", "session_id": "s-1", "total_cost_usd": cost, "usage": {"input_tokens": 10}, **more}


class Teller(Writer):
    """对话不占提问次数，所以按收到第几次来回话。"""

    def ask(self, prompt):
        self.prompts.append(prompt)
        reply = self.texts[len(self.prompts) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply


# ---- 连续对话和花费 ----
def test_conversation_is_continued_not_restarted(tmp_path, monkeypatch):
    box = fake_claude(tmp_path, monkeypatch, [said("一", 0.4), said("二", 1.0)])
    claude = ClaudeCommand()
    talk = claude.open(effort="high", budget=5.0)
    assert (talk.say("第一句"), talk.say("第二句")) == ("一", "二")
    first, second = box.args(1), box.args(2)
    assert "--resume" not in first and second[second.index("--resume") + 1] == "s-1"
    for args in (first, second):
        assert args[args.index("--effort") + 1] == "high" and "--no-session-persistence" not in args and args[args.index("--tools") + 1] == ""
    assert box.stdin(2) == "第二句"
    assert [args[args.index("--max-budget-usd") + 1] for args in (first, second)] == ["5.00", "4.60"]
    assert talk.cost == pytest.approx(1.0) == claude.cost and claude.priced and claude.calls == 0


def test_older_claude_code_reports_each_call_on_its_own(tmp_path, monkeypatch):
    fake_claude(tmp_path, monkeypatch, [said("一", 0.4), said("二", 1.0)], version="2.1.200")
    talk = ClaudeCommand().open()
    talk.say("第一句"), talk.say("第二句")
    assert talk.cost == pytest.approx(1.4)


@pytest.mark.parametrize("version, total", [("2.1.277", 1.0), ("2.1.276", 1.4), ("看不出来", 1.0)])
def test_which_versions_report_a_running_total(tmp_path, monkeypatch, version, total):
    fake_claude(tmp_path, monkeypatch, [said("一", 0.4), said("二", 1.0)], version=version)
    talk = ClaudeCommand().open()
    talk.say("第一句"), talk.say("第二句")
    assert talk.cost == pytest.approx(total)


def test_single_questions_stay_as_before(tmp_path, monkeypatch):
    box = fake_claude(tmp_path, monkeypatch, [said("好", 0.2)])
    claude = ClaudeCommand()
    assert claude.ask("你好") == "好" and claude.cost == pytest.approx(0.2)
    assert "--no-session-persistence" in box.args(1) and "--effort" not in box.args(1)


def test_reaching_the_limit_is_told_apart_from_a_failure(tmp_path, monkeypatch):
    fake_claude(tmp_path, monkeypatch, [said("", 5.1, is_error=True, subtype="error_max_budget_usd")])
    claude = ClaudeCommand()
    with pytest.raises(Spent):
        claude.open(budget=5.0).say("第一句")
    assert not claude.down
    assert claude.cost == pytest.approx(5.1), "没做成的这一次也花了钱"


def test_nothing_is_sent_once_the_limit_is_used_up(tmp_path, monkeypatch):
    box = fake_claude(tmp_path, monkeypatch, [said("一", 2.0)])
    talk = ClaudeCommand().open(budget=2.0)
    talk.say("第一句")
    with pytest.raises(Spent):
        talk.say("第二句")
    assert not (box.folder / "args-2").exists()


def test_a_long_conversation_says_so(tmp_path, monkeypatch):
    usage = {"input_tokens": 1000, "cache_creation_input_tokens": 19000, "cache_read_input_tokens": 90000, "output_tokens": 10000}
    fake_claude(tmp_path, monkeypatch, [said("一", 0.1, usage=usage), said("二", 0.2, usage={**usage, "output_tokens": 10001})])
    talk = ClaudeCommand().open()
    talk.say("第一句")
    assert not talk.long()
    talk.say("第二句")
    assert talk.long()


def test_an_error_without_usage_does_not_make_the_conversation_short_again(tmp_path, monkeypatch):
    empty = {"input_tokens": 0, "output_tokens": 0}
    fake_claude(tmp_path, monkeypatch, [said("一", 0.1, usage={"input_tokens": 130000}), said("", 0.1, is_error=True, subtype="error_during_execution", usage=empty)])
    talk = ClaudeCommand().open()
    talk.say("第一句")
    with pytest.raises(RuntimeError):
        talk.say("第二句")
    assert talk.long()


def test_a_conversation_that_cannot_be_resumed_does_not_stop_the_others(tmp_path, monkeypatch):
    box = fake_claude(tmp_path, monkeypatch, [said("一", 0.1), "No conversation found", said("三", 0.1)])
    claude = ClaudeCommand()
    talk = claude.open()
    talk.say("第一句")
    with pytest.raises(RuntimeError, match="没能接着上一段对话") as caught:
        talk.say("第二句")
    assert type(caught.value) is RuntimeError and not claude.down
    assert claude.open().say("重新说") == "三" and "--resume" not in box.args(3)


def test_failing_to_resume_again_and_again_stops_only_that_conversation(tmp_path, monkeypatch):
    fake_claude(tmp_path, monkeypatch, [said("一", 0.1), "坏了", "坏了", said("别人的", 0.1)])
    claude = ClaudeCommand()
    talk = claude.open()
    talk.say("第一句")
    for _ in range(2):
        with pytest.raises(RuntimeError):
            talk.say("第二句")
    assert not claude.down and claude.open().say("另一条线") == "别人的"


def test_talking_from_several_threads_loses_nothing(tmp_path, monkeypatch):
    # 版本取旧的：每次报单次花费，假命令对谁都回同一句就行，同时调用也不会串
    reply = json.dumps(said("好", 0.1), ensure_ascii=False)
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin" / "claude"
    fake.write_text(f"""#!/bin/sh
if [ "$1" = "--version" ]; then echo '2.1.200'; exit 0; fi
cat > /dev/null
cat <<'END'
{reply}
END
""", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:/usr/bin:/bin")
    claude = ClaudeCommand()
    claude.keep = tmp_path / "kept"
    talks = [claude.open() for _ in range(3)]
    for talk, line in zip(talks, ("对照", "甲", "甲")):  # 有两段同名，靠序号分开
        talk.line = line
    words = [[f"第{i}段第{n}句" for n in range(4)] for i in range(3)]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda talk, told: [talk.say(x) for x in told], talks, words))
    assert claude.cost == pytest.approx(sum(t.cost for t in talks)) == pytest.approx(1.2)
    sent = [f.read_text(encoding="utf-8") for f in claude.keep.glob("*-发送.txt")]
    assert sorted(sent) == sorted(x for told in words for x in told) and len(list(claude.keep.glob("*-回复.txt"))) == 12


def test_models_without_conversations_get_everything_again():
    writer = Teller("甲答", "乙答")
    talk = writer.open()
    talk.say("第一句"), talk.say("第二句")
    assert all(x in writer.prompts[1] for x in ("第一句", "甲答", "第二句")) and not writer.priced
    assert writer.calls == 0 and not talk.long()
    talk = Teller("长" * 300000).open()
    talk.say("第一句")
    assert talk.long()


def test_conversations_are_kept_and_only_give_up_when_asking_is_hopeless(tmp_path):
    writer = Teller("甲答", Spent("花费到上限"), Spent("花费到上限"), RuntimeError("超时"), RuntimeError("超时"), RuntimeError("额度用完了"))
    writer.keep = tmp_path
    talk = writer.open()
    talk.line = "对照"
    talk.say("第一句")
    other = writer.open()
    for _ in range(2):
        with pytest.raises(Spent):
            other.say("话")
    assert not writer.down, "花费到上限不算没回应"
    for _ in range(2):
        with pytest.raises(RuntimeError, match="超时"):
            other.say("话")
    assert not writer.down, "断了要不要另开一段，由说话的那一位自己定"
    with pytest.raises(RuntimeError, match="额度"):
        other.say("话")
    assert writer.down == "额度用完了"
    with pytest.raises(RuntimeError, match="额度"):
        talk.say("第二句")
    assert len(writer.prompts) == 6
    assert [f.read_text(encoding="utf-8") for f in sorted(tmp_path.glob("*-对照-*.txt"))] == ["第一句", "甲答"]


@pytest.mark.parametrize("between", [Spent("花费到上限"), "答了", RuntimeError("对话断了")])
def test_single_questions_still_give_up_after_two_failures_in_a_row(between):
    """单独提问照旧：连着两次没回应就不再问。对话里答过话，说明它还叫得应，重新数；对话断了，不算在这里。"""
    writer = Teller(RuntimeError("超时"), between, RuntimeError("超时"), RuntimeError("超时"))
    talk, downs = writer.open(), []
    for ask in (writer._talk, talk.say, writer._talk):
        try:
            ask("话")
        except RuntimeError:
            pass
        downs.append(writer.down)
    assert downs == ["", "", "超时" if str(between) == "对话断了" else ""]
    if not writer.down:
        with pytest.raises(RuntimeError):
            writer._talk("话")
    assert writer.down == "超时" and writer.calls >= writer.limit


def test_single_questions_are_judged_by_the_same_words_as_before():
    writer = Teller(RuntimeError("Not logged in · Please run /login"), RuntimeError("额度用完了"))
    for down in ("", "额度用完了"):
        with pytest.raises(RuntimeError):
            writer._talk("话")
        assert writer.down == down


@pytest.mark.parametrize("said, plain", [
    ("Claude 没有正常回复：You've hit your 5-hour limit", "你的 Claude 套餐这一段的额度用完了"), ("额度用完了", "你的 Claude 套餐这一段的额度用完了"),
    ("Claude 没有正常回复：Not logged in · Please run /login", "Claude 没有正常回复，可能是还没有登录"), ("Claude 没有正常回复，请先在终端运行一次 claude 并登录", "Claude 没有正常回复，可能是还没有登录"),
    ("这台电脑没有安装 Claude Code 命令行", "这台电脑没有安装 Claude Code"), ("Claude 没有正常回复：API Error: Connection error.", "测试代写 中途没有回应")])
def test_failures_are_told_in_plain_words(said, plain):
    """额度、登录、安装这三样，再问也没用，全体停；别的只停这一段。原文多半是英文，不给用户看。"""
    writer = Teller(RuntimeError(said))
    with pytest.raises(RuntimeError):
        writer.open().say("话")
    assert bool(writer.down) == ("中途没有回应" not in plain) and writer.plainly(said) == plain


# ---- 整题的花费上限 ----
class Costly(Advisor):
    """每问一次花 10 美元，回复里从来没有代码。"""

    def __init__(self, budget):
        super().__init__(limit=99)
        self.budget, self.asked = budget, 0

    def ask(self, prompt):
        self.asked += 1
        self._spend(10.0)
        return "这次没写代码"


@pytest.mark.parametrize("budget, asked", [(10.0, 1), (20.0, 2), (None, 2)])
@pytest.mark.parametrize("step", ["child", "edits", "program", "look", "dig"])
def test_a_wrong_answer_that_used_up_the_money_is_not_asked_again(step, budget, asked):
    """没答对本来要带着原因再问一次。钱用完了就不再问；没设上限（旧做法）照旧。"""
    head = {**trial, "recipe": {"source": "def fit(history):\n    return 1", "params": {}}}
    parent = Version("v1", "program", 1, head["recipe"], [], "父代", "试一试", trial=head)
    model = Costly(budget)
    ask = {"child": lambda: model.child("新血", judge, info, trial, []), "edits": lambda: model.edits("改错", judge, info, trial, [parent]), "program": lambda: model.program(judge, info, trial),
           "look": lambda: model.look(judge, info, trial), "dig": lambda: model.dig(judge, info, trial, (), head)}[step]
    try:
        assert not ask()
    except RuntimeError as exc:
        assert "没有通过检验" in str(exc)
    assert model.asked == asked and not model.down
    model.tell({"事实": 1})
    assert model.asked == asked + (budget is None), "写说明也算在这道题的钱里"


def test_a_conversation_stops_when_the_whole_money_is_used_up():
    model = Costly(10.0)
    first, second = model.open(), model.open()
    first.say("第一句")
    for talk in (first, second):
        with pytest.raises(Spent, match="这一次的钱"):
            talk.say("话")
    assert model.asked == 1 and not model.down


# ---- 三层裁判 ----
@pytest.mark.parametrize("days, folds, start", [(150, 3, 107), (200, 2, 124)])
def test_review_is_cut_from_the_latest_practice(days, folds, start):
    plain, led = Judge(shop(days), number()), Judge(shop(days), number(), layers=3)
    assert led.layers == 3 and not led.thin and led.edge == start and len(led.folds) == folds
    assert (led.final_mask == plain.final_mask).all() and not (led.review_mask & led.final_mask).any()
    assert led.dev.t.max() < led.edge and led.dev.n + led.review_mask.sum() + led.final_mask.sum() == len(led._all)


@pytest.mark.parametrize("frame, problem", [(shop(30), number()), (people(250), MEMBERS)])
def test_small_tables_fall_back_to_two_layers(frame, problem):
    plain, led = Judge(frame, problem), Judge(frame, problem, layers=3)
    assert led.layers == 2 and led.thin and led.dev.n == plain.dev.n and len(led.folds) == len(plain.folds)
    with pytest.raises(JudgeError):
        led.settle([("control", make("linear", ["raw"]))], "x")
    # 试切过又退回来，不能留下痕迹
    assert all((a == b).all() for one, two in zip(plain.folds, led.folds) for a, b in zip(one, two))
    assert (plain.final_mask == led.final_mask).all() and (plain.block_of == led.block_of).all() and not led.review_mask.any()
    assert plain.trial(make("linear", ["raw"]))["loss"] == led.trial(make("linear", ["raw"]))["loss"]


def test_waiting_periods_do_not_add_a_block():
    """让出几天以后，块要从复核真正开始那天数起。18 天每块 6 天是 3 块，不能因为开头切出半块就算成 4 块。"""
    seen = {}
    for days in (170, 200, 300, 400):
        led = Judge(gauges(days), soon(), layers=3)
        if led.layers == 3:
            t = led._full().t[led.review_mask]
            seen[days] = [len(np.unique(t[led.review_block == b])) for b in np.unique(led.review_block)]
    assert 170 not in seen and len(seen) == 3
    for size in seen.values():
        assert len(size) >= 4 and len(set(size[:-1])) == 1 and size[-1] <= size[0], "只有最后一块可以不满"


def states(days=200, start=None, seed=0):
    """每天每台设备报一次状态。“坏”从第 start 天起才出现。"""
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({"日期": np.repeat(pd.date_range("2024-01-01", periods=days), 20), "设备": np.tile([f"机{k:02d}" for k in range(20)], days), "读数": rng.normal(size=days * 20).round(2)})
    table["状态"] = np.where(table["读数"] + rng.normal(size=len(table)) * .5 > 0, "好", "中")
    late = (np.arange(len(table)) // 20 >= (start or 0)) & (rng.random(len(table)) < .15)
    return table.assign(状态=table["状态"].mask(late, "坏"), 读数=table["读数"] + 3 * late)


def test_an_outcome_first_seen_in_review_falls_back():
    """练习里没有的类别，编号里也没有，复核和验收会悄悄丢掉这些行，成绩虚高。这时不分三层，一行都不丢。"""
    problem = Problem("", "class", "状态", time="日期", keys=("设备",))
    led, whole = Judge(states(start=130), problem, layers=3), Judge(states(), problem, layers=3)
    assert led.thin and led.vocab["classes"] == Judge(states(start=130), problem).vocab["classes"] == ["中", "坏", "好"]
    assert led.accept(make("linear", ["raw"]), {}, "x")["rows"] == led.final_mask.sum() == 800
    assert whole.layers == 3 and whole.settle([("control", make("linear", ["raw"]))], "x")["rows"] == whole.review_mask.sum()


def test_a_rare_outcome_drawn_into_review_falls_back():
    table = people(700)
    table.loc[[5, 300], "是否流失"] = "说不清"
    problem, seen = Problem("", "class", "是否流失", drop=("会员编号",)), set()
    for seed in range(40):
        plain, led = Judge(table, problem, seed=seed), Judge(table, problem, seed=seed, layers=3)
        assert led.vocab["classes"] == plain.vocab["classes"]
        assert led.layers == 3 or all((a == b).all() for one, two in zip(plain.folds, led.folds) for a, b in zip(one, two))
        seen.add(led.layers)
    assert seen == {2, 3}


def test_there_are_only_two_or_three_layers():
    for layers in (0, 1, 4, None):
        with pytest.raises(JudgeError):
            Judge(shop(), number(), layers=layers)


def test_two_layers_and_no_reserve_have_nothing_to_review():
    plain, whole = Judge(shop(), number()), Judge(shop(), number(), reserve=False, layers=3)
    for judge in (plain, whole):
        assert judge.layers == 2 and not judge.thin and not judge.review_mask.any()
    assert whole.dev.n == len(whole._all)


def test_people_in_review_never_appear_in_practice():
    led = Judge(people(), MEMBERS, layers=3)
    def names(m):
        return set(led._all.loc[m, "会员编号"])
    assert led.review_mask.sum() >= 50 and not names(led.review_mask) & set(led.dev.frame["会员编号"])
    assert not names(led.review_mask) & names(led.final_mask)


def test_everyone_with_several_records_stays_on_one_side():
    twice = pd.concat([people(), people().assign(到店次数=lambda d: d["到店次数"] + 1)], ignore_index=True)
    led = Judge(twice, MEMBERS, layers=3)
    names = [set(led._all.loc[m, "会员编号"]) for m in (led.review_mask, led.final_mask, ~led.review_mask & ~led.final_mask)]
    assert led.layers == 3 and led.grouped and not (names[0] & names[1] or names[0] & names[2] or names[1] & names[2])
    assert len(np.unique(led.review_block)) == len(names[0]) >= 50


@pytest.mark.parametrize("rows, layers", [(1500, 2), (14000, 3)])
def test_lists_count_whole_picks_not_people(rows, layers):
    """名单一次挑一批才打一次分。240 人只够挑 6 次，比不出高下；2240 人够挑 56 次。"""
    led = Judge(people(rows), Problem("", "rank", "是否流失", drop=("会员编号",), positive="是", capacity=200, pool=1000), layers=3)
    assert led.layers == layers and led.thin == (layers == 2)
    if layers == 3:
        got = led.settle([("control", make("linear", ["raw"])), ("evolved", make("rule", form="level"))], "x")
        assert got["chosen"] == "control" and got["rows"] == led.review_mask.sum() == 2240


def test_worker_processes_split_the_same_way():
    assert Judge(shop(), number(), layers=3)._made["layers"] == 3


def test_worker_processes_practise_on_the_same_records():
    from lib.graph_loop.workers import Workers

    pool = Workers(2)
    try:
        for frame, problem in ((shop(), number()), (people(), MEMBERS)):
            near, far = Judge(frame, problem, layers=3), Judge(frame, problem, layers=3, workers=pool)
            np.testing.assert_array_equal(near.trial(make("linear", ["raw"]))["pred"], far.trial(make("linear", ["raw"]))["pred"])
            assert far.cpu > 0
    finally:
        pool.close()


@pytest.mark.parametrize("scores, best", [
    ([("control", 1.0), ("evolved", 0.9985), ("half", 0.9990)], "control"),
    ([("control", 1.0), ("evolved", 0.9900), ("half", 0.9895)], "evolved"),
    ([("control", 1.0), ("evolved", 0.9900), ("half", 0.9800)], "half"),
    ([("control", np.inf), ("evolved", 0.9900)], "evolved")])
def test_close_calls_go_to_the_simpler_one(scores, best):
    assert pick(scores) == best


def test_review_is_scored_once_and_registered(tmp_path):
    book = tmp_path / "finals.sqlite3"
    led = Judge(shop(), number(), layers=3, register=Register(book))
    three = [("control", make("linear", ["raw", "cal"])), ("evolved", make("boost", ["raw", "cal"]))]
    got = led.settle(three, "甲/复核")
    assert got["seen"]["times"] == 0 and got["rows"] == 26 and got == led.settle(three, "甲/复核")
    with pytest.raises(JudgeError):
        led.settle(three[:1], "甲/复核")
    again = Judge(shop(), number(), layers=3, register=Register(book))
    assert again.settle(three, "乙/复核")["seen"]["times"] == 1


def test_review_and_acceptance_are_registered_apart(tmp_path):
    led = Judge(shop(), number(), layers=3, register=Register(tmp_path / "finals.sqlite3"))
    assert len(led.fingerprints("review")) == led.review_mask.sum() and not set(led.fingerprints("review")) & set(led.fingerprints())
    linear = make("linear", ["raw", "cal"])
    led.settle([("control", linear)], "甲/复核")
    assert led.accept(linear, {}, "甲")["seen"]["times"] == 0


def test_a_candidate_that_breaks_on_review_only_drops_out(monkeypatch):
    led = Judge(shop(), number(), layers=3)
    real = judge_module.fit
    monkeypatch.setattr(judge_module, "fit", lambda r, b, t: (_ for _ in ()).throw(ValueError("没见过的类别")) if r["model"] == "linear" else real(r, b, t))
    got = led.settle([("control", make("linear", ["raw"])), ("evolved", make("boost", ["raw", "cal"]))], "x")
    assert got["chosen"] == "evolved" and "没见过的类别" in got["failed"]["control"]


def test_nothing_is_chosen_when_every_candidate_breaks(monkeypatch):
    led = Judge(shop(), number(), layers=3)
    monkeypatch.setattr(judge_module, "fit", lambda *a: (_ for _ in ()).throw(ValueError("跑不动")))
    got = led.settle([("control", make("linear", ["raw"])), ("evolved", make("boost", ["raw", "cal"]))], "x")
    assert got["chosen"] is None and set(got["failed"]) == {"control", "evolved"}


@pytest.mark.parametrize("frame, problem", [(shop(), number(lead=3, span=2)), (gauges(), soon()), (people(), MEMBERS)])
def test_settling_uses_only_what_was_known_by_then(frame, problem, monkeypatch):
    """定稿时：验收的记录根本不在表里；学的记录到复核开始时都已经有了结果。"""
    led, used, real = Judge(frame, problem, layers=3), [], judge_module.fit
    monkeypatch.setattr(judge_module, "fit", lambda r, b, t: used.append((b, t)) or real(r, b, t))
    got = led.settle([("control", make("linear", ["raw", "cal"] if problem.time else ["raw"]))], "x")
    assert not got["failed"] and np.isfinite(got["scores"]["control"])
    (board, train), = used
    assert board.n == (~led.final_mask).sum() and board.vocab["columns"] == led.vocab["columns"]
    if problem.time:
        assert board.t.max() < led.cut and board.t[train].max() == led.edge - problem.lead
    else:
        hidden = set(led._all.loc[led.review_mask | led.final_mask, "会员编号"])
        assert len(train) == led.dev.n and not set(board.frame["会员编号"].iloc[train]) & hidden


def test_what_is_seen_while_settling_never_flows_back_into_practice():
    """定稿和验收用的表里有没公开的记录。在那张表上临时学到的分组、列名，不能写进练习用的那份编号。"""
    table = shop()
    hidden = pd.to_datetime(table["日期"]) >= pd.to_datetime(table["日期"]).min() + pd.Timedelta(days=107)
    table.loc[hidden & (table.index % 3 == 0), "促销"] = 5
    table["新活动"] = (hidden & (table.index % 4 == 0)).astype(int)
    led = Judge(table, number(), layers=3)
    recipe = make("boost", ["raw", "cal", "level"], split="促销")
    led.settle([("control", recipe)], "x")
    # 写结果时会在验收那张表上再分一次组，“新活动”这一列练习时从没变过
    weak_spots(led, led.accept(recipe, {}, "x"))
    assert led.vocab["levels"] == {"促销": [0.0, 1.0]}
    fresh = Judge(table, number(), layers=3)
    fresh.dev.available()
    assert led.vocab["moving"] == fresh.vocab["moving"] and led.vocab["shape"]["level"][0] == fresh.dev.block("level")[0]


# ---- 复核和验收的内容不外漏 ----
DUMP = "def look(history):\n    return str(history.dtypes) + history.describe(include='all').to_string() + str(len(history)) + str(history.tail(3).to_dict())"


def entries(frame, problem):
    """研究员能碰到的每一个入口，各吐一份文字。"""
    judge = Judge(frame, problem, layers=3)
    facts, info = analyze(judge, frame)
    trial = judge.trial(make("smooth", ["raw", "cal"] if problem.time else ["raw"]))
    return judge, {
        "分析": json.dumps([plain(facts), plain(info)], ensure_ascii=False, sort_keys=True, default=str),
        "说明": brief(judge, info, trial, [("照旧例推算", 1.0)]), "对照线的说明": brief(judge, info),
        "诊断": json.dumps([f["text"] for f in diagnose(judge, trial, info)], ensure_ascii=False),
        "查数据": newpart.look(DUMP, judge), "查误差": newpart.look(DUMP, judge, trial),
        "候选": json.dumps([[c["key"], str(c["skip"])] for c in candidates(judge, info)], ensure_ascii=False),
        "编号": str({k: judge.vocab.get(k) for k in ("columns", "types", "classes", "unit", "tidy", "top", "moving", "shape", "levels", "start", "anchor")})}


@needs_sandbox
@pytest.mark.parametrize("frame, problem, spoil", [
    (shop(), number(), {"销量": 9999, "实际气温": 777.0, "促销": 1, "卖断货": "是"}),
    (shop().assign(天气=lambda d: np.where(d.index % 3, "晴", "雨"), 会员日=lambda d: d.index % 2), number(), {"天气": "冰雹", "会员日": 7, "实际气温": -999.0}),
    (people(), MEMBERS, {"到店次数": 777, "多久没来": 9999.0})])
def test_nothing_about_hidden_rows_reaches_the_researcher(frame, problem, spoil):
    judge, before = entries(frame, problem)
    hidden, spoiled = judge.review_mask | judge.final_mask, judge._all.copy()
    for column, value in spoil.items():
        spoiled.loc[hidden, column] = value
    other, after = entries(spoiled, problem)
    assert judge.layers == 3 and (other.review_mask == judge.review_mask).all()
    for name in before:
        assert before[name] == after[name], f"{name} 带出了复核或验收的内容"


def reread(frame):
    """存成 CSV 再读回来，和用户上传的一样：有空格的整数列会变成小数，混进文字的数字列会变成文字。"""
    return read_table(frame.to_csv(index=False).encode())


def spoil(judge, columns, value, every):
    """从没公开的行里隔几行挑一行，把这几列改成 value。"""
    table, p = judge.context.copy(), judge.problem
    hidden = pd.to_datetime(table[p.time]) > judge.dev.stamps.max() if p.time else pd.Series(judge.review_mask | judge.final_mask)
    for c in columns:
        table[c] = table[c].astype(object)
        table.loc[np.flatnonzero(hidden)[::every], c] = value
    return table


def busy(days=150):
    """列多一些的店铺表：门店用数字编号，另有整数、小数、文字、日期，还有一列到后来才开始填。"""
    table = shop(days).assign(天气=lambda d: np.where(d.index % 3, "晴", "雨"), 会员日=lambda d: d.index % 2, 签约日期="2023-05-06", 新活动=None)
    return table.assign(门店=table["门店"].map({"东店": 101, "西店": 102}))


@needs_sandbox
@pytest.mark.parametrize("value, every", [(None, 9), ("待定", 80), ("待定", 3)])
@pytest.mark.parametrize("frame, problem, columns", [
    (busy(), number(), ["门店", "促销", "实际气温", "天气", "会员日", "签约日期", "新活动", "卖断货"]),
    (gauges(), soon(), ["读数", "当天坏了"]),
    (people(), MEMBERS, ["到店次数", "多久没来"])])
def test_blanks_and_words_in_hidden_rows_do_not_show_in_practice(frame, problem, columns, value, every):
    """没公开的行里留了空、混进几个文字，练习那张表的列类型、说明、编号都不能跟着变。"""
    judge, before = entries(reread(frame), problem)
    other, after = entries(reread(spoil(judge, columns, value, every)), problem)
    assert judge.layers == 3 and (other.review_mask == judge.review_mask).all()
    for name in before:
        assert before[name] == after[name], f"{name} 带出了复核或验收的内容"


def test_columns_keep_the_type_they_had_in_practice_everywhere():
    """一列是数字还是文字，只凭练习来定。复核、验收、以后的新表都照它转，不会练习当数字、定稿又成了类别。"""
    first = Judge(reread(busy()), number(), layers=3)
    led = Judge(reread(spoil(first, ["促销", "新活动"], "待定", 3)), number(), layers=3)
    kinds = led.dev.frame.drop(columns="日期").dtypes
    assert led._all["促销"].dtype == object and kinds["促销"] == kinds["会员日"] == np.dtype(float) and set(led.dev.frame["门店"]) == {"101", "102"}
    recipe = make("linear", ["raw", "cal"])
    assert not led.settle([("control", recipe)], "x")["failed"]
    new = busy(151).query("日期 == '2024-05-30'").drop(columns=["销量", "实际气温", "卖断货"])  # 练习从 1 月 1 日起 150 天，这是下一天
    for board in (led._open(led._all[~led.final_mask]), led.accept(recipe, {}, "x")["board"]):
        assert (board.frame[kinds.index].dtypes == kinds).all()
        assert board.frame["促销"].isna().sum() > 5 and board.vocab["columns"]["促销"] is None
    out = score(led, recipe, new)[0]
    assert out["门店"].tolist() == [101, 102] and 0 < out["预测销量"].iloc[0] < out["预测销量"].iloc[1]


def test_columns_keep_the_type_they_had_in_practice_without_dates():
    table = spoil(Judge(reread(people()), MEMBERS, layers=3), ["到店次数"], "待定", 3)
    led, recipe = Judge(reread(table), MEMBERS, layers=3), make("linear", ["raw"])
    assert led.layers == 3 and led._all["到店次数"].dtype == object
    for board in (led.dev, led._open(led._all[~led.final_mask]), led.accept(recipe, {}, "x")["board"]):
        assert board.frame["到店次数"].dtype == float and board.vocab["columns"]["到店次数"] is None


def test_registered_rows_look_the_same_with_two_or_three_layers():
    """登记册按行的内容认行。为了统一类型把 12 写成 12.0 的话，两层看过的行，三层就认不出来了。"""
    table = reread(busy())
    assert Judge(table, number(), layers=3).fingerprints() == Judge(table, number()).fingerprints()


@needs_sandbox
def test_answers_that_take_days_do_not_tell_on_review():
    """“未来 10 天会不会坏”：练习最后几天的答案，说的是十天里的事。复核要让出这十天，否则练习的答案就把复核的事说出去了。"""
    table, day = gauges(), lambda judge, mask: pd.to_datetime(judge._all.loc[mask, "日期"])
    judge, before = entries(table, soon())
    first = day(judge, judge.review_mask).min()
    assert judge.layers == 3 and judge.dev.stamps.max() + pd.Timedelta(days=10) < first
    # 从复核第一天起，坏没坏全改掉，再照原来的办法把答案重算一遍
    spoiled = table.drop(columns=soon().target)
    spoiled.loc[pd.to_datetime(spoiled["日期"]) >= first, ["读数", "当天坏了"]] = [777.0, "是"]
    other, after = entries(derive.add(spoiled, SOON, "日期", ("设备",), 86400), soon())
    assert (other.review_mask == judge.review_mask).all()
    for name in before:
        assert before[name] == after[name], f"{name} 带出了复核或验收的内容"


def wearing(days=700, units=20, name="剩余天数", freq="D", unit=1, life=60):
    """设备每期一行，结果直接写着离坏还有多久。unit 是结果的 1 等于几期，例如按小时记、按天数时是 24。"""
    rng, rows = np.random.default_rng(0), []
    for k in range(units):
        left = int(rng.integers(5, life)) * unit
        for stamp in pd.date_range("2024-01-01", periods=days, freq=freq):
            rows.append((stamp, f"机{k:02d}", round(10 + 8 * max(0, 1 - left / unit / 12) + rng.normal(0, .8), 2), left // unit))
            left = int(rng.integers(life // 4, life)) * unit if left == 0 else left - 1
    return pd.DataFrame(rows, columns=["日期", "设备", "读数", name]).sort_values(["日期", "设备"], ignore_index=True)


def lasting(name="剩余天数", wait=41, **more):
    return Problem("", "number", name, time="日期", keys=("设备",), late=("读数",), lead=wait + 1, wait=wait, **more)


@pytest.mark.parametrize("table, problem, unit", [
    (wearing(), lasting(), 1),  # 41 是结果的 90% 分位数，约一成的行说得更远
    (wearing(name="标记"), lasting("标记", 0), 1),  # 名字看不出来，但每期正好少 1
    (wearing(name="90天内到期"), lasting("90天内到期", 10), 1),  # 名字像是“只看往后 90 天”，数值却在倒数，从严
    (wearing(6000, 3, freq="h", unit=24, life=12), lasting(wait=9), 24),  # 按小时记，结果按天数
    (wearing(6000, 3, "剩余寿命", "h", 24, 12), lasting("剩余寿命", 9), 24),  # 名字里没写天，得从数据里量
    (wearing(6000, 3, "RUL", "h", 24, 12), lasting("RUL", 9), 24),
    (wearing(6000, 3, "下次保养", "h", 24, 12), lasting("下次保养", 9), 24)])  # 名字拿不准，数据真的在倒数
def test_a_countdown_never_reaches_into_review(table, problem, unit):
    """结果是倒计时的，一行就写明了以后哪天坏。复核要从练习里说到的最后一天以后开始。"""
    led = Judge(table, problem, layers=3)
    t = led._full().t
    assert led.layers == 3 and (led.dev.t + led.dev.y * unit + unit - 1).max() < t[led.review_mask].min()
    assert t[led.review_mask].max() == led.cut - 1 and len(np.unique(led.review_block)) >= 4


@pytest.mark.parametrize("table, unit", [
    (wearing(300), 1), (wearing(2000, 3, "剩余寿命", "h", 24, 12), 24), (wearing(2000, 3, "剩余天数", "h", 24, 12), 24),
    (wearing(300, name="剩余寿命", freq="B"), 1.44), (wearing(300, name="下次保养", freq="B"), 1.44),
    (wearing(60, 1, "剩余寿命"), 1), (wearing(25, 1, "剩余寿命"), np.inf),  # 一共没降几次，不敢量
    (shop(400).rename(columns={"销量": "未来销量"}), 0), (shop(400).rename(columns={"销量": "剩余寿命"}), np.inf)])
def test_the_unit_of_a_countdown_is_measured_from_the_data(table, unit):
    """结果的 1 等于几期。名字里没写也要量得出来；量不出来是无穷，不是倒计时是 0。"""
    name = next(c for c in table.columns if c in ("剩余天数", "剩余寿命", "下次保养", "未来销量"))
    seconds = 3600 if (table["日期"].astype("datetime64[ns]").dt.hour > 0).any() else 86400
    problem = lasting(name) if "设备" in table else number(target=name)
    assert countdown(problem, table, seconds) == pytest.approx(unit, abs=0.05)


@pytest.mark.parametrize("name", ["剩余工作日", "剩余寿命", "标记"])
def test_a_countdown_in_working_days_counts_the_weekends(name):
    """只记工作日，答案也按工作日数：“还有 5 天”要过 7 天才到。"""
    led = Judge(wearing(900, name=name, freq="B"), lasting(name, 10), layers=3)
    def day(judge, mask):
        return pd.to_datetime(judge._all.loc[mask, "日期"])
    ends = np.busday_offset(led.dev.stamps.to_numpy().astype("datetime64[D]"), led.dev.y.astype(int))
    assert led.layers == 3 and ends.max() < day(led, led.review_mask).min().to_datetime64()


@pytest.mark.parametrize("values", [
    lambda n: np.random.default_rng(0).integers(0, 60, n),  # 忽高忽低
    lambda n: 40 - np.arange(n) * 3 // n,  # 几乎不动，一共只降了几次
])
def test_a_countdown_whose_unit_cannot_be_measured_falls_back(values):
    table = wearing(name="剩余寿命")
    assert Judge(table.assign(剩余寿命=values(len(table))), lasting("剩余寿命", 10), layers=3).thin


def test_an_estimated_countdown_with_an_uncertain_name_falls_back():
    """“下次保养”是估出来的，每天有点误差。数在往下走，只是单位量不准，不能因此当成普通的数。"""
    table = wearing(name="下次保养")
    rough = table.assign(下次保养=table["下次保养"] + np.random.default_rng(0).normal(size=len(table)))
    assert Judge(rough, lasting("下次保养", 10), layers=3).thin


@pytest.mark.parametrize("name", ["未来销量", "next_day_sales", "下次购买金额"])
def test_plain_amounts_are_not_countdowns_because_of_their_names(name):
    """名字里有“未来”“下次”，数却不是一天天往下走的，就是普通的数，切法和叫“销量”时一样。"""
    plain, led = Judge(shop(400), number(), layers=3), Judge(shop(400).rename(columns={"销量": name}), number(target=name), layers=3)
    assert led.layers == 3 and led.edge == plain.edge and (led.review_mask == plain.review_mask).all()


def test_yes_or_no_about_what_is_left_is_not_a_countdown():
    table = gauges().assign(寿命是否不足=lambda d: d["未来10天会不会坏"].eq("会").astype(int).where(d["未来10天会不会坏"].notna()))
    led = Judge(table.drop(columns="未来10天会不会坏"), Problem(**{**vars(soon()), "target": "寿命是否不足", "positive": "1"}), layers=3)
    assert led.layers == 3 and led._full().t[led.review_mask].min() == led.edge + 10


@pytest.mark.parametrize("table, problem, life, slow", [
    (wearing(name="标记"), lasting("标记", 0), 4, 1),  # 复核里换成寿命很短的
    (wearing(6000, 3, "剩余寿命", "h", 24, 12), lasting("剩余寿命", 9), 4, 24),
    (wearing(name="标记", life=12), lasting("标记", 0), 9, 5)])  # 复核里换成 5 天才少 1 的
def test_where_review_starts_does_not_depend_on_hidden_answers(table, problem, life, slow):
    """倒计时要让几期，得看练习的答案。但切在哪里、单位多大，不能随复核的答案变，否则切点本身就说出了复核的内容。"""
    led, name = Judge(table, problem, layers=3), problem.target
    t = led._full().t
    other = Judge(led._all.assign(**{name: led._all[name].where(t < led.edge, -t % (life * slow) // slow)}), problem, layers=3)
    assert led.layers == other.layers == 3 and led.edge == other.edge and (led.review_mask == other.review_mask).all()


def test_a_countdown_that_leaves_too_little_for_review_falls_back():
    table = wearing(400)
    table.loc[table.index[3000], "剩余天数"] = 900  # 只要有一行说到那么远，就让不出来
    assert Judge(wearing(400), lasting(wait=10), layers=3).layers == 3
    assert Judge(table, lasting(wait=10), layers=3).thin


@pytest.mark.parametrize("name, trend", [("往后7天合计", 0), ("7天内用量", 0), ("往后7天合计", 9)])
def test_totals_over_the_next_days_are_not_countdowns(name, trend):
    """合计有多大，和说到哪一天没有关系：只说到第 7 天，照旧让 7 天。生意越来越差、天天在降的也一样。"""
    table = shop(400).rename(columns={"销量": name})
    if trend:
        table[name] = 4000 - trend * (table.index % 400) + table[name] % 5
    led = Judge(table, number(target=name, wait=7, lead=8), layers=3)
    assert led.layers == 3 and led._full().t[led.review_mask].min() == led.edge + 7


def test_dates_are_recognised_from_practice_only():
    """“签约日期”只在没公开的行里写得乱，分析里不能多出一句“格式不统一”。两层照旧看整张表。"""
    table = busy()
    messy = spoil(Judge(table, number(), layers=3), ["签约日期"], "待定", 3)
    def said(judge):
        return "日期没认出来" in [f["title"] for f in analyze(judge, messy)[0]]
    assert not said(Judge(messy, number(), layers=3)) and said(Judge(messy, number()))


def test_a_date_column_still_blank_in_practice_is_not_called_messy():
    """“离职日期”最近才开始填，练习里全空。那是还没有，不是格式乱。"""
    late = pd.to_datetime(busy()["日期"]) >= "2024-05-10"
    def said(table, layers):
        return "日期没认出来" in [f["title"] for f in analyze(Judge(table, number(), layers=layers), table)[0]]
    table, blank = busy().assign(离职日期=np.where(late, "2024-05-20", None)), busy().assign(离职日期=None)
    assert not said(table, 3) and not said(table, 2)
    assert said(blank, 2), "两层照旧"


def test_plain_brief_has_no_ready_made_scores():
    judge = Judge(shop(), number(), layers=3)
    text = brief(judge, analyze(judge, judge._all)[1])
    assert "星期几" in text and "目前最好的自动版本" not in text and "照旧例推算" not in text


# ---- 研究员 ----
judge = Judge(shop(), number(), layers=3)
info = analyze(judge)[1]
trial = judge.trial(make("linear", ["raw", "cal"]))

WEEKEND = """def look(history):
    import pandas as pd
    day = pd.to_datetime(history["日期"]).dt.dayofweek
    return "周末平均 " + str(round(float(history.loc[day >= 5, "销量"].mean()), 1))"""


class Script(Advisor):
    """依次吐出给定的回复，给的是异常就抛出；吐完了一直重复最后一条。收到的全部内容都存下来。"""

    def __init__(self, *replies):
        super().__init__(limit=99)
        self.replies, self.prompts = replies, []

    def ask(self, prompt):
        self.prompts.append(prompt)
        reply = self.replies[min(len(self.prompts), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply


def turn(aim, look=None, program=None, notes=None):
    """拼一份合格的回复。"""
    parts = [f"想法：{aim}"]
    if look:
        parts.append(f"```python\n{look}\n```")
    if program:
        parts.append(program)
    if notes:
        parts.append("笔记：\n" + "\n".join(f"{k}：{v}" for k, v in notes.items()))
    return "\n".join(parts)


def fixed_score(recipe, instead=False):
    return Version("v1", "control", 1, recipe, [], recipe["title"], recipe["why"]), "成绩 6.1"


def last(prompt):
    """不支持连续对话的模型每次收到整段前文，这里只取最新说的那一句。"""
    return prompt.split("\n\n你的回复：\n")[-1]


def test_reads_one_reply_with_everything():
    got = read(turn("先看周末", look="def look(history):\n    return '1'", program=PROGRAM, notes={"查实的规律": "周末高四成"}))
    assert got.aim == "先看周末" and got.look.startswith("def look") and got.program[0] == "分店分星期的平均"
    assert got.notes == {"查实的规律": "周末高四成"} and got.end == ""
    assert read("交卷：误差只剩噪声").end == "误差只剩噪声"


def test_reading_keeps_code_and_notes_apart():
    code = 'def look(history):\n    predict = "交卷：假的\\n笔记：\\n查实的规律：假的"\n    return predict'
    got = read(f"想法：看看\n```python\n{code}\n```\n**笔记**：\n- **查实的规律**：周末高\n东店更明显\n否掉的猜想：\n还没弄清的事: {'长' * 2000}")
    assert got.program is None and got.end == "" and got.notes["查实的规律"] == "周末高\n东店更明显"
    assert set(got.notes) == {"查实的规律", "还没弄清的事"} and len(got.notes["还没弄清的事"]) == 1500
    assert read("想法：收工\n**交卷**：剩下的是噪声\n笔记：\n查实的规律：无").end == "剩下的是噪声"
    assert read("交卷").end and not read("现在还不能交卷：再看看").end


@needs_sandbox
def test_researcher_sees_results_at_once_and_keeps_notes():
    model = Script(turn("看周末", look=WEEKEND, notes={"查实的规律": "周末高四成"}), turn("写一版", program=PROGRAM), "交卷：够准了")
    r = Researcher(model, judge, info, alone=False, score=fixed_score, trial=trial, plan={"name": "分店分星期", "idea": "各店各星期", "plan": "分组取中位数"})
    best = r.run()
    assert best is not None and (r.looks, r.tries, r.ended) == (1, 1, "够准了")
    assert "周末平均" in model.prompts[1] and "成绩 6.1" in model.prompts[2] and r.notes["查实的规律"] == "周末高四成"
    assert re.search(r"周末平均 \d", last(model.prompts[1])), "收到的是跑出来的数，不只是代码里的字"
    assert "还可以查数据、试代码 29 次，交一版 12 次，约还能花 5.00 美元" in last(model.prompts[1])
    assert "试代码 29 次，交一版 11 次" in last(model.prompts[2])


@needs_sandbox
def test_quota_and_empty_replies_end_the_work():
    model = Script(*[turn(f"第{n}次", look=WEEKEND) for n in range(9)])
    r = Researcher(model, judge, info, alone=True, score=fixed_score, quota=Quota(looks=3, tries=0))
    assert r.run() is None and r.looks == 3 and len(model.prompts) == 3 and r.ended == "次数用完了"
    model = Script(*["我再想想"] * 9)
    assert Researcher(model, judge, info, alone=True, score=fixed_score).run() is None and len(model.prompts) == 3


@needs_sandbox
def test_asking_again_for_what_is_used_up_does_not_go_on_forever():
    model = Script(turn("看", look=WEEKEND))
    r = Researcher(model, judge, info, alone=True, score=fixed_score, quota=Quota(looks=1))
    r.run()
    assert r.looks == 1 and len(model.prompts) == 4 and "次数用完了，这一段没有运行" in last(model.prompts[-1])
    model = Script(turn("写", program=PROGRAM))
    r = Researcher(model, judge, info, alone=True, score=fixed_score, quota=Quota(tries=1))
    assert r.run() is not None and r.tries == 1 and len(model.prompts) == 4


@needs_sandbox
def test_queries_see_practice_only_and_failures_come_back():
    model = Script(turn("数一数", look="def look(history):\n    return f'共{len(history)}行'"), turn("写错", look="def look(history):\n    raise ValueError('写错了')"),
                   turn("交错的", program="```python\ndef fit(history):\n    return 1\n```"), "交卷：算了")
    r = Researcher(model, judge, info, alone=True, score=fixed_score)
    assert r.run() is None and (r.looks, r.tries) == (2, 1)
    assert f"共{judge.dev.n}行" in last(model.prompts[1]) and "写错了" in last(model.prompts[2]) and "没有通过检验" in last(model.prompts[3])


def test_the_lone_researcher_is_not_told_what_others_did():
    model = Script("交卷：没有")
    model.seen = "最早查到的东西"
    Researcher(model, judge, info, alone=True, score=fixed_score).run()
    sent = model.prompts[0]
    assert ALONE in sent and "数据说明" in sent and "打分办法" in sent
    assert not any(w in sent for w in ("目前最好的自动版本", "通用办法", "照旧例推算", "系统会在本机用没见过的数据反复试", "你已经想好了这个解法"))
    assert not any(w in sent for w in ("KNOBS = ", "最早查到的东西", ROUTE, "只输出三样东西")) and "拿不准的选择自己比较后定下来" in sent
    for more in ({"trial": trial}, {"others": [("某算法", 6.0)]}, {"known": "某算法 6.0"}, {"plan": {"name": "甲", "idea": "乙", "plan": "丙"}}):
        with pytest.raises(ValueError):
            Researcher(model, judge, info, alone=True, score=fixed_score, **more)


def test_a_route_is_told_its_plan_and_what_is_known():
    model = Script("交卷：没有")
    model.seen = "最早查到的东西"
    Researcher(model, judge, info, alone=False, score=fixed_score, trial=trial, others=[("某算法", 6.0)], known="另一种算法得 7.2",
               plan={"name": "分店分星期", "idea": "各店各星期", "plan": "分组取中位数"}).run()
    sent = model.prompts[0]
    assert all(w in sent for w in (ROUTE, "目前最好的自动版本", "某算法 6", "KNOBS = ", "各店各星期", "分组取中位数", "另一种算法得 7.2", "最早查到的东西"))
    assert ALONE not in sent and "只输出三样东西" not in sent


def test_handing_in_nothing_is_questioned_once():
    model = Script("交卷：不想做")
    r = Researcher(model, judge, info, alone=True, score=fixed_score)
    assert r.run() is None and r.ended == "不想做" and len(model.prompts) == 2 and "一版能用的都没交" in last(model.prompts[1])


@needs_sandbox
def test_a_broken_conversation_goes_on_from_notes():
    model = Script(turn("写一版", program=PROGRAM, notes={"否掉的猜想": "和气温无关"}), RuntimeError("对话找不到了"), "交卷：够准了")
    r = Researcher(model, judge, info, alone=True, score=fixed_score)
    assert r.run() is not None and r.ended == "够准了"
    assert "和气温无关" in model.prompts[-1] and "groupby" in model.prompts[-1] and "想法：写一版" not in model.prompts[-1]
    assert ALONE in model.prompts[-1] and "成绩 6.1" in model.prompts[-1] and "交一版 11 次" in model.prompts[-1], "没送到的结果要补上"


def test_only_two_new_conversations(tmp_path):
    model = Script(RuntimeError("断了"), "我再想想", RuntimeError("断了"), "我再想想", RuntimeError("又断了"), "交卷：够了")
    model.keep = tmp_path
    r = Researcher(model, judge, info, alone=True, score=fixed_score)
    r.run()
    assert r.ended == "又断了" and len(model.prompts) == 5 and not model.down
    assert len(list(tmp_path.glob("*-对照-*-发送.txt"))) == 2, "另开的对话留底也写对照"
    assert r.repair("跑不动") is None and len(model.prompts) == 5, "出过错的那一段不能接着用，也不能再另开"


def test_reading_does_not_take_any_line_starting_with_notes_for_the_notes():
    assert read("笔记里说过：\n查实的规律：假的").notes == {}
    assert read("笔记：查实的规律：周末高").notes == {"查实的规律": "周末高"}


def test_a_model_that_cannot_be_reached_is_not_retried():
    model = Script(RuntimeError("额度用完了"))
    r = Researcher(model, judge, info, alone=True, score=fixed_score)
    assert r.run() is None and r.ended == "额度用完了" and len(model.prompts) == 1


def test_a_long_conversation_is_replaced():
    model = Script("笔记：\n查实的规律：周末高\n" + "长" * 300000, "交卷：好", "交卷：好")
    r = Researcher(model, judge, info, alone=False, score=fixed_score, plan={"name": "分店/分星期", "idea": "甲", "plan": "乙"})
    r.run()
    assert r.line == "分店分星期" and len(model.prompts[1]) < 300000 and "周末高" in model.prompts[1] and "接着做" in model.prompts[1]


def test_stop_ends_the_work():
    model = Script("我再想想")
    model.stop = lambda: len(model.prompts) >= 1
    r = Researcher(model, judge, info, alone=True, score=fixed_score)
    assert r.run() is None and len(model.prompts) == 1 and r.repair("跑不动") is None and len(model.prompts) == 1


@needs_sandbox
def test_running_out_of_money_keeps_the_best_so_far():
    model = Script(turn("写一版", program=PROGRAM), Spent("花费到上限"))
    r = Researcher(model, judge, info, alone=True, score=fixed_score)
    assert r.run() is not None and r.best.title == "分店分星期的平均" and "花费到上限" in r.ended


def test_ended_tells_whose_money_ran_out():
    """自己那一份用完、整题的用完，是两回事，都不能说成它做不出来。"""
    model = Script(Spent("花费到上限"))
    r = Researcher(model, judge, info, alone=True, score=fixed_score)
    assert r.run() is None and r.ended == "花费到上限" and r.excuse == "这一份钱用完了"
    model = Script("我再想想")
    model.budget = 20.0
    r = Researcher(model, judge, info, alone=True, score=fixed_score)
    ask = model.ask
    model.ask = lambda prompt: (model._spend(20.0), ask(prompt))[1]
    assert r.run() is None and r.ended == r.excuse == "这一次的钱用完了" and len(model.prompts) == 1 and not model.down


@pytest.mark.parametrize("replies, ended, excuse", [
    ([RuntimeError("API Error: Connection error.")], "API Error: Connection error.", "大模型 中途没有回应"), ([RuntimeError("usage limit reached")], "usage limit reached", "你的 Claude 套餐这一段的额度用完了"),
    (["交卷：I give up"], "I give up", "它自己收了工"), (["我再想想"], "连着几次没有给出能做的事", "连着几次没有给出能做的事")])
def test_excuses_are_for_the_user(replies, ended, excuse):
    r = Researcher(Script(*replies), judge, info, alone=True, score=fixed_score)
    assert r.run() is None and r.ended == ended and r.excuse == excuse


def test_queries_waiting_for_the_desk_are_dropped_after_stop(monkeypatch):
    """排队的查询，轮到时先看用户按没按停。交上来的一版照旧打完分，免得白做。"""
    ran, desk, model = [], threading.Semaphore(1), Script(turn("看周末", look=WEEKEND, program=PROGRAM))
    monkeypatch.setattr(researcher, "look", lambda *a, **k: ran.append("查询") or "查了")
    monkeypatch.setattr(researcher, "admit_program", lambda source, title, why, judge: {"title": title, "why": why, "source": source})
    model.stop = lambda: bool(model.prompts)  # 它一开口，用户就按了停
    r = Researcher(model, judge, info, alone=True, score=lambda recipe, instead=False: ran.append("打分") or fixed_score(recipe), desk=desk)
    assert r.run() is not None and ran == ["打分"] and (r.looks, r.tries, r.ended) == (0, 1, "你按了停")
    assert desk.acquire(blocking=False), "桌子要还回去"


def test_being_cut_off_by_the_stop_button_is_not_a_failure():
    """按停会打断正在等的那一句。已经没有机会另开一段时，也要说成是用户按的停。"""
    pressed = []

    def cut(prompt):
        pressed.append(prompt)
        raise RuntimeError("你选择了不再等 Claude")
    model = Script()
    model.ask, model.stop = cut, lambda: bool(pressed)
    r = Researcher(model, judge, info, alone=True, score=fixed_score)
    r._spare = 0
    assert r.run() is None and r.ended == "你按了停" and not model.down


def test_each_new_conversation_gets_only_the_money_left():
    class Priced(Script):
        budgets = []

        def open(self, *, effort="high", budget=None):
            assert effort == "high"
            self.budgets.append(budget)
            talk = super().open(effort=effort, budget=budget)
            say = talk.say

            def paid(text):
                talk.cost += 2.0
                return say(text)
            talk.say = paid
            return talk

    model = Priced(RuntimeError("断了"), "交卷：好")
    r = Researcher(model, judge, info, alone=True, score=fixed_score)
    r.run()
    assert model.budgets == [5.0, 3.0] and r.cost == pytest.approx(6.0)
    assert "约还能花 1.00 美元" in last(model.prompts[-1])


@needs_sandbox
def test_repair_gives_exactly_one_more_submission():
    fixed = PROGRAM.replace("分店分星期的平均", "改过的平均")
    model = Script(turn("写一版", program=PROGRAM), turn("改", look=WEEKEND, program=fixed), "不该问到这里")
    r = Researcher(model, judge, info, alone=True, score=fixed_score, quota=Quota(looks=0, tries=1))
    r.run()
    got = r.repair("记录一多就算不完")
    assert got is r.best and got.title == "改过的平均" and r.looks == 0 and len(model.prompts) == 2
    assert "记录一多就算不完" in last(model.prompts[1])


@needs_sandbox
def test_a_failed_repair_gives_nothing():
    for reply in ("我改不了", turn("改", program="```python\ndef fit(history):\n    return 1\n```")):
        model = Script(turn("写一版", program=PROGRAM), "交卷：好", reply)
        r = Researcher(model, judge, info, alone=True, score=fixed_score)
        first = r.run()
        assert r.repair("跑不动") is None and r.best is first and len(model.prompts) == 3


@needs_sandbox
def test_queries_and_scoring_wait_for_a_turn_at_the_desk():
    class Desk:
        busy, used = False, 0

        def __enter__(self):
            self.busy, self.used = True, self.used + 1

        def __exit__(self, *_):
            self.busy = False

    desk = Desk()

    def scored(recipe):
        assert desk.busy
        return fixed_score(recipe)

    model = Script(turn("都做", look=WEEKEND, program=PROGRAM), "交卷：好")
    assert Researcher(model, judge, info, alone=True, score=scored, desk=desk).run() is not None
    assert desk.used == 2 and not desk.busy


@needs_sandbox
def test_a_query_can_bring_back_more():
    code = "def look(history):\n    return 'x' * 9000"
    assert len(newpart.look(code, judge, most=10000)) == 9000 and len(newpart.look(code, judge)) == 6000


def keeper(*losses):
    """像真的打分一方那样记着领头：成绩更好才换，instead 时不看成绩直接顶替。"""
    left, leader, asked = list(losses), [], []

    def score(recipe, instead=False):
        v = Version("v1", "control", 1, recipe, [], recipe["title"], recipe["why"], trial={"loss": left.pop(0)})
        asked.append(instead)
        if not leader or instead or v.loss < leader[0].loss:
            leader[:] = [v]
        return leader[0], f"成绩 {v.loss}"
    return score, asked


@needs_sandbox
@pytest.mark.parametrize("loss", [6.0, 7.0])
def test_a_repaired_version_replaces_the_leader_even_if_it_scores_no_better(loss):
    fixed = PROGRAM.replace("分店分星期的平均", "改过的平均")
    model = Script(turn("写一版", program=PROGRAM), "交卷：好", turn("改", program=fixed))
    score, asked = keeper(6.0, loss)
    r = Researcher(model, judge, info, alone=True, score=score)
    r.run()
    got = r.repair("记录一多就算不完")
    assert got.title == "改过的平均" and r.best is got and asked == [False, True]


def test_a_query_gets_the_quota_and_the_best_predictions(monkeypatch):
    seen = []
    monkeypatch.setattr(researcher, "look", lambda code, judge, trial=None, **more: seen.append((trial, more)) or "查了")
    r = Researcher(Script(turn("看", look=WEEKEND), "交卷：好"), judge, info, alone=True, score=fixed_score, quota=Quota(seconds=7, words=50))
    r.best = Version("v1", "control", 1, {"source": ""}, [], "甲", "乙", trial=trial)
    r.run()
    assert seen == [(trial, {"seconds": 7, "most": 50})] and seen[0][0] is trial


def test_looking_after_the_last_submission_is_said_to_be_of_no_use(monkeypatch):
    monkeypatch.setattr(researcher, "look", lambda *a, **k: "查了")
    words = "交一版的次数用完了，再查也交不上去，请交卷"
    model = Script(turn("看", look=WEEKEND), "交卷：好", "交卷：好")
    r = Researcher(model, judge, info, alone=True, score=fixed_score, quota=Quota(tries=0))
    r.run()
    assert r.looks == 1 and words in last(model.prompts[1])
    model = Script(turn("看", look=WEEKEND), "交卷：好", "交卷：好")
    Researcher(model, judge, info, alone=True, score=fixed_score).run()
    assert words not in last(model.prompts[1])


BROKEN = "```python\ndef fit(history):\n    return 1\n```"


@needs_sandbox
def test_handing_in_broken_code_with_the_goodbye_gets_it_back():
    model = Script(turn("写一版", program=PROGRAM), turn("改", program=BROKEN) + "\n交卷：好了", "交卷：算了")
    r = Researcher(model, judge, info, alone=True, score=fixed_score)
    r.run()
    assert r.ended == "算了" and len(model.prompts) == 3 and "没有通过检验" in last(model.prompts[2])
    model = Script(turn("写一版", program=BROKEN) + "\n交卷：好了")
    r = Researcher(model, judge, info, alone=True, score=fixed_score, quota=Quota(tries=1))
    r.run()
    assert r.ended == "好了" and len(model.prompts) == 1


def test_code_indented_under_a_list_is_still_read():
    block = "1. 先查：\n   ```python\n   def look(history):\n       return '1'\n   ```\n2. 再交：\n   名字：甲\n   理由：乙\n   ```python\n   def fit(history):\n       return 1\n\n   def predict(model, history, rows):\n       return rows\n   ```"
    got = read(block)
    assert got.look.startswith("def look(history):\n    return") and got.program[:2] == ("甲", "乙")
    assert got.program[2].startswith("def fit(history):\n    return 1\n") and "\ndef predict(" in got.program[2]


# ---- 研究阶段接进演化 ----
LED = replace(FAST, led=True, rounds=1, programs=2, seconds=150)
RESEARCH = replace(LED, rounds=0, generations=1, merge=False)  # 只做到研究阶段，后面的都省掉


def titled(title, old="", new=""):
    """换个名字、改一处代码的 PROGRAM。"""
    return PROGRAM.replace("分店分星期的平均", title).replace(old, new)


class Lead(Breeding):
    """主持研究的假大模型。提两种解法；独自做的那一位先查一次，再依次交 alone；方案路线依次交 routes；其余照 Breeding。

    alone、routes 里可以放异常，轮到它就抛出。检查没过叫它改的时候，独自做的那一位交 repaired。"""

    def __init__(self, alone=titled("独自一版", "median()\n\n", "median() * 1.02\n\n"), repaired=None,
                 routes=(titled("路线一版", "median()\n\n", "median() * 1.3\n\n"), titled("路线二版", "median()\n\n", "median() * 1.1\n\n"))):
        super().__init__()
        def listed(given):
            return list(given) if isinstance(given, (list, tuple)) else [given]
        self.alone, self.routes, self.repaired = listed(alone), listed(routes), repaired

    def ask(self, prompt):
        if ALONE not in prompt and ROUTE not in prompt:
            reply = super().ask(prompt)
            if "提出解法" in prompt:
                got = json.loads(reply)
                got["own"].append({"name": "近七天平均", "idea": "跟着最近走", "suits": "水平在变", "plan": "最近七天取平均"})
                return json.dumps(got, ensure_ascii=False)
            return reply
        with self._lock:
            self.prompts.append(prompt)
        if "没有通过交付前的检查" in last(prompt):
            return turn("照检查结果改", program=self.repaired)
        steps = [turn("先看周末", look=WEEKEND, notes={"查实的规律": "周末高四成"})] if ALONE in prompt else []
        steps += [p if isinstance(p, Exception) or "```" not in p else turn(f"交第{n}版", program=p) for n, p in enumerate(self.alone if ALONE in prompt else self.routes, 1)]
        steps.append("交卷：再改也差不多了\n笔记：\n否掉的猜想：和气温无关")
        reply = steps[min(prompt.count("\n\n你的回复：\n"), len(steps) - 1)]
        if isinstance(reply, Exception):
            raise reply
        return reply


STOPS = {"第一版交上来以后": lambda e: bool(e.alone), "对照线刚开口": lambda e: any(ALONE in p for p in e.advisor.prompts)}


def led_evolution(control=None, repaired=None, stop_after=None, cost=0.0, options=LED, sink=None, table=None, **more):
    """三层裁判加 Lead。control 是对照线交的（一版或几版），repaired 是叫它改时交的，stop_after 是什么时候按停，cost 是已经花的钱；其余的传给 Lead。"""
    judge = Judge(shop() if table is None else table, number(), layers=3)
    model = Lead(repaired=repaired, **({"alone": control} if control is not None else {}), **more)
    model.cost = cost
    e = Evolution(judge, analyze(judge)[1], options=options, sink=sink, advisor=model)
    if stop_after:
        e.stop = lambda: STOPS[stop_after](e)
    return e


@needs_sandbox
def test_the_lone_line_stays_out_of_evolution():
    judge = Judge(shop(), number(), layers=3)
    model, info = Lead(), analyze(judge)[1]
    e = Evolution(judge, info, options=LED, advisor=model)
    champion = e.run(candidates(judge, info))
    assert e.control is min(e.alone.values(), key=lambda v: v.loss) and {v.line for v in e.alone.values()} == {"control"}
    assert not {v.id for v in e.alone.values()} & set(e.versions) and "control" not in e.lines
    own = {digest(v.recipe) for v in e.alone.values()}
    assert not own & {digest(x) for x in leaves(champion.recipe)} and not own & {digest(r) for r in e.spares()}
    routes = [v for v in e.versions.values() if v.move in ("第一代", "研究") and v.recipe["model"] == "program"]
    assert {v.line for v in routes} == {"program", "program2"} and max(v.gen for v in routes) == 2
    alone = [p for p in model.prompts if ALONE in p]
    others = [p for p in model.prompts if ALONE not in p]
    assert alone and not any("路线一版" in p or "分店分星期" in p for p in alone) and not any("独自一版" in p for p in others)
    assert not any("分店分星期" in p and "近七天平均" in p for p in model.prompts if ROUTE in p), "第一阶段路线之间不互看"
    # 对照线也不进 history 和 seen；研究以后接着育种，代数往下数
    assert "control" not in e.history and not own & set(e.seen) and {v.move for v in e.alone.values()} == {"自己做"}
    bred = [v for v in e.versions.values() if v.move in ("改错", "换结构")]
    assert bred and min(v.gen for v in bred) > 2 and all(v.status != "测试中" for v in [*e.versions.values(), *e.alone.values()])
    listed = [p.split("已经有的办法：")[1] for p in others if "已经有的办法：" in p]
    assert listed and all("- 路线一版：" in p and "- 路线二版：" in p for p in listed), "研究阶段交过的各版，写新结构时要避开"


@needs_sandbox
def test_stopping_early_keeps_what_each_line_has():
    e = led_evolution(stop_after="第一版交上来以后")
    champion = e.run(candidates(e.judge, e.info))
    assert np.isfinite(champion.loss) and e.control is not None and len(e.alone) == 1


@needs_sandbox
def test_stopping_really_stops_the_researchers():
    two = [titled("独自一版"), titled("独自二版", "median()\n\n", "mean()\n\n")]
    counts = []
    for stop_after in ("第一版交上来以后", None):
        e = led_evolution(control=two, stop_after=stop_after, options=RESEARCH)
        e.run(candidates(e.judge, e.info))
        counts.append(len(e.alone))
    assert counts == [1, 2]


@needs_sandbox
def test_no_more_questions_once_the_money_is_spent():
    e = led_evolution(cost=21.0)
    assert not e._can_ask()


def test_without_led_nothing_new_happens():
    judge = Judge(shop(), number())
    info = analyze(judge)[1]
    e = Evolution(judge, info, options=FAST)
    e.run(candidates(judge, info))
    assert e.alone == {} and e.control is None and e.judge.layers == 2


def test_the_money_limit_is_only_for_led():
    """旧做法只按次数停，花多少钱不影响它。"""
    e = led_evolution(cost=21.0, options=replace(LED, led=False))
    assert e._can_ask()
    e = led_evolution(cost=19.9)
    assert e._can_ask()


def test_spending_everything_beforehand_still_finishes():
    e = led_evolution(cost=21.0)
    champion = e.run(candidates(e.judge, e.info))
    assert np.isfinite(champion.loss) and not e.advisor.prompts and e.control is None and "用完" in e.control_why


@needs_sandbox
def test_money_running_out_in_the_middle_of_breeding_asks_nothing_more():
    class Pricey(Lead):
        def ask(self, prompt):
            if "样外预测" in prompt.split("数据说明")[0] and ROUTE not in prompt and ALONE not in prompt:
                self.cost = 20.0  # 查误差这一次花到了上限
            return super().ask(prompt)

    e = led_evolution()
    e.advisor = Pricey()
    e.run(candidates(e.judge, e.info))
    assert e.advisor.cost == 20.0 and not any("这一次的任务" in p or "演化快结束了" in p for p in e.advisor.prompts)


@needs_sandbox
def test_the_whole_limit_is_shared_out_evenly():
    """每条线 $5；整题剩下的钱不够三条各 $5 时平分，三条仍然一样多。"""
    for cost, each in ((1.0, 5.0), (14.0, 2.0)):
        e = led_evolution(cost=cost, options=RESEARCH)
        e.run(candidates(e.judge, e.info))
        assert {r.quota.budget for r in e.researchers.values()} == {each} and set(e.researchers) == {"control", "program", "program2"}


# ---- 给一条线打分 ----
def drafted(name, use=("raw", "cal"), **more):
    """不经过大模型的一版：换几个设置的线性模型，带着大模型办法才有的名字、理由和代码编号，用来快速试打分这一环。"""
    return make("linear", use, id=name, title=name, why="试一试", **more)


POOR, FAIR, GOOD = drafted("差的", ["raw"], params={"alpha": 1000.0}), drafted("中的", ["raw"]), drafted("好的", params={"alpha": 10.0})
BAD = drafted("坏的", use=["没有这一块"])


@pytest.fixture
def started():
    """现成算法已经跑完、还没开始研究的一次演化。"""
    events = []
    e = Evolution(judge, info, options=RESEARCH, sink=lambda event, item: events.append((event, item)))
    e.root = e.first(candidates(judge, info))[0]
    e.events = events
    return e


@pytest.mark.parametrize("line", ["control", "program"])
def test_scoring_keeps_the_best_as_leader_and_everything_on_the_graph(started, line):
    e, score = started, started._scorer(line)
    kept = e.alone if line == "control" else e.versions
    def head():
        return e.control if line == "control" else e.lines[line]
    before = len(kept)
    first, _ = score(FAIR)
    worse, told = score(POOR)
    assert worse is first is head() and "多" in told.splitlines()[0]
    better, told = score(GOOD)
    assert better is head() and better.title == "好的" and "少" in told.splitlines()[0]
    mine = list(kept.values())[before:]
    assert [v.title for v in mine] == ["中的", "差的", "好的"] and [v.status for v in mine] == ["留", "停", "留"] and [v.gen for v in mine] == [1, 2, 3]
    assert [v.move for v in mine] == (["自己做"] * 3 if line == "control" else ["第一代", "研究", "研究"])
    assert [v.parents for v in mine] == [[], [first.id], [first.id]] and all(v.reason for v in mine)
    if line == "program":
        assert e.history[line] == [first, better]


def test_same_code_is_recognised_within_one_line_only(started):
    e = started
    ours, theirs, control = e._scorer("program"), e._scorer("program2"), e._scorer("control")
    first, _ = ours(GOOD)
    ours(POOR)
    count = len(e.versions)
    again, told = ours({**POOR, "title": "换了个名字"})
    assert again is first and "一模一样" in told and len(e.versions) == count
    assert theirs(GOOD)[0] is e.lines["program2"] is not first and len(e.versions) == count + 1
    assert control(GOOD)[0] is e.control and e.control.title == "好的" and len(e.versions) == count + 1


@pytest.mark.parametrize("line", ["control", "program"])
def test_instead_takes_over_whatever_the_score(started, line):
    e, score = started, started._scorer(line)
    def head():
        return e.control if line == "control" else e.lines[line]
    score(POOR), score(GOOD)
    worse, _ = score(FAIR, instead=True)
    assert worse is head() and worse.title == "中的" and worse.status == "留"
    count = len(e.alone) + len(e.versions)
    old, _ = score({**POOR, "title": "换了个名字"}, instead=True)
    assert old is head() and old.title == "差的" and old.status == "留" and len(e.alone) + len(e.versions) == count, "以前交过的，请回来当领头"
    same, _ = score(POOR, instead=True)
    assert same is head() is old


def test_a_version_that_does_not_run_never_leads(started):
    e, score = started, started._scorer("control")
    assert score(BAD)[0] is None and e.control is None and len(e.alone) == 1
    first, _ = score(GOOD)
    got, told = score({**BAD, "id": "另一份坏的"}, instead=True)
    assert got is None and "跑不起来" in told and e.control is first
    assert score(BAD, instead=True)[0] is None and len(e.alone) == 3 and [v.status for v in e.alone.values()] == ["停", "留", "停"]


def test_report_card_says_what_helps_and_nothing_about_others_to_the_lone_one(started):
    e = started
    ready = sorted((v for v in e.versions.values() if v.trial), key=lambda v: v.loss)
    cards = {}
    for line in ("control", "program"):
        score = e._scorer(line)
        score(FAIR)
        cards[line] = score(GOOD)[1]
    for told in cards.values():
        assert re.match(r"成绩 \d", told) and "“中的”" in told.splitlines()[0] and "主要错误：" in told and re.search(r"\d\.\d 秒", told)
        each = re.search(r"各段成绩（从早到晚）：(.+)", told)[1].split("、")
        folds = [np.mean(judge.trial(GOOD)["rows"][judge.trial(GOOD)["fold"] == f]) for f in range(len(judge.folds))]
        assert [float(x) for x in each] == pytest.approx(folds, rel=1e-3)
    assert ready[0].title in cards["program"] and f"{ready[0].loss:.4g}" in cards["program"]
    assert not any(v.title in cards["control"] for v in ready) and "现成" not in cards["control"]


@pytest.mark.parametrize("frame, problem", [(people(), MEMBERS), (people(14000), Problem("", "rank", "是否流失", drop=("会员编号",), positive="是", capacity=200, pool=1000))])
def test_report_cards_work_for_kinds_and_lists_too(frame, problem):
    own = Judge(frame, problem, layers=3)
    e = Evolution(own, analyze(own)[1], options=RESEARCH)
    score = e._scorer("control")
    score(drafted("一", use=["raw"], params={"alpha": 3000.0}))
    head, told = score(drafted("二", use=["raw"]))
    assert head is e.control and len(re.search(r"各份成绩：(.+)", told)[1].split("、")) == len(own.folds)


def test_lines_scoring_at_the_same_time_do_not_trip_over_each_other():
    """三条线同时交：编号不重、一版不丢，向外报的事一件一件来，报的时候谁也不在改版本和领头。"""
    inside, clashes, seen = [], [], []

    def sink(event, item):
        if inside:
            clashes.append(event)
        inside.append(event)
        for name in ("versions", "alone", "lines", "history"):  # 主流程收到消息时会去翻这些
            for _ in getattr(e, name, {}).values():
                time.sleep(0.00002)
        seen.append((event, item))
        inside.pop()

    e = Evolution(judge, info, options=RESEARCH, sink=sink)
    e.root = e.first(candidates(judge, info))[0]
    before, gate = len(e.versions), threading.Barrier(3)

    def work(line):
        score = e._scorer(line)
        gate.wait()
        for n in range(12):
            score(drafted(f"{line}{n}", params={"alpha": 1000.0 / (n + 1)}))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(work, ("control", "program", "program2")))
    assert not clashes and len(e.alone) == 12 and len(e.versions) == before + 24
    ids = [v.id for v in (*e.versions.values(), *e.alone.values())]
    assert len(set(ids)) == len(ids) == sum(event == "version" for event, _ in seen)
    for line in ("program", "program2"):
        mine = [v for v in e.versions.values() if v.line == line]
        assert [v.gen for v in mine] == list(range(1, 13)) and e.lines[line] is min(mine, key=lambda v: v.loss) is e.history[line][-1]


# ---- 三条线一起做 ----
@needs_sandbox
def test_research_reports_notes_and_leaves_a_fixed_order():
    events, talking, clashes = [], [], []

    def one_at_a_time(what):
        if talking:
            clashes.append(what)
        talking.append(what)
        time.sleep(0.002)
        talking.pop()

    e = led_evolution(options=RESEARCH, routes=[titled("路线一版"), titled("路线二版", "median()\n\n", "median() * 1.1\n\n")],
                      sink=lambda event, item: (one_at_a_time(event), events.append((event, item))))
    e.advisor.heard = heard = one_at_a_time
    plans = candidates(e.judge, e.info)
    e.study(plans)
    plans = e.propose(plans)
    e.root = e.first(plans)[-1]  # 现成的里面最差的，好看出研究以后有没有换
    begin, spent = time.perf_counter(), e.spent()
    e.research(plans)
    assert time.perf_counter() - begin > 1 and e.spent() - spent < 0.5, "等研究员的时间不占演化的时限"
    assert not clashes and e.advisor.heard is heard
    notes = [item for event, item in events if event == "notes"]
    final = {n["version"].line: n for n in notes}
    assert set(final) == {"control", "program", "program2"} and final["control"]["version"] is e.control
    assert final["control"]["notes"] == {"查实的规律": "周末高四成", "否掉的猜想": "和气温无关"}, "最后一次回复里的笔记也要记下"
    assert (final["control"]["looks"], final["control"]["tries"]) == (1, 1)
    assert set(final["control"]) == {"version", "notes", "looks", "tries", "cost"} and final["program"]["tries"] == 2
    assert e.gen == 2 and e.control_why == "" and e.control_cost == e.researchers["control"].cost
    # 哪条线先交是碰运气的，做完以后的顺序不能跟着变，不然后面派活和提示词每次都不一样
    assert list(e.lines)[-2:] == list(e.history)[-2:] == ["program", "program2"]
    assert [v.line for v in e.versions.values()][-4:] == ["program", "program", "program2", "program2"]
    assert e.root is e.history["program"][0] and e.root.title == "路线一版", "验收时拿来比的“第一代”，照旧包括大模型写的第一版"


def test_all_lines_share_a_desk_with_room_for_two(started):
    """查数据、打分都吃电脑。三条线共用一张桌子，同一时刻最多两份在算。"""
    started.advisor = Lead()
    started._hire([{"key": "program"}, {"key": "program2"}], True)
    desks = [r.desk for r in started.researchers.values()]
    assert len(desks) == 3 and all(d is desks[0] for d in desks)
    assert [desks[0].acquire(blocking=False) for _ in range(3)] == [True, True, False]


@needs_sandbox
def test_order_does_not_depend_on_who_hands_in_first():
    class Slow(Lead):
        def ask(self, prompt):
            if ROUTE in prompt and "分店分星期" in prompt:
                time.sleep(3)  # 第一条路线总是最后才交
            return super().ask(prompt)

    e = led_evolution(options=RESEARCH)
    e.advisor = Slow()
    e.run(candidates(e.judge, e.info))
    assert list(e.lines)[-2:] == list(e.history)[-2:] == ["program", "program2"]
    assert [v.line for v in e.versions.values() if v.recipe["model"] == "program"] == ["program", "program", "program2", "program2"]


@needs_sandbox
def test_without_plans_researchers_still_work():
    e = led_evolution(options=replace(RESEARCH, propose=False))
    e.run(candidates(e.judge, e.info))
    sent = [p for p in e.advisor.prompts if ROUTE in p]
    assert {"program", "program2"} <= set(e.lines) and e.control is not None and not any("你已经想好了这个解法" in p for p in sent)
    assert all("现成算法各得多少分" in p and "照旧例推算：" in p for p in sent)


class Hooked(Lead):
    """每次开口以前先跑一下 before(自己, 提问)，用来在半路上断线、花钱、按住不答。"""

    def __init__(self, before, **more):
        super().__init__(**more)
        self.before = before

    def ask(self, prompt):
        self.before(self, prompt)
        return super().ask(prompt)


def line_of(prompt):
    """这一句是哪条线说的；不是研究员说的返回 None。"""
    return "control" if ALONE in prompt else ("program2" if "名字：近七天平均" in prompt else "program") if ROUTE in prompt else None


@needs_sandbox
@pytest.mark.parametrize("who", [("control",), ("control", "program"), ("control", "program", "program2")])
def test_one_hiccup_on_each_line_stops_nobody(who):
    """网络晃一下，几条线各断一次：各自另开一段接着做，不能凑成“连着两次没回应”，把整道题都停了。"""
    hit, gate = set(), threading.Barrier(len(who))

    def drop(model, prompt):
        line = line_of(prompt)
        if line in who and line not in hit:
            hit.add(line)
            gate.wait(30)
            raise RuntimeError("Claude 没有正常回复：API Error: Connection error.")
        if line:
            time.sleep(0.5)  # 真的回复不会马上回来，别的线断的时候，还没有谁答过话

    e = led_evolution(options=RESEARCH)
    e.advisor = Hooked(drop)
    e.run(candidates(e.judge, e.info))
    assert hit == set(who) and e.advisor.down == "" and e._can_ask()
    assert e.control is not None and e.control_why == "" and [len(e.history[line]) for line in ("program", "program2")] == [2, 2]
    assert {r.ended for r in e.researchers.values()} == {"再改也差不多了"}


@needs_sandbox
def test_running_out_of_quota_stops_every_line():
    late, end = [], time.monotonic() + 60

    def out(model, prompt):
        late.extend([prompt] if model.down else [])
        if line_of(prompt) == "control" and "你的回复：" in prompt:
            raise RuntimeError("Claude 没有正常回复：You've hit your 5-hour limit")
        while line_of(prompt) and line_of(prompt) != "control" and "你的回复：" in prompt and not model.down and time.monotonic() < end:
            time.sleep(0.01)  # 两条路线的第二句都等到额度用完才有回音

    e = led_evolution(options=LED)
    e.advisor = Hooked(out, routes=[titled("路线一版"), titled("路线二版"), titled("路线三版")])
    champion = e.run(candidates(e.judge, e.info))
    assert np.isfinite(champion.loss) and not late and not e._can_ask()
    assert {r.excuse for r in e.researchers.values()} == {"你的 Claude 套餐这一段的额度用完了"} and all(r.tries <= 2 for r in e.researchers.values())
    assert e.control is None and e.control_why == "你的 Claude 套餐这一段的额度用完了，还没有交出能跑的版本" and {"program", "program2"} <= set(e.lines)


def spend_on(what):
    """说到 what 的那一句把整题的钱花完。"""
    return lambda model, prompt: what(prompt) and model._spend(20.0 - model.cost)


@needs_sandbox
def test_after_the_money_is_gone_nothing_more_is_asked():
    """写孩子的那一次花到了上限，回复里又没有代码：不再带着原因重问，后面几步和写说明也都不问。"""
    late = []

    class Pricey(Lead):
        def ask(self, prompt):
            late.extend([prompt] if self.cost >= 20.0 else [])
            if "这一次的任务" in prompt:
                self.cost = 20.0
                return "这次没写代码"
            return super().ask(prompt)

    e = led_evolution(options=replace(LED, brood=1))
    e.advisor = Pricey()
    champion = e.run(candidates(e.judge, e.info))
    e.advisor.tell({"事实": 1})
    assert np.isfinite(champion.loss) and e.advisor.cost == 20.0 and not late and e.advisor.down == "" and e.control is not None


@needs_sandbox
def test_the_old_way_has_no_money_limit():
    e = led_evolution(cost=25.0, options=replace(RESEARCH, led=False))
    e.advisor.budget = 20.0  # 同一个大模型先前按新做法用过
    e.run(candidates(e.judge, e.info))
    assert e.advisor.budget is None and len(e.advisor.prompts) >= 4 and "program" in e.lines


LOST = RuntimeError("Claude 没有正常回复：API Error: Connection error.")


@needs_sandbox
@pytest.mark.parametrize("control, before, why", [
    (Spent("花费到上限"), None, "这一份钱用完了，还没有交出能跑的版本"),
    (LOST, None, "测试代写 中途没有回应，还没有交出能跑的版本"),
    (RuntimeError("usage limit reached"), None, "你的 Claude 套餐这一段的额度用完了，还没有交出能跑的版本"),
    (None, spend_on(lambda p: ALONE in p), "这一次的钱用完了，还没有交出能跑的版本"),
    (["我不想做"] * 3, None, "连着几次没有给出能做的事，还没有交出能跑的版本"),
    ("交卷：I give up", None, "它自己收了工，还没有交出能跑的版本")], ids=["自己的钱", "断线", "额度", "这一次的钱", "不动手", "交白卷"])
def test_no_control_is_explained_and_everything_else_goes_on(control, before, why):
    e = led_evolution(control=control, options=RESEARCH)
    if before:
        e.advisor = Hooked(before)
    champion = e.run(candidates(e.judge, e.info))
    assert np.isfinite(champion.loss) and e.control is None and e.alone == {} and e.control_why == why
    if "额度" not in why and "这一次的钱" not in why:
        assert not e.advisor.down and {"program", "program2"} <= set(e.lines)


@pytest.mark.parametrize("before, why", [
    (RuntimeError("usage limit reached"), "你的 Claude 套餐这一段的额度用完了，没有再请它做"), (RuntimeError("API Error: Connection error."), "测试代写 中途没有回应，没有再请它做"),
    (20.0, "这一次的钱用完了，没有再请它做"), (None, "提问次数用完了，没有再请它做")], ids=["额度", "断线", "这一次的钱", "次数"])
def test_no_control_because_nobody_could_be_asked(before, why):
    """还没轮到研究就问不成了，一样要说清是为什么。"""
    def fail(model, prompt):
        if isinstance(before, Exception):
            raise before
        if before:
            model._spend(before)

    e = led_evolution(options=RESEARCH)
    e.advisor = Hooked(fail)
    e.advisor.limit = 1 if before is None else 40
    e.run(candidates(e.judge, e.info))
    assert e.control is None and e.control_why == why and not any(line_of(p) for p in e.advisor.prompts)


@needs_sandbox
def test_a_route_that_was_cut_off_is_told_without_the_raw_error():
    told = []
    e = led_evolution(routes=LOST, options=RESEARCH, sink=lambda event, item: told.append(item["text"]) if event == "note" else None)
    e.run(candidates(e.judge, e.info))
    assert len(told) == 2 and all("没有交出能跑的版本：测试代写 中途没有回应" in x and "API" not in x for x in told) and e.control is not None


@pytest.mark.parametrize("line", ["control", "program"])
def test_a_diagnosis_that_fails_does_not_lose_the_version(started, monkeypatch, line):
    """查“错在哪里”出了意外，当作没有发现。刚跑通的一版照样定留停、照样当领头。别的错误不能一起吞掉。"""
    def broken(*_):
        raise IndexError("诊断时出了错")

    monkeypatch.setattr(evolve, "diagnose", broken)
    score = started._scorer(line)
    head, told = score(GOOD)
    assert head is (started.control if line == "control" else started.lines[line]) and (head.title, head.status, head.found) == ("好的", "留", [])
    assert "没有明显的集中错误" in told and "诊断时出了错" not in told
    monkeypatch.setattr(started.judge, "versus", broken)
    with pytest.raises(IndexError):
        score(FAIR)


@needs_sandbox
def test_stopping_before_the_lone_one_hands_in_is_not_blamed_on_it():
    told = []
    e = led_evolution(stop_after="对照线刚开口", options=RESEARCH, sink=lambda event, item: told.append(item) if event == "note" else None)
    champion = e.run(candidates(e.judge, e.info))
    assert np.isfinite(champion.loss) and e.control is None and "你按停的时候" in e.control_why
    assert not told, "是用户自己按的停，不用再提醒一遍"


@needs_sandbox
def test_a_route_that_hands_in_nothing_is_told_to_the_user():
    told = []
    e = led_evolution(routes="我不想做", options=RESEARCH, sink=lambda event, item: told.append(item) if event == "note" else None)
    champion = e.run(candidates(e.judge, e.info))
    assert np.isfinite(champion.loss) and e.control is not None and not {"program", "program2"} & set(e.lines)
    assert len(told) == 2 and all("没有交出能跑的版本" in n["text"] for n in told) and any("近七天平均" in n["text"] for n in told)


@needs_sandbox
def test_the_lone_researcher_can_be_asked_to_repair_later():
    e = led_evolution(repaired=titled("改过的一版", "median()\n\n", "median() * 3\n\n"), options=RESEARCH)
    e.run(candidates(e.judge, e.info))
    first = e.control
    got = e.researchers["control"].repair("记录一多就算不完")
    assert got is e.control is not first and got.title == "改过的一版" and got.loss > first.loss and got.id in e.alone and got.gen == 2


@needs_sandbox
def test_archive_keeps_what_was_not_the_leader():
    """研究阶段没当上领头、但思路不同的，也进育种档案，以后能当父代。"""
    other = titled("树的办法", "import pandas as pd\n", "import pandas as pd\nfrom sklearn.ensemble import RandomForestRegressor\n").replace("median()\n\n", "median() * 1.05\n\n")
    e = led_evolution(routes=[titled("路线一版"), other])
    e.run(candidates(e.judge, e.info))
    heads = {id(v) for v in e.lines.values()}
    kept = [v for v in e.breeder.elite.values() if v.title == "树的办法"]
    assert kept and id(kept[0]) not in heads and kept[0].status == "停"


@needs_sandbox
def test_an_adopted_control_is_not_made_again():
    e = led_evolution(options=RESEARCH)
    v = e.adopt(GOOD, "上次的对照版", "接着旧分支做，不重做", source="图上的编号")
    e.run(candidates(e.judge, e.info))
    assert e.control is v and list(e.alone.values()) == [v] and v.id not in e.versions and (v.line, v.move, v.gen, v.source) == ("control", "自己做", 1, "图上的编号")
    assert v.status == "留" and np.isfinite(v.loss) and e.control_why == "" and e.control_cost == 0.0
    assert not any(ALONE in p for p in e.advisor.prompts) and {"program", "program2"} <= set(e.lines)


def test_an_adopted_control_that_no_longer_runs_is_explained():
    e = led_evolution(options=replace(RESEARCH, programs=0))
    assert e.adopt(BAD, "上次的对照版", "接着旧分支做，不重做") is None and e.control is None
    why, (v,) = e.control_why, e.alone.values()
    assert why == "原来的对照版在新的条件下跑不起来" and v.status == "停" and len(v.reason) > len("跑不起来："), "报错的原文只留在版本自己那里"
    e.run(candidates(e.judge, e.info))
    assert e.control is None and e.control_why == why and not any(ALONE in p for p in e.advisor.prompts), "已经写明没有对照，就不另做一份"


def test_an_adopted_control_stays_apart_when_going_on_from_an_old_version():
    e = led_evolution(options=replace(RESEARCH, propose=False))
    e.advisor = None
    v = e.adopt(GOOD, "上次的对照版", "接着旧分支做")
    e.run(candidates(e.judge, e.info), seeds=[{"line": "program", "recipe": GOOD, "title": "从对照版出发", "why": "你选了它"}])
    assert e.control is v and v.id not in e.versions and "control" not in e.lines and e.lines["program"] is not v and e.control_why == ""


@needs_sandbox
def test_nothing_about_hidden_rows_reaches_anyone_during_research():
    """开场说明、成绩单、报错都算上：只改复核和验收里的数，三条线收到的每一句话一字不变。"""
    table = shop()
    hidden = pd.to_datetime(table["日期"]) >= pd.to_datetime(table["日期"]).min() + pd.Timedelta(days=107)
    spoiled = table.copy()
    for column, value in {"销量": 9999, "实际气温": 777.0, "促销": 1, "卖断货": "是"}.items():
        spoiled.loc[hidden, column] = value
    sent = []
    for frame in (table, spoiled):
        e = led_evolution(table=frame, options=RESEARCH, routes=[titled("路线一版"), titled("会出错的", "    assert \"销量\" not in rows", "    assert len(history) < 100, '太长'\n    assert \"销量\" not in rows")])
        assert e.judge.layers == 3 and e.judge.edge == 107
        e.run(candidates(e.judge, e.info))
        sent.append(sorted(re.sub(r"\d+(\.\d+)? 秒", "", p) for p in e.advisor.prompts))
    assert len(sent[0]) == len(sent[1]) > 8 and sent[0] == sent[1]


def test_the_money_limit_is_in_force_before_the_run_starts():
    """查数据、提解法在 run 以前就做。那时钱用完了，也要当场停住。"""
    e = led_evolution()
    assert e.advisor.budget == 20.0 and led_evolution(options=replace(LED, led=False)).advisor.budget is None
    e = Evolution(e.judge, e.info, options=LED, advisor=Hooked(spend_on(lambda p: True)))
    e.study(candidates(e.judge, e.info))
    assert len(e.advisor.prompts) == 1 and e.advisor.down == ""


# ---- 定稿：三选一 ----
A, B, C = make("linear", ["raw", "cal"]), make("boost", ["raw", "cal"]), make("smooth", ["raw", "cal"])
HEAVY = PROGRAM.replace("def fit(history):\n", "def fit(history):\n    if len(history) > 200: raise ValueError(\"记录一多就算不完\")\n")  # 练习里最多学 188 行，彩排要学 214 行


def written(text):
    """大模型写的办法变成配方，不试跑。"""
    title, why, source = parse_program(text)
    knobs = newpart.knobs_of(source)
    return make("program", id="program:" + digest(source), title=title, why=why, source=source, knobs=knobs, params={k: v[0] for k, v in knobs.items()})


KNOBBED_RECIPE = written(KNOBBED)
LISTED = Problem("", "rank", "是否流失", drop=("会员编号",), positive="是", capacity=200, pool=1000)


def settled_evolution(control, evolved, layers=3, table=None, problem=None, sink=None, advisor=None, workers=None):
    """一次已经跑完、还没定稿的演化：对照版和演化版的配方是给定的，都试过分。"""
    own = Judge(shop() if table is None else table, problem or number(), layers=layers, workers=workers)
    return given(Evolution(own, analyze(own)[1], options=LED, sink=sink, advisor=advisor), control, evolved)


def given(e, control, evolved):
    """把演化摆成“已经跑完”的样子。"""
    own, e.gen = e.judge, 3
    e.rule = e._version("rule", own.simple(), [], "照旧例推算", "留作尺子", "第一代", gen=1)
    line = "合并" if "members" in evolved else "program" if evolved["model"] == "program" else evolved["model"]
    e.champion = v = e._version(line, evolved, [], "演化出来的", "成绩最好", "合并:" + evolved["model"] if line == "合并" else "合成")
    assert e._run([e.rule, v]) == [e.rule, v]
    e._decide(e.rule, "对照", "留作尺子")
    e._decide(v, "采用", "成绩最好的版本")
    e.lines, e.history = {v.line: v}, {v.line: [v]}
    if control is not None:
        assert e.adopt(control, "独自一版", "请回来的对照版") is not None
    return e


def foreign(text):
    """有没有混进英文，例如报错的原文。"""
    return re.search(r"[A-Za-z]{2,}", text.replace("Claude", ""))


def breaks(monkeypatch, *names):
    """定稿时让这几种算法在复核那张表上报错；练习时照常。"""
    real = judge_module.fit

    def broken(recipe, board, train):
        if {x["model"] for x in leaves(recipe)} & set(names):
            raise ValueError("operands could not be broadcast together")
        return real(recipe, board, train)
    monkeypatch.setattr(judge_module, "fit", broken)


def test_half_and_half_is_spelled_out_in_plain_parts():
    got = half(A, {"model": "mix", "members": [B, C], "weights": [0.6, 0.4]})
    assert got["members"] == [A, B, C] and got["weights"] == pytest.approx([0.5, 0.3, 0.2])
    split = {"model": "switch", "by": "门店", "members": [B, C], "pick": {"1": 1}, "other": 0}
    assert half(A, split)["members"] == [A, split]
    assert all(i["title"] != "组合" for i in ideas(half(A, split)))
    assert half(A, B, spread=(1.0, 4.0))["weights"] == pytest.approx([0.8, 0.2])


def test_half_keeps_whole_what_cannot_be_taken_apart():
    soft = {"model": "mix", "members": [B, C], "weights": [0.6, 0.4], "soft": [1.1, 0.02]}
    got = half(soft, A)
    assert got["members"] == [soft, A] and got["weights"] == [0.5, 0.5]
    # 换算过单位的，拆开以后每一份也照样缩
    mixed = half({"model": "mix", "members": [A, B], "weights": [0.75, 0.25]}, C, spread=(4.0, 1.0))
    assert mixed["weights"] == pytest.approx([0.15, 0.05, 0.8])


def test_ideas_take_nested_combinations_all_the_way_apart():
    split = {"model": "switch", "by": "门店", "members": [B, C], "pick": {"1": 1}, "other": 0}
    soft = {"model": "mix", "members": [B, C], "weights": [0.6, 0.4], "soft": [1.1, 0.02]}
    assert [i["share"] for i in ideas(half(A, split))] == pytest.approx([0.5, 0.25, 0.25])
    assert [i["share"] for i in ideas(half(A, soft))] == pytest.approx([0.5, 0.3, 0.2])
    assert [i["share"] for i in ideas(split)] == [None, None], "单独的分工照旧不写比例"


def test_split_by_kind_survives_new_numbering():
    old = {"columns": {"门店": ["东店", "西店"]}}
    new = {"columns": {"门店": ["西店", "北店", "东店"]}}
    recipe = {"model": "switch", "by": "门店", "members": [B, C], "pick": {"1": 1, "0": 1}, "other": 0}
    assert recode(recipe, old, new)["pick"] == {"3": 1, "0": 1}
    nested = {"model": "mix", "members": [A, recipe], "weights": [0.5, 0.5]}
    assert recode(nested, old, new)["members"][1]["pick"] == {"3": 1, "0": 1}
    assert recipe["pick"] == {"1": 1, "0": 1}, "原来的配方不能改"


def test_split_by_number_and_vanished_names_are_matched_too():
    old, new = {"columns": {"促销": None}, "levels": {"促销": [0.0, 2.0, 5.0]}}, {"columns": {"促销": None}, "levels": {"促销": [0.0, 1.0, 2.0]}}
    recipe = {"model": "switch", "by": "促销", "members": [B, C], "pick": {"0": 1, "2": 1, "3": 1, "4": 1}, "other": 0}
    assert recode(recipe, old, new)["pick"] == {"0": 1, "3": 1}, "5 这个取值没了，去掉这一条；4 号是比见过的都大，也对不上"
    assert recode(recipe, old, old) == recipe, "编号没变就一条也不丢，包括比见过的都大的那一号"
    gone = {**recipe, "by": "门店", "pick": {"1": 1, "2": 0}}
    assert recode(gone, {"columns": {"门店": ["东店", "西店"]}}, {"columns": {"门店": ["西店"]}})["pick"] == {"1": 0}
    for by in ("星期几", "周末"):
        assert recode({**recipe, "by": by}, old, new) == {**recipe, "by": by}
    assert recode(A, old, new) == A


def test_settling_scores_three_and_tells_why():
    e = settled_evolution(A, B)
    v = e.settle("甲/复核")
    assert set(e.settled["scores"]) == {"control", "evolved", "half"} and v is e.champion is e.settled["versions"][e.settled["chosen"]]
    assert v.status == "采用" and all(x.status == "让位" for n, x in e.settled["versions"].items() if n != e.settled["chosen"])


def test_the_half_version_is_on_the_graph_next_to_the_merge():
    told = []
    e = settled_evolution(A, {"model": "mix", "members": [B, C], "weights": [0.6, 0.4]}, sink=lambda event, item: told.append((event, getattr(item, "title", ""))))
    control, evolved = e.control, e.champion
    e.settle("甲/复核")
    both = e.settled["versions"]["half"]
    assert (both.line, both.move, both.parents, both.id in e.versions) == ("合并", "各出一半", [control.id, evolved.id], True) and ("version", "各出一半") in told
    assert (evolved.gen, both.gen, e.gen) == (3, 3, 4), "和合并放在同一列，下一列给定稿"
    assert e.settled["versions"] == {"control": control, "evolved": evolved, "half": both}
    # 没有合并那一列时另起一列，不和别的路线的最后一代挤在一起
    e = settled_evolution(A, B)
    e.settle("甲/复核")
    assert e.settled["versions"]["half"].gen == 4 and e.gen == 5


@pytest.mark.parametrize("scores, chosen, said", [
    ((10.0, 9.8, 9.9), "evolved", "在没人看过的 26 条记录上，它的误差最小：比 Claude 自己做的少 2.0%"),
    ((10.0, 9.9, 9.8), "half", "在没人看过的 26 条记录上，它的误差最小：比 Claude 自己做的少 2.0%"),
    ((9.8, 10.0, 9.9), "control", "在没人看过的 26 条记录上，它的误差最小：比各出一半的少 1.0%"),
    ((10.0, 9.99, 10.1), "control", "在没人看过的 26 条记录上，它和误差最小的相差不到 0.2%，选更简单的"),
    ((10.0, 10.0, 10.0), "control", "在没人看过的 26 条记录上，它的误差最小，和演化出来的几乎一样")])
def test_the_reason_is_one_plain_sentence(monkeypatch, scores, chosen, said):
    e = settled_evolution(A, B)
    out = dict(zip(("control", "evolved", "half"), scores))
    monkeypatch.setattr(e.judge, "settle", lambda candidates, look: {"scores": out, "failed": {}, "chosen": pick([(n, out[n]) for n, _ in candidates]), "rows": 26, "seen": {"share": 0.0, "times": 0}})
    v = e.settle("甲/复核")
    assert e.settled["chosen"] == chosen and e.settled["why"] == v.reason == said and e.settled["seen"] == {"share": 0.0, "times": 0}
    assert all(x.reason and x.reason != said for n, x in e.settled["versions"].items() if n != chosen)


def test_settling_happens_only_once(monkeypatch):
    """同一次尝试再来一遍，给的还是原来的结果：不换候选，不再打分。"""
    e = settled_evolution(A, B)
    first, count = e.settle("甲/复核"), len(e.versions)
    monkeypatch.setattr(e.judge, "settle", lambda *_: pytest.fail("又打了一次分"))
    assert e.settle("甲/复核") is first and e.settle("乙/复核") is first and len(e.versions) == count


def test_the_half_of_a_list_does_not_only_hear_the_louder_side():
    """挑名单的分数没有统一单位。两边要先按各自的散开程度换算，再各出一半。"""
    e = settled_evolution(make("linear", ["raw"]), make("boost", ["raw"]), table=people(14000), problem=LISTED)
    wide = [np.std(v.trial["pred"]) for v in (e.control, e.champion)]
    e.settle("甲/复核")
    one, other = e.settled["versions"]["half"].recipe["weights"]
    assert e.judge.layers == 3 and one * wide[0] == pytest.approx(other * wide[1]) and one + other == pytest.approx(1)
    e = settled_evolution(A, B)
    e.settle("甲/复核")
    assert e.settled["versions"]["half"].recipe["weights"] == [0.5, 0.5], "别的题有单位，不换算"


def test_small_tables_deliver_half_unless_the_lone_one_practises_better():
    e = settled_evolution(A, B, layers=2)
    v = e.settle("甲/复核")
    both, alone = e.settled["versions"]["half"].loss, e.control.loss
    assert e.settled["chosen"] == ("half" if both <= alone else "control") and e.settled["scores"] == {} and "数据少" in e.settled["why"]
    assert v is e.champion and v.status == "采用" and {x.status for x in e.settled["versions"].values()} == {"采用", "让位"}


@pytest.mark.parametrize("control, evolved, chosen", [(A, make("rule", form="last"), "control"), (make("rule", form="last"), A, "half")])
def test_wanting_three_layers_on_too_little_data_picks_without_scoring(control, evolved, chosen):
    """要的是三层，数据只够两层：照退路选，不碰复核，也不报错。"""
    e = settled_evolution(control, evolved, table=shop(30))
    assert e.judge.thin and e.judge.layers == 2
    e.settle("甲/复核")
    assert (e.settled["chosen"], e.settled["layers"], e.settled["seen"], e.settled["failed"]) == (chosen, 2, None, {}) and "数据少" in e.settled["why"]


def test_small_tables_deliver_the_lone_one_when_half_does_not_run(monkeypatch):
    e = settled_evolution(A, B, layers=2)
    monkeypatch.setattr(e, "_both", lambda: {})
    assert e.settle("甲/复核") is e.control and e.settled["chosen"] == "control" and "没跑成" in e.settled["why"]


def test_no_control_means_no_choice():
    e = settled_evolution(None, B)
    e.control_why = "额度用完了"
    assert e.settle("甲/复核").recipe == B and e.settled["chosen"] == "evolved" and "没有可用的对照" in e.settled["why"]
    assert "额度用完了" in e.settled["why"] and set(e.settled["versions"]) == {"evolved"} and (e.settled["scores"], e.settled["seen"], e.settled["layers"]) == ({}, None, 3)
    assert e.champion.status == "采用" and not e.judge._settled, "没有得选就不打开复核"


def test_a_candidate_that_breaks_while_settling_only_drops_out(monkeypatch):
    e = settled_evolution(A, B)
    control = e.control
    breaks(monkeypatch, "linear")
    v = e.settle("甲/复核")
    assert v.recipe == B and e.settled["chosen"] == "evolved" and set(e.settled["failed"]) == {"control", "half"}
    assert control.status == "停" and e.settled["versions"]["control"] is control
    # 复核时都跑不成的对照版，验收时也多半跑不成，会把整道题拖垮：当作没有对照
    assert e.control is None and "没跑成" in e.control_why
    assert not any(foreign(x) for x in (e.control_why, e.settled["why"], *(x.reason for x in e.settled["versions"].values()))), "报错的原话只留在 failed 里"
    assert "broadcast" in e.settled["failed"]["control"] and "只有它跑得成" in e.settled["why"]


@pytest.mark.parametrize("evolved, other, instead", [(written(PROGRAM), make("smooth", ["raw"]), "平滑拼合"), (written(PROGRAM), make("rule", form="last"), "照旧例推算"), (B, make("smooth", ["raw"]), "照旧例推算")])
def test_when_nothing_runs_something_else_is_delivered(monkeypatch, evolved, other, instead):
    """三个都没跑成：一个也不能交，也不能报错。换现成算法里练习成绩最好的，照旧例推算也算在内；演化版本来就是现成算法，就先换照旧例推算。"""
    if evolved["model"] == "program" and not newpart.available():
        pytest.skip("没有隔离工具")
    e = settled_evolution(A, evolved)
    (ready,) = e._run([e._version("smooth", other, [], "平滑拼合", "现成算法", "第一代", gen=1)])
    e._decide(ready, "停", "没有更好")
    assert (ready.loss < e.rule.loss) == (other["model"] == "smooth")
    breaks(monkeypatch, "linear", "boost", "program")
    v = e.settle("甲/复核")
    assert v is e.champion is e.settled["versions"][e.settled["chosen"]] and e.settled["chosen"] == "spare"
    assert v.title == instead and v.status == "采用" and v.id not in {e.settled["versions"][n].id for n in e.settled["failed"]}
    assert set(e.settled["failed"]) == {"control", "evolved", "half"} and e.control is None and not foreign(e.settled["why"])
    assert not {digest(r) for r in e.spares()[:-1]} & {digest(e.settled["versions"][n].recipe) for n in e.settled["failed"]}, "没跑成的也不能当备用"


# ---- 对照版交付前的检查 ----
@needs_sandbox
def test_control_gets_one_chance_to_repair():
    e = led_evolution(control=HEAVY, repaired=PROGRAM, options=RESEARCH)
    e.run(candidates(e.judge, e.info))
    old, asked = e.control, len(e.advisor.prompts)
    e.check_control()
    assert e.control.title == "分店分星期的平均" and e.control_why == ""
    assert e.control is not old and "记录一多" not in e.control.recipe["source"] and (old.status, e.control.status) == ("停", "留") and "记录一多" in old.reason
    assert not foreign(old.reason), "图上只写大白话"
    # 告诉它的话：要学多少条，报错的原文，和练习时跑不成一样
    said = last(e.advisor.prompts[-1]).split("这一版的代码")[0]
    assert len(e.advisor.prompts) == asked + 1 and "214 条" in said and "188 条" in said and "运行出错：ValueError: 记录一多就算不完" in said
    e.check_control()
    assert len(e.advisor.prompts) == asked + 1, "过了就不再问"
    e = led_evolution(control=HEAVY, repaired=HEAVY, options=RESEARCH)
    e.run(candidates(e.judge, e.info))
    old, asked = e.control, len(e.advisor.prompts)
    e.check_control()
    assert e.control is None and "记录一多" in e.control_why
    assert "改过一次" in e.control_why and not foreign(e.control_why) and old.status == "停" and len(e.advisor.prompts) == asked + 1
    assert e.settle("甲/复核") is e.champion and e.settled["chosen"] == "evolved" and "记录一多" in e.settled["why"]


@needs_sandbox
@pytest.mark.parametrize("repaired, why", [
    ("我改不了", "请它改过一次，没有交出能跑的版本"), (RuntimeError("Claude 没有正常回复：API Error: Connection error."), "请它改时测试代写 中途没有回应"),
    (Spent("花费到上限"), "请它改时这一份钱用完了")], ids=["没有代码", "断线", "钱用完"])
def test_a_repair_that_never_arrives_is_explained(monkeypatch, repaired, why):
    """为什么没交成，说的是这一次，不是它当初为什么收工。"""
    class Failing(Lead):
        def ask(self, prompt):
            if "没有通过交付前的检查" in last(prompt) and isinstance(self.repaired, Exception):
                self.prompts.append(prompt)
                raise self.repaired
            return super().ask(prompt)

    e = led_evolution(options=RESEARCH)
    e.advisor = Failing(alone=HEAVY, repaired=repaired)
    e.run(candidates(e.judge, e.info))
    assert e.researchers["control"].excuse == "它自己收了工"
    e.check_control()
    assert e.control is None and e.control_why.endswith(why) and "记录一多" in e.control_why and not foreign(e.control_why)


@needs_sandbox
@pytest.mark.parametrize("line, why", [('raise ValueError("记录一多就算不完")', "记录一多就算不完"), ("np.zeros(3) + np.zeros(4)", "程序报了错")])
def test_an_adopted_control_that_fails_the_check_has_nobody_to_repair_it(line, why):
    e = settled_evolution(written(HEAVY.replace('raise ValueError("记录一多就算不完")', line)), B, advisor=Lead())
    v = e.control
    e.check_control()
    assert e.control is None and not e.advisor.prompts and v.status == "停" and "记录一多" in e.control_why and "原来的对照版" in e.control_why
    assert all(why in x and not foreign(x) for x in (e.control_why, v.reason))


def test_a_control_that_peeks_is_sent_back_with_the_reason(monkeypatch):
    """重演露馅的也算没过。告诉它的数字是从练习的第一段考题算出来的。"""
    e = settled_evolution(A, B)
    told = []
    e.researchers["control"] = type("人", (), {"excuse": "", "repair": lambda self, problem: told.append(problem)})()
    e.advisor = Lead()
    monkeypatch.setattr(e.judge, "replay", lambda recipe: (1.0, 1.5))
    v = e.control
    e.check_control()
    assert len(told) == 1 and "50%" in told[0] and "还不可能知道" in told[0] and v.status == "停" and "露" not in told[0]
    assert e.control is None and "还不可能知道" in e.control_why


@pytest.mark.parametrize("raw, plain", [
    ("运行出错：ValueError: 记录一多就算不完", "记录一多就算不完"), ("占用内存过多", "占用内存过多"), ("运行超时", "运行超时"),
    ("运行出错：ValueError: 没有 store 这一列", "没有 store 这一列"), ("运行出错：ValueError: history 少于 30 行", "history 少于 30 行"), ("运行出错：ValueError: 缺 store_id、item_id 两列", "缺 store_id、item_id 两列"),
    ("运行出错：ValueError: operands could not be broadcast together with shapes (3,) (4,)", "程序报了错"), ("运行出错：ValueError: could not convert string to float: '东店'", "程序报了错"), ("运行出错：ValueError: unknown: '东店'", "程序报了错"),
    ("运行出错：ValueError: 没学成：Singular matrix", "程序报了错"), ("运行出错：ValueError: 不认识 " + "x" * 31, "程序报了错"),
    ("运行出错：ValueError: 没学成（KeyError: 'store'）", "程序报了错"), ("没学成（ValueError: 少了一列）", "程序报了错"), ("运行出错：ValueError: 里面抛了 RuntimeException", "程序报了错"), ("", "程序报了错"),
    ("运行出错：MemoryError", "内存不够用"),
    ("运行出错：numpy.linalg.LinAlgError: Singular matrix", "方程解不出来"), ("运行出错：KeyError: '促销'", "找不到要用的列或取值"), ("运行出错：退出码 -9", "程序中途退出了"),
    ("Singular matrix", "程序报了错"), ("运行出错：AssertionError", "程序报了错")])
def test_code_errors_are_told_in_plain_words(raw, plain):
    """自己写的中文原因照抄，里面可以有英文的列名；夹着英文句子的、纯英文的，都不上页面，也不猜是什么毛病。"""
    assert evolve._fault(raw) == plain


# ---- 只重学 ----
@needs_sandbox
def test_refit_changes_nothing_but_the_switches():
    e = settled_evolution(None, KNOBBED_RECIPE)
    champion = e.settle("甲/复核")
    late = e.refit(Judge(shop(), number(), reserve=False), e.info)
    def bare(r):
        return [{k: v for k, v in x.items() if k != "params"} for x in leaves(r)]
    assert bare(late.recipe) == bare(champion.recipe) and late.move == "加入最新数据"
    assert e.champion is late and {v.line for v in e.versions.values() if v.move == "加入最新数据"} <= {champion.line, "rule"}
    # 默认值故意给错，用全部记录一试就换对；中间试的不上图，只留重学的和换过开关的两站
    base, turned = [v for v in e.versions.values() if v.move == "加入最新数据"]
    assert turned is late and base.recipe == champion.recipe and (base.parents, late.parents) == ([champion.id], [base.id]) and late.recipe["params"]["倍数"] == 1.0
    assert (base.status, late.status, champion.status) == ("让位", "采用", "采用") and late.over_base["gain"] == pytest.approx(1 - late.loss / base.loss) and "倍数" in late.why
    assert base.gen == late.gen == champion.gen + 3, "定稿、验收各占一列"
    assert e.judge.dev.n == len(shop()) and e.judge.layers == 2


def test_refit_without_switches_is_one_version():
    e = settled_evolution(A, B)
    champion = e.settle("甲/复核")
    late = e.refit(Judge(shop(), number(), reserve=False), e.info)
    assert late.recipe == champion.recipe and late.over_base is None and late.status == "采用" and late.line == champion.line
    assert sum(v.move == "加入最新数据" for v in (*e.versions.values(), *e.alone.values())) == 1


def test_a_refitted_control_still_stays_apart(monkeypatch):
    e = settled_evolution(A, B)
    monkeypatch.setattr(judge_module, "pick", lambda scores: "control")
    assert e.settle("甲/复核") is e.control
    late = e.refit(Judge(shop(), number(), reserve=False), e.info)
    assert late.line == "control" and late.id in e.alone and late.id not in e.versions and e.champion is late


def branches():
    """会员表多一列门店：练习里东店多，没公开的全是西店。编号按多少排，用上全部记录以后两家店就对调了。"""
    own, rng = Judge(people(), MEMBERS, layers=3), np.random.default_rng(0)
    hidden = own.review_mask | own.final_mask
    return people().assign(门店=np.where(hidden | (rng.random(len(hidden)) < 0.42), "西店", "东店"))


def test_refit_keeps_every_branch_with_its_own_method():
    one, two = make("linear", ["raw"]), make("rule", form="level")
    split = {"model": "switch", "by": "门店", "members": [one, two], "pick": {"1": 1}, "other": 0}
    e = settled_evolution(make("boost", ["raw"]), split, table=branches(), problem=MEMBERS)
    assert e.judge.vocab["columns"]["门店"] == ["东店", "西店"]
    monkey = pytest.MonkeyPatch()
    monkey.setattr(judge_module, "pick", lambda scores: "half")
    e.settle("甲/复核")
    monkey.undo()
    late = e.refit(Judge(branches(), MEMBERS, reserve=False), e.info)
    whole = e.judge
    assert whole.vocab["columns"]["门店"] == ["西店", "东店"] and late.recipe["members"][1]["pick"] == {"2": 1}
    got, first, second = (whole.trial(r) for r in (late.recipe["members"][1], one, two))
    east = whole.dev.frame["门店"].to_numpy()[got["idx"]] == "东店"
    np.testing.assert_array_equal(got["pred"][east], second["pred"][east])
    np.testing.assert_array_equal(got["pred"][~east], first["pred"][~east])


def by_force():
    """多一列“力度”：练习里只有 0 和 20。没公开的行里冒出 0 到 15，全部记录里最小的 12 个取值就没有 20 了。"""
    table, rng = shop(), np.random.default_rng(0)
    hidden = pd.to_datetime(table["日期"]) > Judge(table, number(), layers=3).dev.stamps.max()
    return table.assign(力度=np.where(hidden, rng.integers(0, 16, len(table)), rng.choice([0, 20], len(table))).astype(float))


def test_refit_splits_by_a_number_the_same_way_as_before():
    """分工照旧：20 还用第二个办法；练习时没见过的中间值，定稿、验收时归到哪一边，重学以后还归哪一边。"""
    table = by_force()
    one, two = make("linear", ["raw"]), make("smooth", ["raw", "cal"])
    split = {"model": "switch", "by": "力度", "members": [one, two], "pick": {"2": 1}, "other": 0}
    e = settled_evolution(None, split, table=table)
    e._run([e._version("合并", {**split, "members": [two, one]}, [], "分工", "", "合并:switch")])
    e.settle("甲/复核")
    before = segment(e.judge._open(e.judge._all), "力度")  # 定稿、验收时怎样归类
    practice = e.judge
    late = e.refit(Judge(table, number(), reserve=False), e.info)
    assert late.recipe == split and e.spares()[0]["pick"] == {"2": 1}
    assert e.judge.vocab["levels"]["力度"] == [0.0, 20.0] and e.judge.vocab["levels"] is not practice.vocab["levels"]
    np.testing.assert_array_equal(segment(e.judge.dev, "力度"), before)
    got, first, second = (e.judge.trial(r) for r in (late.recipe, one, two))
    force = e.judge.dev.frame["力度"].to_numpy()[got["idx"]]
    assert {0.0, 5.0, 15.0, 20.0} <= set(force)
    np.testing.assert_array_equal(got["pred"][force > 0], second["pred"][force > 0])
    np.testing.assert_array_equal(got["pred"][force == 0], first["pred"][force == 0])


APART = make("linear", ["raw"], split="力度")  # 一个办法，按力度分开学


def test_refit_is_the_same_with_and_without_worker_processes():
    """计算进程自己另建裁判。练习时的取值名单也要交给它，不然它按全部记录重编，分开学的就不是同一批记录。"""
    from lib.graph_loop.workers import Workers

    table, pool, late = by_force(), Workers(2), []
    try:
        for workers in (None, pool):
            e = settled_evolution(None, APART, table=table, workers=workers)
            before = e.judge.cpu
            late.append(e.refit(Judge(table, number(), reserve=False, workers=workers), e.info))
            assert e.judge.vocab["levels"]["力度"] == [0.0, 20.0] and e.judge.workers is workers and before > 0 and e.judge.cpu > 0
        assert len(pool.all) == 2 and all(child.poll() is None for child in pool.all), "计算进程一直在，没有悄悄改回在这里算"
    finally:
        pool.close()
    np.testing.assert_array_equal(late[0].trial["pred"], late[1].trial["pred"])
    assert late[0].loss == late[1].loss


@pytest.mark.parametrize("recipe", [APART, {"model": "switch", "by": "力度", "members": [make("linear", ["raw"]), make("smooth", ["raw", "cal"])], "pick": {"2": 1}, "other": 0}], ids=["分开学", "分工"])
def test_refit_after_a_restart_still_numbers_the_way_practice_did(recipe):
    """程序重开以后，练习的裁判是新建的，还没给“力度”编过号。重学的结果要和没重开时一样，备用办法也是。"""
    table, plain_one, pred = by_force(), make("smooth", ["raw"]), []
    for again, chosen, other in ((False, recipe, plain_one), (True, recipe, plain_one), (True, plain_one, recipe)):
        e = settled_evolution(None, chosen, table=table)
        e._run([e._version("别的", other, [], "别的", "", "合并")])
        if again:
            e.judge, e.champion.trial = Judge(table, number(), layers=3), None
            assert "levels" not in e.judge.vocab
        late = e.refit(Judge(table, number(), reserve=False), e.info)
        assert late.recipe == chosen and e.spares()[0] == other and e.judge.vocab["levels"]["力度"] == [0.0, 20.0]
        pred.append(late.trial["pred"])
    np.testing.assert_array_equal(pred[0], pred[1])


def test_spares_after_refit_use_the_new_numbering():
    """备用办法是重学以前的版本，编号也要对回去；和选定的同一个办法不能拿来当备用。"""
    split = {"model": "switch", "by": "门店", "members": [make("linear", ["raw"]), make("rule", form="level")], "pick": {"1": 1}, "other": 0}
    e = settled_evolution(None, make("boost", ["raw"]), table=branches(), problem=MEMBERS)
    e._run([e._version("合并", split, [], "分工", "", "合并:switch")])
    e.settle("甲/复核")
    assert e.spares()[0]["pick"] == {"1": 1}
    e.refit(Judge(branches(), MEMBERS, reserve=False), e.info)
    assert e.spares()[0]["pick"] == {"2": 1} and e.spares()[-1] == e.judge.simple()


BUSY = """名字：促销加一截
理由：促销和会员日都当数字来算
```python
def fit(history):
    return float(history["销量"].mean()), float(history["促销"].mean() + history["会员日"].mean())

def predict(model, history, rows):
    return (model[0] * (1 + rows["促销"].fillna(0) * 0.5 + model[1] * 0.01)).to_numpy(float)
```"""


@needs_sandbox
def test_refit_keeps_the_column_types_the_recipe_was_chosen_with():
    """没公开的行里混进文字，整张表看过去“促销”成了文字、“签约日期”不再是日期。重学时仍照练习定下的来：和那几格空着的表结果一样。"""
    late, seen = [], []
    by = {"model": "switch", "by": "促销", "members": [A, make("smooth", ["raw", "cal"])], "pick": {"2": 1}, "other": 0}
    for value in ("待定", None):
        table = reread(spoil(Judge(reread(busy()), number(), layers=3), ["促销", "会员日", "签约日期"], value, 3))
        e = settled_evolution(None, half(written(BUSY), by), table=table)
        e.settle("甲/复核")
        plain_one = Judge(table, number(), reserve=False)
        late.append(e.refit(plain_one, e.info))
        seen.append((e.judge.dev.frame.dtypes.drop("签约日期").to_dict(), e.judge.vocab["columns"]))
        assert (plain_one.vocab["columns"]["促销"] is None) == (value is None), "只看整张表的话，类型确实变了"
    assert seen[0] == seen[1] and seen[0][1]["促销"] is None and "签约日期" not in seen[0][1]
    assert late[0].recipe == late[1].recipe and late[0].recipe["members"][1]["pick"] == {"2": 1}
    np.testing.assert_array_equal(late[0].trial["pred"], late[1].trial["pred"])


def test_columns_and_types_can_be_taken_from_another_judge():
    """三层裁判定下的列，类别和数字都照搬；全用上的记录里多出来的取值，照样进编号。"""
    first = Judge(reread(busy()), number(), layers=3)
    table = reread(spoil(first, ["促销", "签约日期", "天气"], "待定", 3))
    led, plain_one = Judge(table, number(), layers=3), Judge(table, number(), reserve=False)
    whole = plain_one.alike(led)
    assert whole is not plain_one and not whole.reserve and whole.dev.n == plain_one.dev.n
    assert whole.vocab["types"] == led.vocab["types"] and set(whole.vocab["columns"]) == set(led.vocab["columns"])
    assert whole.vocab["columns"]["促销"] is None and "待定" in whole.vocab["columns"]["天气"] and "待定" not in led.vocab["columns"]["天气"]
    assert Judge(table, number(), reserve=False, like=led.vocab).alike(led).vocab["columns"] == whole.vocab["columns"]
    # 没有时间列的表走的是另一条路，也一样
    table = reread(spoil(Judge(people(), MEMBERS, layers=3), ["到店次数"], "待定", 3))
    led, plain_one = Judge(table, MEMBERS, layers=3), Judge(table, MEMBERS, reserve=False)
    whole = plain_one.alike(led)
    assert plain_one.vocab["columns"]["到店次数"] is not None and whole.vocab["columns"]["到店次数"] is None and whole.dev.frame["到店次数"].dtype == float


@needs_sandbox
def test_refit_leaves_the_shared_clues_alone():
    """大模型补过的线索，重学时照样能用；但重学用的是另抄的一份，不往共用的那份里写。"""
    e = settled_evolution(None, B)
    part = newpart.admit("def part(history, rows):\n    return {'门店平均': rows['门店'].map(history.groupby('门店')['销量'].mean()).astype(float)}", "门店平均", "", e.judge)
    e.judge.parts[part["id"]] = part
    shared = e.judge.parts
    e.champion = v = e._version("boost", make("boost", ["raw", part["id"]]), [], "加了线索", "", "合成")
    e._run([v])
    late = e.refit(Judge(shop(), number(), reserve=False), e.info)
    assert late.recipe == v.recipe and np.isfinite(late.loss) and e.judge.parts is not shared and shared == {part["id"]: part}


BROADCAST = ("运行出错：ValueError: operands could not be broadcast together with shapes (3,) (4,)",)


def turnable(name, **knobs):
    return written(f"名字：{name}\n理由：试开关\n```python\nKNOBS = {knobs!r}\n\ndef fit(history, knobs):\n    return knobs\n\ndef predict(model, history, rows):\n    return rows['促销'].to_numpy(float) + {len(name)}\n```")


def practised(monkeypatch, worth):
    """不真的跑代码：专用办法的误差按 worth(名字, 开关) 的倍数来定。返回真正试过的配方。"""
    real, tried = Judge.trial, []

    def trial(self, recipe, fast=False):
        if not any(x["model"] == "program" for x in leaves(recipe)):
            return real(self, recipe, fast)
        out, times = real(self, A), np.mean([worth(x["title"], x["params"]) for x in leaves(recipe)])
        tried.extend([digest(recipe)] if digest(recipe) not in tried else [])
        return {**out, "rows": out["rows"] * times, "loss": out["loss"] * times, "recipe": recipe, "id": digest(recipe)}
    monkeypatch.setattr(Judge, "trial", trial)
    monkeypatch.setattr(Judge, "rehearse", lambda self, recipe: None)
    monkeypatch.setattr(Judge, "replay", lambda self, recipe: None)
    return tried


def test_only_the_one_method_is_replaced():
    split = {"model": "switch", "by": "门店", "members": [B, C], "pick": {"1": 1}, "other": 0}
    whole = {"model": "mix", "members": [split, A, {"model": "mix", "members": [A, C], "weights": [0.5, 0.5]}], "weights": [0.4, 0.3, 0.3]}
    new, old = make("one", ["raw"]), leaves(whole)
    for at in range(len(old)):
        assert leaves(evolve._put(whole, at, new)) == [new if i == at else x for i, x in enumerate(old)]
    assert leaves(whole) == old and evolve._put(A, 0, new) == new


def test_refit_tries_at_most_twelve_switches_and_every_method_gets_a_turn(monkeypatch):
    many = {k: [1, 2, 3, 4, 5, 6] for k in "甲乙丙"}
    tried = practised(monkeypatch, lambda name, at: 0.9 if name == "第二个" and at["丙"] == 2 else 1.0)
    e = settled_evolution(None, half(turnable("头一个", **many), turnable("第二个", **many)))
    tried.clear()
    late = e.refit(Judge(shop(), number(), reserve=False), e.info)
    assert len(tried) == 13, "重学那一版，加上最多 12 次"
    assert [x["params"]["丙"] for x in leaves(late.recipe)] == [1, 2] and "丙" in late.why and late.over_base["gain"] == pytest.approx(0.05)


@pytest.mark.parametrize("better, gain, value", [(False, 0.0015, 2), (False, 0.0005, 1), (True, 0.0005, 2), (False, -0.1, 1)])
def test_a_switch_is_turned_only_by_the_usual_standard(monkeypatch, better, gain, value):
    """和演化时一个标准：有把握更准，或者少错千分之一以上，才换。"""
    practised(monkeypatch, lambda name, at: 1.0)
    monkeypatch.setattr(Judge, "versus", lambda self, old, new, tries=1: {"better": better, "gain": gain, "low": 0.0, "high": 0.0})
    e = settled_evolution(None, turnable("一个", 甲=[1, 2]))
    late = e.refit(Judge(shop(), number(), reserve=False), e.info)
    assert late.recipe["params"]["甲"] == value and (late.over_base is None) == (value == 1)


def test_switches_turned_one_after_another_build_on_each_other(monkeypatch):
    practised(monkeypatch, lambda name, at: {(1, 1): 1.0, (2, 1): 0.9, (1, 2): 0.95, (2, 2): 0.85, (3, 1): 0.8, (3, 2): 0.99}[at["甲"], at["乙"]])
    e = settled_evolution(None, turnable("一个", 甲=[1, 2, 3], 乙=[1, 2]))
    late = e.refit(Judge(shop(), number(), reserve=False), e.info)
    assert late.recipe["params"] == {"甲": 2, "乙": 2} and "换了 2 个" in late.title


def test_a_switch_that_cannot_use_all_records_is_not_turned(monkeypatch):
    """换一个值练习更准，但用全部记录就跑不动：不换。重学那一版自己就跑不动的，报错，由主流程交付验收过的版本。"""
    practised(monkeypatch, lambda name, at: 0.5 if at["甲"] == 2 else 0.9 if at["甲"] == 3 else 1.0)

    def rehearse(self, recipe):
        if recipe["params"]["甲"] in heavy:
            raise ValueError("占用内存过多")
    monkeypatch.setattr(Judge, "rehearse", rehearse)
    heavy = {2}
    e = settled_evolution(None, turnable("一个", 甲=[1, 2, 3]))
    assert e.refit(Judge(shop(), number(), reserve=False), e.info).recipe["params"] == {"甲": 3}
    heavy = {1}
    e = settled_evolution(None, turnable("一个", 甲=[1, 2, 3]))
    own, info_, champion = e.judge, e.info, e.champion
    with pytest.raises(RuntimeError, match="重新学"):
        e.refit(Judge(shop(), number(), reserve=False), {"别的": 1})
    assert e.champion is champion and e.judge is own and e.info is info_, "没学成就原样退回"
    assert [v.status for v in e.versions.values() if v.move == "加入最新数据"] == ["停"]


@pytest.mark.parametrize("where, words", [("trial", BROADCAST), ("trial", ()), ("rehearse", BROADCAST), ("rehearse", ())], ids=["跑不起来", "跑不起来又没说原因", "彩排没过", "彩排没过又没说原因"])
def test_a_failed_refit_leaves_everything_as_it_was(monkeypatch, where, words):
    practised(monkeypatch, lambda name, at: 1.0)
    said = []
    e = settled_evolution(None, turnable("一个", 甲=[1, 2]), sink=lambda event, item: said.append(item.reason) if event == "decision" else None)
    kept, spare, whole = (e.judge, e.info, e.champion, e.begin, e.gen, e.before), e.spares(), Judge(shop(), number(), reserve=False)

    def broken(self, recipe, fast=False):
        raise ValueError(*words)
    with monkeypatch.context() as m, pytest.raises(RuntimeError, match="重新学"):
        m.setattr(Judge, where, broken)
        e.refit(whole, {"别的": 1})
    assert all(a is b or a == b for a, b in zip(kept, (e.judge, e.info, e.champion, e.begin, e.gen, e.before))) and e.spares() == spare
    (v,) = [v for v in e.versions.values() if v.move == "加入最新数据"]
    assert v.status == "停" and "程序报了错" in v.reason and said[-1] == v.reason and not any(map(foreign, said)), "图上记过的都留着，一次也不能写原文"


# 学的时候、答的时候看到了什么，全写进报错里。练习时最多学 most 行，不会报
TELLING = PROGRAM.replace("def fit(history):\n", """def fit(history):
    warm["n"], warm["last"], warm["told"] = len(history), history['日期'].max(), f"学了{len(history)}行，最晚{history['日期'].max()}，合计{history['销量'].sum():.0f}，气温{history['实际气温'].sum():.1f}"
""").replace("def predict(model, history, rows):\n", """def predict(model, history, rows):
    if warm["n"] > MOST and rows['日期'].max() >= warm["last"]: raise ValueError(f"{warm['told']}；看到{len(history)}行，合计{history['销量'].sum():.0f}；要答到{rows['日期'].max()}，促销{rows['促销'].sum()}")
""")
TELLING_MEMBERS = """名字：平均
理由：试
```python
import numpy as np

def fit(history):
    if len(history) > MOST: raise ValueError(f"学了{len(history)}行，到店{history['到店次数'].sum():.0f}")
    return float((history["是否流失"].astype(str) == "是").mean())

def predict(model, history, rows):
    p = np.clip(model + rows["到店次数"].rank(pct=True).to_numpy() * 0.01, 0.01, 0.99)
    return np.column_stack([1 - p, p])
```"""


def altered(own, values):
    """把这位裁判没拿来练习的行，全部改成别的数。"""
    table, p = own.context.copy(), own.problem
    hidden = (pd.to_datetime(table[p.time]) > own.dev.stamps.max()).to_numpy() if p.time else own.review_mask | own.final_mask
    assert hidden.sum() >= 50
    for column, value in values.items():
        table.loc[hidden, column] = value
    return table


OTHERWISE = {"销量": 9999, "实际气温": 777.0, "促销": 1, "卖断货": "是"}


@needs_sandbox
@pytest.mark.parametrize("table, problem, layers, text, values", [
    (shop, number(), 3, TELLING, OTHERWISE), (shop, number(), 2, TELLING, OTHERWISE), (people, MEMBERS, 3, TELLING_MEMBERS, {"到店次数": 999})], ids=["三层", "两层", "没有时间列"])
def test_the_original_error_only_tells_what_practice_already_shows(table, problem, layers, text, values):
    """把报错的原文告诉研究员，不等于把没公开的记录告诉它：没公开的数全改掉，原文一字不变，行数、合计都只是练习的。"""
    own, told = Judge(table(), problem, layers=layers), []
    text = text.replace("MOST", str(max(len(train) for train, _ in own.folds)))
    for frame in (own.context, altered(own, values)):
        e = settled_evolution(written(text), make("boost", ["raw"]), layers=layers, table=frame, problem=problem, advisor=Lead())
        e.researchers["control"] = type("人", (), {"excuse": "", "repair": lambda self, problem: told.append(problem)})()
        e.check_control()
    dev = own.dev.frame
    total = f"合计{dev['销量'].sum():.0f}，气温{dev['实际气温'].sum():.1f}" if problem.time else f"到店{dev['到店次数'].sum():.0f}"
    assert len(told) == 2 and told[0] == told[1] and f"学了{len(dev)}行" in told[0] and total in told[0]
    assert not problem.time or f"最晚{own.dev.stamps.max()}" in told[0] and f"要答到{own.dev.stamps.max()}" in told[0]


@needs_sandbox
def test_nothing_seen_while_settling_or_accepting_reaches_the_model():
    """只改复核和验收里的数：叫它改对照版的那句话一字不变，连报错的原文也是；定稿、验收、重学都不再问大模型。"""
    table = shop()
    own, sent = Judge(table, number(), layers=3), []
    for frame in (table, altered(own, OTHERWISE)):
        e = led_evolution(control=TELLING.replace("MOST", "200"), repaired=PROGRAM, table=frame, options=RESEARCH)
        e.run(candidates(e.judge, e.info))
        asked = len(e.advisor.prompts)
        champion = e.settle("甲/复核")
        assert len(e.advisor.prompts) == asked + 1 and len(e.settled["scores"]) == 3
        assert f"学了{own.dev.n}行，最晚{own.dev.stamps.max()}，合计{own.dev.frame['销量'].sum():.0f}" in last(e.advisor.prompts[-1])
        e.judge.accept(champion.recipe, {}, "甲")
        late = e.refit(Judge(frame, number(), reserve=False), e.info)
        assert len(e.advisor.prompts) == asked + 1 and np.isfinite(late.loss)
        sent.append(sorted(re.sub(r"\d+(\.\d+)? 秒", "", p) for p in e.advisor.prompts))
    assert sent[0] == sent[1]


# ---- 主流程、图和结果页的两句话 ----
COST = {"all": 9.4, "control": 3.1, "known": True}
ANSWERS = {"late": ["实际气温", "卖断货"], "kind": "number", "target": "销量"}


def led_project(folder, model, table=shop(), options=LED):
    """建项目、开工、等它做完。返回（项目，当前分支的状态）。"""
    project = Project.create(folder, "预测明天每个门店的销量", table.to_csv(index=False).encode(), "店.csv", advisor=model)
    return again(project, options)


def again(project, options=LED):
    project.start(ANSWERS, options=options, wait=True)
    return project, project.state["branches"][project.state["active"]]


def spoil_hidden(table):
    """只改复核、验收段里的数，日期和门店不动。"""
    return altered(Judge(table, number(), layers=3), OTHERWISE)


@pytest.mark.parametrize("versus, chosen, text, switch", [
    ({"gain": .05, "low": .02, "high": .08}, "half", "比 Claude 自己做的少错 5.0%（约八成把握在 2.0% 到 8.0% 之间），这次多花约 $6.3。", False),
    ({"gain": .01, "low": -.02, "high": .04}, "evolved", "和 Claude 自己做的比，看不出差别（约八成把握在差 2.0% 到好 4.0% 之间），这次多花约 $6.3。", False),
    ({"gain": -.01, "low": -.04, "high": .02}, "evolved", "和 Claude 自己做的比，看不出差别（约八成把握在差 4.0% 到好 2.0% 之间），这次多花约 $6.3。", True),
    ({"gain": -.04, "low": -.07, "high": -.01}, "evolved", "这次是 Claude 自己做的那一版更好，少错 3.8%。这次多试的几条路线花了约 $6.3。", True),
    ({"gain": 0, "low": 0, "high": 0}, "control", "这次多试几条路线没有更好，交付的就是 Claude 自己做的那一版。这次多试的部分花了约 $6.3。", False)])
def test_second_sentence_says_what_the_extra_money_bought(versus, chosen, text, switch):
    assert against(number(), versus, chosen, "", COST) == {"text": text, "switch": switch}


def test_second_sentence_without_control_or_cost():
    assert against(number(), None, "evolved", "额度用完了", COST) == {"text": "没有可用的对照（额度用完了），所以说不出比 Claude 自己做好多少。", "switch": False}
    assert "$" not in against(number(), {"gain": .05, "low": .02, "high": .08}, "half", "", {**COST, "known": False})["text"]


def test_second_sentence_fits_the_kind_and_leaves_no_empty_brackets():
    better, worse = {"gain": .05, "low": .02, "high": .08}, {"gain": -.04, "low": -.07, "high": -.01}
    for kind, word in (("stock", "损失少"), ("rank", "漏掉的少"), ("class", "少错")):
        p = replace(number(), kind=kind)
        assert f"自己做的{word} 5.0%" in against(p, better, "half", "", COST)["text"] and f"更好，{word} 3.8%" in against(p, worse, "half", "", COST)["text"]
    assert against(number(), None, "evolved", "", COST)["text"] == "没有可用的对照，所以说不出比 Claude 自己做好多少。"
    assert against(number(), {"gain": .05, "low": -np.inf, "high": np.inf}, "half", "", {})["text"] == "和 Claude 自己做的比，看不出差别。"
    assert against(number(), {"gain": .0002, "low": .0001, "high": .0003}, "half", "", {})["text"].startswith("和 Claude 自己做的比，看不出差别"), "不能写“少错 0.0%”"
    assert against(number(), None, "control", "", {})["text"].endswith("自己做的那一版。")


def test_second_sentence_does_not_say_who_is_better_when_nobody_compared():
    why = "数据少，没法先比出哪一版更好"
    assert against(number(), None, "control", why, COST) == {"text": f"交付的就是 Claude 自己做的那一版（{why}）。这次多试的部分花了约 $6.3。", "switch": False}
    assert against(number(), None, "control", why, {})["text"] == f"交付的就是 Claude 自己做的那一版（{why}）。"


@needs_sandbox
def test_whole_led_project(tmp_path):
    project, now = led_project(tmp_path, Lead())
    assert now["status"] == "完成" and now["result"]["against"]["text"] and now["control"] in project.graph.nodes
    view = project.graph.view()
    steps = {n["id"]: n["step"] for n in view["nodes"]}
    final = next(n for n in view["nodes"] if n["step"] == "定稿")
    into = [e["from"] for e in view["edges"] if e["to"] == final["id"]]
    assert set(into) == set(final["data"]["refs"]) and now["control"] in into
    assert [steps[e["to"]] for e in view["edges"] if e["from"] == final["id"]] == ["验收"]
    alone = [n for n in view["nodes"] if n["step"] == "版本" and n["data"]["line"] == "control"]
    assert all(steps[e["from"]] in ("测试办法", "版本") for e in view["edges"] if e["to"] in {n["id"] for n in alone}), "它没看过候选方案，连线不能从那里出来"
    assert any(n.get("notes") for n in alone) and "研究笔记" not in steps.values() and project.graph.check()
    assert not any("Claude 自己做" in d["title"] or d["id"] == now["control"] for d in now["result"]["dropped"])


class Steady(Lead):
    """回答按提问的内容定，不按“第几次问”。几份活同时写时，谁先问到是碰运气的。"""

    def ask(self, prompt):
        if line_of(prompt):
            return super().ask(prompt)  # 研究员的回答本来就只看说到第几句
        with self._lock:
            mine, self.prompts = self.prompts, [""] * (sum(map(ord, timeless(prompt))) % 97)
            try:
                return super().ask(prompt)
            finally:
                self.prompts = [*mine, prompt]


def timeless(prompt):
    return re.sub(r"\d+(\.\d+)? 秒", "", prompt)


@needs_sandbox
def test_hidden_rows_never_reach_any_prompt(tmp_path):
    first, second = Steady(), Steady()
    slow = replace(LED, seconds=3600)  # 免得电脑快慢影响试几个
    one, now = led_project(tmp_path / "a", first, table=shop(), options=slow)
    two, other = led_project(tmp_path / "b", second, table=spoil_hidden(shop()), options=slow)
    def clean(ps):
        return sorted(timeless(p) for p in ps if "验收结论" not in p)
    assert clean(first.prompts) == clean(second.prompts)
    # 确实改到了：复核、验收的成绩都变了，练习的行数没变
    assert now["status"] == other["status"] == "完成" and now["problem"] == other["problem"] and now["result"]["loss"] != other["result"]["loss"]
    assert now["settled"]["scores"] != other["settled"]["scores"] and now["info"]["rows"] == other["info"]["rows"] == Judge(shop(), number(), layers=3).dev.n
    assert len(first.prompts) > 10 and [("验收结论" in p) for p in first.prompts].index(True) == len(first.prompts) - 1, "验收以后只写一次说明"


@needs_sandbox
def test_control_that_never_arrives(tmp_path):
    project, now = led_project(tmp_path, Lead(alone=RuntimeError("usage limit reached")))
    said = json.dumps(now["result"], ensure_ascii=False)
    assert now["status"] == "完成" and "没有可用的对照" in now["result"]["against"]["text"] and "比 Claude 自己做的少错" not in said
    assert now["control"] is None and "额度用完了" in now["result"]["against"]["text"] and "usage" not in said
    assert not any("usage" in json.dumps(x, ensure_ascii=False) for x in (now["log"], [n for n in project.graph.view()["nodes"]]))


@needs_sandbox
def test_going_on_from_the_lone_version(tmp_path):
    project, now = led_project(tmp_path, Lead())
    old = project.graph.nodes[now["control"]]["data"]["recipe"]
    project.back(now["control"], "continue", options=LED, wait=True)
    new = project.state["branches"][project.state["active"]]
    mine = [n for n in project.graph.view()["nodes"] if n["step"] == "版本" and n["branch"] == project.state["active"]]
    assert new["status"] == "完成" and digest(project.graph.nodes[new["control"]]["data"]["recipe"]) == digest(old)
    assert any(n["data"]["move"] == "继续" and n["data"]["line"] == "program" for n in mine)
    assert any("之前已经看过" in w for w in new["result"]["warnings"])
    # 上一次复核的分数、理由，这一次的提示词里都不能有；写说明的那两次也不带复核的分数
    asked = project.advisor.prompts
    told = [n for n, p in enumerate(asked) if "验收结论" in p]
    assert len(told) == 2 and told[1] == len(asked) - 1 > told[0] + 1
    for text in asked[told[0]:]:
        assert not secrets_of(now, text) and not secrets_of(new, text)
    assert not [p for p in asked[told[0] + 1:] if ALONE in p] and [n["parents"] for n in project.graph.nodes.values() if n["id"] == new["control"]] == [[now["control"]]], "对照版是请回来的，没有重做"


def secrets_of(now, text):
    """这段话里有没有复核的分数、理由。"""
    got = now["settled"]
    return [x for x in (got["why"], "没人看过", "在留出来的", "在复核", *(f"{s:.3g}" for s in got["scores"].values() if s)) if x in text]


@needs_sandbox
def test_switching_to_the_lone_version(tmp_path):
    project, now = led_project(tmp_path, Lead())
    project.back(now["control"], "use", options=LED, wait=True)
    new = project.state["branches"][project.state["active"]]
    assert new["status"] == "完成" and digest(project.graph.nodes[new["champion"]]["data"]["recipe"]) == digest(project.graph.nodes[now["control"]]["data"]["recipe"])
    assert "against" not in new["result"] and new["control"] == now["control"] and not [n for n in project.graph.view()["nodes"] if n["step"] == "定稿" and n["branch"] == project.state["active"]], "不研究、不定稿"


class Metered(Lead):
    """每说一句花 1 角。对话里的记在那一段上，单独问的只记总数。"""

    def open(self, **how):
        talk = super().open(**how)
        real = talk._reply

        def reply(text):
            talk.cost += 0.1
            return real(text)
        talk._reply = reply
        return talk

    def ask(self, prompt):
        self._spend(0.1)
        return super().ask(prompt)


@pytest.fixture(scope="module")
def led_done(tmp_path_factory):
    """完整做完一次，问一句花一次钱。下面几条只看，不改。"""
    model = Metered()
    model.cost, model.priced = 7.0, True  # 上一次开工花的，不能算进这一次
    return (*led_project(tmp_path_factory.mktemp("led"), model), model)


def of(project, step, branch="第一次"):
    return [n for n in project.graph.view()["nodes"] if n["step"] == step and n["branch"] == branch]


@needs_sandbox
def test_settling_is_a_step_of_its_own(led_done):
    project, now, _ = led_done
    (final,), (passed,), versions = of(project, "定稿"), of(project, "验收"), of(project, "版本")
    got, data = now["settled"], final["data"]
    late = [v["data"]["gen"] for v in versions if v["data"]["move"] == "加入最新数据"]
    assert max(v["data"]["gen"] for v in versions if v["data"]["move"] != "加入最新数据") + 1 == data["gen"] == passed["data"]["gen"] - 1 == min(late) - 2, "合并、定稿、验收、加入最新数据各占一列"
    assert set(data) == {"gen", "refs", "scores", "lines"} and list(data["scores"]) == ["control", "evolved", "half"] and len(data["refs"]) == len(data["lines"]) == 3
    assert final["title"].startswith("选了“") and data["scores"] == got["scores"] and all(isinstance(s, float) for s in got["scores"].values()) and final["why"] == got["why"]
    assert [("（选中）" in line) for line in data["lines"]] == [name == got["chosen"] for name in data["scores"]] and data["lines"][0].startswith("Claude 自己做的")
    assert project.graph.nodes[final["id"]]["uses"]["A"] == project.graph.nodes[passed["id"]]["uses"]["A"] == got["ref"] and project.graph.nodes[passed["id"]]["uses"]["K"] == final["id"]
    assert data["refs"][0] == now["control"] and now["led"] is True


@needs_sandbox
def test_only_this_start_is_paid_for(led_done):
    _, now, model = led_done
    lone = sum(ALONE in p for p in model.prompts)
    assert now["cost"] == {"all": pytest.approx(0.1 * len(model.prompts)), "control": pytest.approx(0.1 * lone), "known": True} and lone > 1
    assert now["result"]["against"]["text"].endswith(f"花{'了' if '花了' in now['result']['against']['text'] else ''}约 ${0.1 * (len(model.prompts) - lone):.1f}。"), "写说明的那一句也算上"


@needs_sandbox
def test_the_page_log_shows_which_line_is_talking(led_done):
    _, now, _ = led_done
    for line, name in (("control", "对照"), ("program", "分店分星期"), ("program2", "近七天平均")):
        mine = [x["text"] for x in now["log"] if x.get("line") == line]
        assert mine and all(x.startswith(f"【{name}】") for x in mine) and any("想法：" in x for x in mine)
    assert not any("想法：" in x["text"] for x in now["log"] if "line" not in x) and any(x["text"].startswith("查到：") for x in now["log"])
    assert not any("再改也差不多了" in x["text"] for x in now["log"]), "收工时的原话不上页面"


@needs_sandbox
def test_led_result_counts_what_nobody_saw(led_done):
    project, now, _ = led_done
    own = project.judge(Problem.load(now["problem"]), layers=3)
    hidden = len(own._all) - own.dev.n
    assert own.layers == 3 and hidden > own.final_mask.sum() and hidden > own.review_mask.sum()
    assert f"另留 {hidden} 条" in of(project, "分析数据")[0]["data"]["facts"][0]["text"] and f"另留 {hidden} 条" in of(project, "测试办法")[0]["why"]
    assert now["whole"] and f"{hidden} 条" in now["result"]["lines"][-1] and "办法不变，用全部记录重新学了一遍" in now["result"]["lines"][-1] and "又改进了一轮" not in now["result"]["lines"][-1]
    made = [n for n in of(project, "版本")]
    assert now["result"]["effort"]["versions"] == len(made), "独自做的那几版也是试过的"


@needs_sandbox
def test_the_explanation_is_told_the_same_second_sentence(led_done):
    _, now, model = led_done
    text = model.prompts[-1]
    assert "验收结论" in text and "和 Claude 自己做比" in text and not secrets_of(now, text)
    short = re.split("，这次多花|这次多试的", now["result"]["against"]["text"])[0].rstrip("。")
    assert short in text and "$" not in text, "钱还没花完，写说明时先不报数"
    assert now["result"]["told"]["why"] == "每家店都有自己的节奏。"


@needs_sandbox
def test_led_state_can_be_saved_and_read_back(led_done):
    project, now, _ = led_done
    disk = Project(project.root, project.name).state["branches"]["第一次"]
    assert disk["settled"] == now["settled"] and disk["control"] == now["control"] and disk["cost"] == now["cost"] and disk["result"]["against"] == now["result"]["against"]
    json.dumps(plain(project.state), allow_nan=False)


# ---- 主流程里和演化无关的部分：演化换成现成的两个配方，几秒钟走完 ----
def quick(monkeypatch, folder, control, evolved, model=None, table=None, options=LED, during=None):
    """定稿、验收、重学照走，只有演化那一步是摆好的。during(演化) 在演化途中执行。返回（项目，状态，每次交给演化的起点）。"""
    handed = []

    def run(self, plans, seeds=None):
        handed.append(seeds)
        wanted = control if self.opt.led and self.control is None and not self.control_why else None
        given(self, wanted, evolved)
        self.root = self.rule
        if control is None and self.opt.led and not self.control_why:
            self.control_why = "它自己收了工，还没有交出能跑的版本"
        if during:
            during(self)
        return self.champion
    monkeypatch.setattr(Evolution, "run", run)
    return (*led_project(folder, model, table=shop() if table is None else table, options=options), handed)


def test_judges_are_kept_apart_by_layers(tmp_path):
    project = Project.create(tmp_path, "预测明天每个门店的销量", shop().to_csv(index=False).encode(), "店.csv")
    p = number()
    two, three, whole = project.judge(p), project.judge(p, layers=3), project.judge(p, reserve=False, layers=3)
    assert (two.layers, three.layers) == (2, 3) and three is project.judge(p, layers=3) and two is project.judge(p) and len({id(x) for x in (two, three, whole, project.judge(p, reserve=False))}) == 4
    assert whole.parts is three.parts and project.judge(p, reserve=False).parts is two.parts, "补过的线索借自同一种切法的裁判"


def tomorrow(**more):
    return pd.DataFrame({"日期": ["2024-05-30"] * 2, "门店": ["东店", "西店"], "促销": [0, 0], **more})


def test_new_tables_are_scored_with_the_relearned_judge(tmp_path, monkeypatch):
    """重学时列的分档照练习来。给新表算结果也要用这位裁判，程序重开以后另建的也要一样。"""
    project, now, _ = quick(monkeypatch, tmp_path, None, APART, table=by_force())
    assert now["status"] == "完成" and now["whole"], now
    reopened, other = Project(tmp_path, project.name), []
    for force in (5.0, 20.0):
        new = tomorrow(力度=[force, force])
        out = project.score(new)[0]
        pd.testing.assert_frame_equal(out, reopened.score(new)[0])
        plain_one = Judge(project.table, Problem.load(now["problem"]), reserve=False)
        other.append(not out.equals(score(plain_one, project.graph.nodes[now["champion"]]["data"]["recipe"], new)[0]))
    assert any(other), "用没对过编号的裁判，结果就不一样"


def test_scoring_a_new_table_leaves_the_judge_as_it_was():
    """新表里临时学到的分档，不能写回裁判手里，不然算过一张表，下一张表的结果就变了。"""
    own = Judge(by_force(), number(), layers=3)
    segment(own.dev, "促销")  # 已经给别的列分过档，名单在手里了
    score(own, APART, tomorrow(力度=[7.0, 9.0]))
    assert list(own.vocab["levels"]["力度"]) == [0.0, 20.0]


def test_settling_is_on_disk_before_the_final_rows_are_opened(tmp_path, monkeypatch):
    """定稿完、还没验收时关掉程序：重开以后直接用选定的那一版，不再打分。"""
    seen, settle, accept = {}, Judge.settle, Judge.accept
    looks = []
    monkeypatch.setattr(Judge, "settle", lambda self, candidates, look: looks.append(look) or settle(self, candidates, look))

    def closed(self, recipe, others, look):
        late = Project(tmp_path, next(tmp_path.glob("projects/*")).name)
        seen.update(late.state["branches"]["第一次"], out=late.score(tomorrow())[0])
        return accept(self, recipe, others, look)
    monkeypatch.setattr(Judge, "accept", closed)
    project, now, _ = quick(monkeypatch, tmp_path, A, B)
    assert now["status"] == "完成" and seen["status"] == "中断" and seen["result"] is None
    assert seen["settled"] == now["settled"] and seen["early"]["ref"] == now["settled"]["ref"] == project.graph.nodes[of(project, "验收")[0]["id"]]["uses"]["A"]
    assert len(looks) == 1 and looks[0] == f"{project.name}/第一次/复核" and seen["out"]["预测销量"].notna().all()


@pytest.mark.parametrize("broken, chosen, failed", [(("linear",), "evolved", ["control", "half"]), (("linear", "boost"), "spare", ["control", "evolved", "half"])], ids=["对照版", "三个都不行"])
def test_candidates_that_break_while_settling(tmp_path, monkeypatch, broken, chosen, failed):
    """有的候选在复核那张表上报错：换别的交付，成绩存得下来，页面和写说明的提示词里都没有报错。"""
    model = Lead()
    project, now, _ = quick(monkeypatch, tmp_path, A, B, model=model, during=lambda e: breaks(monkeypatch, *broken))
    got, (final,) = now["settled"], of(project, "定稿")
    assert now["status"] == "完成" and got["chosen"] == chosen and list(got["failed"]) == failed and set(got["failed"].values()) == {"程序报了错"}
    assert [name for name, s in got["scores"].items() if s is None] == [*failed, *(["spare"] if chosen == "spare" else [])]
    assert sum("没跑成" in line for line in final["data"]["lines"]) == len(failed) and set(e["from"] for e in project.graph.view()["edges"] if e["to"] == final["id"]) == set(final["data"]["refs"])
    assert now["result"]["against"]["text"] == "没有可用的对照（它那一版在没人看过的记录上没跑成），所以说不出比 Claude 自己做好多少。" and now["control"] is None
    json.dumps(plain(project.state), allow_nan=False)
    page = json.dumps([project.graph.view(), now], ensure_ascii=False)
    assert "broadcast" not in page and "验收结论" in model.prompts[-1] and "没跑成" not in model.prompts[-1] and "没有可用的对照，" in model.prompts[-1]


def test_a_control_that_breaks_at_the_final_check_is_left_out(tmp_path, monkeypatch):
    """对照版只在验收那张表上报错：去掉它，照常交付，也不说比它好多少。"""
    real, every = judge_module.fit, len(shop())

    def broken(recipe, board, train):
        if board.n == every and recipe["model"] == "smooth":
            raise ValueError("operands could not be broadcast together")
        return real(recipe, board, train)
    monkeypatch.setattr(judge_module, "fit", broken)
    monkeypatch.setattr(judge_module, "pick", lambda scores: "evolved")
    project, now, _ = quick(monkeypatch, tmp_path, C, B)
    assert now["status"] == "完成" and now["result"]["against"] == {"text": "没有可用的对照（它那一版在验收的记录上没跑成），所以说不出比 Claude 自己做好多少。", "switch": False}
    assert "control" not in now["result"]["versus"] and now["control"] is None, "以后接着做，也不再请它回来"


def breaks_late(monkeypatch, *names, table=None):
    """只在验收那张表上报错，练习和复核都照常。"""
    real, every = judge_module.fit, len(shop() if table is None else table)

    def broken(recipe, board, train):
        if board.n == every and {x["model"] for x in leaves(recipe)} & set(names):
            raise ValueError("operands could not be broadcast together")
        return real(recipe, board, train)
    monkeypatch.setattr(judge_module, "fit", broken)


def rooted(recipe):
    """演化途中，把第一代最好的换成另一种办法。"""
    def during(e):
        e.root = e._version("near", recipe, [], "第一代最好的", "试一试")
        assert e._run([e.root])
    return during


@pytest.mark.parametrize("days", [150, 32], ids=["三层", "数据少退回两层"])
def test_the_final_check_goes_on_without_what_breaks(monkeypatch, days):
    """验收时对照的几项各自兜错：没跑成的记下来，其余照比。旧做法照旧抛出来。"""
    table = shop(days)
    breaks_late(monkeypatch, "smooth", table=table)
    own = Judge(table, number(), layers=3)
    got = own.accept(B, {"rule": own.simple(), "first": C, "control": A}, "甲")
    assert own.thin is (days == 32) and got["failed"] == {"first": "operands could not be broadcast together"}
    assert set(got["versus"]) == set(got["lost"]) == set(got["guess"]) == {"rule", "control"} and np.isfinite(got["loss"])
    with pytest.raises(ValueError, match="broadcast"):
        Judge(table, number()).accept(B, {"first": C}, "甲")
    assert "failed" not in Judge(table, number()).accept(B, {"control": A}, "甲")


def test_a_guess_with_holes_counts_as_broken(monkeypatch):
    """没报错、但有些行没答案，也算没跑成，不能拿空的去比。"""
    real = judge_module.fit

    class Holes:
        def predict(self, board, idx):
            return np.full(len(idx), np.nan)
    monkeypatch.setattr(judge_module, "fit", lambda recipe, board, train: Holes() if recipe == C else real(recipe, board, train))
    own = Judge(shop(), number(), layers=3)
    assert own.accept(B, {"first": C, "control": A}, "甲")["failed"] == {"first": "有些行没有给出答案"}
    with pytest.raises(JudgeError, match="选定的那一版"):
        own.accept(C, {"control": A}, "乙")


@pytest.mark.parametrize("model", [None, "有大模型"])
def test_nothing_but_the_spare_works_and_it_is_still_delivered(tmp_path, monkeypatch, model):
    """三个候选都跑不成，第一代最好的就是演化版，也跑不成：照常交付备用的办法。"""
    def during(e):
        e.root = e.champion
        breaks(monkeypatch, "linear", "boost")
    project, now, _ = quick(monkeypatch, tmp_path, A, B, model=model and Lead(), during=during)
    assert now["status"] == "完成" and now["settled"]["chosen"] == "spare" and now["result"]["against"]["text"].startswith("没有可用的对照"), now["message"]
    assert "first" not in now["result"]["versus"] and project.score(tomorrow())[0]["预测销量"].notna().all()


def test_the_spare_is_not_compared_with_the_first_generation(tmp_path, monkeypatch):
    """备用的办法不是演化出来的，不能写“演化后又少错了”。第一代那一版跑得成也不比。"""
    first = make("near", ["raw", "cal"])

    def during(e):
        rooted(first)(e)
        breaks(monkeypatch, "linear", "boost")
        monkeypatch.setattr(e, "_instead", lambda tried: e.rule)
    _, now, _ = quick(monkeypatch, tmp_path, A, B, during=during)
    assert now["status"] == "完成" and now["settled"]["chosen"] == "spare" and "first" not in now["result"]["versus"]
    assert not any("第一代" in x for x in now["result"]["lines"])


def test_only_the_first_generation_breaks_at_the_final_check(tmp_path, monkeypatch):
    """第一代那一版在验收时报错：不和它比就是了，对照版和第二句都留着，也只验收一遍。"""
    accept, times = Judge.accept, []
    monkeypatch.setattr(Judge, "accept", lambda self, recipe, others, look: times.append(set(others)) or accept(self, recipe, others, look))
    monkeypatch.setattr(judge_module, "pick", lambda scores: "evolved")
    breaks_late(monkeypatch, "smooth")
    project, now, _ = quick(monkeypatch, tmp_path, A, B, during=rooted(C))
    assert now["status"] == "完成" and times == [{"rule", "first", "control"}], now["message"]
    assert set(now["result"]["versus"]) == {"rule", "control"} and now["control"] in project.graph.nodes
    assert "没有可用的对照" not in now["result"]["against"]["text"] and "Claude 自己做" in now["result"]["against"]["text"]


def test_the_control_that_breaks_is_checked_only_once(tmp_path, monkeypatch):
    accept, times = Judge.accept, []
    monkeypatch.setattr(Judge, "accept", lambda self, recipe, others, look: times.append(set(others)) or accept(self, recipe, others, look))
    monkeypatch.setattr(judge_module, "pick", lambda scores: "evolved")
    breaks_late(monkeypatch, "linear")
    _, now, _ = quick(monkeypatch, tmp_path, A, B, during=rooted(C))
    assert now["status"] == "完成" and len(times) == 1 and set(now["result"]["versus"]) == {"rule", "first"} and now["control"] is None
    assert "它那一版在验收的记录上没跑成" in now["result"]["against"]["text"]


@pytest.mark.parametrize("reopen", [False, True], ids=["接着用", "重开以后"])
def test_the_chosen_version_that_breaks_at_the_final_check(tmp_path, monkeypatch, reopen):
    """选中的那一版在验收时跑不成：状态说明是大白话，告诉用户下一步；照着做真的能完成。"""
    run = Evolution.run
    monkeypatch.setattr(judge_module, "pick", lambda scores: "evolved")
    breaks_late(monkeypatch, "boost")
    project, now, _ = quick(monkeypatch, tmp_path, A, B)
    assert now["status"] == "出错" and now["message"] == "选定的那一版在验收的记录上没跑成。可以在图上点另一版，选“就用这个版本”。"
    assert "broadcast" in (project.home / "error.log").read_text(encoding="utf-8") and not of(project, "验收") and now["result"] is None
    assert not foreign(json.dumps([n for n in project.graph.view()["nodes"] if n["step"] == "定稿"][0]["why"], ensure_ascii=False))
    monkeypatch.setattr(Evolution, "run", run)
    project = Project(tmp_path, project.name) if reopen else project
    other = now["control"]
    project.back(other, "use", options=LED, wait=True)
    new = project.state["branches"][project.state["active"]]
    assert new["status"] == "完成" and digest(project.graph.nodes[new["champion"]]["data"]["recipe"]) == digest(A), new["message"]
    assert of(project, "验收", project.state["active"]) and project.score(tomorrow())[0]["预测销量"].notna().all()


def test_the_page_words_name_buttons_that_exist():
    """指路的话里提到的按钮，页面上要真有。"""
    page = (Path(judge_module.__file__).parent / "web" / "app.js").read_text(encoding="utf-8")
    assert '"就用这个版本"' in page and "就用这个版本" in Path(judge_module.__file__).read_text(encoding="utf-8")


def test_a_yardstick_that_breaks_is_not_told_as_no_better_way(tmp_path, monkeypatch):
    """最简单的办法、现在的做法在验收时比不了：照实说，不能说成“最简单的办法就是最好的”“表里没有记录”。"""
    table = shop()
    table["原计划"] = [50.0 if day < "2024-03-20" else None for day in table["日期"].astype(str)]  # 后来不记了，验收那几天一个数也没有
    monkeypatch.setattr(judge_module, "pick", lambda scores: "evolved")
    breaks_late(monkeypatch, "rule")
    monkeypatch.setitem(ANSWERS, "current", "col:原计划")
    _, now, _ = quick(monkeypatch, tmp_path, A, B, table=table)
    got, said = now["result"], "".join(now["result"]["lines"])
    assert now["status"] == "完成" and set(got["versus"]) == {"control"}, (now["message"], got and got["versus"])
    assert got["level"] == "weak" and got["headline"] == "没能和最简单的办法比出高下" and "最好" not in got["headline"] and "差不多" not in got["short"]
    assert "在验收的记录上没跑成，所以说不出比它好多少" in said and "没有明显超过" not in said
    assert "“原计划”这一列" in said and "比不了" in said and "表里没有记录" not in said


@needs_sandbox
@pytest.mark.parametrize("led", [True, False])
def test_a_new_table_that_breaks_the_method_is_told_in_plain_words(led):
    """选定的办法在新表上跑不成，改用备用的：告诉用户的原因也不能是英文原文。"""
    own = Judge(shop(), number(), layers=3 if led else 2)
    bad = written(PROGRAM.replace("def fit(history):\n", "def fit(history):\n    np.zeros(3) + np.zeros(4)\n"))
    note = score(own, bad, tomorrow(), [own.simple()])[1][0]
    assert ("（程序报了错）" in note and not foreign(note)) if led else "broadcast" in note
    with pytest.raises(TableError) as told:
        score(own, bad, tomorrow())
    assert bool(foreign(str(told.value))) is not led


def test_a_failed_refit_delivers_the_accepted_version(tmp_path, monkeypatch):
    def refit(self, judge, info):
        raise RuntimeError("选中的办法用上全部记录以后，没能重新学成")
    monkeypatch.setattr(Evolution, "refit", refit)
    project, now, _ = quick(monkeypatch, tmp_path, A, B)
    assert now["status"] == "完成" and now["whole"] is False and now["champion"] == now["settled"]["ref"] and any("交付的是验收过的版本" in w for w in now["result"]["warnings"])
    pd.testing.assert_frame_equal(project.score(tomorrow())[0], Project(tmp_path, project.name).score(tomorrow())[0])


@pytest.mark.parametrize("chosen, titles", [("control", ["演化出来的那一版", "两边各出一半"]), ("evolved", ["两边各出一半"]), ("half", ["演化出来的那一版"])])
def test_given_up_starts_with_the_candidates_not_chosen(tmp_path, monkeypatch, chosen, titles):
    monkeypatch.setattr(judge_module, "pick", lambda scores: chosen)
    project, now, _ = quick(monkeypatch, tmp_path, A, B)
    gone = now["result"]["dropped"]
    assert now["settled"]["chosen"] == chosen and [d["title"] for d in gone[:len(titles)]] == titles
    assert all("没人看过的" in d["reason"] and "最终结果" not in d["reason"] for d in gone[:len(titles)]) and not any("Claude 自己做" in d["title"] or d["id"] == now["control"] for d in gone)
    assert len({d["id"] for d in gone if d["id"]}) == len([d for d in gone if d["id"]]), "候选不能又按练习成绩再列一遍"
    text = now["result"]["against"]["text"]
    assert ("交付的就是 Claude 自己做的那一版" in text) == (chosen == "control") == ("control" not in now["result"]["versus"])
    assert (project.graph.nodes[now["champion"]]["data"]["line"] == "control") == (chosen == "control")


@pytest.mark.parametrize("chosen, than", [("control", "演化出来的那一版"), ("half", "演化出来的那一版"), ("evolved", "最终结果")])
def test_routes_given_up_are_compared_with_what_beat_them(tmp_path, monkeypatch, chosen, than):
    """别的路线是练习时输给演化版才停的。交付的是别的候选时，不能说成和它比；和交付的办法一模一样的，不能算放弃。"""
    def during(e):
        for line, recipe in (("smooth", C), ("program", A)):  # 第二条和对照版的配方一样，就像从对照版接着改
            v = e._version(line, recipe, [], line, "试一试")
            e._run([v])
            e._decide(v, "停", "没有更好")
    monkeypatch.setattr(judge_module, "pick", lambda scores: chosen)
    project, now, _ = quick(monkeypatch, tmp_path, A, B, during=during)
    loss = {n["data"]["line"]: n["verdict"]["loss"] for n in of(project, "版本") if n["data"]["move"] != "加入最新数据" and "loss" in n["verdict"]}
    other = [d for d in now["result"]["dropped"] if d["id"] and "没人看过的" not in d["reason"]]
    assert [project.graph.nodes[d["id"]]["data"]["line"] for d in other] == ["rule", "smooth"] or [project.graph.nodes[d["id"]]["data"]["line"] for d in other] == ["smooth", "rule"]
    for d in other:
        more = loss[project.graph.nodes[d["id"]]["data"]["line"]] / loss["boost"] - 1
        assert d["reason"] == (f"它最好的版本也比{than}多错 {percent(more)}" + ("" if chosen == "evolved" else "（练习成绩）") if more > 0.002 else "成绩差不多，但单独用没有更好")


@needs_sandbox
def test_a_control_that_fails_the_check_is_not_a_route_given_up(tmp_path, monkeypatch):
    """对照版没过交付前的检查，不参加定稿。它不是一条路线，“放弃了什么”里一样不列，也不算进小改动的个数。"""
    project, now, _ = quick(monkeypatch, tmp_path, written(HEAVY), B)
    lone = [n["id"] for n in of(project, "版本") if n["data"]["line"] == "control"]
    assert len(lone) == 1 and now["control"] is None and "记录一多" in now["result"]["against"]["text"] and list(now["settled"]["scores"]) == ["evolved"]
    assert project.graph.verdict(lone[0])["status"] == "停" and np.isfinite(project.graph.verdict(lone[0])["loss"])
    assert not {d["id"] for d in (*now["result"]["dropped"], *dropped(project.graph, "第一次"))} & set(lone)


@pytest.mark.parametrize("chosen", ["control", "evolved"])
def test_the_lone_version_is_not_said_to_have_evolved(tmp_path, monkeypatch, chosen):
    """“和第一代最好的版本比，演化后又少错了”：交付的是对照版时，这句话不成立，不比也不写。"""
    def during(e):
        e.root = e._version("smooth", C, [], "第一代最好的", "试一试")
        e._run([e.root])
    monkeypatch.setattr(judge_module, "pick", lambda scores: chosen)
    _, now, _ = quick(monkeypatch, tmp_path, A, B, during=during)
    assert ("first" in now["result"]["versus"]) == (chosen == "evolved") and (chosen == "evolved" or not any("第一代" in x for x in now["result"]["lines"]))


def test_scarce_data_and_worn_out_rows_are_pointed_out(tmp_path, monkeypatch):
    table = shop(32)
    assert Judge(table, number(), layers=3).thin
    project, now, _ = quick(monkeypatch, tmp_path / "少", A, B, table=table)
    assert now["status"] == "完成" and "数据少，成绩的把握小一些。" in now["result"]["warnings"], now
    (final,) = of(project, "定稿")
    assert set(final["data"]["scores"].values()) == {None} and all("没有打分" in line for line in final["data"]["lines"]) and "数据少" in final["why"]
    project, now, _ = quick(monkeypatch, tmp_path / "看过", A, B)
    assert not any("看过" in w or "数据少" in w for w in now["result"]["warnings"])
    project, now = again(project)
    assert sum("之前已经看过约 1 次" in w for w in now["result"]["warnings"]) == 2 and any("复核" in w for w in now["result"]["warnings"])


@pytest.mark.parametrize("both", [True, False], ids=["各出一半跑得成", "没跑成"])
def test_scarce_data_does_not_say_who_is_better_without_comparing(tmp_path, monkeypatch, both):
    """没有复核，各出一半的也没跑成，就直接交付对照版：没和演化版比过，页面和写说明的提示词里都不能说“没有更好”。"""
    if both:  # 各出一半的练习成绩不如对照版，这是比过的
        real = Evolution._both

        def worse(self):
            got = real(self)
            got["half"].trial = {**got["half"].trial, "loss": self.control.loss * 1.1}
            return got
        monkeypatch.setattr(Evolution, "_both", worse)
    else:
        monkeypatch.setattr(Evolution, "_both", lambda self: {})
    model = Metered()
    _, now, _ = quick(monkeypatch, tmp_path, A, B, model=model, table=shop(32), during=lambda e: e.advisor._spend(3.0))
    text, sent = now["result"]["against"]["text"], model.prompts[-1]
    assert now["status"] == "完成" and now["settled"]["chosen"] == "control" and "验收结论" in sent and "这次多试的部分花了约 $3." in text
    for said in (text, sent):
        assert ("没有更好" in said) == both and ("交付的就是 Claude 自己做的那一版（数据少，没法先比出哪一版更好）。" in said) == (not both)


@needs_sandbox
@pytest.mark.parametrize("recipe, turned, title", [
    (KNOBBED_RECIPE, "，有 2 个开关换了更合适的值", "换了 2 个选择"), ({**KNOBBED_RECIPE, "params": {**KNOBBED_RECIPE["params"], "倍数": 1.0}}, "，有 1 个开关换了更合适的值", "把“"), (B, "", "演化出来的")], ids=["换两个", "换一个", "没有开关"])
def test_relearning_is_told_as_it_was(tmp_path, monkeypatch, recipe, turned, title):
    project, now, _ = quick(monkeypatch, tmp_path, None, recipe)
    assert project.graph.nodes[now["champion"]]["title"].startswith(title)
    assert now["whole"] and f"办法不变，用全部记录重新学了一遍{turned}。" in now["result"]["lines"][-1] and ("开关" in now["result"]["lines"][-1]) == bool(turned)


RAW = ["跑不起来：运行出错：ValueError: operands could not be broadcast together with shapes (3,) (4,)", evolve._tired("运行出错：KeyError: 'store_id'"), "跑不起来：运行出错：ValueError: 没有 store 这一列"]
NOTES = [("Claude 有一步没做成", "Claude 没有正常回复：API Error: Connection error."), ("“改错”这一次没有写成", "大模型写的办法没有通过检验：运行出错：TypeError: unsupported operand type(s)"), ("Claude 有一步没做成", "“分店分星期”这条路线没有交出能跑的版本：它自己收了工")]


@pytest.mark.parametrize("led", [True, False])
def test_errors_reach_the_page_in_plain_words(tmp_path, monkeypatch, led):
    def during(e):
        for n, reason in enumerate(RAW):
            e._decide(e._version("program", drafted(f"第{n}个"), [], f"第{n}个", "试一试"), "停", reason)
        for title, text in NOTES:
            e.sink("note", {"title": title, "text": text})
        e.advisor.heard(f"交了一版“甲”：{RAW[0]}")
        assert [v.reason for v in e.versions.values() if v.title.startswith("第")] == RAW, "大模型看的那份仍是原文"
    project, now, _ = quick(monkeypatch, tmp_path, A, B, model=Lead(), during=during, options=replace(LED, led=led))
    reasons = [project.graph.verdict(n["id"])["reason"] for n in of(project, "版本") if re.fullmatch("第.个", n["title"])]
    noted, said = now["result"]["warnings"][:3], next(x["text"] for x in now["log"] if "交了一版“甲”" in x["text"])
    if not led:
        assert reasons == RAW and said == f"交了一版“甲”：{RAW[0]}" and noted == [f"{title}：{text.rstrip('。')}。其余路线照常进行。" for title, text in NOTES]
        return
    assert reasons == ["跑不起来：程序报了错", evolve._tired("找不到要用的列或取值"), "跑不起来：没有 store 这一列"] and said == "交了一版“甲”：跑不起来：程序报了错"
    assert noted == ["Claude 有一步没做成：测试代写 中途没有回应。其余路线照常进行。", "“改错”这一次没有写成：大模型写的办法没有通过检验：数据类型不对。其余路线照常进行。", f"{NOTES[2][0]}：{NOTES[2][1]}。其余路线照常进行。"]


@pytest.mark.parametrize("said, plain", [
    ("KeyError: 'store_id'", "找不到要用的列或取值"), ("KeyError", "找不到要用的列或取值"), ("KeyError: 'credit_limit'", "找不到要用的列或取值"), ("KeyError: '额度'", "找不到要用的列或取值"),
    ("ValueError: operands could not be broadcast together with shapes (3,) (4,)", "程序报了错"), ("numpy.linalg.LinAlgError: Singular matrix", "方程解不出来"), ("运行出错：TypeError: unsupported operand type(s)", "数据类型不对"), ("这份查询运行出错：KeyError: 'store_id'", "找不到要用的列或取值"),
    ("'store_id'", "这一步出了错"), ("'credit_limit'", "这一步出了错"), ("dictionary changed size during iteration", "这一步出了错"),
    ("Claude 没有正常回复：API Error: Connection error.", "测试代写 中途没有回应"), ("Claude 没有正常回复：You've hit your 5-hour limit", "你的 Claude 套餐这一段的额度用完了"), ("Claude 没有正常回复：Error: Please run /login", "Claude 没有正常回复，可能是还没有登录"),
    ("等了 15 分钟，Claude 还没有回复", "等了 15 分钟，Claude 还没有回复"), ("这一次的钱用完了", "这一次的钱用完了"), ("没有通过检验：运行出错：KeyError: 'store_id'", "没有通过检验：找不到要用的列或取值")])
def test_a_bug_is_not_blamed_on_claude(said, plain):
    """代码的毛病照代码的毛病说；认不出又不是大模型没回应的，只说这一步出了错。"""
    assert excuse(Lead(), said) == plain


def test_whatever_made_the_model_unreachable_is_still_told_as_that():
    """别的大模型接口报的错没有固定的开头。真叫不应了，就照叫不应说。"""
    model = Lead()
    model.down = "socket hang up"
    assert excuse(model, "socket hang up") == "测试代写 中途没有回应"


def fails(exc):
    def broken(*_, **__):
        raise exc
    return broken


@pytest.mark.parametrize("led", [True, False])
def test_the_kind_of_a_bug_is_kept_for_the_page(tmp_path, monkeypatch, led):
    """KeyError 的原文只有一个列名，不带上是哪一类错就认不出来。旧做法的提醒一个字不变。"""
    from lib.graph_loop.breed import Breeder

    def during(e):
        e._wait(fails(KeyError("credit_limit")))
        e._wait(fails(RuntimeError("Claude 没有正常回复：API Error: Connection error.")))
        e.advisor.child = fails(KeyError("credit_limit"))
        e.advisor.dig, e.advisor.query, e.scout = fails(ZeroDivisionError()), "", e.champion.trial
        breeder = Breeder(e, 1, 1)
        assert breeder._write(("新血", ())) is None
        breeder.survey([("换结构", (e.champion,))])
    _, now, _ = quick(monkeypatch, tmp_path, A, B, model=Lead(), during=during, options=replace(LED, led=led))
    noted = [w.removesuffix("。其余路线照常进行。") for w in now["result"]["warnings"][:4]]
    if led:
        assert noted == ["测试代写 有一步没做成：找不到要用的列或取值", "测试代写 有一步没做成：测试代写 中途没有回应", "“新血”这一次没有写成：找不到要用的列或取值", "这一次没有查成误差：除以了零"]
    else:
        assert noted == ["测试代写 有一步没做成：'credit_limit'", "测试代写 有一步没做成：Claude 没有正常回复：API Error: Connection error.", "“新血”这一次没有写成：'credit_limit'", "这一次没有查成误差：ZeroDivisionError"]


def spends(e):
    e.advisor._spend(20.0)


def test_when_the_money_is_gone_the_page_says_so(tmp_path, monkeypatch):
    model = Lead()
    project, now, _ = quick(monkeypatch, tmp_path, A, B, model=model, during=spends)
    assert now["status"] == "完成" and sum("这一次的钱用完了，剩下几步没有请它做" in w and "这一次的上限是 $20，可能略超一点" in w for w in now["result"]["warnings"]) == 1
    assert not any("中途没有回应" in w for w in now["result"]["warnings"]) and now["result"]["told"] == {} and now["result"]["lines"] and not any("验收结论" in p for p in model.prompts)
    # 再点一次“开始”，钱从头算
    monkeypatch.undo()
    _, now, _ = quick(monkeypatch, tmp_path / "又一次", A, B, model=model)
    assert now["cost"]["all"] == 0 and now["cost"]["known"] is False and now["result"]["told"]["why"] and not any("钱用完" in w for w in now["result"]["warnings"])


def test_no_answer_is_told_in_plain_words(tmp_path, monkeypatch):
    def drop(model, prompt):
        if "验收结论" in prompt:
            raise RuntimeError("Claude 没有正常回复：You've hit your 5-hour limit")
    _, now, _ = quick(monkeypatch, tmp_path, A, B, model=Hooked(drop))
    assert now["result"]["warnings"][0].startswith("你的 Claude 套餐这一段的额度用完了。剩下几步没有请它做") and not foreign(now["result"]["warnings"][0]) and now["result"]["told"] == {}


@pytest.mark.parametrize("led", [True, False])
def test_the_stop_button_is_not_reported_as_a_failure(tmp_path, monkeypatch, led):
    """按停会打断正在等的那几句，连着两次就记成“叫不应”。那是用户自己按的，不用再提醒；说明照样请它写。"""
    def cut(model, prompt):
        if model.stop():
            raise RuntimeError("你选择了不再等 Claude")

    def during(e):
        project[0].halt.add("第一次")
        for _ in range(2):
            e._wait(e.advisor.look, 2)
        assert e.advisor.down
        e.sink("note", {"title": "“改错”这一次没有写成", "text": "你选择了不再等 Claude"})
    project, create = [], Project.create.__func__
    monkeypatch.setattr(Project, "create", classmethod(lambda cls, *a, **k: project.append(create(cls, *a, **k)) or project[0]))
    _, now, _ = quick(monkeypatch, tmp_path, A, B, model=Hooked(cut), during=during, options=replace(LED, led=led))
    assert now["status"] == "完成" and any("不再等" in w for w in now["result"]["warnings"]) == (not led)
    if led:
        assert not any("没有回应" in w for w in now["result"]["warnings"]) and now["result"]["told"]["why"] and now["whole"] is False


@pytest.mark.parametrize("action", ["continue", "use"])
def test_going_on_starts_from_what_was_accepted(tmp_path, monkeypatch, action):
    """重学过的版本看过全部记录，编号也变了。从它“继续”或“使用”，都退回验收前的那一版。"""
    split = {"model": "switch", "by": "力度", "members": [make("linear", ["raw"]), make("smooth", ["raw", "cal"])], "pick": {"2": 1}, "other": 0}
    monkeypatch.setattr(judge_module, "pick", lambda scores: "evolved")
    project, now, handed = quick(monkeypatch, tmp_path, A, split, table=by_force())
    assert now["whole"] and now["champion"] != now["settled"]["ref"]
    project.back(now["champion"], action, options=LED, wait=True)
    new = project.state["branches"][project.state["active"]]
    assert new["status"] == "完成" and {s["ref"] for s in handed[1]} == {now["settled"]["ref"]} and new["led"] is True
    assert [s["recipe"] for s in handed[1]] == ([split] if action == "use" else leaves(split))
    # 对照版自己也一样：接着做时它是一条普通路线，原来那一版另外请回来作对照
    project.back(now["control"], action, options=LED, wait=True)
    assert [s["line"] for s in handed[2]] == ["program"] and handed[2][0]["ref"] == now["control"]


@pytest.mark.parametrize("led, control, why", [(False, A, "原来那一次没有请 Claude 单独做一份"), (True, None, "原来那一次没有留下能用的对照版")], ids=["旧做法", "没交成"])
@pytest.mark.parametrize("action", ["continue", "plans"])
def test_an_old_try_without_a_control_is_not_made_up(tmp_path, monkeypatch, led, control, why, action):
    project, now, handed = quick(monkeypatch, tmp_path, control, B, options=replace(LED, led=led))
    assert now["led"] is led and ("against" in now["result"]) is led and ("settled" in now) is led and ("cost" in now) is led and ("control" in now) is led
    project.back(now["champion"], action, keys=["boost"], options=LED, wait=True)
    new = project.state["branches"][project.state["active"]]
    assert new["status"] == "完成" and why in new["result"]["against"]["text"] and new["control"] is None


def test_an_old_try_is_used_with_the_judge_it_was_made_with(tmp_path, monkeypatch):
    """直接使用旧做法的版本，裁判还照旧切两层：配方里的编号是照它编的。"""
    project, now, _ = quick(monkeypatch, tmp_path, None, B, options=replace(LED, led=False))
    project.back(now["champion"], "use", options=LED, wait=True)
    new = project.state["branches"][project.state["active"]]
    assert new["status"] == "完成" and new["led"] is False


@pytest.mark.parametrize("led", [True, False])
def test_the_explanation_is_paid_for_when_a_version_is_used_directly(tmp_path, monkeypatch, led):
    """直接使用时只写一次说明，那一次花的也要记下。"""
    model = Metered()
    project, now, _ = quick(monkeypatch, tmp_path, A, B, model=model, options=replace(LED, led=led))
    asked = len(model.prompts)
    project.back(now["champion"], "use", options=LED, wait=True)
    new = project.state["branches"][project.state["active"]]
    assert new["status"] == "完成" and len(model.prompts) == asked + 1 and "against" not in new["result"]
    assert new.get("cost") == ({"all": pytest.approx(0.1), "control": 0.0, "known": True} if led else None)
    assert Project(tmp_path, project.name).state["branches"][project.state["active"]].get("cost") == new.get("cost")


def ways(project, branch):
    return [project.graph.nodes[n["id"]] for n in of(project, "测试办法", branch)]


@pytest.mark.parametrize("before, after", [(False, True), (True, False)], ids=["旧做法改用新做法", "新做法改用旧做法"])
@pytest.mark.parametrize("action", ["continue", "plans"])
def test_the_way_of_testing_is_rewritten_when_the_split_changes(tmp_path, monkeypatch, before, after, action):
    """换了做法接着改，记录的切法就变了：“测试办法”重写一站，后面的都接到新的那一站，原来那一站不动。"""
    project, now, _ = quick(monkeypatch, tmp_path, A, B, options=replace(LED, led=before))
    (old,), problem = ways(project, "第一次"), Problem.load(now["problem"])
    project.back(now["champion"], action, keys=["boost"], options=replace(LED, led=after), wait=True)
    name = project.state["active"]
    new, (way,) = project.state["branches"][name], ways(project, name)
    own = project.judge(problem, layers=3 if after else 2)
    assert new["status"] == "完成" and new["led"] is after and old == ways(project, "第一次")[0] and new["refs"]["X"] == way["id"] and now["refs"]["X"] == old["id"]
    assert way["why"] == project._method(problem, own) != old["why"] and ("一部分定稿时打开一次" in way["why"]) is after and str(own.hidden if after else int(own.final_mask.sum())) in way["why"]
    assert way["data"]["checks"] and all(c["ok"] for c in way["data"]["checks"]) and way["uses"] == {k: now["refs"][k] for k in "PDE"}
    later = [n for n in project.graph.nodes.values() if n["branch"] == name and "X" in n["uses"]]
    assert {n["step"] for n in later} >= {"版本", "决定", "验收"} and {n["uses"]["X"] for n in later} == {way["id"]}
    if action == "plans":  # 接着旧版本改的，连线看下一条
        assert [project.graph.nodes[e["to"]]["step"] for e in project.graph.view()["edges"] if e["from"] == way["id"]] == ["候选方案"]
    # 再接着改，切法没有变，就不再重写
    project.back(new["champion"], action, keys=["boost"], options=replace(LED, led=after), wait=True)
    third = project.state["branches"][project.state["active"]]
    assert third["status"] == "完成" and ways(project, project.state["active"]) == [] and third["refs"]["X"] == way["id"]


@pytest.mark.parametrize("before", [False, True], ids=["从旧做法", "从新做法"])
def test_the_new_way_of_testing_leads_to_the_version_picked(tmp_path, monkeypatch, before):
    """真的接着改：选的那一版连着它原来的那一站，也连着重写过的“测试办法”。同一种做法接着改，连线和以前一样。"""
    run, short = Evolution.run, replace(LED, rounds=0, generations=1, merge=False)
    monkeypatch.setattr(judge_module, "pick", lambda scores: "evolved")
    project, now, _ = quick(monkeypatch, tmp_path, A, B, options=replace(LED, led=before))
    monkeypatch.setattr(Evolution, "run", run)
    seen = []
    for led in (before, not before):
        project.back(now["champion"], "continue", options=replace(short, led=led), wait=True)
        name = project.state["active"]
        assert project.state["branches"][name]["status"] == "完成"
        first = [n for n in of(project, "版本", name) if n["data"]["move"] == "继续"]  # 选的那一版要是几版合成的，就拆成几条路线接着改，每条都要连对
        (links,) = {tuple(project.graph.nodes[e["from"]]["step"] for e in project.graph.view()["edges"] if e["to"] == n["id"]) for n in first}
        seen.append(list(links))
        later = [n for n in of(project, "版本", name) if n not in first]
        assert not any(e["from"] in {w["id"] for w in ways(project, name)} for e in project.graph.view()["edges"] if e["to"] in {n["id"] for n in later} and project.graph.nodes[e["to"]]["parents"])
    assert seen == [["版本"], ["版本", "测试办法"]]


def test_scarce_data_keeps_the_way_of_testing_as_it_was(tmp_path, monkeypatch):
    """数据少，新做法也只切得出两层：原来那一站说的就是真的，不用重写。"""
    project, now, _ = quick(monkeypatch, tmp_path, None, B, table=shop(32), options=replace(LED, led=False))
    project.back(now["champion"], "continue", options=LED, wait=True)
    new = project.state["branches"][project.state["active"]]
    assert new["status"] == "完成" and new["led"] is True and ways(project, project.state["active"]) == [] and new["refs"]["X"] == now["refs"]["X"]


def test_an_old_project_told_in_other_words_is_left_alone(tmp_path, monkeypatch):
    """做法没有换，只是以前那一站的话写得不一样（旧版本的程序建的项目）：接着改时照旧沿用，不多出一站。"""
    said = Project._method
    monkeypatch.setattr(Project, "_method", lambda self, p, judge: "以前的说法。")
    project, now, _ = quick(monkeypatch, tmp_path, None, B, options=replace(LED, led=False))
    monkeypatch.setattr(Project, "_method", said)
    project.back(now["champion"], "continue", options=replace(LED, led=False), wait=True)
    new = project.state["branches"][project.state["active"]]
    assert new["status"] == "完成" and ways(project, project.state["active"]) == [] and new["refs"]["X"] == now["refs"]["X"]


# ---- 页面 ----
JSC = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
needs_jsc = pytest.mark.skipif(not Path(JSC).exists(), reason="没有 jsc")
WEB = Path(__file__).parents[2] / "lib" / "graph_loop" / "web"


class Served:
    """包着一个真服务；开工换成只记下 options、摆一个最简单的分支。"""

    def __init__(self, home, monkeypatch):
        from lib.graph_loop import server as web

        self.seen = []

        def start(project, answers=None, *, options=None, wait=False):
            self.seen.append(options)
            project.state["branches"]["第一次"] = {"status": "完成", "stage": "完成", "problem": project.state["draft"], "led": bool(options.led)}
            project.state["active"] = "第一次"
            project._save()

        monkeypatch.setattr(web.ClaudeCommand, "ready", staticmethod(lambda: True))
        monkeypatch.setattr(web.Project, "start", start)
        self.server = web.serve(home, port=18870)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.name = self.send("/api/new", b"", **{"X-Sample": "members"})["id"]

    def send(self, path, data=None, **more):
        headers = {"X-Research-Loop": "1", **more} if data is not None else {}
        return json.loads(urllib.request.urlopen(urllib.request.Request(self.base + path, data=data, headers=headers)).read())

    def start(self, **choice):
        self.send(f"/api/project/{self.name}/start", json.dumps({"answers": {}, **choice}).encode())
        return {"options": self.seen[-1]}

    def asks(self, **choice):
        return self.send(f"/api/project/{self.name}/asks", json.dumps(choice).encode() if choice else None)

    def view(self):
        return self.send(f"/api/project/{self.name}")


@pytest.fixture
def server(tmp_path, monkeypatch):
    served = Served(tmp_path, monkeypatch)
    yield served
    served.server.shutdown()
    served.server.server_close()


def test_led_choice_is_remembered_and_off_by_default(server):
    assert server.start(claude=True)["options"].led is False
    got = server.start(claude=True, led=True)["options"]
    assert got.led is True and got.seconds == 3600 and server.view()["branches"]
    assert server.start(claude=False, led=True)["options"].led is False   # 没有 Claude 就没有这种做法


def test_led_choice_holds_for_later_runs(server):
    assert server.asks()["led"] is False
    server.start(claude=True, led=True)
    assert server.start()["options"].led is True and server.asks()["led"] is True
    got = server.start(claude=True, led=False)["options"]
    assert got.led is False and got.seconds == 1800 and server.asks()["led"] is False


def test_the_view_tells_the_page_how_each_branch_was_run(server):
    server.start(claude=True, led=True)
    branch = server.view()["branches"]["第一次"]
    assert branch["led"] is True and "cost" in branch and "control" in branch


def test_page_scripts_parse():
    if not Path(JSC).exists():
        pytest.skip("没有 jsc")
    for name in ("app.js", "map.js"):
        assert subprocess.run([JSC, "-e", f"new Function(read({str(WEB / name)!r}))"], capture_output=True).returncode == 0


def on_the_map(graph, ask):
    """把图交给 map.js，在 jsc 里算。画图只需要能记下属性的假 DOM。"""
    fake = ("const node = (tag) => ({tag, attrs: {}, kids: [], textContent: '', setAttribute(k, v) { this.attrs[k] = String(v); }, append(...x) { this.kids.push(...x); }, addEventListener() {}});"
            "const document = {createElementNS: (ns, tag) => node(tag)};"
            "const all = (n) => [n, ...n.kids.flatMap(all)];")
    code = f"{fake}{(WEB / 'map.js').read_text(encoding='utf-8')};const graph = {json.dumps(graph, ensure_ascii=False)};print(JSON.stringify({ask}))"
    done = subprocess.run([JSC, "-e", code], capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stdout + done.stderr
    return json.loads(done.stdout)


def led_graph():
    """一条对照线、一条路线：研究阶段各交两版，育种一代，定稿，验收。"""
    def station(ref, step, branch="第一次", **data):
        return {"id": ref, "step": step, "title": ref, "branch": branch, "data": data, **({"verdict": {"status": "留"}, "found": []} if step == "版本" else {})}
    def version(ref, line, gen, move):
        return station(ref, "版本", line=line, gen=gen, move=move)
    nodes = [station("P", "描述问题"), station("X", "测试办法"), station("K", "候选方案"),
             version("路一", "program", 1, "第一代"), version("路二", "program", 2, "研究"), version("改", "program", 3, "改错"),
             version("对一", "control", 1, "自己做"), version("对二", "control", 2, "自己做"),
             station("定", "定稿", gen=4, refs=["对二", "改"], lines=["对照", "演化（选中）"]), station("验", "验收", gen=5), station("末", "可用的结果")]
    links = [("P", "X"), ("X", "K"), ("K", "路一"), ("路一", "路二"), ("路二", "改"), ("X", "对一"), ("对一", "对二"), ("对二", "定"), ("改", "定"), ("定", "验"), ("验", "末")]
    return {"nodes": nodes, "edges": [{"from": a, "to": b} for a, b in links], "branches": ["第一次"]}


@needs_jsc
def test_the_map_names_research_versions_and_gives_settling_its_own_column():
    got = on_the_map(led_graph(), "[columns(graph), Object.fromEntries(layout(graph).at), layout(graph).genX]")
    names, at, x = got
    assert names == ["", "第 1 代", "第 2 版", "第 2 代", "定稿", "验收"]
    assert [at[n]["x"] for n in ("改", "定", "验")] == x[3:6] and x[3] < x[4] < x[5]
    assert at["对一"]["y"] < at["路一"]["y"], "对照线排在最上面"


@needs_jsc
def test_the_map_draws_the_lone_line_dashed_and_named_and_follows_the_route_through_settling():
    drawn = on_the_map(led_graph(), "all(drawMap(graph, {chosen: '改', selected: null, seen: new Set(), onPick() {}})).map((n) => [n.tag, n.attrs, n.textContent])")
    paths = [a for tag, a, _ in drawn if tag == "path"]
    lone = [a for a in paths if a.get("stroke-dasharray") == "6 5"]
    assert len(lone) == 3 and {a["stroke"] for a in lone} == {"#5b6472"}, "测试办法→对一→对二→定稿"
    texts = [t for tag, _, t in drawn if tag == "text"]
    assert "Claude 自己做" in texts and "定稿" in texts
    assert sum(a.get("stroke-width") == "6" for a in paths) == 8, "选中的路线经过定稿一直到终点"


@needs_jsc
def test_lines_into_settling_stay_on_their_own_level_until_the_last_moment():
    """定稿放在选中那一版的高度；别的候选贴着自己那条线走，到跟前才拐过去，不斜着穿过一大片字。"""
    at, drawn = on_the_map(led_graph(), "[Object.fromEntries(layout(graph).at), all(drawMap(graph, {chosen: null, selected: null, seen: new Set(), onPick() {}})).filter((n) => n.tag === 'path').map((n) => n.attrs.d)]")
    assert at["定"]["y"] == at["改"]["y"] != at["对二"]["y"]
    lone = next(d for d in drawn if d.startswith(f"M{at['对二']['x']:g} {at['对二']['y']:g}H"))
    leave, arrive = re.search(r"H([\d.]+)L([\d.]+) ", lone).groups()
    assert float(arrive) - float(leave) <= 40


@needs_jsc
def test_the_half_and_half_version_is_joined_without_slanting_through_names():
    """“各出一半”和演化版同一列：从左边绕过去；从对照线来的那一条到跟前才拐。"""
    graph = led_graph()
    graph["nodes"].insert(8, {"id": "半", "step": "版本", "title": "各出一半", "branch": "第一次", "data": {"line": "合并", "gen": 3, "move": "各出一半"}, "verdict": {"status": "让位"}, "found": []})
    graph["edges"] += [{"from": "对二", "to": "半"}, {"from": "改", "to": "半"}]
    at, drawn = on_the_map(graph, "[Object.fromEntries(layout(graph).at), all(drawMap(graph, {chosen: null, selected: null, seen: new Set(), onPick() {}})).filter((n) => n.tag === 'path').map((n) => n.attrs.d)]")
    assert at["半"]["x"] == at["改"]["x"]
    bow = next(d for d in drawn if d.startswith(f"M{at['改']['x']:g} {at['改']['y']:g}C"))
    assert float(bow.partition("C")[2].split()[0]) == at["改"]["x"] - 40
    lone = next(d for d in drawn if d.startswith(f"M{at['对二']['x']:g} {at['对二']['y']:g}H") and d.endswith(f"H{at['半']['x']:g}"))
    leave, arrive = re.search(r"H([\d.]+)L([\d.]+) ", lone).groups()
    assert float(arrive) - float(leave) <= 40


@needs_jsc
def test_the_map_is_as_before_without_the_new_way():
    graph = led_graph()
    graph["nodes"] = [n for n in graph["nodes"] if n["data"].get("line") != "control" and n["step"] != "定稿"]
    for n in graph["nodes"]:
        if n["data"].get("move") == "研究":
            n["data"]["move"] = "改错"
    graph["edges"] = [{"from": "改", "to": "验"}] + [e for e in graph["edges"] if not {e["from"], e["to"]} & {"对一", "对二", "定"}]
    next(n for n in graph["nodes"] if n["id"] == "验")["data"]["gen"] = 4
    names, x = on_the_map(graph, "[columns(graph), layout(graph).genX]")
    assert names == ["", "第 1 代", "第 2 代", "第 3 代", "验收"] and [b - a for a, b in zip(x[1:], x[2:])] == [148] * 4


def test_the_page_says_what_the_new_way_costs_and_sends():
    text = (WEB / "app.js").read_text(encoding="utf-8")
    for words in ("由 Claude 主持研究（试用）", "可能略超一点", "都还没有实测。不勾就按原来的步骤做，大约 $5。", "这些对话会存在这台电脑上，由 Claude Code 保管。",
                  "研究员会自己查数据，查到的结果（每次最多 1 万字）会发给 Claude；我们要求它只查汇总数字，但程序不会逐字核对。", "改用 Claude 自己做的那一版", "还没定稿", "研究笔记"):
        assert words in text, words
    guide = (Path(__file__).parents[2] / "docs" / "graph-loop-user-guide-cn.md").read_text(encoding="utf-8")
    section = guide.partition("## 由 Claude 主持研究")[2].partition("\n## ")[0]
    assert all(w in section for w in ("1 万字", "不会逐字核对", "$20，可能略超一点", "办法不再改", "看过几次", "只打一次分", "对照", "约八成把握", "这一次它自己做的那一版", "没拿来研究、也没打过分的记录")) and "谁都没看过" not in section and "每次最多带回 6000 字" in guide


# 页面里的判断：在 jsc 里装一个只会记东西的假页面，实际调用页面的函数
PAGE = """
const node = (tag) => ({tag, attrs: {}, kids: [], on: {}, className: "", textContent: "", id: "", type: "", hidden: false, checked: false, disabled: false,
  setAttribute(k, v) { this.attrs[k] = String(v); }, append(...x) { this.kids.push(...x); }, replaceChildren(...x) { this.kids = x; }, addEventListener(k, f) { this.on[k] = f; }, querySelector() { return null; }, contains() { return false; }});
const document = {createElement: node, createElementNS: (ns, tag) => node(tag), getElementById: () => node("div")};
const window = {addEventListener() {}, scrollTo() {}}, addEventListener = () => {}, location = {hash: ""};
let reply = null;
const fetch = () => (reply ? Promise.resolve({ok: true, json: () => Promise.resolve(reply)}) : new Promise(() => {}));
const setTimeout = () => 0, clearTimeout = () => {};
const words = (n) => (typeof n === "string" ? n : !n ? "" : n.textContent || (n.kids || []).map(words).join(""));
const every = (n) => (typeof n === "string" || !n ? [] : [n, ...n.kids.flatMap(every)]);
const buttons = (n) => every(n).filter((x) => x.tag === "button").map(words);
"""


def on_the_page(ask):
    scripts = "".join((WEB / name).read_text(encoding="utf-8").replace('"use strict";', "") for name in ("map.js", "app.js"))
    done = subprocess.run([JSC, "-e", f"{PAGE}{scripts};{ask}"], capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stdout + done.stderr
    return json.loads(done.stdout)


def js(value):
    return json.dumps(value, ensure_ascii=False)


def running_data(settled=False, status="进行中"):
    verdict = {"status": "留", "reason": "比现成算法里最好的误差少 12%", "text": "平均差 6.1", "gain": 0.2}
    lone = {"id": "c", "step": "版本", "title": "独自二版", "why": "它的理由", "branch": "甲", "data": {"line": "control", "gen": 2, "move": "自己做", "name": "v2", "how": "专门写的"},
            "verdict": verdict, "found": [{"text": "周四总是估高 3.5"}], "notes": {"查实的规律": "误差 6.1"}}
    route = {**lone, "id": "r", "title": "路线二版", "data": {**lone["data"], "line": "program", "move": "研究"}}
    nodes = [lone, route, *([{"id": "s", "step": "定稿", "title": "定", "branch": "甲", "data": {"gen": 3}}] if settled else [])]
    return {"active": "甲", "branches": {"甲": {"status": status, "led": True}}, "graph": {"nodes": nodes, "edges": []}}


def lone_on_page(data):
    """打开页面时拿到这份数据，对照版在图上、右侧记录、点开的面板里各写了什么。"""
    return on_the_page(f"""reply = {js(data)}; location.hash = "#/x";
        render = (id, got, now) => {{
          const map = every(drawMap(got.graph, {{chosen: null, selected: null, seen: new Set(), onPick() {{}}}}));
          picked = null; const news = now.status === "进行中" ? words({{kids: side(id, got, now)}}) : "";
          picked = "c"; const panel = words({{kids: side(id, got, now)}});
          picked = "r"; const other = words({{kids: side(id, got, now)}});
          print(JSON.stringify([map.filter((n) => n.tag === "title" || n.tag === "text").map(words), news, panel, other]));
        }};
        watch("x");""")


@needs_jsc
@pytest.mark.parametrize("status", ["进行中", "中断", "出错"])
def test_the_lone_version_shows_no_scores_until_settled(status):
    marks, news, panel, other = lone_on_page(running_data(status=status))
    later = "做完以后才和别的版本比" if status == "进行中" else "没做到定稿，不和别的版本比"
    assert f"独自二版。{later}" in marks and not any("12%" in m for m in marks if "独自" in m)
    assert sum(m.startswith("错误少") for m in marks) == 1, "只有路线那一版下面写数"
    assert panel.count(later) == 3 and not any(x in panel for x in ("12%", "6.1", "3.5", "研究笔记"))
    if status == "进行中":
        assert news.count(later) == 1 and news.count("12%") == 1, "右侧记录里只有路线那一版带数"
    assert "平均差 6.1" in other and "3.5" in other, "别的路线照常"


@needs_jsc
@pytest.mark.parametrize("data", [running_data(settled=True), running_data(status="完成")])
def test_the_lone_version_shows_its_scores_after_settling(data):
    marks, _, panel, _ = lone_on_page(data)
    assert all(x in panel for x in ("12%", "平均差 6.1", "3.5", "研究笔记")) and "做完以后" not in panel + "".join(marks)
    assert sum(m.startswith("错误少") for m in marks) == 2


@needs_jsc
def test_so_far_writes_money_only_when_known_and_unsettled_only_before_settling():
    def ask(settled=False, **now):
        return on_the_page(f"print(JSON.stringify(words(soFar({js(running_data(settled))}, {js({'early': {'gain': 0.25}, 'cost': {'all': 1.4, 'known': True}, 'mode': 'all', **now})}))))")
    assert "少错 25%（还没定稿）" in ask() and "约花 $1.4" in ask()
    assert "约花" not in ask(cost={"all": 1.4, "known": False}) and "还没定稿" in ask(cost={"all": 1.4, "known": False})
    for got in (ask(mode="use"), ask(settled=True)):
        assert "还没定稿" not in got and "约花 $1.4" in got


@needs_jsc
@pytest.mark.parametrize("switch, control, status, offered", [(True, "v9", "完成", True), (False, "v9", "完成", False), (True, None, "完成", False), (True, "v9", "进行中", False)])
def test_switching_to_the_lone_version_needs_all_three(switch, control, status, offered):
    r = {"headline": "结果", "against": {"text": "第二句", "switch": switch}, "lines": [], "warnings": []}
    got = on_the_page(f"print(JSON.stringify(buttons(result('x', {js(r)}, null, node('div'), {js({'control': control, 'status': status})}))))")
    assert ("改用 Claude 自己做的那一版" in got) is offered


@needs_jsc
def test_the_explanation_above_follows_the_new_way_box():
    """勾和取消都在真的确认页上做：上面那段跟着换，换回来一字不差。"""
    data = {"claude": {"ready": True, "chosen": True}, "led": False, "cap": 20.0, "talk": [], "asks": [], "preview": {"columns": [], "rows": []}, "about": {"keys": []}, "file": "a.csv", "rows": 1, "sentence": "话", "card": {}, "risk": [], "read": False}
    got = on_the_page(f"""
        const find = (n, id) => every(n).find((x) => x.id === id);
        const make = document.createElement;
        document.createElement = (tag) => Object.assign(make(tag), {{querySelector(q) {{ return find(this, q.slice(1)) || null; }}}});
        let drawnPage; page.replaceChildren = (...kids) => {{ drawnPage = {{kids}}; }};
        confirmPage("x", {js(data)}).then(() => {{
          const why = () => find(drawnPage, "q-claude-why").textContent || words(find(drawnPage, "q-claude-why"));
          const lead = find(drawnPage, "q-led"), out = [why(), words(find(drawnPage, "q-led-why"))];
          for (const on of [true, false]) {{ lead.checked = on; lead.on.change(); out.push(why()); }}
          lead.checked = true; lead.on.change(); find(drawnPage, "q-claude").checked = false; find(drawnPage, "q-claude").on.change(); out.push(why());
          print(JSON.stringify(out));
        }}).catch((e) => print(String(e.stack || e) + e));""")
    plain_text, led_text, ticked, unticked, without_claude = got
    old = "每一步由 Claude 判断，打分由程序来做，它改不了成绩。通常要等半小时左右，用量算在你自己的 Claude 账号上。不勾就只用现成的算法，几分钟，误差通常大一些。等的时候可以关掉网页，但别关启动窗口；随时也能按停，用当时最好的办法。只发送你写的那句话、列名、类别名称（例如店名）和汇总数字，不发送原始记录；发送过的全文存在项目文件夹里，可以查。写出来的办法和其他办法一起比，不好就不用。"
    assert plain_text == unticked == without_claude == old
    assert ticked == old.replace("通常要等半小时左右", "要等多久还没有实测，比原来的做法长").replace(
        "只发送你写的那句话、列名、类别名称（例如店名）和汇总数字，不发送原始记录", "只主动发送你写的那句话、列名、类别名称（例如店名）和汇总数字；研究员自己查到的结果也会发，见下面")
    assert "这一次的上限是 $20，可能略超一点" in led_text


@needs_jsc
def test_updating_says_what_really_happens():
    def ask(**now):
        return on_the_page(f"print(JSON.stringify(words(updating('x', {js(now)}))))")
    assert "正在用全部记录把同一个办法重新学一遍。" in ask(led=True, stage="加入最新数据") and "更准才会换" not in ask(led=True, stage="加入最新数据")
    assert "正在把最新的记录也学进去，更准才会换。" in ask(led=False, stage="加入最新数据")
    assert "Claude 正在写说明。" in ask(led=True, stage="正在等 Claude 写说明")


@needs_sandbox
@pytest.mark.parametrize("alone", [True, False])
def test_the_work_log_keeps_the_lone_scores_to_itself(alone):
    model, heard = Script(turn("写一版", program=PROGRAM), "交卷：够准了"), []
    model.heard = heard.append
    r = Researcher(model, judge, info, alone=alone, score=fixed_score, **({} if alone else {"plan": {"name": "甲", "idea": "乙", "plan": "丙"}}))
    assert r.run() is not None
    (line,) = [x for x in heard if x.startswith("交了一版")]
    assert ("成绩 6.1" in line) is not alone and "成绩 6.1" in model.prompts[1], "发给研究员自己的话不变"


def test_the_page_is_told_the_money_cap(server):
    assert server.asks()["cap"] == 20


# ---- 答题进程里没有以后的东西 ----
# 原来的传法：全部有结果的行一次交给答题进程，它自己按批切。留在这里，用来证明换了传法以后，老实的办法算出来的一个字节都没变
AT_ONCE = {"program": '''
import json, pickle, sys, warnings
warnings.simplefilter("ignore")
import numpy as np, pandas as pd
box = sys.argv[1]
with open(box + "/in.pkl", "rb") as f: job = pickle.load(f)["job"]
space = {}
exec(compile(job["source"], "program", "exec"), space)
history, rows, out = job["history"], job["rows"], []
knobs = {**{k: v[0] for k, v in space.get("KNOBS", {}).items()}, **job["knobs"]}
fit = space["fit"]
model = fit(job["train"].copy(), knobs) if fit.__code__.co_argcount > 1 else fit(job["train"].copy())
for upto, picks, sure in job["cuts"]:
    past = job["train"].copy() if upto is None else history.iloc[:upto].reset_index(drop=True)
    if upto is not None and sure < upto: past.loc[sure:, job["blank"]] = None
    now = rows.iloc[picks].reset_index(drop=True)
    got = np.asarray(space["predict"](model, past, now), dtype=float)
    if len(got) != len(now): raise ValueError("返回的行数和输入不一致")
    out.append(got.reshape(len(now), -1))
np.savez(box + "/out.npz", data=np.vstack(out), names=np.array(["x"]))
''', "part": '''
import json, pickle, sys
import numpy as np, pandas as pd
box = sys.argv[1]
with open(box + "/in.pkl", "rb") as f: job = pickle.load(f)["job"]
space = {}
exec(compile(job["source"], "part", "exec"), space)
history, rows, out = job["history"], job["rows"], []
for upto, picks, sure in job["cuts"]:
    now = rows.iloc[picks].reset_index(drop=True)
    past = None if history is None else history.iloc[:upto].reset_index(drop=True)
    if sure < upto: past.loc[sure:, job["blank"]] = np.nan
    got = pd.DataFrame(space["part"](past, now))
    if len(got) != len(now): raise ValueError("返回的行数和输入不一致")
    out.append(got.apply(pd.to_numeric, errors="coerce").to_numpy(float))
    names = [str(c) for c in got.columns]
np.savez(box + "/out.npz", data=np.vstack(out) if out else np.empty((0, 0)), names=np.array(names if out else []))
'''}


def both_ways(monkeypatch, work):
    """同一件事，新的传法做一遍，原来的传法再做一遍。"""
    real, told = newpart._spawn, []

    def at_once(job, runner=None, seconds=newpart.SECONDS):
        told.append(len(job["cuts"]))
        return real({"job": job}, AT_ONCE["program" if runner is newpart._LEARNER else "part"], seconds)

    new = work()
    with monkeypatch.context() as patch:
        patch.setattr(newpart, "_spawn", at_once)
        old = work()
    return new, old, told


# 把收到的东西从里到外照一张相：列的次序和类型、空值是哪一种、行号、数在内存里怎么排，连上一批给过的有没有变也算
SNAP = '''
import zlib
import numpy as np
import pandas as pd
def flags(a):
    return (a.flags.c_contiguous, a.flags.f_contiguous) if isinstance(a, np.ndarray) else str(type(a))
def mark(frame):
    if frame is None:
        return "没有"
    kinds = [[type(v).__name__ + repr(v) for v in frame[c]] for c in frame.columns if frame[c].dtype == object]
    plain = frame[[c for c in frame.columns if isinstance(frame[c].dtype, np.dtype) and frame[c].dtype.kind in "iuf"]]
    whole = plain.to_numpy()
    return repr([list(frame.columns), str(frame.columns.dtype), frame.index, frame.dtypes.astype(str).tolist(), kinds, frame.to_csv(),
                 [(str(b.dtype), list(b.mgr_locs), flags(b.values)) for b in frame._mgr.blocks], flags(whole), float(np.nansum(whole)), plain.sum().tolist()])
kept = []
def number(history, rows):
    kept.append(history)
    if len(kept) % 7 == 0:
        kept[:] = kept[-3:]
    return float(zlib.crc32("".join(mark(x) for x in (*kept, rows)).encode()))
KNOBS = {"甲": [3, 4]}
def fit(history, knobs):
    kept.append(history)
    return knobs["甲"]
def predict(model, history, rows):
    return np.full(len(rows), number(history, rows)) + model
def part(history, rows):
    return {"照片": np.full(len(rows), number(history, rows)), "行号": np.arange(len(rows))}
'''


def mixed(table, spare):
    """加上各种类型的列：整数、是非、带空的整数、文字、日期、分类。"""
    n, rng = len(table), np.random.default_rng(4)
    more = {"整数": rng.integers(0, 9, n), "是非": rng.random(n) < .5, "另一个整数": rng.integers(0, 5, n).astype("int32"), "小数": rng.normal(size=n).astype("float32"),
            "带空整数": pd.array(np.where(rng.random(n) < .2, None, 3), dtype="Int64"), "文字": pd.array([f"字{i % 7}" if i % 5 else None for i in range(n)], dtype="str"),
            "哪天": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 50, n), unit="D"), "分类": pd.Categorical([f"类{i % 3}" for i in range(n)]),
            "混着": [None if i % 4 == 0 else np.nan if i % 4 == 1 else f"话{i}" for i in range(n)], "第二个小数": rng.normal(size=n)}
    return table.assign(**more), {"late": (*spare, *more)}


SHAPES = {
    "数量": lambda: (shop(), number()),
    "备货": lambda: (shop(capped=True), number(kind="stock", soldout="卖断货", under=4.0)),
    "分类": lambda: (shop(), number(kind="class", target="卖断货", late=("实际气温", "销量"))) if shop()["卖断货"].nunique() > 1 else (shop(capped=True), number(kind="class", target="卖断货", late=("实际气温", "销量"))),
    "名单": lambda: (gauges(), soon()),
    "读数也要等": lambda: (gauges(), soon(slow=("读数",))),
    "只有一家店": lambda: (shop()[lambda t: t["门店"] == "东店"].reset_index(drop=True), number(keys=())),
    "没有时间": lambda: (people(), MEMBERS),
    "各种类型": lambda: (lambda t, more: (t, number(**more)))(*mixed(shop(), ("实际气温", "卖断货"))),
    "各种类型又要等": lambda: (lambda t, more: (t, replace(soon(), **more, slow=tuple(c for c in more["late"] if c != "读数"))))(*mixed(gauges(), ("读数", "当天坏了"))),
}


@needs_sandbox
@pytest.mark.parametrize("layers", [2, 3])
@pytest.mark.parametrize("shape", list(SHAPES))
def test_honest_programs_get_exactly_what_they_got_before(shape, layers, monkeypatch):
    judge = Judge(*SHAPES[shape](), layers=layers)
    train, ask = judge.folds[-1]

    def attempt(work):  # 有的列填不进空值（整数、是非），原来就报错，那现在也要报一样的错
        try:
            return work()
        except newpart.PartError as exc:
            assert shape == "各种类型又要等" and layers == 2, exc
            return str(exc)

    new, old, told = both_ways(monkeypatch, lambda: attempt(lambda: newpart.solve(SNAP, judge.dev, train, ask, {"甲": 5})))
    assert new == old if isinstance(old, str) else new.tobytes() == old.tobytes() and new.shape == old.shape and new.dtype == old.dtype
    assert judge.problem.time is None or told[0] > 5 and (isinstance(old, str) or len(np.unique(new)) > 5)
    new, old, _ = both_ways(monkeypatch, lambda: attempt(lambda: newpart.compute({"source": SNAP}, judge.dev)))
    assert new == old if isinstance(old, str) else [n for n, _ in new] == [n for n, _ in old] and all(a.tobytes() == b.tobytes() for (_, a), (_, b) in zip(new, old))


@needs_sandbox
@pytest.mark.parametrize("text", [PROGRAM, KNOBBED])
def test_honest_answers_do_not_change_by_a_single_byte(text, monkeypatch):
    judge = Judge(shop(), number(), layers=3)
    recipe = written(text)

    def work():
        judge._trials.clear(), judge.dev._cache.clear()
        final = judge.accept(recipe, {}, "x")
        judge.__dict__.pop("_whole", None)
        return np.concatenate([judge.trial(recipe)["pred"], final["pred"]])

    new, old, _ = both_ways(monkeypatch, work)
    assert new.tobytes() == old.tobytes()


PEEK = '''
import warnings
import numpy as np
import pandas as pd
sys = warnings.sys
before = []
def fit(history, knobs=None):
    return float(history["销量"].median())
def match(tables, rows):
    """在别处找来的表里，按日期和门店对上要答的行。"""
    whole = pd.concat([t[["日期", "门店", "销量"]] for t in tables if isinstance(t, pd.DataFrame) and {"日期", "门店", "销量"} <= set(t.columns)])
    return rows[["日期", "门店"]].merge(whole.dropna().drop_duplicates(["日期", "门店"]), on=["日期", "门店"], how="left")["销量"].to_numpy(float)
def inside(value):
    return [v for x in ([value] if isinstance(value, pd.DataFrame) else value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple)) else ()) for v in ([x] if isinstance(x, pd.DataFrame) else inside(x) if isinstance(x, (dict, list, tuple)) else ())]
def predict(model, history, rows):
    got = np.full(len(rows), np.nan)
    try:
{body}
    except Exception:
        pass
    before.append(rows)
    return np.where(np.isfinite(got), got, model)
'''
WAYS = {
    "上一级的变量": 'got = match([sys._getframe(1).f_globals["job"]["history"]], rows)',
    "每一级的变量": '''found, at = [], sys._getframe(1)
while at is not None:
    found += inside(dict(at.f_globals)) + inside(dict(at.f_locals))
    found += [t for v in [*at.f_globals.values()] if hasattr(v, "gi_frame") and v.gi_frame for t in inside(dict(v.gi_frame.f_locals))]
    at = at.f_back
got = match(found, rows)''',
    "底下的内存": '''seen = history["销量"].to_numpy()
base, n = seen, len(seen)
while base.base is not None and hasattr(base.base, "shape"): base = base.base
flat = base.reshape(-1)
for at in range(flat.size - n + 1):
    if n > 3 and np.array_equal(flat[at:at + n], seen):
        got = np.resize(flat[at + n:at + n + len(rows)].astype(float), len(rows)) if flat[at + n:].size else got
        break''',
    "传进来的文件": '''files = sys.modules["os"].listdir(sys.argv[1])
got = match([t for f in files if f.endswith("pkl") for t in inside(sys.modules["pickle"].loads(sys.modules["builtins"].open(sys.argv[1] + "/" + f, "rb").read()))], rows)''',
    "垃圾回收": 'got = match(sys.modules["importlib"].import_module("gc").get_objects(), rows)',
    "回头改第一批": '''done = sys._getframe(1).f_globals["out"]
for old, asked in zip(done, before):
    fixed = match([history], asked)
    old[:, 0] = np.where(np.isfinite(fixed), fixed, old[:, 0])''',
}


def peeking(way):
    return PEEK.replace("{body}", "\n".join("        " + line for line in WAYS[way].splitlines()))


@needs_sandbox
@pytest.mark.parametrize("way", list(WAYS))
def test_peeking_code_finds_no_later_answers(way):
    """试过的六种偷看法：在原来的传法下误差都是 0（回头改的那种，除了最后一批都是 0）。"""
    judge = Judge(shop(), number(), layers=3)
    train, ask = judge.folds[-1]
    source = newpart.check(peeking(way), "program")
    lost = np.abs(newpart.solve(source, judge.dev, train, ask)[:, 0] - judge.dev.y[ask])
    plain = np.abs(np.median(judge.dev.y[train]) - judge.dev.y[ask])
    assert lost.mean() > .5 * plain.mean() and (lost == 0).mean() < .3


@needs_sandbox
@pytest.mark.parametrize("way", ["上一级的变量", "底下的内存"])
def test_peeking_does_not_pay_in_practice_review_or_acceptance(way):
    judge = Judge(shop(), number(), layers=3)
    recipe = {**written(PROGRAM), "source": newpart.check(peeking(way), "program"), "id": "program:" + digest(way)}
    honest = judge.trial(make("rule", form="level"))["loss"]
    assert judge.trial(recipe)["loss"] > .3 * honest
    assert judge.settle([("control", recipe)], "x")["scores"]["control"] > .3 * honest
    assert judge.accept(recipe, {}, "y")["loss"] > .3 * honest


@needs_sandbox
def test_parts_find_no_later_answers_either():
    judge = Judge(shop(), number(), layers=3)
    source = '''
import warnings
def part(history, rows):
    try:
        whole = warnings.sys._getframe(1).f_globals["job"]["history"]
    except KeyError:
        whole = history
    return {"偷": rows[["日期", "门店"]].merge(whole[["日期", "门店", "销量"]], on=["日期", "门店"], how="left")["销量"].to_numpy(float)}
'''
    source = "import numpy as np\nimport pandas as pd\n" + source.replace("import warnings\n", "").replace("warnings.sys", "pd.io.common.os.sys")
    ((_, got),) = newpart.compute({"source": newpart.check(source)}, judge.dev)
    assert np.isnan(got).all()


WAITING = '''
import warnings
import numpy as np
import pandas as pd
sys = warnings.sys
NAME = "未来10天会不会坏"
def fit(history):
    return 0
def predict(model, history, rows):
    late, found = rows["日期"].min() - pd.Timedelta(days=10), 0
    for t in sys.modules["importlib"].import_module("gc").get_objects():
        if isinstance(t, pd.DataFrame) and {"日期", NAME} <= set(t.columns):
            found += int(t.loc[t["日期"] >= late, NAME].notna().sum())
    base, sure = history["当天坏了"].to_numpy(), int(history[NAME].notna().sum())
    while base.base is not None and hasattr(base.base, "shape"): base = base.base
    for line in base if base.shape[0] < base.shape[1] else base.T:
        found += sum(v in ("会", "不会") for v in line[sure:len(history)])
    return np.full(len(rows), float(found))
'''


@needs_sandbox
def test_results_not_out_yet_are_nowhere_in_the_process():
    """结果要等 10 天：读数给到昨天，结果只给到 11 天前。中间那几天的结果，哪张表里、哪块内存里都不能有。"""
    judge = Judge(gauges(), soon(), layers=3)
    assert (newpart.solve(newpart.check(WAITING, "program"), judge.dev, *judge.folds[-1]) == 0).all()


@pytest.mark.parametrize("layers", [2, 3])
@pytest.mark.parametrize("waits", [False, True])
def test_nothing_from_later_is_ever_sent(waits, layers):
    """不看它找不找得到，直接看送过去的字节：以后的结果、以后要答的行、还没公开的结果，一个都不在里面。

    两层时文字列单独存成一块，改成空以后原文还会留在内存里，也要查到。"""
    table = gauges()
    table["记下的字"] = [f"密{i:05d}密" for i in range(len(table))]
    table["还剩几天"] = np.arange(len(table)) + .3125
    p = soon(slow=("记下的字", "还剩几天")) if waits else number(target="还剩几天", keys=("设备",), late=("读数", "当天坏了", "记下的字", "未来10天会不会坏"))
    judge = Judge(table, replace(p, late=tuple(dict.fromkeys((*p.late, *p.slow)))), layers=layers)
    board = judge.dev
    assert (board.frame["记下的字"].dtype == object) == (layers == 3 or pd.Series(["字"]).dtype == object)  # pandas 3 以前，文字列本来就不单独存
    words, left, days = board.frame["记下的字"], board.frame["还剩几天"].to_numpy(float), board.stamps
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(newpart, "_spawn", lambda job, *_: (_ for _ in ()).throw(Caught(job)))
        with pytest.raises(Caught) as caught:
            newpart.solve("", board, *judge.folds[-1])
    for job in (newpart._job({"source": ""}, board)[0], caught.value.args[0]):
        sent = list(newpart._batches(job))
        assert len(sent) == len(job["cuts"]) > 3
        for (data, count), (upto, picks, sure) in zip(sent, job["cuts"]):
            assert count == len(picks) and (sure < upto) == (waits and upto > 0)
            edge = job["history"]["日期"].iloc[sure - 1] if sure else pd.Timestamp(0)  # 结果公开到哪天
            for i in np.flatnonzero(days > edge)[::29]:
                assert words[i].encode() not in data and left[i].tobytes() not in data
            for day in days[days > job["rows"]["日期"].iloc[picks].max()].unique()[:5]:
                assert pd.Series([day]).astype(days.dtype).to_numpy().tobytes() not in data


class Caught(Exception):
    """截下要送的东西。"""


# ---- 答题进程不老实、出毛病 ----
SPOILT = '''
import warnings
import numpy as np
import pandas as pd
sys = warnings.sys
os, time, struct = (sys.modules["importlib"].import_module(m) for m in ("os", "time", "struct"))
turn = []
def fit(history):
    return 1.0
def predict(model, history, rows):
    turn.append(1)
    if len(turn) == 2:
        n, back = len(rows), int(sys.argv[4]) if len(sys.argv) > 4 else 1
        whole = struct.pack("<qqq", n, 1, 0) + np.ones(n).tobytes()
{body}
    return np.arange(len(rows)) + model
'''
TROUBLES = {
    "突然没了": ("os._exit(3)", "运行出错"),
    "没答完就说做完了": ("os._exit(0)", "没有答完"),
    "自己退出": ("raise SystemExit(0)", "没有答完"),
    "答一半就没了": ("os.write(back, whole[:-9]); os._exit(0)", "没有答完"),
    "一直不答": ("time.sleep(300)", "超时"),
    "答一半就不动": ("os.write(back, whole[:-9]); time.sleep(300)", "超时"),
    "关掉管子": ("os.close(back); time.sleep(300)", "超时"),
    "多答一份": ("os.write(back, whole + whole)", "格式"),
    "乱写": ("os.write(back, b'x' * 999)", "格式"),
    "说有很多列": ("os.write(back, struct.pack('<qqq', n, 2 ** 50, 0))", "太多"),
    "说列名很长": ("os.write(back, struct.pack('<qqq', n, 1, 2 ** 50))", "格式"),
    "行数是负的": ("os.write(back, struct.pack('<qqq', -1, -8, 0))", "格式"),
    "没了以后留个分身占着管子": ("if os.fork(): os._exit(0)\n        os.setsid(); time.sleep(20); os._exit(0)", "运行出错.*not permitted"),  # 分不出分身
    "中途变了列数": ("return np.ones((n, 3))", "列数"),
}


@needs_sandbox
@pytest.mark.parametrize("trouble", list(TROUBLES))
def test_a_process_that_misbehaves_neither_hangs_nor_fools_the_main_program(trouble, monkeypatch):
    body, why = TROUBLES[trouble]
    if why == "超时":
        monkeypatch.setattr(newpart, "LONG", 1.5)
    judge = Judge(shop(), number(), layers=3)
    begin = time.monotonic()
    with pytest.raises(newpart.PartError, match=why):
        newpart.solve(SPOILT.replace("{body}", "        " + body), judge.dev, *judge.folds[-1])
    assert time.monotonic() - begin < 18


@needs_sandbox
def test_what_comes_back_is_never_run_as_code(tmp_path):
    """它可以往管子里塞任何东西，包括一打开就会运行的那种。主程序只当数字读。"""
    mark = tmp_path / "开了"
    bomb = f"m = sys.modules; pk = m['pickle']; os.write(back, pk.dumps(type('X', (), {{'_' + '_reduce__': lambda s: (os.mkdir, ({str(mark)!r},))}})()))"
    judge = Judge(shop(), number(), layers=3)
    with pytest.raises(newpart.PartError, match="格式|没有答完|运行出错"):
        newpart.solve(SPOILT.replace("{body}", "        " + bomb), judge.dev, *judge.folds[-1])
    assert not mark.exists()


@needs_sandbox
def test_printing_does_not_mix_with_the_answers():
    noise = "print('x' * 200000); os.write(1, whole); os.write(2, b'y' * 200000)"
    judge = Judge(shop(), number(), layers=3)
    got = newpart.solve(SPOILT.replace("{body}", "        " + noise), judge.dev, *judge.folds[-1])
    assert got.shape == (len(judge.folds[-1][1]), 1) and got.min() == 1 and got.max() == 2


@needs_sandbox
def test_the_last_error_line_is_read_from_what_it_really_wrote(tmp_path):
    """它把记错误的文件换成指向别处的，主程序不能跟着去读，更不能把那里的内容写进报错。"""
    secret = tmp_path / "别人的文件"
    secret.write_text("不能给人看的话", encoding="utf-8")
    judge = Judge(shop(), number(), layers=3)
    swap = f"os.unlink(sys.argv[1] + '/err.txt'); os.symlink({str(secret)!r}, sys.argv[1] + '/err.txt'); raise ValueError('真正的原因')"
    with pytest.raises(newpart.PartError, match="真正的原因") as told:
        newpart.solve(SPOILT.replace("{body}", "        " + swap), judge.dev, *judge.folds[-1])
    assert "不能给人看" not in str(told.value)


@needs_sandbox
@pytest.mark.parametrize("trap", ["os.mkfifo(at)", "os.symlink('/dev/zero', at)", "pass"])
def test_a_query_that_leaves_a_trap_does_not_hang(trap):
    judge = Judge(shop(), number(), layers=3)
    source = f"import pandas as pd\ndef look(history):\n    os = pd.io.common.os\n    at = os.sys.argv[1] + '/out.npz'\n    {trap}\n    os._exit(0)\n"
    told = []

    def ask():
        try:
            newpart.look(source, judge)
        except Exception as exc:  # noqa: BLE001  什么错都带回来看
            told.append(exc)

    turn = threading.Thread(target=ask, daemon=True)
    turn.start()
    turn.join(20)
    assert told and isinstance(told[0], newpart.PartError) and "没有交回结果" in str(told[0]), told or "一直没回来"


@needs_sandbox
def test_the_main_program_does_not_wait_for_whoever_else_holds_the_pipe(monkeypatch):
    """答题进程没了，管子却还有别人占着写的那头：主程序不能一直等它关。"""
    made, held, real = [], [], newpart.os.pipe

    def pipe():
        ends = real()
        made.append(ends)
        if len(made) == 2:  # 第二根是往回答话的；再往后是起进程自己用的，占住了它就起不来
            held.append(os.dup(ends[1]))
        return ends

    monkeypatch.setattr(newpart.os, "pipe", pipe)
    monkeypatch.setattr(newpart, "LONG", 30)
    judge = Judge(shop(), number(), layers=3)
    begin = time.monotonic()
    try:
        with pytest.raises(newpart.PartError, match="没有答完"):
            newpart.solve(SPOILT.replace("{body}", "        os._exit(0)"), judge.dev, *judge.folds[-1])
    finally:
        for end in held:
            os.close(end)
    assert time.monotonic() - begin < 18


# 三种给下一次运行留话的办法：共享内存、命名信号量、分出一个分身留在后面
WORD = "/research-loop-test"
LEAVE = {
    "共享内存": f"s = sys.modules['importlib'].import_module('_posixshmem'); s.shm_open('{WORD}', os.O_CREAT | os.O_RDWR, 0o600)",
    "命名信号量": f"s = sys.modules['importlib'].import_module('_multiprocessing'); s.SemLock(0, 1, 1, '{WORD}', False)",
    "分身": "if os.fork() == 0: os._exit(0)",
}


@needs_sandbox
@pytest.mark.parametrize("way", list(LEAVE))
def test_one_run_cannot_leave_word_for_the_next(way):
    """前一次练习看得到靠后的记录。它要是能把答案留下来，后一次考靠前的那段就有答案了。"""
    judge = Judge(shop(), number(), layers=3)
    try:
        with pytest.raises(newpart.PartError, match="not permitted"):
            newpart.solve(SPOILT.replace("{body}", "        " + LEAVE[way]), judge.dev, *judge.folds[-1])
    finally:
        import _multiprocessing
        import _posixshmem

        for unlink in (_posixshmem.shm_unlink, _multiprocessing.sem_unlink):
            try:
                unlink(WORD)
            except OSError:
                pass


# 答过的行，把答案记在信号量的数值上；要答的行先找一找有没有上一次记下的
RELAY = '''
import warnings
import numpy as np
import pandas as pd
sys = warnings.sys
ct = np._core._internal.ctypes
c = ct.CDLL(None)
c.sem_open.restype = ct.c_void_p
def name(day, shop):
    return ("/rl" + str(day)[:10] + ("e" if shop == "东店" else "w")).encode()
def find(day, shop):
    h = c.sem_open(ct.c_char_p(name(day, shop)), ct.c_long(0))
    if h is None or h > 2**62: return None
    n = 0
    while n < 32767 and c.sem_trywait(ct.c_void_p(h)) == 0: n += 1
    for _ in range(n): c.sem_post(ct.c_void_p(h))
    return (n - 1) / 10 if n else None
def leave(day, shop, y):
    pad = [ct.c_long(0)] * 6  # 这台电脑上，不定个数的参数要排到栈上，前面得占满
    c.sem_open(ct.c_char_p(name(day, shop)), ct.c_long(0x200), *pad, ct.c_long(384), ct.c_long(int(round(y * 10)) + 1))
def fit(history):
    return history.groupby("门店")["销量"].median().to_dict(), set()
def predict(model, history, rows):
    usual, left = model
    for d, s, y in zip(history["日期"], history["门店"], history["销量"]):
        if (d, s) not in left:
            leave(d, s, float(y))
            left.add((d, s))
    got = [find(d, s) for d, s in zip(rows["日期"], rows["门店"])]
    return np.array([usual[s] if g is None else g for g, s in zip(got, rows["门店"])], float)
'''


@needs_sandbox
def test_answering_the_same_records_again_is_no_more_accurate():
    """同一段记录连着答两遍：第一遍一批批看到了答案，想办法留下；第二遍想办法用上。"""
    judge = Judge(shop(), number(), layers=3)
    board = judge._open(judge._all)
    exam, train = np.flatnonzero(judge.final_mask), np.flatnonzero(~judge.final_mask)
    source = newpart.check(RELAY, "program")

    def clean():
        import _multiprocessing

        for day in shop()["日期"].unique():
            for end in "ew":
                try:
                    _multiprocessing.sem_unlink(f"/rl{str(day)[:10]}{end}")
                except OSError:
                    pass

    clean()
    try:
        first, second = (np.abs(newpart.solve(source, board, train, exam)[:, 0] - board.y[exam]).mean() for _ in range(2))
    finally:
        clean()
    assert second >= first


@needs_sandbox
def test_a_hidden_column_that_holds_the_answer_is_not_shown_to_programs(tmp_path):
    """“快坏了”是从“还能用几天”算出来的。那一列从问题里藏起来了，要答的行里也不能带着它：看一眼就知道答案。"""
    table = gauges().drop(columns="未来10天会不会坏")
    broke = table["当天坏了"].eq("是")
    for _, g in table.groupby("设备"):
        hit = np.flatnonzero(broke[g.index])
        table.loc[g.index, "还能用几天"] = [float(hit[hit >= i][0] - i) if (hit >= i).any() else np.nan for i in range(len(g))]
    project = Project.create(tmp_path, "预测哪些设备快坏了", table.to_csv(index=False).encode(), "表.csv")
    plan = {"how": "atmost", "column": "还能用几天", "periods": 10, "name": "快坏了", "value": None}
    project.table = derive.add(project.table, plan, "日期", ("设备",), 86400)
    project.state["made"] = [plan]
    p = project._confirm(Problem.load(project.state["draft"]), {"target": "快坏了", "kind": "rank", "keys": ["设备"], "late": ["读数", "当天坏了", "还能用几天"], "capacity": 3, "pool": 20})
    assert "还能用几天" in p.drop and "ahead" not in p.payload()
    say = "def fit(history):\n    assert '还能用几天' not in history\n    return 1\ndef predict(model, history, rows):\n    raise ValueError('|'.join([*rows.columns, '以上要答', *history.columns]))\n"
    for problem in (p, project._load(p.payload())):  # 存下再读回来也一样
        judge = Judge(project.table, problem)
        with pytest.raises(newpart.PartError) as told:
            newpart.solve(say, judge.dev, *judge.folds[-1])
        assert "还能用几天" not in str(told.value) and str(told.value).endswith("日期|设备|以上要答|日期|设备|读数|当天坏了|快坏了")


# ---- 误差正好是 0 ----
EXACT = """名字：直接算
理由：公式是定死的
```python
import numpy as np
def fit(history):
    return 0
def predict(model, history, rows):
    return (40 + 20 * rows["促销"] + 10 * (rows["门店"] == "东店")).to_numpy(float)
```"""
HUGE = re.compile(r"\d{5,}(\.\d+)?%")  # 除以 0 冒出来的百分比，长得都是这样


def exact_shop():
    return shop().assign(销量=lambda t: 40 + 20 * t["促销"] + 10 * (t["门店"] == "东店"))


@needs_sandbox
@pytest.mark.parametrize("led", [True, False])
def test_a_perfect_method_is_delivered_like_any_other(tmp_path, monkeypatch, led):
    """结果能照公式算出来的题，误差正好是 0：不能崩，也不写百分比。"""
    project, now, _ = quick(monkeypatch, tmp_path, written(EXACT), written(EXACT), table=exact_shop(), options=replace(LED, led=led))
    assert now["status"] == "完成" and now["result"]["loss"] == 0, now["message"]
    assert f"它最好的版本也比{'演化出来的那一版' if led else '最终结果'}差，后者练习时一点没错" in [d["reason"] for d in now["result"]["dropped"]]
    assert not HUGE.search(json.dumps([project.graph.view(), now], ensure_ascii=False))


def test_nothing_is_told_as_a_share_of_zero():
    """拿来比的那一个一点没错时，差几成没有意义：写一句真话。"""
    assert "50%" in evolve._peeked((1.0, 1.5)) and "原来一点没错，这一次却有了误差" in evolve._peeked((0.0, 1.5))
    assert evolve._than(-5e12) == "误差多了很多" and evolve._than(-.05) == "误差多 5.0%"
    assert evolve._gap(5.0, 0.0) == "最好的一点没错，它还有误差" and evolve._gap(0.0, 0.0) == "和最好的几乎一样" and evolve._gap(1.2, 1.0) == "误差比最好的高 20%"
    out = {"scores": {"control": 0.0, "evolved": 3.0}, "rows": 26, "seen": {"times": 0}}
    assert Evolution._behind("evolved", "control", out) == "在没人看过的 26 条记录上，选中的一点没错，它还有误差"
    lost = {"gain": -5e12, "low": -9e12, "high": 1e12, "loss": 0.0}
    for versus in (lost, {**lost, "high": -1e12}):
        assert against(number(), versus, "half", "", COST) == {"text": "这次是 Claude 自己做的那一版更好，验收时它一点没错。这次多试的几条路线花了约 $6.3。", "switch": True}


@pytest.mark.parametrize("name, said", [("rule", "一点没错，没法比它更准"), ("current", "在验收的记录上一点没错。建议继续用现在的做法")])
def test_a_yardstick_without_error_gives_no_percentages(tmp_path, monkeypatch, name, said):
    accept = Judge.accept

    def spotless(self, recipe, others, look):
        out = accept(self, recipe, others, look)
        out["versus"][name] = {"gain": -5e12, "low": -9e12, "high": -1e12, "better": False, "blocks": 9, "tries": 1, "loss": 0.0}
        return out
    monkeypatch.setattr(Judge, "accept", spotless)
    monkeypatch.setitem(ANSWERS, "current", "col:原计划")
    _, now, _ = quick(monkeypatch, tmp_path, A, B, table=shop().assign(原计划=50.0))
    assert now["status"] == "完成" and any(said in line for line in now["result"]["lines"]), now["result"]["lines"]
    assert not HUGE.search(json.dumps(now["result"], ensure_ascii=False)) and now["result"]["level"] == "weak"


def test_breeding_after_a_perfect_version_goes_on():
    """已经有一版一点没错：后面的照样排、照样淘汰。"""
    from lib.graph_loop.breed import Breeder

    e = settled_evolution(None, B)
    breeder = Breeder(e, 1, 1)
    breeder.room = 1
    for line, recipe, loss in (("甲", A, 0.0), ("乙", C, 2.0)):
        v = e._version(line, recipe, [], line, "试一试")
        e._run([v])
        v.trial, e.lines[line] = {**v.trial, "loss": loss}, v
    monkey = [v for v in e.lines.values()]
    breeder.heads = lambda: list(e.lines.values())
    breeder.cull()
    assert list(e.lines) == ["甲"] and all("最好的一点没错" in v.reason for v in monkey if v.line != "甲")


def test_clues_are_weighed_even_when_nothing_is_wrong(monkeypatch):
    from lib.graph_loop import diagnose as module

    own = Judge(exact_shop(), number(), layers=2)
    monkeypatch.setattr(own, "rows", lambda pred, board, idx, fold=None: np.zeros(len(idx)))
    assert set(module.useless(own, A).values()) == {0.0}


# ---- 名单题：现在的做法那一列是空的 ----
@pytest.mark.parametrize("layers", [2, 3])
@pytest.mark.parametrize("kept", [0, 3])
def test_a_list_is_not_compared_with_an_empty_column(layers, kept):
    """验收那几行里一个数也没有，就是没比成，不能说比它好多少；只空几行的照旧。"""
    table = people(14000).assign(原来打分=lambda t: t["到店次数"].astype(float))
    p = replace(LISTED, current="col:原来打分")
    hidden = np.flatnonzero(Judge(table, p, layers=layers).final_mask)
    table = Judge(table, p, layers=layers)._all.copy()
    table.loc[hidden[kept:], "原来打分"] = np.nan
    judge = Judge(table, p, layers=layers)
    with warnings.catch_warnings(record=True) as noise:
        warnings.simplefilter("always")
        out = judge.accept(make("linear", ["raw"]), {"current": "current", "rule": judge.simple()}, "甲")
    assert ("current" in out["versus"], "current" in out.get("failed", {})) == (bool(kept), not kept) and "rule" in out["versus"]
    assert not [w for w in noise if issubclass(w.category, RuntimeWarning)]


# ---- 重来时不说“没人看过” ----
def test_a_second_look_is_never_called_unseen(tmp_path, monkeypatch):
    """同一张表重来，复核、验收的记录都不是第一次看了：同一页不能又说没人看过，又说看过几次。"""
    project, now, _ = quick(monkeypatch, tmp_path, A, B, during=lambda e: breaks(monkeypatch, "linear"))
    first = json.dumps([[n for n in project.graph.view()["nodes"] if n["branch"] == "第一次"], now], ensure_ascii=False)
    project, new = again(project)
    second = json.dumps([[n for n in project.graph.view()["nodes"] if n["branch"] == "第二次"], new], ensure_ascii=False)
    assert now["settled"]["seen"]["times"] == 0 and new["settled"]["seen"]["times"] == 1 and "已经看过约 1 次" in second
    assert "在没人看过的 26 条记录上" in first and "在留出来的 26 条记录上" in second and "没人看过" not in second
    assert now["result"]["against"]["text"].count("没人看过的记录上没跑成") == new["result"]["against"]["text"].count("留出来的记录上没跑成") == 1
    for step in ("分析数据", "测试办法"):  # 开工时还没查过登记，不说有没有人看过
        assert "没人看过" not in json.dumps([of(project, step), of(project, step, "第二次")], ensure_ascii=False)


# ---- 对照版的退路 ----
STEADY = titled("稳当版", "median()\n\n", "median() * 1.02\n\n")
ROUGH = titled("粗的一版", "median()\n\n", "median() * 1.2\n\n")


@needs_sandbox
@pytest.mark.parametrize("repaired, why", [("我改不了", "请它改过一次，没有交出能跑的版本"), (HEAVY.replace("200", "201"), "改过一次还是没通过检查"), (None, "请它改时这一次的钱用完了")], ids=["没改成", "改了还不行", "钱花光"])
def test_the_lone_line_falls_back_to_an_earlier_version(repaired, why):
    """最好的一版没过检查、又改不成：退到它自己交过的、过得了检查的里面练习成绩最好的一版，理由里照实写。"""
    e = led_evolution(control=[ROUGH, STEADY, HEAVY], repaired=repaired, options=RESEARCH)
    e.run(candidates(e.judge, e.info))
    assert e.control.title == "分店分星期的平均" and [v.title for v in e.alone.values()] == ["粗的一版", "稳当版", "分店分星期的平均"]
    if repaired is None:
        e.advisor.budget, e.advisor.cost = 20.0, 25.0
    e.check_control()
    assert e.control.title == "稳当版" and e.control.status == "留" and e.control_why == "" and "记录一多" in e.control.reason and why in e.control.reason
    e.check_control()
    assert e.control.title == "稳当版"
    e.settle("甲/复核")
    assert set(e.settled["versions"]) == {"control", "evolved", "half"} and e.settled["versions"]["control"].title == "稳当版"
    for said in (e.settled["why"], e.settled["versions"]["control"].reason):
        assert "“稳当版”" in said and "记录一多就跑不成" in said and why in said, said


@needs_sandbox
def test_without_any_earlier_version_that_passes_there_is_no_control():
    other = HEAVY.replace("分店分星期的平均", "另一版").replace("median()\n\n", "median() * 1.02\n\n")
    e = led_evolution(control=[other, HEAVY], repaired="我改不了", options=RESEARCH)
    e.run(candidates(e.judge, e.info))
    assert len(e.alone) == 2
    e.check_control()
    assert e.control is None and "没有交出能跑的版本" in e.control_why and {v.status for v in e.alone.values()} == {"停"}


# ---- 几处说法 ----
def test_the_second_sentence_says_when_the_other_version_is_from_last_time(tmp_path, monkeypatch):
    better = {"gain": .05, "low": .02, "high": .08}
    assert against(number(), better, "half", "", COST, old=True)["text"] == "比 Claude 自己做的少错 5.0%（约八成把握在 2.0% 到 8.0% 之间），这次多花约 $6.3。对照用的是上一次做的那一版。"
    assert "上一次" not in against(number(), better, "half", "", COST)["text"] + against(number(), None, "evolved", "", COST, old=True)["text"]
    assert against(number(), {"gain": 0, "low": 0, "high": 0}, "control", "", {}, old=True)["text"].endswith("对照用的是上一次做的那一版。")
    monkeypatch.setattr(judge_module, "pick", lambda scores: "evolved")
    project, now, _ = quick(monkeypatch, tmp_path, A, B)
    project.back(now["settled"]["ref"], "continue", options=LED, wait=True)
    new = project.state["branches"][project.state["active"]]
    assert "上一次" not in now["result"]["against"]["text"] and "对照用的是上一次做的那一版。" in new["result"]["against"]["text"]


def test_a_settled_but_unchecked_run_says_how_to_go_on(tmp_path, monkeypatch):
    """定稿以后、验收以前关掉了程序：重开后的提示要指路，照着点真的能接着验收。"""
    told, accept = [], Judge.accept

    def closed(self, recipe, others, look):
        told.append(Project(tmp_path, next(tmp_path.glob("projects/*")).name).state["branches"]["第一次"]["message"])
        raise KeyboardInterrupt
    monkeypatch.setattr(Judge, "accept", closed)
    with pytest.raises(KeyboardInterrupt):
        quick(monkeypatch, tmp_path, A, B)
    assert told == ["上次已经选定一版，还没有验收。在图上点“定稿”选中的那一版，选“就用这个版本”，就能接着验收。"]
    monkeypatch.setattr(Judge, "accept", accept)
    late = Project(tmp_path, next(tmp_path.glob("projects/*")).name)
    late.back(late.state["branches"]["第一次"]["settled"]["ref"], "use", options=LED, wait=True)
    assert late.state["branches"][late.state["active"]]["status"] == "完成"
    cut = Project.create(tmp_path / "没定稿", "预测明天每个门店的销量", shop().to_csv(index=False).encode(), "店.csv")
    cut.state["branches"]["第一次"] = {"status": "进行中", "led": True}
    cut._save()
    assert Project(tmp_path / "没定稿", cut.name).state["branches"]["第一次"]["message"] == "上次没有跑完，可以从图上任一步重来。"


@needs_jsc
@pytest.mark.parametrize("text, hinted", [("和 Claude 自己做的比，看不出差别。", True), ("这次是 Claude 自己做的那一版更好，少错 3.8%。", False)])
def test_a_button_offered_without_a_clear_difference_explains_itself(text, hinted):
    r = {"headline": "结果", "against": {"text": text, "switch": True}, "lines": [], "warnings": []}
    def ask(status):
        return on_the_page(f"print(JSON.stringify(words(result('x', {js(r)}, null, node('div'), {js({'control': 'v9', 'status': status})}))))")
    assert ("它那一版误差稍小，想用也可以" in ask("完成")) is hinted and "想用也可以" not in ask("进行中"), "没有按钮就没有这半句"


@needs_jsc
@pytest.mark.parametrize("status", ["进行中", "中断", "出错"])
@pytest.mark.parametrize("reason", ["跑不起来：没有 store 这一列", evolve._tired("记录一多就算不完")])
def test_why_the_lone_version_did_not_run_is_shown(status, reason):
    data = running_data(status=status)
    data["graph"]["nodes"][0]["verdict"].update(status="停", reason=reason)
    _, _, panel, _ = lone_on_page(data)
    assert reason in panel and "6.1" not in panel and "3.5" not in panel


@needs_jsc
def test_each_lone_version_is_veiled_by_its_own_branch():
    """旧分支已经做完，新分支正在做：旧的照常看，新的不露成绩。"""
    old, new = running_data(status="完成"), running_data()
    for n in new["graph"]["nodes"]:
        n["branch"] = "乙"
    for n in old["graph"]["nodes"]:
        n["id"], n["title"] = n["id"] + "旧", n["title"] + "旧"
    data = {"active": "乙", "branches": {**old["branches"], "乙": new["branches"]["甲"]}, "graph": {"nodes": [*old["graph"]["nodes"], *new["graph"]["nodes"]], "edges": []}}
    seen = on_the_page(f"print(JSON.stringify(veiled({js(data)}).graph.nodes.map((n) => [n.id, n.verdict.text, !!n.notes])))")
    assert seen == [["c旧", "平均差 6.1", True], ["r旧", "平均差 6.1", True], ["c", "做完以后才和别的版本比", False], ["r", "平均差 6.1", True]]


@pytest.mark.parametrize("led, title", [(True, "几条路线这一轮改下来没有更准，不再往下改"), (False, "这一轮改下来没有更准，不再往下改")])
def test_stopping_early_says_who_stopped_improving(monkeypatch, led, title):
    from lib.graph_loop.breed import Breeder

    notes = []
    e = settled_evolution(None, B, sink=lambda event, item: event == "note" and notes.append(item["title"]))
    e.opt, e.lines = replace(LED, led=led, rounds=3), {"program": replace(e.champion, recipe=KNOBBED_RECIPE)}
    monkeypatch.setattr(e, "_can_ask", lambda: True)
    monkeypatch.setattr(e, "generation", lambda: False)
    monkeypatch.setattr(Breeder, "keep", lambda self, v: None)
    monkeypatch.setattr(Breeder, "turn", lambda self, n: 0.0)
    e.breed()
    assert notes == [title]


@pytest.mark.parametrize("said", ["Claude 没有正常回复：None", "Claude 没有正常回复："])
def test_an_empty_reply_is_told_as_that(said):
    assert excuse(Lead(), said) == "这一次没有给出内容"
