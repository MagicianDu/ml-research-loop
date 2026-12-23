"""所有入口共用的只读裁决与影子配额。绝不签发执行票据。"""

import argparse
from dataclasses import asdict, replace
import json
import sys

from .research_decision import decide, from_dict
from .research_knowledge import Knowledge
from .version_store import Ledger, encode, key, require


def review(ledger, branch, s, *, dependencies=(), expected=None):
    status = ledger.status()
    account = status["account"]
    tip = status["heads"].get(branch)
    if account["paused"] or account["archive"] or s.paused or not s.authorized:
        return decide(replace(s, paused=True))
    if not tip or (expected and expected != tip):
        return decide(replace(s, unsafe=True))
    try:
        record = ledger.replay(tip)
        k = Knowledge(ledger)
        valid = all(
            x and not k.blocked(x) for x in [*record["refs"].values(), *dependencies]
        )
        x = ledger.version(record["refs"]["X"])["payload"]
        terminal = x.get("terminal_units", [])
        if terminal and not ledger.eligible(terminal):
            valid = False
        if not terminal:
            s = replace(s, eligible=False)
    except (ValueError, KeyError):
        valid = False
    available = min(s.remaining, account["remaining"])
    return decide(
        replace(
            s,
            unsafe=s.unsafe or not valid,
            pending=s.pending or bool(status["pending"]),
            remaining=available,
            final=min(s.final, available),
        )
    )


def dual_review(ledger, branch, s, *, case=None, tournament=None, now=None):
    """并排保存原决议与影子建议，避免把新枚举传给旧执行器。"""
    require((case is None) != (tournament is None), "须指定唯一入口")
    if case is not None:
        from .autonomous_loop import decide_next_autonomous_action

        original = decide_next_autonomous_action(*case)
    else:
        from .tournament_search import check_stop

        original = check_stop(tournament, now=now)
    return dict(original=original, shadow=review(ledger, branch, s), execute=False)


class Simulation:
    """同一份临时课题账本中所有分支共享额度，回退不回补。仅计模拟费用。"""

    def __init__(self, ledger):
        self.db = ledger
        with ledger._db(True) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS simulations(id TEXT PRIMARY KEY, request TEXT, answer TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS envelope(id INTEGER PRIMARY KEY, body TEXT)"
            )

    def allocate(self, branch, decision, s):
        require(decision and isinstance(decision, str), "缺少决定号")
        with self.db._db(True) as db:
            token = key(asdict(s))
            old = db.execute(
                "SELECT request,answer FROM simulations WHERE id=?", (decision,)
            ).fetchone()
            # 重放历史意见不能越过新暂停。
            gate = review(self.db, branch, s)
            if gate["priority"] in (1, 2):
                return gate
            if old:
                require(old[0] == token, "同编号内容不同")
                return json.loads(old[1])
            prior = db.execute("SELECT body FROM envelope WHERE id=1").fetchone()
            if prior:
                book = json.loads(prior[0])
            else:
                cap = min(s.remaining, self.db.status()["account"]["remaining"])
                book = dict(
                    remaining=cap,
                    slots=s.slots.copy(),
                    checks=s.checks,
                    final=min(cap, s.final),
                    used=list(s.used),
                    closed=False,
                )
            require(not book["closed"], "已结题")
            state = replace(s, **{k: v for k, v in book.items() if k != "closed"})
            answer = review(self.db, branch, state)
            bucket = answer["bucket"]
            if bucket:
                book["remaining"] -= answer["cost"]
                if bucket != "final":
                    book["checks"] -= 1
                    book["slots"][bucket] -= 1
                else:
                    book["final"] -= answer["cost"]
                if answer["trial"]:
                    book["used"].append(answer["trial"])
            if answer["priority"] in (4, 5, 9):
                book["closed"] = True
            db.execute("INSERT OR REPLACE INTO envelope VALUES (1,?)", (encode(book),))
            db.execute(
                "INSERT INTO simulations VALUES (?,?,?)",
                (decision, token, encode(answer)),
            )
            return answer


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("ledger")
    a.add_argument("branch")
    args = a.parse_args()
    print(
        encode(
            review(Ledger(args.ledger), args.branch, from_dict(json.load(sys.stdin)))
        )
    )


if __name__ == "__main__":
    main()
