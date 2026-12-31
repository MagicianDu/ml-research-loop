"""研究版本与恢复账本。内容按摘要去重，课题事实独立于分支，不调度训练。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

KINDS = "PDEXAK"
SCHEMA = """
CREATE TABLE IF NOT EXISTS versions(id TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS heads(name TEXT PRIMARY KEY, tip TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS steps(id TEXT PRIMARY KEY, body TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS policy(id INTEGER PRIMARY KEY CHECK(id=1), cap INTEGER NOT NULL, paused INTEGER NOT NULL, archive INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS facts(kind TEXT, subject TEXT, reason TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(kind,subject));
CREATE TABLE IF NOT EXISTS claims(ticket TEXT PRIMARY KEY, branch TEXT, base TEXT, amount INTEGER, spent INTEGER, receipt TEXT UNIQUE, result TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS pending ON claims(branch) WHERE spent IS NULL;
"""


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def key(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def checksum(file):
    h = hashlib.sha256()
    with Path(file).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get(db, table, ref):
    row = db.execute(f"SELECT body FROM {table} WHERE id=?", (ref,)).fetchone()
    require(row, f"缺失记录 {ref}")
    record = json.loads(row[0])
    require(key(record) == ref, f"摘要不符 {ref}")
    return record


def _tip(db, branch):
    row = db.execute("SELECT tip FROM heads WHERE name=?", (branch,)).fetchone()
    require(row, "分支不存在")
    return row[0]


def _balance(db):
    cap, paused, archive = db.execute("SELECT cap,paused,archive FROM policy").fetchone()
    spent, pending = db.execute(
        "SELECT COALESCE(sum(spent),0), COALESCE(sum(CASE WHEN spent IS NULL THEN amount ELSE 0 END),0) FROM claims"
    ).fetchone()
    return {
        "cap": cap,
        "spent": spent,
        "reserved": pending,
        "remaining": cap - spent - pending,
        "paused": bool(paused),
        "archive": bool(archive),
    }


def _verify(db, refs, live=False):
    require(set(refs) == set(KINDS), "必须显式提供 P D E X A K")
    checked = set()

    def visit(ref, expected=None):
        rec = _get(db, "versions", ref)
        require(not expected or rec["kind"] == expected, "版本类别不符")
        if ref in checked:
            return rec
        checked.add(ref)
        if live:
            require(
                not db.execute(
                    "SELECT 1 FROM facts WHERE kind='ban' AND subject=?", (ref,)
                ).fetchone(),
                "依赖已禁用",
            )
        if live and rec["kind"] == "X":
            for unit in rec["payload"].get("terminal_units", []):
                require(
                    not db.execute(
                        "SELECT 1 FROM facts WHERE kind='exposed' AND subject=?",
                        (unit,),
                    ).fetchone(),
                    "终评样本已揭晓",
                )
        for k, dep in rec["uses"].items():
            visit(dep, k)
        for parent in rec["parents"]:
            _get(db, "versions", parent)
        return rec

    for k, ref in refs.items():
        if ref is None:
            require(not live, f"缺少 {k} 版本")
            continue
        rec = visit(ref, k)
        for kind, dep in rec["uses"].items():
            if k in "DXA" and kind in "PDEX":
                require(refs[kind] == dep, f"{k} 所依赖的 {kind} 版本不兼容")


def _insert(db, branch, previous, refs, state, reason, action, source=None, live=False):
    require(branch.strip() and reason.strip(), "缺少分支名或决策原因")
    _verify(db, refs, live=live)
    if None in refs.values():
        require(
            all(state.get("missing", {}).get(k) for k in refs if refs[k] is None),
            "缺件须说明原因",
        )
    obj = {
        "branch": branch,
        "previous": previous,
        "refs": refs,
        "state": state,
        "reason": reason,
        "action": action,
        "source": source,
    }
    tip = key(obj)
    db.execute("INSERT INTO steps(id,body) VALUES (?,?)", (tip, encode(obj)))
    db.execute(
        "INSERT INTO heads VALUES (?,?) ON CONFLICT(name) DO UPDATE SET tip=excluded.tip",
        (branch, tip),
    )
    return tip


def _at(db, branch, expected):
    require(expected == _tip(db, branch), "父状态已变更")
    require(
        not db.execute(
            "SELECT 1 FROM claims WHERE branch=? AND spent IS NULL", (branch,)
        ).fetchone(),
        "待对账，禁止推进",
    )
    return _get(db, "steps", expected)


def _executable(db):
    account = _balance(db)
    require(not account["paused"] and not account["archive"], "研究已暂停或仅允许回顾")
    return account


class Ledger:
    """每个课题一份库。所有分支共用一个不可随快照重置的总额度及揭晓、禁用记录。"""

    def __init__(self, path):
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(path)

    @classmethod
    def create(cls, path, cap=0, *, paused=True, archive=True):
        require(type(cap) is int and cap >= 0, "额度应为非负整数")
        path = Path(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch(mode=0o600, exist_ok=False)
        db = sqlite3.connect(path)
        try:
            db.executescript(SCHEMA)
            db.execute("INSERT INTO policy VALUES (1,?,?,?)", (cap, paused, archive))
            db.commit()
        finally:
            db.close()
        return cls(path)

    @contextmanager
    def _db(self, write=False):
        db = sqlite3.connect(
            self.path.as_uri() + ("?mode=rw" if write else "?mode=ro"),
            uri=True,
            timeout=30,
        )
        try:
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
        finally:
            db.close()

    def put(self, kind, payload, *, parents=(), uses=None):
        require(
            kind in set(KINDS) and isinstance(payload, dict) and payload,
            "缺少版本类别或内容",
        )
        uses = uses or {}
        require(set(uses) <= set(KINDS), "未知依赖类型")
        required = {"D": "P", "X": "PDE", "A": "PDEX"}.get(kind, "")
        require(set(required) <= set(uses), f"{kind} 缺少依赖 {required}")
        obj = {"kind": kind, "payload": payload, "parents": list(parents), "uses": uses}
        with self._db(True) as db:
            for k, ref in [(kind, p) for p in parents] + list(uses.items()):
                require(_get(db, "versions", ref)["kind"] == k, "版本关系不匹配")
            db.execute("INSERT OR IGNORE INTO versions VALUES (?,?)", (key(obj), encode(obj)))
            _get(db, "versions", key(obj))
        return key(obj)

    def version(self, ref):
        with self._db() as db:
            return _get(db, "versions", ref)

    def listing(self):
        """按登记顺序返回全部版本。只读，供上层还原整张图。"""
        with self._db() as db:
            return [(ref, json.loads(body)) for ref, body in db.execute("SELECT id,body FROM versions ORDER BY rowid")]

    def record(self, branch, expected, refs, state, reason):
        """登记离线快照。执行器必须使用 reserve 与 settle，不能通过此方法分配经费。"""
        with self._db(True) as db:
            if expected is None:
                require(
                    not db.execute("SELECT 1 FROM heads WHERE name=?", (branch,)).fetchone(),
                    "分支已存在",
                )
            else:
                _at(db, branch, expected)
            return _insert(
                db,
                branch,
                expected,
                refs,
                state,
                reason,
                "登记",
                live=not _balance(db)["archive"],
            )

    def mark(self, kind, subject, reason):
        require(
            kind in {"exposed", "ban", "pause"} and subject and reason,
            "缺少不可回退事实",
        )
        with self._db(True) as db:
            if kind == "ban":
                _get(db, "versions", subject)
            if kind == "pause":
                db.execute("UPDATE policy SET paused=1")
            db.execute(
                "INSERT OR IGNORE INTO facts(kind,subject,reason) VALUES (?,?,?)",
                (kind, subject, reason),
            )

    def status(self):
        with self._db() as db:
            return {
                "account": _balance(db),
                "heads": dict(db.execute("SELECT name,tip FROM heads")),
                "facts": db.execute(
                    "SELECT kind,subject,reason FROM facts ORDER BY kind,subject"
                ).fetchall(),
                "pending": [
                    r[0] for r in db.execute("SELECT ticket FROM claims WHERE spent IS NULL")
                ],
            }

    def replay(self, tip):
        with self._db() as db:
            obj = _get(db, "steps", tip)
            _verify(db, obj["refs"])
            return obj

    def fork(self, source, new, reason):
        with self._db(True) as db:
            require(
                not db.execute("SELECT 1 FROM heads WHERE name=?", (new,)).fetchone(),
                "分支已存在",
            )
            item = _get(db, "steps", source)
            return _insert(
                db,
                new,
                source,
                item["refs"],
                item["state"],
                reason,
                "分支",
                source,
                live=not _balance(db)["archive"],
            )

    def rollback(self, branch, expected, target, reason):
        with self._db(True) as db:
            _at(db, branch, expected)
            cursor = expected
            while cursor and cursor != target:
                cursor = _get(db, "steps", cursor)["previous"]
            require(cursor and cursor != expected, "只能回退到本分支祖先")
            old = _get(db, "steps", cursor)
            return _insert(
                db,
                branch,
                expected,
                old["refs"],
                old["state"],
                reason,
                "回退",
                target,
                live=not _balance(db)["archive"],
            )

    def resume(self, branch, expected, *, runtime, required, artifacts=None):
        """只有同一运行协议、完备状态和已复核对象才可续跑。"""
        with self._db() as db:
            cur = _at(db, branch, expected)
            s = cur["state"]
            declared = _get(db, "versions", cur["refs"]["X"])["payload"].get("required_state", [])
            required = set(required) | set(declared)
            require(
                s.get("complete") is True
                and required
                and all(s.get(k) is not None for k in required),
                "恢复状态不全，拒绝精确续跑",
            )
            require(s.get("runtime") and runtime == s["runtime"], "运行环境不匹配")
            _verify(db, cur["refs"], live=True)
            for ref, digest in s.get("artifacts", {}).items():
                require(
                    artifacts and ref in artifacts and checksum(artifacts[ref]) == digest,
                    "恢复对象缺失或损坏",
                )
            require(_executable(db)["remaining"] > 0, "预算耗尽")
            return s

    def reserve(self, ticket, branch, expected, amount):
        require(ticket and type(amount) is int and amount > 0, "额度应为正整数")
        with self._db(True) as db:
            account = _executable(db)
            cur = _at(db, branch, expected)
            _verify(db, cur["refs"], live=True)
            require(amount <= account["remaining"], "额度不足")
            require(
                not db.execute("SELECT 1 FROM claims WHERE ticket=?", (ticket,)).fetchone(),
                "重复票据，先对账",
            )
            db.execute(
                "INSERT INTO claims(ticket,branch,base,amount) VALUES (?,?,?,?)",
                (ticket, branch, expected, amount),
            )
        return ticket

    def settle(self, ticket, spent, receipt, refs, state):
        """回执、实际开销、恢复点同一事务提交。暂停时只允许已发生请求对账。"""
        require(type(spent) is int and spent >= 0 and receipt, "回执或费用无效")
        with self._db(True) as db:
            row = db.execute(
                "SELECT branch,base,amount,spent,receipt,result FROM claims WHERE ticket=?",
                (ticket,),
            ).fetchone()
            require(row, "未知票据")
            branch, base, reserved, cost, old, result = row
            if result:
                doc = _get(db, "steps", result)
                require(
                    (spent, receipt, refs, state) == (cost, old, doc["refs"], doc["state"]),
                    "回执冲突",
                )
                return result
            require(
                _tip(db, branch) == base and spent <= reserved,
                "父状态冲突或超出预留，须对账",
            )
            require(
                not db.execute("SELECT 1 FROM claims WHERE receipt=?", (receipt,)).fetchone(),
                "重复回执",
            )
            predecessor = _get(db, "steps", base)["refs"]
            require(
                all(refs.get(k) == predecessor[k] for k in "PDEX"),
                "运行中不得更换问题、数据、工程或实验协议",
            )
            new = _insert(db, branch, base, refs, state, ticket, "回执", live=True)
            db.execute(
                "UPDATE claims SET spent=?,receipt=?,result=? WHERE ticket=?",
                (spent, receipt, new, ticket),
            )
            return new

    def eligible(self, identities):
        """按来源实体摘要核对资格，用于新终评，不接受文件名或改名后的别名。"""
        with self._db() as db:
            return bool(identities) and not any(
                db.execute(
                    "SELECT 1 FROM facts WHERE kind='exposed' AND subject=?", (v,)
                ).fetchone()
                for v in identities
            )

    def history(self, branch):
        with self._db() as db:
            tip = _tip(db, branch)
            rows = []
            while tip:
                entry = _get(db, "steps", tip)
                rows.append(
                    {
                        "tip": tip,
                        "action": entry["action"],
                        "reason": entry["reason"],
                        "source": entry["source"],
                        "branch": entry["branch"],
                    }
                )
                tip = entry["previous"]
            return rows

    def restore_program(self, branch, tip, destination, task):
        """从完整的本地确定性进化状态恢复原票据。目标必须是新目录，不能恢复已揭晓的终评。"""
        from .program_evolution import _archive_path

        state = self.resume(branch, tip, runtime=task.fingerprint, required=["program_archive"])
        archive = state["program_archive"]
        require(
            archive["task"] == task.name
            and archive["fingerprint"] == task.fingerprint
            and archive["final"] is None
            and len(archive["batches"]) < archive["generations"],
            "任务、进度或终评状态不支持精确续跑",
        )
        path = _archive_path(Path(destination), archive["run_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=False, mode=0o600)
        db = sqlite3.connect(path)
        try:
            with db:
                db.execute("CREATE TABLE archive(id INTEGER PRIMARY KEY, state TEXT NOT NULL)")
                db.execute("INSERT INTO archive VALUES(1,?)", (encode(archive),))
        finally:
            db.close()
        return path

    def verify(self):
        with self._db() as db:
            require(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "账本损坏")
            for (ref,) in db.execute("SELECT id FROM versions"):
                _get(db, "versions", ref)
            for (tip,) in db.execute("SELECT id FROM steps"):
                d = _get(db, "steps", tip)
                _verify(db, d["refs"])
                for r in ("previous", "source"):
                    if d[r]:
                        _get(db, "steps", d[r])
            for name, tip in db.execute("SELECT name,tip FROM heads"):
                require(_get(db, "steps", tip)["branch"] == name, "指针损坏")
            require(_balance(db)["remaining"] >= 0, "预算错误")
            return dict(
                db.execute("SELECT json_extract(body,'$.kind'),COUNT(*) FROM versions GROUP BY 1")
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger")
    p.add_argument(
        "command",
        choices=[
            "status",
            "verify",
            "history",
            "replay",
            "fork",
            "rollback",
            "version",
        ],
    )
    p.add_argument("args", nargs="*")
    a = p.parse_args()
    print(json.dumps(getattr(Ledger(a.ledger), a.command)(*a.args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
