"""跨问题的经验：在相近的问题上，哪种改动有用。只存改动类型和成败，不存用户数据。"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path


def situation(info):
    size = "少" if info["rows"] < 1500 else "中" if info["rows"] < 20000 else "多"
    return {"kind": info["kind"], "time": int(info["time"]), "size": size}


class Experience:
    def __init__(self, path, *, frozen=False):
        self.path, self.frozen = Path(path), frozen
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS tried(project TEXT, kind TEXT, time INT, size TEXT, model TEXT,"
                       " move TEXT, better INT, gain REAL, PRIMARY KEY(project, model, move, gain))")

    def learn(self, project, where, model, move, better, gain):
        if self.frozen:
            return
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("INSERT OR IGNORE INTO tried VALUES (?,?,?,?,?,?,?,?)",
                       (project, where["kind"], where["time"], where["size"], model, move, int(better), float(gain)))

    def prior(self, project, where, model, move):
        """返回 (倍数, 说明)。越相近的问题分量越重；没有经验时倍数为 1。"""
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            rows = db.execute("SELECT kind,time,size,model,better FROM tried WHERE move=? AND project<>?",
                              (move, project)).fetchall()
        won = seen = 0.0
        for kind, time, size, own, better in rows:
            weight = (1.0 if kind == where["kind"] else 0.3) * (1.0 if time == where["time"] else 0.3) * (
                1.0 if size == where["size"] else 0.6) * (1.0 if own == model else 0.5)
            seen += weight
            won += weight * better
        # 贝塔先验：平均每三次改动有一次有用
        rate = (won + 1) / (seen + 3)
        text = f"在相近的问题上试过约 {seen:.0f} 次，{won / seen:.0%} 有用" if seen >= 2 else None
        return 3 * rate, text

    def size(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            return db.execute("SELECT COUNT(DISTINCT project), COUNT(*) FROM tried").fetchone()
