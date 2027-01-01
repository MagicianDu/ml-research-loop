"""裁判。切分数据、打分、比较、防作弊，并登记验收数据被看过几次。"""

from __future__ import annotations

import re
import sqlite3
import time
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import RLock

import numpy as np
import pandas as pd
from scipy import stats

from .board import Board, cast, types_of
from .newpart import roomy
from .parts import blend, digest, fit, make, segment
from .problem import countdown, farthest
from .profile import segments
from .table import TableError, as_time, step_of
from .workers import WorkerDown

ALPHA = 0.10


class JudgeError(RuntimeError):
    """裁判自检没有通过，不能继续。"""


def pick(scores, close=0.002):
    """选误差最小的。相差不到 close 就当一样好，选排在前面的。"""
    best = min(loss for _, loss in scores)
    return next(name for name, loss in scores if loss <= best * (1 + close))


def columns_of(vocab):
    """从 vocab 里只取：用哪些列、各是数字还是文字、数字列分开看时有哪几档。类别的编号不要，那要按新的记录重编。

    数字列只记最小的 12 个取值。也按新的记录重记的话，原来的取值可能被挤出去，没见过的中间值也会换一边。
    """
    return {"types": vocab.get("types"), "levels": dict(vocab.get("levels", {})), "columns": {c: None if kinds is None else [] for c, kinds in vocab["columns"].items()}}


class Register:
    """跨项目登记验收数据。按行登记，重跑、改名、新建项目都不会清零。"""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS seen(row TEXT, look TEXT, PRIMARY KEY(row, look))")

    def look(self, rows, look):
        """登记一次查看，返回其中已被看过的比例和次数（不含本次）。"""
        rows = [str(r) for r in rows]
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            counts = []
            for start in range(0, len(rows), 500):
                part = rows[start:start + 500]
                marks = ",".join("?" * len(part))
                got = dict(db.execute(f"SELECT row, COUNT(*) FROM seen WHERE look<>? AND row IN ({marks}) GROUP BY row",
                                      [look, *part]))
                counts += [got.get(r, 0) for r in part]
            db.executemany("INSERT OR IGNORE INTO seen VALUES (?,?)", [(r, look) for r in rows])
        counts = np.array(counts or [0])
        return {"share": float((counts > 0).mean()), "times": int(np.ceil(counts.mean() - 1e-9))}


class Judge:
    def __init__(self, frame, problem, *, register=None, parts=None, seed=0, workers=None, reserve=True, layers=2, like=None):
        """reserve 为假时不再留验收数据：只在验收做完以后，用全部记录继续改进时使用。

        layers 为 3 时，从练习里再切出一层“复核”，只在定稿时打一次分。不够分就退回两层，并把 thin 记为真。
        like 是选出办法的那位裁判的 vocab，只重学时给：用哪些列、各是数字还是文字、数字列分几档都照它，不看整张表重新认。
        """
        if layers not in (2, 3):
            raise JudgeError(f"裁判只能分两层或三层，不能分 {layers} 层。")
        problem.check(frame)
        self.like = None if like is None else columns_of(like)
        self._made, self.workers = {"frame": frame, "problem": problem, "seed": seed, "reserve": reserve, "layers": layers, "like": self.like}, workers
        self.reserve, self._third = reserve, layers == 3 and reserve
        self._name = "judge-" + uuid.uuid4().hex
        if workers is not None:
            weakref.finalize(self, workers.forget, self._name)
        self.problem, self.register, self.seed = problem, register, seed
        self.parts = parts if parts is not None else {}
        p = problem
        self.notes = []
        if p.time and p.wait:
            frame = self._ripe(frame)
        whole, frame = frame, frame[frame[p.target].notna()].reset_index(drop=True)
        if p.time:
            stamps = as_time(frame[p.time])
            if stamps is None:
                raise TableError(f"“{p.time}”这一列看不出是日期。")
            frame = frame[stamps.notna()].reset_index(drop=True)
            frame = frame.iloc[np.argsort(as_time(frame[p.time]).to_numpy(), kind="stable")].reset_index(drop=True)
        self._all = self.context = frame
        if p.time and p.wait and p.soon:
            # 最近几期还没有结果，但读数已经有了：不拿来打分，给新表算结果时要用上
            times = as_time(whole[p.time])
            self.context = whole[times.notna()].iloc[np.argsort(times[times.notna()].to_numpy(), kind="stable")].reset_index(drop=True)
        self._lock, self._trials, self._settled = RLock(), {}, {}
        self.fits, self.seconds, self.cpu = 0, 0.0, 0.0
        self._split()
        self._censor_note()

    def _ripe(self, frame):
        """结果要等很久才知道时，最近几期往往只填了已经发生的，没发生的还空着。这几期不能学，也不能打分。"""
        p, times = self.problem, as_time(frame[self.problem.time])
        if times is None or p.kind not in ("class", "rank"):
            return frame
        blank, unit = frame[p.target].isna(), step_of(times)[1] or 30.44 * 86400
        hole = blank & (times > times.max() - pd.Timedelta(seconds=p.wait * unit))
        early = ~blank & (times >= times[hole].min()) if hole.any() else blank & False
        if not early.any() or frame[p.target][early].nunique() > 1:
            return frame
        self.notes.append(f"最近一段日子里，有答案的 {int(early.sum())} 行全是“{frame[p.target][early].iloc[0]}”，因为其余的还不知道结果。这些行没有拿来学，也没有拿来打分。")
        return frame.assign(**{p.target: frame[p.target].where(~early)})

    def alike(self, other):
        """同一张表、同样的切法，但用哪些列、各是数字还是文字、数字列分几档，都照 other。线索另抄一份，学到什么都不写回去。"""
        return Judge(**{**self._made, "like": other.vocab}, register=self.register, parts={**self.parts, **other.parts}, workers=self.workers)

    @property
    def hidden(self):
        """练习时没给看的有多少条。三层时包括复核、验收，和复核让出来的那几期。"""
        return len(self._all) - self.dev.n

    # ---- 切分 ----
    def _split(self):
        p, frame = self.problem, self._all
        n = len(frame)
        self.layers, self.edge, self.review_mask, self.review_block = 2, None, np.zeros(n, bool), np.empty(0, int)
        columns = self.like and self.like["columns"]
        known = {k: self.like[k] for k in ("types", "levels") if self.like and self.like[k]}  # 计算进程也照这样另建，两边才一样
        if p.time:
            probe = Board(frame, p)
            t = probe.t
            periods = np.unique(t)
            # 每一期里有很多人或物时，期数少一些也能比出高下
            wide = p.kind in ("class", "rank") and n / len(periods) >= 40
            least = 5 if wide else 12
            if len(periods) < least:
                raise TableError(f"只有 {len(periods)} 个时间点，至少要 {least} 个才能看出有没有进步。")
            cut = int(np.quantile(t, 0.8, method="higher"))
            cut = min(cut, int(t.max()) - p.span + 1) if self.reserve else int(t.max()) + 1
            head = cut - int(periods[0])
            if head < (1.5 if wide else 4) * (p.lead + p.span):
                raise TableError(f"历史太短：要提前 {p.lead} 期、一次看 {p.span} 期，至少需要 {5 * (p.lead + p.span)} 期的记录。")
            self.vocab = {**probe._vocab(frame[t < cut], columns), "anchor": 0, **known}
            offset = int(round((as_time(frame[p.time]).min() - pd.Timestamp(self.vocab["start"])).total_seconds()))
            assert offset == 0
            self.vocab["anchor"] = cut
            self.final_mask = t >= cut
            self.dev = Board(frame[~self.final_mask], p, vocab=self.vocab, parts=self.parts)
            dt = self.dev.t
            width = max(p.span, int(round(0.11 * head / p.span)) * p.span)
            folds = []
            for k in range(4, 0, -1):
                begin, end = cut - k * width, cut - (k - 1) * width
                train = np.flatnonzero(dt <= begin - p.lead)
                val = np.flatnonzero((dt >= begin) & (dt < end))
                if len(train) >= max(30, 0.15 * len(dt)) and len(val) >= 5:
                    folds.append((train, val))
            if len(folds) < 2:
                raise TableError("历史太短，不够反复测试。请提供更长时间的记录。")
            self.folds = folds
            season = self.dev.seasons[0] if self.dev.seasons else 1
            size = max(p.span, season if width * len(folds) >= 10 * season else 1)
            # “往后 30 天会不会坏”，今天和明天的答案几乎是同一件事。按半个窗口分块，相邻两块还有重叠，在 compare 里再补上
            half, plain = -(-(p.wait + 1) // 2) if p.wait else 1, size
            size, self.overlap = max(size, half), size < p.wait + 1 and p.wait > 0
            self.block_of = (dt - cut) // size
            self.block_near = (dt - cut) // plain
            self.final_block = (t[self.final_mask] - cut) // size
            self.cut = cut
            if self._third:
                self._carve(probe, width, size, plain)
        else:
            rng = np.random.default_rng(self.seed + 11)
            entity, self.overlap = self._entity(frame), False
            probe = Board(frame, p)
            y = probe.y
            if entity is None:
                entity = np.arange(n)
            self.grouped = len(np.unique(entity)) < n
            names = rng.permutation(np.unique(entity))
            label = {e: float(np.mean(y[entity == e])) for e in names} if self.grouped else dict(zip(range(n), y))
            ranked = sorted(names, key=lambda e: label[e])
            # 按结果大小分层抽样，保证每一份里各种情况的比例接近
            final = set()
            for start in range(0, len(ranked) if self.reserve else 0, 5):
                group = ranked[start:start + 5]
                final.add(group[int(rng.integers(len(group)))])
            self.final_mask = np.array([e in final for e in entity])
            rest = [e for e in ranked if e not in final]
            if self._third:
                rest = self._draw(probe, entity, rest, rng)
            mine = ~(self.final_mask | self.review_mask)
            dev = frame[mine]
            if self.layers == 3:
                known["types"] = types_of(dev, p)
                dev = cast(dev, known["types"])
            self.vocab = {**Board(dev, p)._vocab(dev, columns), **known}
            self.dev = Board(dev, p, vocab=self.vocab, parts=self.parts)
            own = entity[mine]
            folds = []
            for repeat in range(2 if len(dev) < 1500 else 1):
                slot = {}
                for start in range(0, len(rest), 5):
                    group = rest[start:start + 5]
                    slot.update(zip(group, rng.permutation(5)[: len(group)]))
                where = np.array([slot[e] for e in own])
                folds += [(np.flatnonzero(where != f), np.flatnonzero(where == f)) for f in range(5)]
            self.folds = folds
            self.block_of = pd.factorize(own)[0]
            self.final_block = pd.factorize(entity[self.final_mask])[0]
        self.val = np.concatenate([v for _, v in self.folds])
        self.fold_of = np.concatenate([np.full(len(v), i) for i, (_, v) in enumerate(self.folds)])
        ok = np.isfinite(self.dev.y)
        self.folds = [(tr[ok[tr]], va) for tr, va in self.folds]
        self.thin = self._third and self.layers == 2
        if self.thin:
            self.review_block = np.empty(0, int)

    def _carve(self, probe, width, size, plain):
        """最靠后的一段练习改作复核，凑不够 4 块就取两段；练习至少留两段。切不出来就什么都不动，照两层来。

        结果要过几期才知道时，练习最后几期的答案说的就是接下来几期里的事。复核让出这几期，谁也不用，免得练习的答案把复核的事说出去。
        “还能用多少天”这种倒计时，每一行都写着哪天坏，要让到说得最远的那一行以后。
        """
        t, p = probe.t, self.problem
        whole = {edge: [(train, val) for train, val in self.folds if self.dev.t[val].max() < edge] for edge in (self.cut - width, self.cut - 2 * width)}
        edges = [edge for edge, folds in whole.items() if len(folds) >= 2]
        seconds = self.vocab["seconds"]
        unit = countdown(p, self._all[t < edges[-1]], seconds) if edges else 0
        if unit == np.inf:  # 知道是倒计时，却量不出它的 1 等于几期，也就不知道该让几期
            return
        if unit:  # 倒计时要让几期，看了答案才知道。一段够不够也看答案的话，切在哪里就把复核的内容说出去了，所以直接按最多的取
            edges = edges[-1:]
        for edge in edges:
            early, folds = self._all[t < edge], whole[edge]
            start = edge + p.wait
            if unit:
                start = max(start, int(np.ceil(round(farthest(p, early, unit, seconds), 6))) + 1)
            mask = (t >= start) & (t < self.cut)
            rows = np.flatnonzero(mask)
            if self._apart(probe, rows, (t[rows] - start) // size) >= 4:
                break
        else:
            return
        if early[p.target].nunique() < 2:  # 只剩一种结果，没有东西可学
            return
        types = types_of(early, p)
        vocab = {**probe._vocab(cast(early, types)), "anchor": edge, "types": types}
        if vocab["classes"] != self.vocab["classes"]:  # 有一类到复核才第一次出现，练习学不到它，复核和验收会悄悄丢掉这些行
            return
        dev = Board(early, p, vocab=vocab, parts=self.parts)
        if not np.array_equal(dev.t, self.dev.t[:dev.n]):  # 少了最后几期，每期多长就认得不一样，“第几期”对不上
            return
        self.vocab, self.dev, self.folds = vocab, dev, folds  # 练习是原来的前面一截，行号不变
        self.block_of, self.block_near = (dev.t - edge) // size, (dev.t - edge) // plain
        self.review_mask, self.layers, self.edge = mask, 3, edge

    def _draw(self, probe, entity, rest, rng):
        """没有时间列时，从验收挑剩的对象里再每 5 个抽 1 个作复核。不够 50 个可比的单位，或把哪一类抽光了，就当没抽过。返回留给练习的对象。"""
        before = rng.bit_generator.state
        drawn = {group[int(rng.integers(len(group)))] for group in (rest[i:i + 5] for i in range(0, len(rest), 5))}
        mask = np.array([e in drawn for e in entity])
        y = self._all[self.problem.target]
        least = 2 if probe.vocab["classes"] is None else y[~self.final_mask].nunique()
        if self._apart(probe, np.flatnonzero(mask), pd.factorize(entity[mask])[0]) < 50 or y[~(self.final_mask | mask)].nunique() < max(2, least):
            rng.bit_generator.state = before
            return rest
        self.review_mask, self.layers = mask, 3
        return [e for e in rest if e not in drawn]

    def _apart(self, probe, rows, block):
        """这些行拿来复核，有多少个可比的单位（时间题就是多少块）。"""
        self.review_block = block
        count = len(np.unique(self._units(rows, probe, None))) if self.problem.kind == "rank" else len(rows)
        return len(np.unique(self.blocks(np.arange(len(rows)), count, "review")))

    def _entity(self, frame):
        """同一个对象出现多次时，整体放在同一份里，避免用它自己的记录猜它自己。"""
        for c in frame.columns:
            if c != self.problem.target and re.search(r"编号|代码|客户|用户|设备|(^|_)id$|code|user|customer", str(c), re.I):
                share = frame[c].nunique() / max(1, len(frame))
                if 0.02 < share < 0.98 and frame[c].notna().all():
                    self.notes.append(f"同一个“{c}”的记录会放在一起测试。")
                    return pd.factorize(frame[c])[0]
        return None

    def _censor_note(self):
        p = self.problem
        if p.kind == "stock":
            share = float(self.dev.capped.mean())
            if share > 0:
                self.notes.append(f"有 {share:.0%} 的记录卖断了货。这些天的真实需求是估计出来的。")
            elif not p.soldout:
                self.notes.append("成绩按记录的销量计算。如果经常卖断货，建议会偏少。")

    # ---- 打分 ----
    def share(self):
        return min(1.0, self.problem.capacity / max(1, self.problem.pool or self.problem.capacity))

    def _units(self, idx, board, blocks):
        """名单类问题按“一次挑选”为单位打分，名单长度随人数等比例缩放。"""
        need = max(40, int(np.ceil(8 / self.share())))
        if board.t is not None:
            order = np.argsort(board.t[idx], kind="stable")
            t = board.t[idx][order]
            unit, current, count, last = np.empty(len(idx), int), 0, 0, None
            for i, v in enumerate(t):
                if v != last and count >= need:
                    current, count = current + 1, 0
                unit[order[i]] = current
                count, last = count + 1, v
            return unit
        order = np.random.default_rng(5).permutation(len(idx))
        unit = np.empty(len(idx), int)
        unit[order] = np.arange(len(idx)) // need
        return np.minimum(unit, max(0, len(idx) // need - 1))

    def rows(self, pred, board, idx, fold=None):
        """每个打分单位的损失。越小越好，平均值就是总成绩。"""
        p, y = self.problem, board.y[idx]
        if p.kind == "number":
            return np.abs(y - pred)
        if p.kind == "stock":
            return p.under * np.maximum(y - pred, 0) + p.over * np.maximum(pred - y, 0)
        if p.kind == "class":
            return -np.log(np.clip(pred[np.arange(len(y)), y.astype(int)], 1e-4, 1))
        fold = np.zeros(len(idx), int) if fold is None else fold
        lost, total = [], []
        jitter = np.random.default_rng(3).random(len(y)) * 1e-9
        for f in np.unique(fold):
            here = np.flatnonzero(fold == f)
            unit = self._units(idx[here], board, None)
            for u in np.unique(unit):
                rows = here[unit == u]
                value = y[rows][np.argsort(-(pred[rows] + jitter[rows]), kind="stable")]
                caught = 0.0
                for near in (0.7, 0.85, 1.0, 1.2, 1.4):
                    size = np.clip(self.share() * near * len(rows), 1, len(rows))
                    whole = int(size)
                    caught += (value[:whole].sum() + (value[whole] * (size - whole) if whole < len(rows) else 0)) / 5
                worth = np.maximum(value, 0).sum()
                lost.append(worth - caught)
                total.append(worth)
        return np.array(lost) / max(np.mean(total), 1e-12)

    def blocks(self, idx, count, final=False):
        """每个打分单位属于哪一块。同一块里的输赢多半是同一件事，只算一次。final 为 "review" 时取复核的块。"""
        block = self.review_block if final == "review" else self.final_block if final else self.block_of
        if count == len(idx):
            return block[idx]
        if not self.overlap:
            return np.arange(count)
        # 名单类问题一天（或几天）打一次分，按先后排好，所以第几个单位就对应第几段日子
        days = np.sort(block[idx])
        return days[(np.arange(count) * len(days) // count)]

    def compare(self, old, new, blocks, tries=1, strict=True):
        """成块配对比较。同时试得越多，门槛越高。"""
        overlap = self.overlap and strict
        diff = old - new
        size = np.bincount(np.unique(blocks, return_inverse=True)[1])
        total = np.bincount(np.unique(blocks, return_inverse=True)[1], diff)
        base = max(float(old.mean()), 1e-12)
        gain, m = float(diff.mean()), len(size)
        if m < 3 or m < 4 and overlap:
            return {"gain": gain / base, "low": -np.inf, "high": np.inf, "better": False, "blocks": m, "tries": tries}
        err = float(np.sqrt(m / (m - 1) * ((total - gain * size) ** 2).sum()) / size.sum())
        free = m - 1
        if overlap:  # 相邻两块的结果窗口还有一半重叠，真正独立的只有一半
            err, free = err * np.sqrt(2), max(2, m / 2 - 1)
        reach = stats.t.ppf(1 - ALPHA / max(1, tries), free) * err
        return {"gain": gain / base, "low": (gain - reach) / base, "high": (gain + reach) / base,
                "better": bool(gain - reach > 0 and gain / base > 5e-4), "blocks": m, "tries": tries}

    # ---- 计算 ----
    def task(self, name, *args):
        """能交给独立进程做的计算。"""
        if name == "fold":
            recipe, f, fast = args
            train, val = self.folds[f]
            if fast and len(train) > 6000:
                train = train[-6000:] if self.problem.time else np.random.default_rng(1).choice(train, 6000, False)
            return fit(recipe, self.dev, train).predict(self.dev, val)
        from .diagnose import overfit, useless

        return {"useless": useless, "overfit": overfit}[name](self, *args)

    def call(self, name, *args):
        """有计算进程就交出去，没有或中途退出就在这里算。结果完全一样。"""
        if self.workers is not None:
            try:
                paths = {}
                used = args[0]["use"] if "use" in args[0] else []
                for part in [b for b in used if b in self.parts]:
                    self.dev.block(part)
                    raw = self.dev._cache[part]
                    paths[part] = self.workers.share(f"{self._name}-{part.replace(':', '-')}", (self.parts[part], raw))
                job = {"judge": self.workers.share(self._name, self._made), "parts": paths, "task": name, "args": args}
                result, cpu = self.workers.call(job)
                with self._lock:
                    self.cpu += cpu
                return result
            except WorkerDown:
                pass
        begin = time.thread_time()
        try:
            return self.task(name, *args)
        finally:
            with self._lock:
                self.cpu += time.thread_time() - begin

    # ---- 试一个版本 ----
    def trial(self, recipe, fast=False):
        """只用开发数据。返回样外预测和成绩；验收数据不参与。"""
        name = (digest(recipe), fast)
        with self._lock:
            if name in self._trials:
                return self._trials[name]
        begin = time.perf_counter()
        if "members" in recipe:
            outs = [self.trial(m, fast) for m in recipe["members"]]
            idx, fold = outs[0]["idx"], outs[0]["fold"]
            groups = segment(self.dev, recipe["by"])[idx] if recipe["model"] == "switch" else None
            pred = blend(recipe, [o["pred"] for o in outs], groups)
            cost = 0.0
        else:
            folds = [len(self.folds) - 1] if fast else list(range(len(self.folds)))
            if self.workers is not None and len(folds) > 1:
                with ThreadPoolExecutor(len(folds)) as pool:
                    pred = list(pool.map(lambda f: self.call("fold", recipe, f, fast), folds))
            else:
                pred = [self.call("fold", recipe, f, fast) for f in folds]
            idx = np.concatenate([self.folds[f][1] for f in folds])
            pred, fold = np.concatenate(pred), np.concatenate([np.full(len(self.folds[f][1]), f) for f in folds])
            cost = time.perf_counter() - begin
            with self._lock:
                self.fits += len(folds)
                self.seconds += cost
        loss = self.rows(pred, self.dev, idx, fold)
        out = {"idx": idx, "fold": fold, "pred": pred, "rows": loss, "loss": float(loss.mean()), "seconds": cost,
               "recipe": recipe, "id": name[0]}
        with self._lock:
            self._trials[name] = out
        return out

    def versus(self, old, new, tries=1):
        # 演化里从宽、验收时从严。误收一个版本，后面还有验收把关；错过一个真进步，就找不回来了
        n = len(old["rows"])
        if self.overlap:
            return self.compare(old["rows"], new["rows"], self.block_near[old["idx"]] if n == len(old["idx"]) else np.arange(n), tries, strict=False)
        return self.compare(old["rows"], new["rows"], self.blocks(old["idx"], n), tries)

    # ---- 定稿 ----
    def _open(self, frame):
        """带着没公开的记录的表。编号都照练习的来，另抄一份：在这张表上临时学到的东西，不能写回练习用的那份。"""
        for name in self.dev.available():
            self.dev.block(name)
        for name in segments(self.dev):
            segment(self.dev, name)
        vocab = {k: dict(v) if isinstance(v, dict) else v for k, v in self.vocab.items()}
        return Board(frame, self.problem, vocab=vocab, parts=self.parts)

    def settle(self, candidates, look):
        """拿复核数据给锁定的候选打分，选误差最小的。candidates 是 [(名字, 配方)]，简单的排前面；look 是哪一次定稿。

        一次定稿只打一次分：同一组再来，给的还是原来的结果；换一组就不给。候选全都跑不成时，chosen 是空的。
        """
        if self.layers != 3:
            raise JudgeError("这位裁判手里没有复核数据，不能用它来选。")
        locked = sorted((name, digest(recipe)) for name, recipe in candidates)
        with self._lock:
            kept = self._settled.setdefault(look, {"locked": locked})
        if kept["locked"] != locked:
            raise JudgeError("复核数据只打一次分，候选已经锁定，不能再换。")
        if "out" in kept:
            return kept["out"]
        seen = self.register.look(self.fingerprints("review"), look) if self.register else {"share": 0.0, "times": 0}
        board, review = self._open(self._all[~self.final_mask]), self.review_mask[~self.final_mask]
        train = np.flatnonzero(~review if board.t is None else board.t <= self.edge - self.problem.lead)
        train = train[np.isfinite(board.y[train])]
        idx = np.flatnonzero(review & np.isfinite(board.y))
        scores, failed = {}, {}
        for name, recipe in candidates:
            try:
                with roomy():
                    scores[name] = float(self.rows(fit(recipe, board, train).predict(board, idx), board, idx).mean())
                if not np.isfinite(scores[name]):
                    raise ValueError("有些行没有给出答案")
            except Exception as exc:  # noqa: BLE001  一个候选跑不成，只去掉它，不能拖垮整题
                scores[name], failed[name] = np.inf, str(exc) or type(exc).__name__
        kept["out"] = {"scores": scores, "failed": failed, "chosen": pick(list(scores.items())) if len(failed) < len(scores) else None, "rows": int(len(idx)), "seen": seen}
        return kept["out"]

    # ---- 验收 ----
    def _full(self):
        with self._lock:
            if not hasattr(self, "_whole"):
                self._whole = self._open(self._all) if self.layers == 3 else Board(self._all, self.problem, vocab=self.vocab, parts=self.parts)
            return self._whole

    def fingerprints(self, which="final"):
        p = self.problem
        names = [*p.keys, p.time, p.target] if p.time else [c for c in self._all.columns if c not in p.drop]
        part = self._all.loc[self.review_mask if which == "review" else self.final_mask, sorted(names, key=str)].astype(str)
        return pd.util.hash_pandas_object(part, index=False).map(lambda v: f"{v:016x}").tolist()

    def rehearse(self, recipe):
        """交付前的彩排：像真正使用时那样，用手里的全部记录学一遍，再答一批，只看跑不跑得动，不算成绩。

        练习时每次只用一部分记录。大模型写的办法可能在练习里没事，记录一多就超出内存或时间，那样交给用户就是一用就报错。
        内存按练习时的上限卡，真正使用时上限更宽，留出余地给以后越来越多的记录。
        """
        board = self.dev
        size = max(1, min(board.n, max(int(self.final_mask.sum()), board.n // 5)))
        order = np.argsort(board.t, kind="stable") if board.t is not None else np.random.default_rng(0).permutation(board.n)
        fit(recipe, board, np.flatnonzero(np.isfinite(board.y))).predict(board, np.sort(order[-size:]))

    def replay(self, recipe):
        """重演最早那段考题：只给截至那天的表，编号、整理办法、线索全部从头来过，再学再考。返回 (原来的误差, 重演的误差)。

        平时的线索是在整张开发表上一次算好的。哪一处不小心用到了以后才有的信息，成绩就会虚高，而且越早的考段虚高得越多。重演一遍就露馅。
        """
        if self.dev.t is None:
            return None
        train, val = self.folds[0]
        until = int(np.searchsorted(self.dev.t, self.dev.t[val].max(), side="right"))
        frame = self.dev.frame.iloc[:until]
        board = Board(frame, self.problem, vocab={**self.dev._vocab(frame), **{k: self.vocab[k] for k in ("classes", "step", "seconds", "start", "anchor") if k in self.vocab}}, parts=self.parts)
        with roomy():
            pred = fit(recipe, board, train).predict(board, val)
        trial = self.trial(recipe)
        old = trial["pred"][trial["fold"] == 0]
        return tuple(float(self.rows(x, self.dev, val).mean()) for x in (old, pred))

    def accept(self, recipe, others, look):
        """打开验收数据。others 是用来对照的版本，一起只算看一次。

        新做法（layers 给的是 3，数据少退回两层也算）里，对照的几项跑不成就跳过，原因记进 failed；选定的那一版自己跑不成，说成大白话再抛出来。"""
        if not self.reserve:
            raise JudgeError("这位裁判手里没有留验收数据，不能给验收成绩。")
        seen = self.register.look(self.fingerprints(), look) if self.register else {"share": 0.0, "times": 0}
        board = self._full()
        final = self.final_mask
        idx = np.flatnonzero(final)
        train = np.flatnonzero(~final if board.t is None else board.t <= self.cut - self.problem.lead)
        train = train[np.isfinite(board.y[train])]
        good = np.isfinite(board.y[idx])
        place = np.flatnonzero(good)
        idx = idx[good]
        out = {"seen": seen, "rows": int(len(idx)), "versus": {}, "lost": {}, "guess": {}}
        if self._third:
            out["failed"] = {}
        try:
            with roomy():
                pred = fit(recipe, board, train).predict(board, idx)
            mine = self.rows(pred, board, idx)
            self._whole_answer(mine)
        except Exception as exc:
            if not self._third:
                raise
            raise JudgeError("选定的那一版在验收的记录上没跑成。可以在图上点另一版，选“就用这个版本”。") from exc
        block = self.blocks(place, len(mine), final=True)
        out["loss"] = float(mine.mean())
        for name, other in others.items():
            try:
                guess = self.current(board, idx) if other == "current" else fit(other, board, train).predict(board, idx)
                theirs = self.rows(guess, board, idx)
                self._whole_answer(theirs)
            except Exception as exc:  # noqa: BLE001  一项对照跑不成，只是不和它比，不能拖垮整题
                if not self._third:
                    raise
                out["failed"][name] = str(exc) or type(exc).__name__
                continue
            if other == "current" and self.problem.kind == "rank" and not np.isfinite(guess).any():
                out.setdefault("failed", {})[name] = "这一列在验收的记录上全是空的"  # 空着的会排在一起，比出来的输赢是假的
                continue
            out["lost"][name], out["guess"][name] = theirs, guess
            out["versus"][name] = {**self.compare(theirs, mine, block), "loss": float(theirs.mean())}
        if self.problem.kind == "rank":
            # 最简单的办法有时比随便挑还差，赢了它不算有用，还得赢过随便挑
            rng = np.random.default_rng(6)
            luck = np.mean([self.rows(rng.random(len(idx)), board, idx) for _ in range(30)], axis=0)
            out["versus"]["chance"] = {**self.compare(luck, mine, block), "loss": float(luck.mean())}
            # 用户手边最容易照做的：只看一列，从高到低挑。赢不了它，就该告诉用户不必用复杂的办法
            if self.handy():
                handy = self.handy()[0]
                guess = self.alone(board)[handy][idx]
                theirs = self.rows(guess, board, idx)
                out["one"], out["guess"]["one"] = handy, guess
                out["versus"]["one"] = {**self.compare(theirs, mine, block), "loss": float(theirs.mean())}
        out["pred"], out["idx"], out["board"] = pred, idx, board
        return out

    def _whole_answer(self, loss):
        """有些行没有答案，成绩就是空的，也算没跑成。旧做法不查。"""
        if self._third and not np.isfinite(loss).all():
            raise ValueError("有些行没有给出答案")

    @staticmethod
    def alone(board):
        """只看一列来挑：表里的每个数字列、事后列到做决定那一刻为止的读数，各按从高到低和从低到高排。"""
        out = {}
        for block in [b for b in ("raw", "late") if b in board.available()]:
            names, data, cats = board.block(block)
            for i in [i for i, c in enumerate(cats) if not c and np.isfinite(data[:, i]).any()]:
                for way, sign in (("从高到低", 1.0), ("从低到高", -1.0)):
                    value = sign * data[:, i].astype(float)
                    out[names[i], way] = np.where(np.isfinite(value), value, np.nanmin(value) - 1)
        return out

    def handy(self, useful=False):
        """哪一列单独用最准，从好到差排。只用开发数据挑，和别的版本一样，挑的时候看不到验收数据。useful 表示只要确实强过随便挑的。"""
        with self._lock:
            if "handy" in self._trials:
                return self._trials["handy"][useful]
        idx, fold = np.concatenate([v for _, v in self.folds]), np.concatenate([np.full(len(v), f) for f, (_, v) in enumerate(self.folds)])
        lost = {k: float(self.rows(v[idx], self.dev, idx, fold).mean()) for k, v in self.alone(self.dev).items()}
        rng = np.random.default_rng(6)
        luck = np.mean([self.rows(rng.random(len(idx)), self.dev, idx, fold).mean() for _ in range(10)])
        found = sorted(lost, key=lost.get)
        with self._lock:
            self._trials["handy"] = found, [k for k in found if lost[k] < 0.95 * luck]
        return self._trials["handy"][useful]

    def current(self, board, idx):
        """用户现在的做法。只有表里真有记录时才能比较。"""
        name = self.problem.current[4:]
        col = pd.to_numeric(board.frame[name], errors="coerce").to_numpy(float)[idx]
        return np.where(np.isfinite(col), col, np.nanmedian(col) if np.isfinite(col).any() else np.nan)

    # ---- 自检 ----
    def simple(self):
        """最简单的对照办法。"""
        p = self.problem
        if not p.time:
            return make("rule", form="level")
        form = "roll" if p.current == "rule:roll" else "same" if self.dev.seasons else "roll"
        if p.current != "rule:roll" and p.kind == "number" and len(self.dev.series_names) > 1:
            # 需求断断续续时，照近期的中位数估往往更准，对照用更强的那个才公平
            return min((make("rule", form=f) for f in (form, "median")), key=lambda r: self.trial(r)["loss"])
        return make("rule", form=form)

    def selfcheck(self):
        """先证明裁判靠得住，再开始演化。任何一项不过就停止。"""
        p, results = self.problem, []
        train, val = self.folds[-1]
        y = self.dev.y[val]
        if p.kind == "class":
            classes = len(self.vocab["classes"])
            perfect = np.eye(classes)[y.astype(int)]
            guess = np.tile(np.bincount(self.dev.y[train].astype(int), minlength=classes) / len(train), (len(val), 1))
        else:
            perfect, guess = y.astype(float), np.full(len(val), np.median(self.dev.y[train]))
        best, dull = (float(self.rows(v, self.dev, val).mean()) for v in (perfect, guess))
        results.append({"name": "完全答对的程序得分最好", "ok": best < dull or abs(dull) < 1e-9})
        if p.time:
            results.append({"name": "改掉未来的结果，不影响当时能算出的内容", "ok": self._blind()})
        results.append({"name": "结果被打乱后，不会误以为有进步", "ok": self._noise()})
        for r in results:
            if not r["ok"]:
                raise JudgeError(f"裁判自检没有通过：{r['name']}")
        return results

    def _blind(self, extra=()):
        """把决定时刻之后的答案换成乱数，特征必须一模一样。"""
        train, val = self.folds[-1]
        origin = self.dev.t[val] - self.dev.gap[val]
        first = val[origin == origin.min()]
        frame = self.dev.frame.copy()
        soon = (self.dev.t[val] - self.dev.fresh[val])[origin == origin.min()].min()
        rng = np.random.default_rng(9)
        for c in (self.problem.target, *self.problem.late):
            col = frame[c].to_numpy(copy=True)
            after = self.dev.t > (soon if c in self.problem.soon else origin.min())
            col[after] = rng.permutation(col[after])
            frame[c] = col
        other = Board(frame, self.problem, vocab=self.vocab, parts=self.parts)
        for b in [*self.dev.available(), *extra]:
            if not np.array_equal(self.dev.block(b)[1][first], other.block(b)[1][first], equal_nan=True):
                return False
        return True

    def _noise(self):
        train, val = self.folds[-1]
        train = train[-3000:]
        saved = self.dev.y.copy()
        other = Board(self.dev.frame, self.problem, vocab=self.vocab)
        rng = np.random.default_rng(4)
        other.y = rng.permutation(saved)
        use = [b for b in ("raw", "cal") if b in other.available()] or other.available()[:1]
        try:
            pred = fit(make("boost", use, params={"rounds": 60, "leaves": 8}), other, train).predict(other, val)
        except ValueError:
            return True
        if self.problem.kind == "class":
            classes = len(self.vocab["classes"])
            dull = np.tile((np.bincount(other.y[train].astype(int), minlength=classes) + 1) / (len(train) + classes), (len(val), 1))
        elif self.problem.kind == "rank":
            dull = np.zeros(len(val))
        else:
            dull = np.full(len(val), np.quantile(other.y[train], self.problem.under / (self.problem.under + self.problem.over)))
        a, b = self.rows(dull, other, val), self.rows(pred, other, val)
        return not self.compare(a, b, self.blocks(val, len(a)), tries=20)["better"]

    def suspicious(self):
        """只用决定时已知的列就几乎完美，多半是混进了答案。单列、两列合起来的情况都能发现。"""
        use = [b for b in ("raw",) if b in self.dev.available()]
        if not use:
            return []
        train, val = self.folds[-1]
        train = train[-4000:]
        base = make("boost", use, params={"rounds": 150, "rate": 0.1})
        if "pair" in self.dev.available():
            base["use"].append("pair")
        model = fit(base, self.dev, train)
        got = float(self.rows(model.predict(self.dev, val), self.dev, val).mean())
        if self.problem.kind == "class":
            dull = float(self.rows(np.tile(model.fallback, (len(val), 1)), self.dev, val).mean())
        elif self.problem.kind == "rank":
            return []
        else:
            dull = float(self.rows(np.full(len(val), model.fallback), self.dev, val).mean())
        if dull <= 0 or got > (0.02 if self.problem.kind == "class" else 0.06) * dull:
            return []
        harm = {}
        for c in [*self.dev.nums, *self.dev.cats]:
            names = [n for n in self.dev.block("raw")[0] if n == c] + [
                n for n in (self.dev.block("pair")[0] if "pair" in base["use"] else []) if c in re.split("[×÷]", n)]
            less = {**base, "without": names}
            try:
                harm[c] = float(self.rows(fit(less, self.dev, train).predict(self.dev, val), self.dev, val).mean())
            except ValueError:
                harm[c] = dull
        top = sorted(harm, key=lambda c: -harm[c])[:2]
        return [c for c in top if harm[c] > 2 * got]
