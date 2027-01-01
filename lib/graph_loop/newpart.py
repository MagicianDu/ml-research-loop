"""大模型写的新线索和专用办法：只在隔离环境里运行，通过检验后才进入算法库。

隔离环境不能联网、不能写临时目录以外的地方、不能读用户目录里的其他文件，也不能给下一次运行留话（不许用共享内存和信号量，不许分出别的进程）。
系统没有隔离工具时拒绝运行，不会退回到直接运行。
"""

from __future__ import annotations

import ast
import contextlib
import contextvars
import copy
import ctypes
import hashlib
import itertools
import json
import os
import pickle
import re
import select
import shutil
import stat
import struct
import subprocess
import sys
import sysconfig
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SANDBOX = "/usr/bin/sandbox-exec"
IMPORTS = {"numpy", "pandas", "math"}
LEARN = IMPORTS | {"scipy", "sklearn", "warnings", "itertools"}  # 专用办法要自己学，可以多用两个计算库
SECONDS, MEGABYTES, COLUMNS, CUTS = 120, 1500, 8, 300
WORDS = 6000  # 一次查询最多带回多少字
LONG, ROUNDS = 420, 64  # 专用办法每次运行的时限（秒）；一次运行里最多分多少批作答
BANNED = {"open", "eval", "exec", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr", "delattr",
          "input", "breakpoint", "memoryview"}


FILES = {"to_pickle", "to_csv", "to_parquet", "to_hdf", "to_excel", "to_sql", "load", "loadtxt", "genfromtxt", "save", "savez", "savez_compressed", "savetxt",
         "tofile", "fromfile", "memmap", "ctypeslib", "DataSource", "loadmat", "savemat"}


ROOM = contextvars.ContextVar("一个专用办法最多用多少内存（MB）", default=MEGABYTES)


@contextlib.contextmanager
def roomy(jobs=1):
    """真正作答时放宽内存。练习时十来个版本同时跑，每个只能用一点；作答时只跑选定的那个，而且要用全部记录，需要得更多。"""
    whole = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1048576
    mark = ROOM.set(max(MEGABYTES, int(whole * 0.35 / max(1, jobs))))
    try:
        yield
    finally:
        ROOM.reset(mark)


class PartError(ValueError):
    """新线索没有通过检验。"""


# 平时由主程序掐表。主程序被强行关掉时没人掐表了，程序要自己停，不能在用户的电脑上一直占着处理器
_GUARD = '''
import os, resource, sys, threading, time
resource.setrlimit(resource.RLIMIT_CPU, (int(sys.argv[2]), int(sys.argv[2]) + 5))
def _watch(owner=os.getppid()):
    while os.getppid() == owner: time.sleep(1)
    os._exit(1)
threading.Thread(target=_watch, daemon=True).start()
'''


# 分批作答的都从这里拿：主程序先送这一批，收到答案才送下一批。所以进程里只有这一批作答时已经知道的，再怎么翻也翻不出以后的。
# 新到的行接在原来的后面。类型、次序、在内存里怎么排，都和一次读进整张表再切出来的一样，不然加起来的数最后一位会不同
_FEED = '''
import json, os, pickle, struct, sys
import numpy as np, pandas as pd
_in, _back = os.fdopen(int(sys.argv[3]), "rb"), os.fdopen(int(sys.argv[4]), "wb")
for _end in (_in, _back): os.set_inheritable(_end.fileno(), False)
class _Take: read, readinto, readline = _in.read, _in.readinto, _in.readline  # 不给 peek：不然它想多读一点，就会一直等还没送来的下一批
job = pickle.load(_Take)
def _batches(empty):
    store = None
    while True:
        past = now = None
        try: start, piece, upto, sure, whole, now = pickle.load(_Take)
        except EOFError: return
        if piece is not None:
            if not start: store = piece
            else:
                size = upto if whole else len(store) if upto < len(store) else upto + upto // 4 + 64  # 装不下了就换个大一点的，空着的地方先放第一行
                if size != len(store):
                    keep = np.arange(size)
                    keep[start:] = 0
                    store = store.iloc[keep]
                for block, new in zip(store._mgr.blocks, piece, strict=True):
                    if new.ndim > 1: block.values[:, start:upto] = new
                    else: block.values = new._concat_same_type([block.values[:start], new, block.values[upto:]])
            past = store.iloc[:upto].reset_index(drop=True)
            if sure < upto: past.loc[sure:, job["blank"]] = empty
        yield past, now
def _answer(got, names=()):
    names = json.dumps(names).encode()
    _back.write(struct.pack("<qqq", *got.shape, len(names)) + names + got.tobytes())
    _back.flush()
'''


_RUNNER = _FEED + '''
space = {}
exec(compile(job["source"], "part", "exec"), space)
for past, now in _batches(np.nan):
    got = pd.DataFrame(space["part"](past, now))
    if len(got) != len(now): raise ValueError("返回的行数和输入不一致")
    _answer(got.apply(pd.to_numeric, errors="coerce").to_numpy(float), [str(c) for c in got.columns])
'''


_LEARNER = '''
import warnings
warnings.simplefilter("ignore")
''' + _FEED + '''
space = {}
exec(compile(job["source"], "program", "exec"), space)
knobs = {**{k: v[0] for k, v in space.get("KNOBS", {}).items()}, **job["knobs"]}
fit = space["fit"]
model = fit(job["train"].copy(), knobs) if fit.__code__.co_argcount > 1 else fit(job["train"].copy())
for past, now in _batches(None):
    got = np.asarray(space["predict"](model, job["train"].copy() if past is None else past, now), dtype=float)
    if len(got) != len(now): raise ValueError("返回的行数和输入不一致")
    _answer(got.reshape(len(now), -1))
'''

_LOOKER = '''
import json, pickle, sys, warnings
warnings.simplefilter("ignore")
import numpy as np, pandas as pd
box = sys.argv[1]
with open(box + "/in.pkl", "rb") as f: job = pickle.load(f)
space = {}
exec(compile(job["source"], "look", "exec"), space)
np.savez(box + "/out.npz", data=np.array([str(space["look"](job["history"]))]), names=np.array(["x"]))
'''

SHAPES = {"look": {"look": ["history"]}, "part": {"part": ["history", "rows"]}, "program": {"fit": ["history"], "predict": ["model", "history", "rows"]}}


def check(source, form="part"):
    """静态检查：只能有约定好的函数和少数允许的导入。"""
    room, allowed = (6000, IMPORTS) if form == "part" else (30000, LEARN)
    if not isinstance(source, str) or not 1 <= len(source) <= room:
        raise PartError(f"代码长度应在 1 到 {room} 字符之间")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise PartError(f"语法错误：{exc}") from exc
    found, plain = {}, (ast.Import, ast.ImportFrom)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            found[node.name] = [a.arg for a in node.args.args]
        elif form == "part" and not isinstance(node, plain) and not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            raise PartError("最外层只能放导入语句和函数")
    lack = [f"{name}({', '.join(args)})" for name, args in SHAPES[form].items() if name not in found or len(found[name]) < len(args) or form == "part" and found[name] != args]
    if lack:  # 一次说全，免得改了一处又被退回
        raise PartError(f"需要名为 {' 和 '.join(lack)} 的函数" + ("。你交的是查数据用的 look，查数据已经结束，这次要交的是能训练、能预测的办法" if form == "program" and "look" in found else ""))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] not in allowed for a in node.names):
            raise PartError("只能使用 " + "、".join(sorted(allowed)))
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] not in allowed:
            raise PartError("只能使用 " + "、".join(sorted(allowed)))
        if isinstance(node, ast.Name) and node.id in BANNED:
            raise PartError(f"不能使用 {node.id}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith(("__", "read_")) or node.attr in FILES):
            raise PartError(f"不能使用 {node.attr}")
        if form == "part" and isinstance(node, (ast.Global, ast.Nonlocal)):
            raise PartError("不能保存跨次调用的状态")
    return source


def knobs_of(source):
    """办法里留出来的选择：{名字: [默认值, 其他值…]}。由图来试，不再花大模型的用量。"""
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "KNOBS" for t in node.targets):
            try:
                got = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError) as exc:
                raise PartError("KNOBS 只能写成 {名字: [默认值, 其他值]}，值是数字、文字或 True/False") from exc
            if not isinstance(got, dict) or len(got) > 14 or not all(
                    isinstance(k, str) and isinstance(v, list) and 1 <= len(v) <= 6 and all(isinstance(x, (int, float, str, bool, type(None))) for x in v) for k, v in got.items()):
                raise PartError("KNOBS 最多 14 个，每个是 2 到 5 个值的列表，值是数字、文字或 True/False")
            return {k: v for k, v in got.items() if len(v) > 1}
    return {}


def look(source, judge, trial=None, seconds=SECONDS, most=WORDS):
    """按大模型写的查询在本机算一遍，只把汇总文字交给它。给了 trial，就把它的样外预测和误差也放进表里。"""
    source, board, p = check(source, "look"), judge.dev, judge.problem
    table = board.frame.drop(columns=[c for c in board.frame if str(c).startswith("\0") or c in p.drop]).copy()
    if p.time:
        table[p.time] = board.stamps
    if p.kind in ("number", "stock"):
        table[p.target] = pd.to_numeric(board.frame[p.target], errors="coerce")
    if trial is not None:
        idx, pred = np.asarray(trial["idx"]), np.asarray(trial["pred"], float)
        if pred.ndim == 1:
            guess = np.full(board.n, np.nan)
            guess[idx] = pred
            table["样外预测"], table["误差"] = guess, np.asarray(board.y, float) - guess
        else:
            for k, name in enumerate(judge.vocab["classes"]):
                guess = np.full(board.n, np.nan)
                guess[idx] = pred[:, k]
                table[f"把握：{name}"] = guess
            lost = np.full(board.n, np.nan)
            lost[idx] = -np.log(np.clip(pred[np.arange(len(idx)), np.asarray(board.y)[idx].astype(int)], 1e-9, 1))
            table["误差"] = lost
    data, _ = _spawn({"source": source, "history": table.reset_index(drop=True)}, _LOOKER, seconds)
    return str(data[0])[:most]


def available():
    return sys.platform == "darwin" and os.access(SANDBOX, os.X_OK)


def _quote(path):
    return json.dumps(str(path), ensure_ascii=False)


def _profile(box):
    allowed = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(), Path(sysconfig.get_paths()["purelib"]).resolve(), Path(box)}
    rooms = " ".join(f"(subpath {_quote(p)})" for p in sorted(allowed))
    programs = " ".join(f"(literal {_quote(p)})" for p in sorted({
        Path(sys.executable), Path(sys.executable).resolve(),
        *Path(sys.base_prefix).resolve().glob("Resources/Python.app/Contents/MacOS/Python")}))
    return f"""(version 1)
(allow default)
(deny network*)
(deny mach-lookup)
(deny appleevent-send)
(deny signal (target others))
(deny ipc-posix-shm*)
(deny ipc-sysv*)
(deny ipc-posix-sem*)
(deny process-fork)
(deny process-exec*)
(allow process-exec* {programs})
(deny file-write*)
(allow file-write* (subpath {_quote(box)}) (literal "/dev/null"))
(deny file-read-data (subpath "/Users") (subpath "/private/tmp") (subpath "/private/var/folders") (subpath "/Volumes"))
(allow file-read-data {rooms})
"""


def _batches(job):
    """把要送的东西分好批，一批是 (字节, 要答几行)。每批只有新知道的那几行；结果还没公开的，在这里就换成占位的再送，等公开了补送。

    按表在内存里的一块一块来送：几万行的表，每批都另做一张小表太慢。
    """
    history, rows, start = job["history"], job["rows"], 0
    data = pickle.dumps({k: v for k, v in job.items() if k not in ("history", "rows", "cuts")})
    blocks = [] if history is None else history._mgr.blocks
    held = _held(history, job)
    for upto, picks, *sure in job["cuts"]:
        now, piece, sure = rows.iloc[picks].reset_index(drop=True), None, sure[0] if sure else upto
        if history is not None and not start:
            # 第一次送一张表。后面还有没送的，就多送一行（重复第一行），这样它和“从一张更长的表里切出来”排得一样
            # 行号直接换，不用 reset_index：pandas 3 以前它会另抄一份并把同类的列归拢，块就和后面几批的对不上了
            piece = history.iloc[np.append(np.arange(upto), [0] * (0 < upto < len(history))).astype(int)]
            piece.index = pd.RangeIndex(len(piece))
            if sure < upto:
                piece = pickle.loads(pickle.dumps(piece))  # 另抄一份再改。用 copy 会把同类的列归拢到一起，排法就变了
                for b, own in zip(piece._mgr.blocks, _held(piece, job), strict=True):
                    b.values = _hide(b.values, own, sure)
        elif history is not None:
            piece = [_hide(b.values[..., start:upto] if b.values.ndim > 1 else b.values.take(np.arange(start, upto)), own, sure - start) for b, own in zip(blocks, held)]
        yield data + pickle.dumps((start, piece, upto, sure, history is not None and upto == len(history), now)), len(now)
        start, data = sure, b""


def _held(frame, job):
    """每一块里，哪几列是结果还没公开、要遮住的。就看这张表自己怎么排，不借别的表的。"""
    return [] if frame is None else [[i for i, c in enumerate(b.mgr_locs) if frame.columns[c] in job.get("blank", ())] for b in frame._mgr.blocks]


def _hide(values, own, at):
    """一块数据里，own 那几列从第 at 行起换成占位的。类型不能变，变了后面算出来的就和原来不一样。"""
    if not own or at >= values.shape[-1]:
        return values
    if values.ndim == 1:  # 单独成列的要重抄：就地改成空，原文还留在它底下的内存里，会跟着送过去
        return values.take(np.where(np.arange(len(values)) < at, np.arange(len(values)), -1), allow_fill=True)
    values, kind = values.copy(), values.dtype.kind
    values[own, at:] = 0 if kind in "biu" else None if kind == "O" else np.nan if kind == "f" else pd.NaT
    return values


HEAD, WIDE = struct.Struct("<qqq"), 1000  # 答案的开头：几行、几列、列名占几个字节，后面跟着列名和一个个小数；一次最多收多少列


def _spawn(job, runner=None, seconds=SECONDS):
    """每次调用都用全新的空目录，防止上一次留下的内容影响这一次。分批作答的（有 cuts）一批一批送，其余的一次给完。"""
    if not available():
        raise PartError("这台电脑没有可用的隔离环境，不能运行新写的代码")
    box, asks, ends, theirs, got = Path(tempfile.mkdtemp(prefix="part-")).resolve(), "cuts" in job, [], [], None
    try:
        if asks:  # 走单独的两根管子，和它自己打印的东西分开
            (hear, into), (back, say) = os.pipe(), os.pipe()
            ends, theirs = [open(back, "rb", 0), open(into, "wb", 0)], [open(hear, "rb", 0), open(say, "wb", 0)]
        else:
            (box / "in.pkl").write_bytes(pickle.dumps(job))
        (box / "run.py").write_text(_GUARD + (runner or _RUNNER), encoding="utf-8")
        env = {"PATH": "/usr/bin:/bin", "HOME": str(box), "TMPDIR": str(box), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", "LANG": "en_US.UTF-8", "PYTHONUTF8": "1"}
        with (box / "err.txt").open("w+b") as errors:
            proc = subprocess.Popen([SANDBOX, "-p", _profile(box), sys.executable, "-I", str(box / "run.py"), str(box), str(int(2 * seconds) + 30), *(str(e.fileno()) for e in theirs)],
                                    cwd=box, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors,
                                    pass_fds=[e.fileno() for e in theirs], start_new_session=True)
            try:
                watch = _watch(proc, seconds)
                for end in theirs:
                    end.close()
                if asks:
                    got = _ask(proc, watch, _batches(job), *ends)
                while proc.poll() is None:
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(watch())
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            if proc.returncode != 0:
                errors.seek(max(0, errors.seek(0, 2) - 65536))  # 从自己手里这份读：那个文件名可能已经被它换成指向别处的
                lines = errors.read().decode(errors="replace").strip().splitlines()
                raise PartError("运行出错：" + (lines[-1][:300] if lines else f"退出码 {proc.returncode}"))
        if asks and got is None:
            raise PartError("运行出错：没有答完就结束了")
        return got if asks else _saved(box / "out.npz")
    finally:
        for end in (*ends, *theirs):
            end.close()
        shutil.rmtree(box, ignore_errors=True)


def _watch(proc, seconds):
    """看着它有没有超时、超内存，超了就报错。返回一个函数：叫一次看一眼，回答隔多少秒再看。"""
    begin = time.monotonic()

    def look():
        # 按程序真正用掉的处理器时间算。电脑正忙时程序排不上队，不能怪它慢；一直占着不动的，另有总时限
        passed = time.monotonic() - begin
        if passed > seconds and (_worked(proc.pid, passed) > seconds or passed > 6 * seconds):
            raise PartError("运行超时")
        if _memory(proc.pid) > ROOM.get():
            raise PartError("占用内存过多")
        return 0.05 if passed < 2 else 0.3
    return look


def _ask(proc, watch, batches, back, into):
    """一批一批地问。这一批的答案收齐、记下了才送下一批，记下的它再也改不了。返回 (答案, 列名)；没答完就结束了，返回空的。

    它送回来的只当数字读。多答、格式不对都算没跑成；不动了就等到时限。
    """
    door, out, names, due, turns = select.poll(), [], [], 0.0, itertools.chain(batches, [(b"", None)])  # 最后一趟不送也不问，等它自己结束
    for end in (back, into):
        os.set_blocking(end.fileno(), False)
    door.register(back, select.POLLIN)
    coming = next(turns)
    while True:
        (data, count), coming = coming, None
        left, got, size = memoryview(data), bytearray(), None
        if count is None:
            into.close()
        else:
            door.register(into, select.POLLOUT)
        while left or size is None or len(got) < size:
            if time.monotonic() >= due:  # 一批要来回好几趟，不必每趟都看
                pause = watch()
                due = time.monotonic() + pause
            gone = proc.poll() is not None  # 先看它还在不在，再收：它走之前写下的还在管子里
            ready = dict(door.poll(0 if gone else 1000 * pause))
            if left and into.fileno() in ready:
                try:
                    left = left[into.write(left[:65536]) or 0:]
                except BrokenPipeError:  # 它不收了，看它答不答得完
                    left = left[:0]
                if not left:
                    door.unregister(into)
            if not left and coming is None and count is not None:  # 趁它在算，把下一批备好；只是备着，这一批收齐了才送
                coming = next(turns)
                continue
            piece = back.read(1 << 20) if back.fileno() in ready else b"" if gone else None
            if piece == b"":  # 走了，或者把管子关了
                return (np.vstack(out), names) if count is None else None
            got += piece or b""
            if size is None and len(got) >= HEAD.size:
                rows, wide, text = HEAD.unpack_from(got)
                if rows == count and wide > WIDE:
                    raise PartError(f"返回了 {wide} 列，太多了")
                if rows != count or wide < 0 or not 0 <= text <= 1 << 20:
                    raise PartError("没有按约定的格式作答")
                size = HEAD.size + text + rows * wide * 8
            if got and (count is None or size is not None and len(got) > size):
                raise PartError("没有按约定的格式作答")
        try:
            names = json.loads(bytes(got[HEAD.size:HEAD.size + text]))
        except (ValueError, RecursionError):
            names = None
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise PartError("没有按约定的格式作答")
        out.append(np.frombuffer(bytes(got[HEAD.size + text:]), "<f8").reshape(rows, wide))
        if wide != out[0].shape[1]:
            raise PartError("每批返回的列数不一样")


def _saved(path):
    """它存下的结果。只认它自己写的普通文件：换成管道会让人一直等，换成指向别处的会读到别的文件。"""
    try:
        with open(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as file:
            if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
                raise OSError("不是普通文件")
            with np.load(file, allow_pickle=False) as got:
                return got["data"], [str(n) for n in got["names"]]
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        raise PartError("运行出错：没有交回结果") from exc


def _worked(pid, passed):
    """用掉了多少秒处理器时间。查不到就当作一直在跑。"""
    got, base = (ctypes.c_uint64 * 64)(), (ctypes.c_uint32 * 2)()
    try:
        if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(int(pid), 4, ctypes.byref(got)) == 0 and ctypes.CDLL(None).mach_timebase_info(ctypes.byref(base)) == 0:
            return (got[2] + got[3]) * base[0] / base[1] / 1e9  # ri_user_time、ri_system_time
    except (OSError, AttributeError, ZeroDivisionError):
        pass
    return passed


def _memory(pid):
    """用过的最多内存（MB），包括被系统压缩掉的部分。只看驻留内存的话，内存紧张时读数会偏小。"""
    got = (ctypes.c_uint64 * 64)()
    try:
        if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(int(pid), 4, ctypes.byref(got)) == 0:
            return max(got[9], got[30]) / 1048576  # ri_phys_footprint、ri_lifetime_max_phys_footprint
    except (OSError, AttributeError):
        pass
    seen = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return int(seen.stdout.strip() or 0) / 1024


def _job(part, board):
    p = board.problem
    hide = [c for c in (p.target, *p.late, *p.drop) if c in board.frame]
    rows = board.frame.drop(columns=hide)
    if p.time:
        rows[p.time] = board.stamps
    if board.t is None:
        return {"source": part["source"], "history": None, "rows": rows, "cuts": [(0, np.arange(board.n), 0)]}, np.arange(board.n)
    history = board.frame.drop(columns=[c for c in p.drop if c in board.frame]).copy()
    history[p.time], history[p.target] = board.stamps, board.y
    origin = board.t - board.gap
    marks = np.unique(origin)
    if len(marks) > CUTS:
        marks = marks[np.linspace(0, len(marks) - 1, CUTS).astype(int)]
    # 归到不晚于自己的那个时刻，只会少看，不会多看
    group = np.maximum(np.searchsorted(marks, origin, side="right") - 1, 0)
    cuts, order = [], []
    for g in np.unique(group):
        picks = np.flatnonzero(group == g)
        cuts.append(_cut(board, board.t, marks[g], picks, picks))
        order.append(picks)
    return {"source": part["source"], "history": history, "rows": rows, "cuts": cuts, "blank": [p.target, *(c for c in p.slow if c in history)]}, np.concatenate(order)


def _cut(board, t, mark, picks, rows):
    """这一批作答时能看到哪里：(读数到第几行, 答哪些行, 结果到第几行)。结果要等很久才知道时，最近几期只有读数、没有结果。"""
    sure = int(np.searchsorted(t, mark, side="right"))
    return max(sure, int(np.searchsorted(t, (board.t[rows] - board.fresh[rows]).min(), side="right"))) if board.problem.wait else sure, picks, sure


def solve(source, board, train, idx, knobs=None):
    """让专用办法学一遍并作答。分批作答：每批只送去那一刻已经知道的记录，收到答案才送下一批。以后的结果从不进它的进程，所以没有东西可以偷看。"""
    p, idx = board.problem, np.asarray(idx)
    hide = [c for c in (p.target, *p.late) if c in board.frame]
    whole = board.frame.drop(columns=[c for c in board.frame if str(c).startswith("\0") or c in p.ahead]).copy()
    if p.kind in ("number", "stock"):
        whole[p.target] = board.y if not board.capped.any() else pd.to_numeric(board.frame[p.target], errors="coerce")
    if p.time:
        whole[p.time] = board.stamps
    rows = whole.drop(columns=hide).iloc[idx]
    job = {"source": source, "knobs": dict(knobs or {}), "train": whole.iloc[np.sort(train)].reset_index(drop=True), "history": None, "rows": rows}
    if board.t is None:
        job["cuts"], order = [(None, np.arange(len(idx)), 0)], np.arange(len(idx))
    else:
        known = np.arange(board.n) if p.wait else np.flatnonzero(np.isfinite(board.y))
        origin = board.t[idx] - board.gap[idx]
        marks = np.unique(origin)
        if len(marks) > ROUNDS:
            marks = marks[np.linspace(0, len(marks) - 1, ROUNDS).astype(int)]
        group = np.maximum(np.searchsorted(marks, origin, side="right") - 1, 0)
        job["history"] = whole.iloc[known]
        picks = [np.flatnonzero(group == g) for g in np.unique(group)]
        job["cuts"] = [_cut(board, board.t[known], marks[g], pick, idx[pick]) for g, pick in zip(np.unique(group), picks)]
        job["blank"] = [p.target, *(c for c in p.slow if c in whole)]
        order = np.concatenate(picks)
    data, _ = _spawn(job, _LEARNER, LONG)
    out = np.empty_like(data)
    out[order] = data
    return out


def admit_program(source, title, why, judge):
    """先在最近一段开发数据上试跑，能跑通、答得完整、每次一样、换成以后的日期也跑得成，才算数。"""
    source = check(source, "program")
    recipe = {"model": "program", "id": "program:" + hashlib.sha256(source.encode()).hexdigest()[:12], "source": source,
              "title": str(title)[:40], "why": str(why)[:200], "knobs": knobs_of(source)}
    from .parts import make

    recipe = make("program", [], params={k: v[0] for k, v in recipe["knobs"].items()}, **{k: v for k, v in recipe.items() if k != "model"})
    train, ask = judge.folds[-1]
    ask = ask[np.unique(np.linspace(0, len(ask) - 1, 60).astype(int))] if judge.dev.t is None else ask[judge.dev.t[ask] <= judge.dev.t[ask].min() + 2 * judge.problem.span]
    first = solve(source, judge.dev, train, ask)
    wide = len(judge.vocab["classes"]) if judge.problem.kind == "class" else 1
    if first.shape != (len(ask), wide):
        raise PartError(f"predict 应该返回 {len(ask)} 行 {wide} 列，实际是 {first.shape[0]} 行 {first.shape[1]} 列")
    if np.isfinite(first).mean() < 0.98:
        raise PartError("有些行没有给出答案（空值或无穷大）")
    if len(ask) > 20 and np.nanstd(first, 0).max() == 0:
        raise PartError("所有行的答案都一样")
    if not np.allclose(first, solve(source, judge.dev, train, ask), rtol=1e-6, atol=1e-9, equal_nan=True):
        raise PartError("每次运行的结果不一样，请固定随机种子")
    if judge.dev.t is not None:
        try:
            last = solve(source, _years_on(judge), train, ask)
        except PartError as exc:
            raise PartError(f"换成以后的日期就跑不成（{exc}）。这个办法要一直用下去：不要写死日期范围或天数上限，按收到的记录和要答的行现算") from exc
        if np.isfinite(last).mean() < 0.98:
            raise PartError("换成以后的日期就有些行没有答案（空值或无穷大）。不要写死日期范围或天数上限，按收到的记录和要答的行现算")
    return recipe


def runs_out(source, seen):
    """代码里写了往后的日期清单（多半是节假日）时，返回清单写到哪一天。全是过去的日子就不算，那多半是变动点。"""
    days = {pd.to_datetime("-".join(m), errors="coerce") for m in re.findall(r"(?<!\d)(20\d\d)(?:-|/|, ?)(\d{1,2})(?:-|/|, ?)(\d{1,2})(?!\d)", source)} - {pd.NaT}
    return max(days) if len(days) >= 3 and max(days) > seen else None


def _years_on(judge):
    """同一张表，日期整体往后推三年。日期写死的代码，练习时看不出错，过几个月才报错。按天、按周的表推整周，星期几不变。"""
    later = copy.copy(judge.dev)
    later.stamps = judge.dev.stamps + (pd.DateOffset(years=3) if judge.vocab.get("seconds", 0) >= 28 * 86400 else pd.Timedelta(weeks=156))
    return later


def compute(part, board):
    """供特征板调用：返回 [(列名, 数值)]。"""
    job, order = _job(part, board)
    data, names = _spawn(job)
    if data.shape[0] != board.n or not 1 <= data.shape[1] <= COLUMNS or len(names) != data.shape[1]:
        raise PartError(f"要返回 1 到 {COLUMNS} 列")
    out = np.empty_like(data)
    out[order] = data
    out = np.where(np.isfinite(out) & (np.abs(out) < 1e12), out, np.nan)
    return [(f"新线索：{n}", out[:, i]) for i, n in enumerate(names)]


def admit(source, title, why, judge):
    """检验：能运行、结果确定、不偷看未来、不依赖同批其他行。通过后返回部件。"""
    from .board import Board

    source = check(source)
    part = {"id": "part:" + hashlib.sha256(source.encode()).hexdigest()[:12], "title": str(title)[:60], "why": str(why)[:200], "source": source}
    board = judge.dev
    first = np.column_stack([v for _, v in compute(part, board)])
    if not np.isfinite(first).any() or np.nanstd(first, 0).max() == 0:
        raise PartError("算出来的都一样，没有信息")
    if board.t is None:
        pick = np.random.default_rng(0).choice(board.n, min(60, board.n), replace=False)
        few = Board(board.frame.iloc[np.sort(pick)], board.problem, vocab=board.vocab)
        again = np.column_stack([v for _, v in compute(part, few)])
        if not np.allclose(first[np.sort(pick)], again, equal_nan=True, rtol=1e-6, atol=1e-6):
            raise PartError("同一行的结果会随其他行改变，不能用")
    else:
        judge.parts[part["id"]] = part
        try:
            if not judge._blind(extra=[part["id"]]):
                raise PartError("用到了决定时还不知道的结果")
        finally:
            judge.parts.pop(part["id"], None)
    second = np.column_stack([v for _, v in compute(part, board)])
    if not np.array_equal(first, second, equal_nan=True):
        raise PartError("每次运行的结果不一样")
    return part


