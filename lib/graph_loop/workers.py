"""用独立进程训练模型。同一个进程里的多个线程会互相等待，模型小、步骤多时反而更慢。"""

from __future__ import annotations

import atexit
import os
import pickle
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
START = "import sys; sys.path.insert(0, sys.argv[1]); from lib.graph_loop.workers import main; main()"


class WorkerDown(RuntimeError):
    """工作进程中途退出。调用方改在本进程里算。"""


def _write(pipe, item):
    data = pickle.dumps(item, protocol=5)
    pipe.write(struct.pack("<Q", len(data)) + data)
    pipe.flush()


def _read(pipe):
    head = pipe.read(8)
    if len(head) < 8:
        raise EOFError
    size = struct.unpack("<Q", head)[0]
    data = pipe.read(size)
    if len(data) < size:
        raise EOFError
    return pickle.loads(data)  # noqa: S301 只读自己启动的进程写的内容


class Workers:
    def __init__(self, count=None):
        self.count = count or max(2, (os.cpu_count() or 4) - 2)
        self.idle, self.all, self._lock = queue.LifoQueue(), [], threading.Lock()
        self.folder = tempfile.TemporaryDirectory(prefix="research-loop-")
        self.closed = False
        atexit.register(self.close)

    def warm(self):
        """提前启动，免得第一次用时等待。"""
        with self._lock:
            while len(self.all) < self.count and not self.closed:
                self._start()

    def _start(self):
        env = {**os.environ, **{k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}}
        child = subprocess.Popen([sys.executable, "-W", "ignore", "-c", START, str(ROOT)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, env=env, cwd=self.folder.name)
        self.all.append(child)
        self.idle.put(child)

    def share(self, name, item):
        """把较大的内容存到只有本用户能读的临时文件，各进程各读一次。"""
        path = Path(self.folder.name) / name
        with self._lock:
            if not path.exists():
                temp = path.with_suffix(".tmp")
                temp.write_bytes(pickle.dumps(item, protocol=5))
                temp.replace(path)
        return str(path)

    def forget(self, name):
        for path in Path(self.folder.name).glob(name + "*"):
            path.unlink(missing_ok=True)

    def _take(self):
        """等一个空闲的进程。别的任务手里的进程可能已经死了、不会再还回来，所以每隔一会儿补齐一次，不能一直干等。"""
        while not self.closed:
            self.warm()
            try:
                return self.idle.get(timeout=0.5)
            except queue.Empty:
                pass
        raise WorkerDown("计算进程已经关闭")

    def _drop(self, child):
        child.kill()
        with self._lock:
            if child in self.all:
                self.all.remove(child)

    def call(self, job):
        child = self._take()
        try:
            _write(child.stdin, job)
            good, result, cpu = _read(child.stdout)
        except (EOFError, OSError, struct.error) as exc:
            self._drop(child)
            raise WorkerDown("计算进程意外退出") from exc
        except BaseException:
            self._drop(child)
            raise
        self.idle.put(child)
        if not good:
            raise ValueError(result)
        return result, cpu

    def close(self):
        self.closed = True
        for child in self.all:
            try:
                child.stdin.close()
            except OSError:
                pass
            child.terminate()
        for child in self.all:
            try:
                child.wait(3)
            except subprocess.TimeoutExpired:
                child.kill()
        self.all = []
        self.folder.cleanup()


_shared, _guard = None, threading.Lock()


def shared():
    """整个程序共用一组进程。"""
    global _shared
    with _guard:
        if _shared is None or _shared.closed:
            _shared = Workers()
        return _shared


def main():
    from collections import OrderedDict

    import numpy as np

    from .judge import Judge

    into, out = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    judges, parts = OrderedDict(), {}
    while True:
        try:
            job = _read(into)
        except EOFError:
            return
        begin = time.process_time()
        try:
            key = job["judge"]
            if key not in judges:
                judges[key] = Judge(**pickle.loads(Path(key).read_bytes()))  # noqa: S301 父进程写的
                while len(judges) > 2:
                    judges.popitem(last=False)
            judges.move_to_end(key)
            judge = judges[key]
            for name, path in job["parts"].items():
                if name not in judge.dev._cache:
                    if path not in parts:
                        parts[path] = pickle.loads(Path(path).read_bytes())  # noqa: S301 父进程写的
                    judge.parts[name], block = parts[path]
                    judge.dev._cache[name] = judge.dev._align(name, *block)
            result = (True, judge.task(job["task"], *job["args"]), time.process_time() - begin)
        except (ValueError, ArithmeticError, KeyError, np.linalg.LinAlgError) as exc:
            result = (False, str(exc), time.process_time() - begin)
        _write(out, result)
