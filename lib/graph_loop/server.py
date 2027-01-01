"""本机网页服务。只监听 127.0.0.1，数据不离开这台电脑。"""

from __future__ import annotations

import io
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import RLock
from urllib.parse import unquote

from .advisor import ClaudeCommand
from .evolve import Options
from .problem import KINDS, Problem
from .project import Project, listing, plain
from .samples import SAMPLES
from .table import MAX_BYTES, TableError
from .workers import shared

WEB = Path(__file__).with_name("web")
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/map.js": ("map.js", "text/javascript"),
         "/style.css": ("style.css", "text/css")}


class App:
    def __init__(self, home):
        self.home = Path(home).expanduser().resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        self.open, self._lock = {}, RLock()

    def project(self, name):
        with self._lock:
            if name not in self.open:
                self.open[name] = Project(self.home, name, workers=shared())
            return self.open[name]

    def create(self, sentence, body, filename):
        shared().warm()
        made = Project.create(self.home, sentence, body, filename, workers=shared())
        with self._lock:
            self.open[made.name] = made
        return made


def handler(app, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "ResearchLoop"

        def log_message(self, *args):
            pass

        def _send(self, code, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(plain(body), ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def _safe(self):
            """防止别的网页借浏览器操作本机服务。"""
            if self.headers.get("Host") not in hosts:
                self._send(403, {"error": "只能从这台电脑访问。"})
                return False
            if self.command == "POST" and self.headers.get("X-Research-Loop") != "1":
                self._send(403, {"error": "请求来源不对。"})
                return False
            return True

        def _body(self):
            size = int(self.headers.get("Content-Length") or 0)
            if size > MAX_BYTES:
                raise TableError("文件超过 200 MB，请先只保留最近两三年的数据。")
            return self.rfile.read(size)

        def _run(self, work):
            try:
                self._send(200, work())
            except TableError as exc:
                self._send(400, {"error": str(exc)})
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                self._send(400, {"error": "请求的内容不完整。"})

        def do_GET(self):
            if not self._safe():
                return
            path = self.path.split("?")[0]
            if path in FILES:
                name, kind = FILES[path]
                self._send(200, (WEB / name).read_bytes(), kind)
            elif path == "/api/projects":
                self._run(lambda: {"projects": listing(app.home), "claude": ClaudeCommand.ready(),
                                   "samples": [{"id": k, "title": v["title"], "sentence": v["sentence"]} for k, v in SAMPLES.items()]})
            elif found := re.fullmatch(r"/api/project/([0-9a-z-]+)", path):
                self._run(lambda: self._view(app.project(found[1])))
            elif found := re.fullmatch(r"/api/project/([0-9a-z-]+)/asks", path):
                self._run(lambda: self._asks(app.project(found[1]), None))
            else:
                self._send(404, {"error": "没有这个页面。"})

        def do_POST(self):
            if not self._safe():
                return
            if self.path == "/api/new":
                self._run(self._new)
                return
            found = re.fullmatch(r"/api/project/([0-9a-z-]+)/(asks|start|back|stop|switch|score|ahead)", self.path)
            if not found:
                self._send(404, {"error": "没有这个操作。"})
                return
            self._run(lambda: self._act(app.project(found[1]), found[2]))

        def _new(self):
            sentence, sample = unquote(self.headers.get("X-Sentence", "")), self.headers.get("X-Sample", "")
            body = self._body()
            if sample:
                if sample not in SAMPLES:
                    raise TableError("没有这个例子。")
                body, name = SAMPLES[sample]["table"]().to_csv(index=False).encode(), SAMPLES[sample]["title"] + "（模拟数据）.csv"
                sentence = sentence or SAMPLES[sample]["sentence"]
            else:
                name = unquote(self.headers.get("X-Filename", ""))
            if not body:
                raise TableError("请先选一张表。")
            made = app.create(sentence, body, name)
            made.state["claude"] = self.headers.get("X-Claude") == "1"
            made._save()
            return {"id": made.name}

        def _asks(self, project, answers, claude=None, reply=""):
            if claude is not None:
                project.state["claude"] = bool(claude)
            if project.state.get("claude") and ClaudeCommand.ready():
                with project._lock:  # 同一页开了两次时，只问一遍
                    project.advisor = ClaudeCommand(limit=2, timeout=300)
                    project.interview(reply, answers)
            return {"read": bool(project.state.get("read")), "talk": project.state.get("talk", []), "card": project.state.get("card", {}), "risk": project.state.get("risk", []), "asks": project.asks(answers), "about": project.about(answers), "preview": project.preview(answers=answers), "sentence": project.state["sentence"], "file": project.state["file"],
                    "rows": project.state["rows"], "claude": {"ready": ClaudeCommand.ready(), "chosen": bool(project.state.get("claude"))}, "led": bool(project.state.get("led")), "cap": Options().budget}

        def _view(self, project):
            s = project.state
            keep = ("status", "stage", "message", "result", "champion", "problem", "seconds", "mode", "log", "early", "led", "cost", "control")
            branches = {k: {n: b.get(n) for n in keep} for k, b in s["branches"].items()}
            for k, b in branches.items():
                b["kind"], b["waited"] = KINDS[b["problem"]["kind"]], max(0, round(time.time() - s["branches"][k].get("since", time.time())))
                b["stopping"] = k in project.halt
            return {**({} if s["active"] else {"preview": project.preview()}), "id": s["id"], "sentence": s["sentence"], "file": s["file"], "rows": s["rows"], "active": s["active"], "branches": branches,
                    "graph": project.graph.view(), "claude": ClaudeCommand.ready()}

        def _act(self, project, action):
            if action in ("score", "ahead"):
                sheet = None
                if action == "score":
                    out, notes = project.score(self._body(), unquote(self.headers.get("X-Filename", "")))
                else:
                    self._body()
                    out, notes, sheet = project.ahead()
                text = io.StringIO()
                out.to_csv(text, index=False)
                # 屏幕上先看结果：标识、答案、其余列；下载的文件保持原来的顺序
                sent = project.answers(out)
                asked = project.asked(out)  # 连同最近几天的记录一起传上来时，屏幕上只放要算的那些行
                if 0 < asked.sum() < len(out):
                    notes, out = [f"另有 {int((~asked).sum())} 行已经有结果，不用算，只用来学习。下载的文件里都在。", *notes], out[asked]
                show, when = out.sort_values("名次", kind="stable") if "名次" in out else out, Problem.load(project.state["branches"][project.state["active"]]["problem"]).time
                if when in out and out[when].nunique() == 1:  # 全是同一天的，日期写在表外面，不占一列
                    day, sent = str(out[when].iloc[0]), [c for c in sent if c != when]
                else:
                    day, when = "", None
                head = show[[*sent, *[c for c in out.columns if c not in (*sent, when) and out[c].notna().any()]]].head(12).astype(object)
                return {"columns": [str(c) for c in head.columns], "total": len(out), "day": day, "notes": notes, "csv": text.getvalue(), "sheet": None if sheet is None else sheet.to_csv(index=False),
                        "rows": [["" if v is None or v != v else str(v) for v in r] for r in head.to_numpy()]}
            data = json.loads(self._body() or b"{}")
            if action == "asks":
                return self._asks(project, data.get("answers"), data.get("claude"), str(data.get("reply") or ""))
            if action == "stop":
                project.stop()
            elif action == "switch":
                project.switch(data["branch"])
            else:
                # 用户在确认页上选过一次，之后在这个问题上的重来都照此办理
                for key in ("claude", "led"):
                    if key in data:
                        project.state[key] = bool(data[key])
                project.advisor = ClaudeCommand() if project.state.get("claude") and ClaudeCommand.ready() else None
                led = bool(project.state.get("led")) and project.advisor is not None  # 没有 Claude 就没有这种做法
                usual = 3600 if led else 1800 if project.state.get("claude") else 600
                options = Options(seconds=min(3600.0, max(10.0, float(data.get("seconds") or usual))), led=led)
                if action == "start":
                    project.start(data.get("answers"), options=options)
                else:
                    project.back(data["ref"], data["action"], answers=data.get("answers"), keys=data.get("keys"), options=options)
            return {"ok": True, "active": project.state["active"]}

    return Handler


def serve(home, port=8760):
    """返回准备好的服务。端口被占用时自动换下一个。"""
    app = App(home)
    for number in range(port, port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", number), handler(app, number))
            server.app = app
            return server
        except OSError:
            continue
    raise OSError("没有可用的端口")
