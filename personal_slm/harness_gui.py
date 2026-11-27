"""Loopback conversation sessions with replayable live events from the shared harness."""
from dataclasses import dataclass, field
import hashlib
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from threading import Condition, Lock, Thread
import traceback
from urllib.parse import parse_qs, urlsplit
import webbrowser
import xml.etree.ElementTree as ET

from .harness_agent import Harness
from .harness_tools import Registry
from .serve import Handler as LocalHandler, check_id

FILE_LIMIT = 2 * 1024 * 1024
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}


class Busy(ValueError):
    pass


class Run:
    def __init__(self, request_id, message, thinking, file_key, filename):
        self.id, self.message, self.thinking = request_id, message, thinking
        self.file_key, self.filename = file_key, filename
        self.events = []
        self.finished = False
        self.changed = Condition()

    def publish(self, event):
        with self.changed:
            self.events.append(dict(event, seq=len(self.events) + 1))
            self.finished = event["type"] in ("done", "error")
            self.changed.notify_all()

    def after(self, cursor):
        with self.changed:
            self.changed.wait_for(lambda: self.finished or len(self.events) > cursor, timeout=12)
            return self.events[cursor:], self.finished

    def snapshot(self):
        with self.changed:
            return dict(id=self.id, message=self.message, thinking=self.thinking, file=self.filename,
                        events=list(self.events), finished=self.finished)


@dataclass
class Session:
    harness: Harness
    title: str
    filename: str
    runs: dict = field(default_factory=dict)


class Desk:
    def __init__(self, make_harness, config, filename=""):
        self.make_harness, self.config = make_harness, config
        self.initial_filename = filename
        self.sessions = {}
        self.lock = Lock()
        self.active = None

    def state(self, sid):
        check_id(sid)
        with self.lock:
            session = self.sessions.get(sid)
            return dict(config=self.config, sessions=[{"id":k, "title":v.title} for k,v in reversed(self.sessions.items())],
                        filename=session.filename if session else self.initial_filename,
                        runs=[r.snapshot() for r in session.runs.values()] if session else [])

    def start(self, data):
        sid, rid = data.get("session"), data.get("id")
        check_id(sid)
        check_id(rid)
        message = data.get("message")
        thinking = data.get("thinking", self.config["thinking"])
        if not isinstance(message, str) or not message.strip() or len(message) > 12000:
            raise ValueError("요청을 1~12,000자로 입력해 주세요.")
        if type(thinking) is not int or not 0 <= thinking < self.config["context"]:
            raise ValueError("생각 예산을 문맥 길이 안에서 지정해 주세요.")
        attachment = data.get("file")
        file_key = "clear" if "file" in data else "keep"
        if attachment is not None:
            if not isinstance(attachment, dict):
                raise ValueError("첨부 파일 형식을 확인해 주세요.")
            name, content = attachment.get("name"), attachment.get("text")
            if not isinstance(name, str) or not 1 <= len(name) <= 255 or not isinstance(content, str):
                raise ValueError("파일 이름과 텍스트가 필요합니다.")
            raw = content.encode("utf-8")
            if len(raw) > FILE_LIMIT:
                raise ValueError("파일은 2 MiB 이하의 UTF-8 텍스트여야 합니다.")
            file_key = (name, hashlib.sha256(raw).hexdigest())
        message = message.strip()
        with self.lock:
            session = self.sessions.get(sid)
            existing = session.runs.get(rid) if session else None
            if existing:
                if (message, thinking, file_key) != (existing.message, existing.thinking, existing.file_key):
                    raise Busy("다른 요청이 같은 실행 ID를 사용했습니다.")
                return existing
            if self.active:
                raise Busy("실행 중인 작업이 끝나면 다음 요청을 보낼 수 있어요.")
            if not session:
                session = Session(self.make_harness(), message[:60], self.initial_filename)
                self.sessions[sid] = session
            if "file" in data:
                session.filename = attachment["name"] if attachment else ""
                session.harness.registry.document = attachment["text"] if attachment else ""
            run = Run(rid, message, thinking, file_key, session.filename)
            # Database idempotency keys are shared by tools across GUI conversations.
            tool_id = hashlib.sha256(f"{sid}/{rid}".encode()).hexdigest()[:48]
            session.runs[rid] = run
            self.active = run
            worker = Thread(target=self._work, args=(session.harness, run, tool_id), daemon=True)
            try:
                worker.start()
            except RuntimeError:
                del session.runs[rid]
                self.active = None
                raise
            return run

    def _work(self, harness, run, tool_id):
        try:
            result = harness.ask(run.message, thinking=run.thinking, max_new=self.config["max_new"],
                                 max_tools=self.config["max_tools"], model_answer=self.config["model_answer"],
                                 request_id=tool_id, on_event=run.publish)
            terminal = {"type":"done", **{key:result[key] for key in ("answer","answer_source","usage","stop")}}
        except (ValueError, OSError, RuntimeError, KeyError, ET.ParseError) as exc:
            terminal = {"type":"error", "message":str(exc)}
        except Exception:
            traceback.print_exc()
            terminal = {"type":"error", "message":"실행 중 오류가 발생했습니다. 터미널에서 실행 기록을 확인해 주세요."}
        with self.lock:
            self.active = None
            run.publish(terminal)

    def get_run(self, sid, rid):
        check_id(sid)
        check_id(rid)
        with self.lock:
            return self.sessions[sid].runs[rid]


class Handler(LocalHandler):
    def do_GET(self):
        if not self.local_host():
            return self.send(403, {"error":"로컬 주소로 열어 주세요."})
        url = urlsplit(self.path)
        if url.path in ASSETS:
            name, mime = ASSETS[url.path]
            return self.send(200, (Path(__file__).with_name("gui") / name).read_bytes(), mime+"; charset=utf-8")
        if url.path == "/favicon.ico":
            return self.send(204, b"")
        query = parse_qs(url.query)
        sid = query.get("session", [""])[0]
        try:
            if url.path == "/api/state":
                return self.send(200, self.server.desk.state(sid))
            if url.path == "/api/events":
                run = self.server.desk.get_run(sid, query.get("id", [""])[0])
                after = int(query.get("after", ["0"])[0])
                with run.changed:
                    if not 0 <= after <= len(run.events):
                        raise ValueError("이벤트 위치를 확인해 주세요.")
                return self.stream(run, after)
        except ValueError as exc:
            return self.send(400, {"error":str(exc)})
        except KeyError:
            return self.send(404, {"error":"이 실행을 찾을 수 없습니다."})
        self.send(404, {"error":"페이지가 없습니다."})

    def do_POST(self):
        if self.path != "/api/run":
            return self.send(404, {"error":"페이지가 없습니다."})
        origin = self.headers.get("Origin")
        if not self.local_host() or origin and origin != "http://" + self.headers["Host"]:
            return self.send(403, {"error":"로컬 창에서 요청해 주세요."})
        if self.headers.get_content_type() != "application/json":
            return self.send(415, {"error":"JSON 메시지가 필요합니다."})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= FILE_LIMIT * 6 + 100000:
                return self.send(413, {"error":"첨부 파일이나 메시지가 너무 큽니다."})
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("메시지 형식을 확인해 주세요.")
            run = self.server.desk.start(data)
        except Busy as exc:
            return self.send(409, {"error":str(exc)})
        except (ValueError, UnicodeError) as exc:
            return self.send(400, {"error":str(exc)})
        return self.send(200, {"id":run.id})

    def stream(self, run, after):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            while True:
                rows, finished = run.after(after)
                for event in rows:
                    self.wfile.write(json.dumps(event, ensure_ascii=False).encode() + b"\n")
                if not rows and not finished:
                    self.wfile.write(b"\n")
                self.wfile.flush()
                after += len(rows)
                if finished:
                    return
        except (BrokenPipeError, ConnectionResetError):
            return


def serve(runtime, args, document):
    config = dict(model_name=runtime.model_name, device=runtime.device.type, context=runtime.context, thinking=args.thinking_budget,
                  max_new=args.max_new_tokens, max_tools=args.max_tools, model_answer=args.model_answer)
    def make_harness():
        return Harness(runtime, Registry(runtime, args.weights, args.db, document))
    desk = Desk(make_harness, config, Path(args.file).name if args.file else "")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.desk = desk
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"G0 에이전트  {url}  ({runtime.device.type})", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
