"""Local web interface; each request persists its tool effects and replayable reply together."""
import argparse
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import threading
import time
from urllib.parse import urlsplit
import webbrowser

import torch
from tokenizers import Tokenizer
from .agent import Policy, describe, respond
from .data import sha
from .model import Decoder
from .schema_call import predict as predict_call
from .world import ARITY, Call, Observation, State, execute

ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=ROOT/"artifacts/personal-slm-20261125/final"
DATA=Path.home()/"Library/Application Support/BRINGER 개인 비서/assistant.sqlite3"
REQUEST_ID=re.compile(r"[A-Za-z0-9_-]{8,90}")


class UndoConflict(ValueError):
    pass


def check_id(request_id):
    if not isinstance(request_id,str) or not REQUEST_ID.fullmatch(request_id):
        raise ValueError("요청 ID 형식을 확인해 주세요.")


def store_value(con,store,title,value):
    column={"notes":"content","tasks":"done"}[store]
    if value is None:
        con.execute(f"DELETE FROM {store} WHERE title=?",(title,))
    else:
        con.execute(f"INSERT INTO {store}(title,{column}) VALUES(?,?) "
                    f"ON CONFLICT(title) DO UPDATE SET {column}=excluded.{column}",(title,value))


class Service:
    def __init__(self,model_dir,db,*,policy=None):
        self.db=Path(db)
        self.db.parent.mkdir(parents=True,exist_ok=True)
        self.lock=threading.Lock()
        torch.set_num_threads(min(6,os.cpu_count() or 1))
        self.policy=policy if policy is not None else Policy(Decoder.load(model_dir),Tokenizer.from_file(str(Path(model_dir)/"tokenizer.json")))
        with closing(self.connection()) as con:
            with con:
                con.executescript("""
                    CREATE TABLE IF NOT EXISTS notes(title TEXT PRIMARY KEY, content TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS tasks(title TEXT PRIMARY KEY, done INTEGER NOT NULL CHECK(done IN (0,1)));
                    CREATE TABLE IF NOT EXISTS turns(seq INTEGER PRIMARY KEY, request_id TEXT NOT NULL UNIQUE,
                        query TEXT NOT NULL, reply TEXT NOT NULL, trace TEXT NOT NULL, created REAL NOT NULL);
                    CREATE TABLE IF NOT EXISTS turn_changes(request_id TEXT PRIMARY KEY REFERENCES turns(request_id),
                        changes TEXT NOT NULL, reset_through INTEGER);
                """)

    def connection(self):
        return sqlite3.connect(self.db,timeout=60)

    @staticmethod
    def load_state(con):
        return State(dict(con.execute("SELECT title,content FROM notes ORDER BY rowid")),
                     {s:bool(v) for s,v in con.execute("SELECT title,done FROM tasks ORDER BY rowid")})

    def snapshot(self):
        with closing(self.connection()) as con:
            con.execute("BEGIN")
            state=self.load_state(con)
            latest=self.latest_change(con)
            turns=con.execute("""SELECT t.request_id,query,reply,trace,c.reset_through FROM turns t
                LEFT JOIN turn_changes c USING(request_id) ORDER BY seq DESC LIMIT 40""").fetchall()
            return {"notes":state.notes,"tasks":state.tasks,"turns":[
                {"id":rid,"user":q,"answer":a,"trace":json.loads(t),"can_undo":rid==latest,"undone":reset is not None}
                for rid,q,a,t,reset in reversed(turns)]}

    @staticmethod
    def latest_change(con):
        row=con.execute("""SELECT request_id FROM turn_changes JOIN turns USING(request_id)
                           WHERE reset_through IS NULL ORDER BY seq DESC LIMIT 1""").fetchone()
        return row[0] if row else None

    def can_undo(self,request_id):
        with closing(self.connection()) as con:
            return self.latest_change(con)==request_id

    def undo(self,request_id):
        check_id(request_id)
        with self.lock,closing(self.connection()) as con,con:
            con.execute("BEGIN IMMEDIATE")
            row=con.execute("SELECT changes,reset_through FROM turn_changes WHERE request_id=?",(request_id,)).fetchone()
            if not row:
                raise UndoConflict("이 요청에는 되돌릴 수 있는 변경 기록이 없습니다.")
            if row[1] is None:
                if self.latest_change(con)!=request_id:
                    raise UndoConflict("가장 최근 요청의 변경부터 되돌려 주세요.")
                changes=json.loads(row[0])
                state=self.load_state(con)
                for store,title,before,after in changes:
                    if getattr(state,store).get(title)!=after:
                        raise UndoConflict("저장된 값이 이후에 수정되어 이 요청을 되돌릴 수 없습니다.")
                for store,title,before,after in changes:
                    store_value(con,store,title,before)
                con.execute("UPDATE turn_changes SET reset_through=(SELECT MAX(seq) FROM turns) WHERE request_id=?",(request_id,))
            return {"id":request_id,"undone":True}

    def tool_call(self,query,tools,observed):
        with self.lock:
            return predict_call(self.policy,query,tools,observed)

    def chat(self,request_id,query):
        return self._turn(request_id,query,None)

    def direct(self,request_id,call):
        if call.name not in ARITY or call.name in ("chat","finish") or len(call.args)!=ARITY[call.name]:
            raise ValueError("등록된 도구 이름과 인자를 확인해 주세요.")
        if any(not isinstance(v,str) or not v.strip() or len(v)>1500 for v in call.args):
            raise ValueError("도구 인자가 비어 있거나 너무 깁니다.")
        query="/tool "+json.dumps([call.name,*call.args],ensure_ascii=False)
        return self._turn(request_id,query,call)

    def _turn(self,request_id,query,explicit):
        check_id(request_id)
        if not isinstance(query,str) or not query.strip() or len(query)>2400:
            raise ValueError("메시지는 1자에서 2,400자까지 입력해 주세요.")
        query=query.strip()
        with self.lock,closing(self.connection()) as con,con:
            con.execute("BEGIN IMMEDIATE")
            row=con.execute("SELECT query,reply,trace FROM turns WHERE request_id=?",(request_id,)).fetchone()
            if row:
                if row[0]!=query: raise ValueError("다른 메시지에 같은 요청 ID가 사용됐습니다.")
                return {"answer":row[1],"trace":json.loads(row[2])}
            state=self.load_state(con)
            prior_state=State(state.notes.copy(),state.tasks.copy())
            past=con.execute("""SELECT query,reply,trace FROM turns
                         WHERE seq>COALESCE((SELECT MAX(reset_through) FROM turn_changes),0)
                         ORDER BY seq DESC LIMIT 3""").fetchall()
            prior=[]
            observed=[]
            for q,a,t in reversed(past):
                prior.extend([("user",q),("assistant",a)])
                for h in json.loads(t):
                    observed.append(Observation(Call(h["call"]["name"],tuple(h["call"]["args"])),h["ok"],h["value"]))
            if explicit is None:
                answer,history=respond(self.policy,state,query,prior,previous=observed)
            else:
                history=[execute(state,explicit)]
                answer=describe(history)
            trace=[{"call":{"name":h.call.name,"args":list(h.call.args)},"ok":h.ok,"value":h.value} for h in history]
            stores={"note.write":"notes","task.add":"tasks","task.done":"tasks"}
            touched=dict.fromkeys((stores[h.call.name],h.call.args[0]) for h in history if h.ok and h.call.name in stores)
            changes=[]
            for store,title in touched:
                before=getattr(prior_state,store).get(title)
                after=getattr(state,store).get(title)
                if before!=after:
                    changes.append([store,title,before,after])
                    store_value(con,store,title,after)
            con.execute("INSERT INTO turns(request_id,query,reply,trace,created) VALUES(?,?,?,?,?)",
                        (request_id,query,answer,json.dumps(trace,ensure_ascii=False),time.time()))
            if changes:
                con.execute("INSERT INTO turn_changes(request_id,changes) VALUES(?,?)",
                            (request_id,json.dumps(changes,ensure_ascii=False)))
            return {"answer":answer,"trace":trace}


class Handler(BaseHTTPRequestHandler):
    server_version="PersonalSLM"
    def send(self,code,body,ctype="application/json; charset=utf-8"):
        if not isinstance(body,bytes):
            body=json.dumps(body,ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type",ctype)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def local_host(self):
        return self.headers.get("Host","") in (f"127.0.0.1:{self.server.server_port}",f"localhost:{self.server.server_port}")

    def do_GET(self):
        if not self.local_host(): return self.send(403,{"error":"로컬 주소로 열어 주세요."})
        if self.path=="/": self.send(200,Path(__file__).with_name("ui.html").read_bytes(),"text/html; charset=utf-8")
        elif self.path=="/state": self.send(200,self.server.service.snapshot())
        elif self.path=="/health": self.send(200,{"ready":True})
        else: self.send(404,{"error":"페이지가 없습니다."})

    def do_POST(self):
        if self.path not in ("/chat","/tool-call","/undo"): return self.send(404,{"error":"페이지가 없습니다."})
        host=self.headers.get("Host","")
        origin=self.headers.get("Origin")
        if not self.local_host() or origin and origin!="http://"+host: return self.send(403,{"error":"로컬 창에서 요청해 주세요."})
        if self.headers.get_content_type()!="application/json": return self.send(415,{"error":"JSON 메시지가 필요합니다."})
        try:
            length=int(self.headers.get("Content-Length",0))
            limit=65536 if self.path=="/tool-call" else 16384
            if not 0<length<=limit: return self.send(413,{"error":"메시지 크기를 확인해 주세요."})
            data=json.loads(self.rfile.read(length))
            if not isinstance(data,dict): raise ValueError("메시지 형식을 확인해 주세요.")
            if self.path=="/tool-call":
                response=self.server.service.tool_call(data.get("request"),data.get("tools"),data.get("observed"))
            elif self.path=="/undo":
                response=self.server.service.undo(data.get("id"))
            else: response=self.server.service.chat(data.get("id"),data.get("message"))
        except UndoConflict as e: return self.send(409,{"error":str(e)})
        except (ValueError,UnicodeError) as e: return self.send(400,{"error":str(e)})
        except Exception as e:
            print("request failed",type(e).__name__,file=sys.stderr,flush=True)
            return self.send(500,{"error":"이 요청을 마칠 수 없었습니다. 같은 메시지를 다시 시도해 주세요."})
        self.send(200,response)

    def log_message(self,format,*args):
        pass


def verify_release(directory):
    manifest=json.loads((directory/"release.json").read_text())
    if manifest.get("verified") is not True: raise ValueError("최종 가중치 검증이 완료되지 않았습니다.")
    for name in ("model.safetensors","tokenizer.json","config.json","stage.json"):
        if sha(directory/name)!=manifest["sha256"][name]: raise ValueError("가중치 파일 검증 실패: "+name)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--weights",type=Path,default=WEIGHTS)
    p.add_argument("--db",type=Path,default=DATA)
    p.add_argument("--port",type=int,default=0)
    p.add_argument("--open",action="store_true")
    a=p.parse_args()
    verify_release(a.weights)
    svc=Service(a.weights,a.db)
    with ThreadingHTTPServer(("127.0.0.1",a.port),Handler) as server:
        server.service=svc
        url=f"http://127.0.0.1:{server.server_port}/"
        print("개인 비서  "+url,flush=True)
        if a.open: webbrowser.open(url)
        try: server.serve_forever()
        except KeyboardInterrupt: pass


if __name__=="__main__": main()
