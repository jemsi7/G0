"""Run the G0 local GPU agent once, from a pipe, or in an interactive session."""
import argparse
import json
from pathlib import Path
import sys
import unicodedata
from uuid import uuid4
import xml.etree.ElementTree as ET

from .harness_agent import Harness
from .harness_runtime import DEFAULT_WEIGHTS, MAX_CONTEXT, Runtime
from .harness_tools import Registry, SPECS
from .serve import DATA, check_id

MAX_BYTES = 2 * 1024 * 1024
SHORTCUTS = {"/search":("web.search","query"),"/papers":("paper.search","query"),
             "/wiki":("wiki.search","query"),"/news":("news.search","query"),"/open":("web.open","index"),
             "/find":("doc.find","query"),"/time":("clock.now","zone"),"/calc":("calc","expression"),"/undo":("undo","id")}
COMMANDS = "ask, chat, gui, tool, tools, info"


def safe_text(text):
    return "".join(c for c in str(text) if c in "\n\t" or unicodedata.category(c) not in {"Cc","Cf"})


def file_text(path):
    if path == "-":
        raw=sys.stdin.buffer.read(MAX_BYTES+1)
    else:
        with Path(path).expanduser().open("rb") as handle:
            raw=handle.read(MAX_BYTES+1)
    if len(raw)>MAX_BYTES:
        raise ValueError("입력 파일은 2 MiB 이하의 UTF-8 텍스트를 사용해 주세요.")
    try: return raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc: raise ValueError("문서는 UTF-8 텍스트여야 합니다.") from exc


def output_lines(data):
    if "results" in data:
        lines=[data.get("notice") or data.get("provider","검색")]
        for row in data["results"]:
            lines.extend([f'{row["index"]}. {row["title"]}',row["url"]])
            if row["snippet"]:lines.append(row["snippet"])
        if not data["results"]:lines.append("검색 결과가 없습니다.")
        return lines
    if "matches" in data:
        return [f'{x["line"]}행 {x["column"]}열  {x["text"]}' for x in data["matches"]] or ["일치하는 문장이 없습니다."]
    if "text" in data and "url" in data:
        return [data["title"],data["url"],data["text"]]
    if "value" in data:
        return [str(data["value"])]+(["되돌리기 ID  "+data["undo_id"]] if data.get("undo_id") else [])
    if "datetime" in data:
        return [data["datetime"]+"  "+data["zone"]]
    return [json.dumps(data,ensure_ascii=False,indent=2)]


def emit(obj, as_json):
    if as_json:
        raw=json.dumps(obj,ensure_ascii=False,allow_nan=False)
        print("".join(f"\\u{ord(c):04x}" if 127<=ord(c)<=159 else c for c in raw),flush=True)
        return
    if "error" in obj:
        print(safe_text(obj["error"]),file=sys.stderr)
    elif "answer" in obj:
        for item in obj["tools"]:
            label=item["tool"]
            if item["ok"] and item["result"].get("undo_id"):label+=" · 되돌리기 "+item["result"]["undo_id"]
            print(safe_text("["+label+"]"))
            if obj["answer_source"]=="model":
                lines=output_lines(item["result"]) if item["ok"] else [item["error"]]
                print(safe_text("\n".join(lines)))
        label="도구 결과" if obj["answer_source"]=="tools" else "모델 답변"
        print(safe_text("\n"+label+"\n"+(obj["answer"] or "(빈 응답)")))
        u=obj["usage"]
        print(f'[{u["device"]} · 입력 {u["input_tokens"]:,} · 사고 {u["thinking_tokens"]}/{u["thinking_budget"]} · 답변 {u["output_tokens"]} · 도구 {u["tool_calls"]}/{u["max_tools"]}]')
        if u["omitted_old_turns"] or u["omitted_observation_tokens"]:
            print(f'문맥 용량으로 제외한 이전 턴 {u["omitted_old_turns"]}개, 도구 관측 {u["omitted_observation_tokens"]}토큰')
        if obj["stop"] in ("tool_limit","repeated_call","tool_error"):
            print("도구 실행 종료  "+obj["stop"])
    elif "definitions" in obj:
        for spec in obj["definitions"]:
            p=spec["parameters"]; names=", ".join(k if k in p["required"] else k+"?" for k in p["properties"])
            print(safe_text(f'{spec["name"]}({names})  {spec["description"]}'))
    else:
        print(safe_text("\n".join(output_lines(obj))),flush=True)


def direct(registry,name,argtext,request_id=None):
    args=json.loads(argtext) if argtext else {}
    rid=request_id or uuid4().hex
    check_id(rid)
    return registry.call(name,args,rid)


def run_chat(h, args):
    thinking=args.thinking_budget
    terminal=sys.stdin.isatty() and not args.json
    if terminal:
        print(f"G0 · {h.runtime.device.type} · 문맥 {h.runtime.context:,} · /help")
    while True:
        try: line=input("G0 › " if terminal else "").strip()
        except (EOFError,KeyboardInterrupt):
            if terminal: print()
            return 0
        if not line:continue
        command,_,rest=line.partition(" ")
        rest=rest.strip()
        try:
            if args.max_tools==0 and (command in SHORTCUTS or command=="/tool"):
                raise ValueError("도구 호출 상한이 0입니다.")
            if command in ("/quit","/exit"):return 0
            if command=="/help":
                obj={"help":"/budget 64 · /file 경로 · /search 검색어 · /open 1 · /papers 검색어 · /wiki 검색어 · /news 검색어 · /time Asia/Seoul · /calc 수식 · /find 검색어 · /tool 이름 JSON · /undo ID · /tools · /info · /reset · /quit"}
            elif command=="/tools":
                obj={"definitions":list(SPECS.values())}
            elif command=="/info":
                obj=dict(h.runtime.info(),thinking_budget=thinking,max_tools=args.max_tools)
            elif command=="/budget":
                if rest:
                    value=int(rest)
                    if not 0<=value<h.runtime.context:raise ValueError("사고 예산은 0 이상 문맥 길이 미만이어야 합니다.")
                    thinking=value
                obj={"thinking_budget":thinking}
            elif command=="/file":
                h.registry.document=file_text(rest.strip('"')) if rest else ""
                obj={"document_characters":len(h.registry.document)}
            elif command=="/reset":
                h.turns.clear()
                h.registry.results.clear()
                h.registry.recent.clear()
                obj={"reset":True}
            elif command=="/tool":
                name,_,raw=rest.partition(" ")
                obj=direct(h.registry,name,raw)
            elif command in SHORTCUTS:
                name,key=SHORTCUTS[command]
                values={key:(int(rest) if key=="index" else rest)} if rest else {}
                obj=direct(h.registry,name,json.dumps(values))
            elif command.startswith("/"):raise ValueError("알 수 없는 명령입니다. /help로 명령을 확인해 주세요.")
            else:
                obj=h.ask(line,thinking=thinking,max_new=args.max_new_tokens,max_tools=args.max_tools,model_answer=args.model_answer)
            if obj.get("undone") is True:
                h.turns.clear()
            emit(obj,args.json)
        except (ValueError,OSError,KeyError,RuntimeError,ET.ParseError) as exc:
            emit({"error":str(exc)},args.json)


def main(argv=None):
    parser=argparse.ArgumentParser(prog="g0",description="G0 GPU 개인 비서 · 40,000토큰 CLI",
            epilog="예: g0 ask --thinking-budget 64 '웹에서 PyTorch MPS를 검색해 줘'  |  g0 tool calc '{\"expression\":\"18*12\"}'")
    parser.add_argument("command",nargs="?",default="chat",choices=COMMANDS.split(", "))
    parser.add_argument("arguments",nargs="*",metavar="TEXT")
    parser.add_argument("--device",choices=("auto","mps","cuda","cpu"),default="auto",help="auto는 CUDA 또는 Apple GPU를 선택")
    parser.add_argument("--context","--ctx",type=int,default=MAX_CONTEXT,help="입력·사고·답변의 총 토큰 수 (기본 40000)")
    parser.add_argument("--thinking-budget","--think",type=int,help="모델 계획·초안 토큰 상한 (CLI 0, GUI 64)")
    parser.add_argument("--max-new-tokens",type=int,default=128,help="최종 답변 생성 상한")
    parser.add_argument("--max-tools",type=int,default=4,help="한 턴의 도구 호출 상한 (0~20)")
    parser.add_argument("--model-answer",action="store_true",help="도구 사용 후에도 모델의 생성문을 기본 답변으로 표시")
    parser.add_argument("--weights",type=Path,default=DEFAULT_WEIGHTS)
    parser.add_argument("--db",type=Path,default=DATA,help="메모·할 일 SQLite 경로")
    parser.add_argument("--file",help="모델이 읽을 로컬 UTF-8 문서, - 는 표준입력")
    parser.add_argument("--request-id",help="재시도 시 같은 개인 도구 실행 ID를 사용")
    parser.add_argument("--json",action="store_true",help="기계가 읽을 JSON 출력")
    parser.add_argument("--port",type=int,default=0,help="GUI 로컬 포트 (0은 자동)")
    parser.add_argument("--open",action="store_true",help="GUI를 기본 브라우저에서 열기")
    a=parser.parse_intermixed_args(argv)
    try:
        if a.thinking_budget is None:
            a.thinking_budget=64 if a.command=="gui" else 0
        if not 0<=a.port<=65535 or a.command!="gui" and (a.port or a.open):
            raise ValueError("--open과 --port 0~65535는 gui 명령에서 사용해 주세요.")
        if a.command=="tools":
            emit({"definitions":list(SPECS.values())},a.json)
            return 0
        if not 0<=a.thinking_budget<a.context or not 1<=a.max_new_tokens<=a.context or not 0<=a.max_tools<=20:
            raise ValueError("사고·답변 예산과 도구 횟수를 확인해 주세요.")
        if a.command in ("chat","gui","info") and a.arguments:
            raise ValueError(a.command+" 명령에는 위치 인자가 없습니다.")
        if a.command=="tool" and a.max_tools==0:
            raise ValueError("도구 호출 상한이 0입니다.")
        if a.command=="ask" and not a.arguments and (sys.stdin.isatty() or a.file=="-"):
            raise ValueError("ask 뒤에 질문을 쓰거나 표준입력으로 보내 주세요.")
        if a.command in ("chat","gui") and a.file=="-":
            raise ValueError("대화 모드에서는 --file에 문서 경로를 지정해 주세요.")
        if a.command=="gui" and a.device=="auto":
            import torch
            if not torch.cuda.is_available() and not torch.backends.mps.is_available():
                a.device="cpu"
        r=Runtime(a.weights,a.device,a.context)
        if a.command=="info":
            emit(dict(r.info(),thinking_budget=a.thinking_budget,max_new_tokens=a.max_new_tokens,max_tools=a.max_tools),a.json)
            return 0
        doc=file_text(a.file) if a.file else ""
        if a.command=="gui":
            from .harness_gui import serve
            return serve(r,a,doc)
        registry=Registry(r,a.weights,a.db,doc)
        h=Harness(r,registry)
        if a.command=="chat":return run_chat(h,a)
        if a.command=="tool":
            if not 1<=len(a.arguments)<=2:
                raise ValueError("tool 뒤에 등록된 도구 이름과 선택적 JSON 인자 객체를 지정해 주세요.")
            name,*payload=a.arguments
            emit(direct(registry,name,payload[0] if payload else "",a.request_id),a.json)
        else:
            prompt=" ".join(a.arguments) if a.arguments else file_text("-")
            emit(h.ask(prompt,thinking=a.thinking_budget,max_new=a.max_new_tokens,max_tools=a.max_tools,request_id=a.request_id,model_answer=a.model_answer),a.json)
        return 0
    except (ValueError,OSError,KeyError,RuntimeError,ET.ParseError) as exc:
        emit({"error":str(exc)},a.json)
        return 2


if __name__=="__main__":
    raise SystemExit(main())

