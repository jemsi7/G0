"""The callable tools shared by one interactive or one-shot harness session."""
from collections import deque
from datetime import datetime
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import harness_web as web
from .harness_context import ResultRef
from .schema_call import valid_value
from .serve import Service
from .world import Call, calculate


def string(description, maximum=320):
    return {"type":"string","description":description,"minLength":1,"maxLength":maximum}


def tool(name, description, fields=None, optional=()):
    fields = fields or {}
    return {"name":name,"description":description,
            "parameters":{"type":"object","properties":fields,"required":[k for k in fields if k not in optional],
                          "additionalProperties":False}}


QUERY = {"query":string("검색할 단어나 문구. Search query.")}
TITLE = string("메모 또는 할 일의 제목",240)
SPECS = {s["name"]:s for s in (
    tool("web.search","인터넷 전체에서 웹 검색. Search the web.",QUERY),
    tool("web.open","앞선 검색 결과 중 번호를 골라 본문 읽기. Read a numbered search result.",
         {"index":{"type":"integer","minimum":1,"maximum":5,"description":"검색 결과 번호 (1부터 시작)"}}),
    tool("wiki.search","한국어 또는 영어 Wikipedia 백과사전 검색.",QUERY),
    tool("paper.search","Crossref DOI, 학술 논문과 저널 검색.",QUERY),
    tool("news.search","뉴스 기사 검색. Search news headlines.",QUERY),
    tool("doc.find","사용자가 연 로컬 문서에서 관련 문장과 줄 번호 찾기.",QUERY),
    tool("clock.now","현재 날짜, 시각 및 시간대 조회.",{"zone":string("IANA 시간대, 예: Asia/Seoul",80)},("zone",)),
    tool("calc","수식을 계산. Arithmetic calculator.",{"expression":string("계산할 산술식",128)}),
    tool("note.read","저장된 메모 읽기.",{"title":TITLE}),
    tool("note.list","저장된 메모 제목 목록."),
    tool("note.write","메모에 내용을 저장.",{"title":TITLE,"content":string("저장할 내용",1500)}),
    tool("task.add","할 일을 등록.",{"title":TITLE}),
    tool("task.done","할 일을 완료로 표시.",{"title":TITLE}),
    tool("task.list","할 일 목록."),
    tool("undo","최근 개인 데이터 변경을 되돌린다.",{"id":string("실행 기록의 undo_id",90)}),
)}
SEARCH_FUNCTIONS = {"wiki.search":web.wiki,"paper.search":web.papers,"news.search":web.news}
NATIVE = {"note.read","note.list","note.write","task.add","task.done","task.list"}
WRITES = {"note.write","task.add","task.done"}
LOCAL_ZONE = "Asia/Seoul"


def checked(name, values):
    if name not in SPECS or not isinstance(values,dict):
        raise ValueError("등록된 도구 이름과 JSON 인자 객체가 필요합니다.")
    spec = SPECS[name]["parameters"]
    fields = spec["properties"]
    if values.keys()-fields.keys() or set(spec["required"])-values.keys():
        raise ValueError("도구의 필수 인자와 필드 이름을 확인해 주세요.")
    for key,value in values.items():
        if not valid_value(value,fields[key]) or isinstance(value,str) and not value.strip():
            raise ValueError(f"{key} 인자의 형식 또는 범위를 확인해 주세요.")
    return values


STOPWORDS = {"문서","자료","찾아","찾아줘","찾아주세요","알려","알려줘","알려주세요","어디","어떤","있는","the","and","what","find","from","this"}

def document_find(document, query):
    if not document:
        raise ValueError("--file로 연 문서가 없습니다.")
    query = query.strip().casefold()
    tokens = re.findall(r"[\w-]+",query)
    terms = {re.sub(r"(?:에서|으로|에는|을|를|은|는|이|가|의)$","",w) for w in tokens}
    terms = {w for w in terms if w and w not in STOPWORDS}
    if not terms:
        terms = {query}
    rows=[]
    for line_no, line in enumerate(document.splitlines(),1):
        # Overlap preserves hits near fragment boundaries of single-line documents.
        for start in range(0,len(line),320):
            part=line[start:start+440]
            text=part.casefold()
            hits=sum(1 for t in terms if t in text)
            score=(8 if query in text else 0)+hits
            if score:
                rows.append((-score,line_no,start,part))
    chosen=[]
    for _,line,start,body in sorted(rows):
        if any(r["line"]==line and abs(r["column"]-1-start)<440 for r in chosen):
            continue
        chosen.append({"line":line,"column":start+1,"text":body})
        if len(chosen)==3: break
    return {"matches":chosen}


class Registry:
    def __init__(self, runtime, weights, db, document=""):
        self.runtime, self.weights, self.db = runtime, weights, db
        self.document = document
        self.results = []
        self.recent = deque(maxlen=12)
        self._store = None

    @property
    def store(self):
        if self._store is None:
            self._store=Service(self.weights,self.db,policy=self.runtime.policy)
        return self._store

    def call(self,name,args,rid):
        checked(name,args)
        result = self._execute(name, args, rid)
        if name == "undo":
            self.recent.clear()
        else:
            self.recent.append(ResultRef.from_result(name, result))
        return result

    def _execute(self,name,args,rid):
        if name == "web.search" or name in SEARCH_FUNCTIONS:
            self.results = []
            if name == "web.search":
                output=web.web_search(args["query"])
            else:
                rows=SEARCH_FUNCTIONS[name](args["query"])
                output={"provider":{"wiki.search":"Wikipedia","paper.search":"Crossref","news.search":"Google News"}[name],"results":rows}
            self.results=[dict(row,index=i) for i,row in enumerate(output["results"],1)]
            return dict(output,results=list(self.results))
        if name == "web.open":
            index=int(args["index"])
            if index>len(self.results):
                raise ValueError("이 세션의 앞선 검색 결과 번호를 지정해 주세요.")
            return web.open_result(self.results[index-1])
        if name == "doc.find":
            return document_find(self.document,args["query"])
        if name == "clock.now":
            zone=args.get("zone") or LOCAL_ZONE
            try: now=datetime.now(ZoneInfo(zone))
            except (ZoneInfoNotFoundError,ValueError) as exc:
                raise ValueError("유효한 IANA 시간대를 입력해 주세요.") from exc
            return {"zone":zone,"datetime":now.isoformat(timespec="seconds")}
        if name == "calc":
            return {"expression":args["expression"],"value":calculate(args["expression"])}
        if name == "undo":
            return self.store.undo(args["id"])
        keys=SPECS[name]["parameters"]["required"]
        result=self.store.direct(rid,Call(name,tuple(args[k] for k in keys)))
        event=result["trace"][0]
        if not event["ok"]:
            raise ValueError(event["value"])
        output={"value":event["value"],"transaction":rid}
        if name in WRITES and self.store.can_undo(rid):
            output["undo_id"]=rid
        return output

