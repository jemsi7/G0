"""User-scoped tool selection, real observations and a separately budgeted GPU reply."""
from dataclasses import dataclass
import json
import re
from time import monotonic
from uuid import uuid4
import xml.etree.ElementTree as ET
import torch

from .harness_tools import NATIVE, SPECS, WRITES, checked
from .harness_context import REFERENCE, operation, relative_args, selection_view
from .harness_activity import Activity
from .schema_call import choice_logits, normalize, predict, route_choice
from .serve import check_id
from .world import EXPR, QUOTED


@dataclass
class Step:
    request: str
    allowed: tuple
    preferred: str | None = None


NOTE_WRITE = r"저장\s*(?:해|하|부탁|요청)|써\s*줘|적어\s*(?:줘|주|둬|놓)|(?:기록|작성|수정|추가)\s*(?:해|하|부탁)|\b(?:write|save|update)\b"
TASK_DONE = r"완료\s*(?:로|표시|처리|해|하|시켜)|끝낸\s*것으로|끝내\s*(?:줘|주)|\b(?:complete|mark as done)\b"
TASK_ADD = r"(?:추가|등록)\s*(?:해|하|부탁|요청)|넣어\s*(?:줘|주)|올려\s*(?:줘|주)|\badd\b"


def research_tools(text):
    names=["web.search","wiki.search"]
    if re.search(r"논문|학술|연구|학계|crossref|papers?|scientific",text,re.I):names.append("paper.search")
    if re.search(r"뉴스|최근|최신|근황|기사|시사|news|latest|recent",text,re.I):names.append("news.search")
    return tuple(names)


def clauses(text):
    # An action connector inside a quoted search/notes argument is ordinary text.
    saved=[]
    def protect(m):
        saved.append(m.group())
        return f"\x00{len(saved)-1}\x00"
    masked=QUOTED.sub(protect,text.replace("\x00","�"))
    verb_end = r"(?:(?<=하고)|(?<=읽고)|(?<=열고)|(?<=찾고)|(?<=보고)|(?<=쓰고)|(?<=적고)|(?<=해서)|(?<=찾아서)|(?<=읽어서)|(?<=열어서))"
    following = r"(?=첫|두\s*번째|결과|원문|본문|검색|계산|시각|메모|할\s*일|그\s*(?:값|결과|식|내용)|방금|거기)"
    separator = (r"[;；\n]|그리고\s+|(?:그런|그)\s*다음\s*|이어서\s+|\bthen\s+|\band\s+(?=open|read|calculate|search|save)"
                 + "|" + verb_end + r"[,]?\s+" + following + r"|(?<=[.!?])\s+(?=그\s*(?:값|결과|식|내용)|거기|방금)")
    parts=re.split(r"\s*(?:" + separator + r")\s*", masked, flags=re.I)
    return [re.sub(r"\x00(\d+)\x00",lambda m:saved[int(m.group(1))],s).strip() for s in parts if s.strip()]


def agenda(question, has_file, previous_results):
    plan=[]
    for part in clauses(question):
        before=len(plan)
        visible=QUOTED.sub(" ",part).lower()
        def has(pattern): return re.search(pattern,visible,re.I) is not None
        search=None
        if has(r"논문|학술|crossref|\bpapers?\b"): search="paper.search"
        elif has(r"위키|백과|wikipedia"): search="wiki.search"
        elif has(r"뉴스|기사\s*(?:검색|찾)|\bnews\b"): search="news.search"
        elif has(r"웹|인터넷|검색|search|web\b|최신.*(?:알려|찾)"): search="web.search"
        source=previous_results or any(any(n.endswith(".search") for n in s.allowed) for s in plan)
        wants_page=has(r"(?:결과|원문|본문|링크|출처).{0,15}(?:열|읽|확인|요약)|(?:열|읽).{0,8}(?:결과|원문)|\b(?:open|read)\b.{0,24}\b(?:result|source|link|page)\b")
        file_question=has_file and has(r"문서|파일|document|file") and not has(r"웹|인터넷|검색\s*결과|링크|web|link")
        opening=wants_page and not file_question and (source or search or has(r"결과|링크|웹|web|result|link"))
        if has(r"메모|\bnotes?\b") and (has(NOTE_WRITE) or not search and not opening):
            if has(NOTE_WRITE): name="note.write"
            elif has(r"목록|리스트|list"): name="note.list"
            else: name="note.read"
            plan.append(Step(part,(name,),name))
        elif has(r"할\s*일|\btasks?\b"):
            if has(TASK_DONE): name="task.done"
            elif has(TASK_ADD): name="task.add"
            else: name="task.list"
            plan.append(Step(part,(name,),name))
        else:
            if search and not (opening and source and not has(r"검색해|검색하|검색해줘|search for")):
                plan.append(Step(part,(search,),search))
            if opening:
                plan.append(Step(part,("web.open",),"web.open"))
            if has(r"몇\s*시|현지\s*(?:시각|시간)|현재\s*(?:시각|시간|날짜)|지금\s*(?:시각|시간)|오늘\s*날짜|\b(?:time in|current time|what time|today.s date)\b"):
                plan.append(Step(part,("clock.now",),"clock.now"))
            if EXPR.search(part) or has(r"계산해|계산하|계산해서|calculate") or REFERENCE.search(visible) and operation(visible):
                plan.append(Step(part,("calc",),"calc"))
            if has_file and (len(plan)==before or has(r"문서|파일|document|file")):
                plan.append(Step(part,("doc.find",),"doc.find"))
            if len(plan)==before and not has_file and has(r"조사해|조사하|알아봐|찾아봐|찾아\s*줘|research|look up"):
                plan.append(Step(part,research_tools(part)))
    return plan


def compact_query(text):
    quoted=QUOTED.findall(text)
    if quoted:
        return quoted[0]
    text=re.sub(r"^(?:(?:웹|인터넷|위키(?:백과)?|논문|학술|뉴스)(?:에서|으로)?\s+|(?:please\s+)?(?:search(?: the)?(?: web)?(?: for)?|look up)\s+)","",text.strip(),flags=re.I)
    text=re.sub(r"\s*(?:을|를|에\s*(?:대해|대한))?\s*(?:(?:웹|인터넷|위키|논문|뉴스)(?:에서|를|을)?\s*)?(?:검색|찾아|찾기|조사)(?:하고|해서|해(?:\s*주세요|\s*줘요?)?|봐(?:\s*줘)?|\s*줘|하기|기)?\s*[.?!]*$","",text,flags=re.I)
    return text.strip(" ?!.，,")[:320]


def sourced_args(name, text, registry, guessed):
    quoted=QUOTED.findall(text)
    if name in ("web.search","news.search","wiki.search","paper.search","doc.find"):
        value=compact_query(text)
        if value: return {"query":value}
        raise ValueError("검색할 단어나 문구를 알려 주세요.")
    if name=="clock.now":
        zone=re.search(r"\b[A-Za-z_]+/[A-Za-z_]+(?:/[A-Za-z_]+)?\b",text)
        if zone: return {"zone":zone.group()}
        for place,z in (("뉴욕","America/New_York"),("도쿄","Asia/Tokyo"),("런던","Europe/London"),("서울","Asia/Seoul"),("UTC","UTC")):
            if place in text:return {"zone":z}
        return {}
    if name=="calc":
        expr=EXPR.search(text)
        if expr: return {"expression":expr.group().strip()}
    if name=="web.open":
        index=re.search(r"(?:결과\s*#?\s*|result\s*#?\s*)([1-5])|([1-5])\s*(?:번|번째)",text,re.I)
        if index:return {"index":int(index.group(1) or index.group(2))}
        for i,term in enumerate(("첫|first",r"두\s*번째|second",r"세\s*번째|third",r"네\s*번째|fourth",r"다섯\s*번째|fifth"),1):
            if re.search(term,text,re.I):return {"index":i}
        if guessed.get("index") in range(1,len(registry.results)+1):return {"index":guessed["index"]}
        return {"index":1}
    if name in ("note.list","task.list"):
        return {}
    if name in NATIVE and quoted:
        if name!="note.write":return {"title":quoted[0]}
        if len(quoted)>=2:return {"title":quoted[0],"content":quoted[1]}
        if registry.results and re.search(r"결과|출처|검색",text):
            if re.search(r"주소|링크|URL",text,re.I):return {"title":quoted[0],"content":registry.results[0]["url"]}
            if "제목" in text:return {"title":quoted[0],"content":registry.results[0]["title"]}
    if name in WRITES and any(isinstance(v,str) and v not in text for v in guessed.values()):
        raise ValueError("저장할 제목과 내용을 원 요청에서 확인하지 못했습니다.")
    return guessed


def observed_values(registry):
    values=[]
    for ref in reversed(list(registry.recent)[-3:]):
        if ref.value:
            values.append(ref.value[:90])
    for row in registry.results[:5]:
        values.extend((row["index"],row["title"][:60]))
    return list(dict.fromkeys(values))[:11]


def observation_text(trace):
    rows=[]
    for item in trace:
        value=item.get("result",{})
        if isinstance(value,dict) and "results" in value:
            value=[{"번호":v["index"],"제목":v["title"],"발췌":v["snippet"][:220]} for v in value["results"][:4]]
        rows.append(item["tool"]+" "+json.dumps(value if item["ok"] else item["error"],ensure_ascii=False)[:1500])
    return "\n".join(rows)


def evidence_answer(trace,question):
    from .harness_tools import document_find
    if len(trace)>1 and all(item["tool"]=="calc" and item["ok"] for item in trace) and all(
            item.get("arguments_source")=="observation" for item in trace[1:]):
        return str(trace[-1]["result"]["value"])
    parts=[]
    for item in trace:
        if not item["ok"]:
            parts.append(item["error"])
            continue
        data=item["result"]
        if "results" in data:
            if data.get("notice"):parts.append(data["notice"])
            for row in data["results"][:3]:
                parts.append(row["title"]+"\n"+row["url"])
            if not data["results"]:parts.append("검색 결과가 없습니다.")
        elif "text" in data:
            sentences=re.split(r"(?<=[.!?。])\s+|\n+",data["text"])
            matches=document_find("\n".join(sentences),question)["matches"]
            excerpt=matches[0]["text"] if matches else next(iter(sentences),"")
            parts.append(data["title"]+"\n"+excerpt[:420]+"\n"+data["url"])
        elif "matches" in data:
            parts.extend(f'{x["line"]}행  {x["text"]}' for x in data["matches"])
            if not data["matches"]:parts.append("문서에서 일치하는 구절을 찾지 못했습니다.")
        elif "value" in data:
            parts.append(str(data["value"]))
        elif "datetime" in data:
            parts.append(data["datetime"]+"  "+data["zone"])
    return "\n\n".join(parts)


@torch.inference_mode()
def required_read_tool(policy,request,schemas,observed):
    functions=normalize(schemas)
    choice=route_choice(policy.tok,policy.model.config.context,request,functions,observed)
    scores=choice_logits(policy,[choice])[0,1:len(functions)+1]
    return functions[int(scores.argmax())].name


class Harness:
    def __init__(self,runtime,registry):
        self.runtime,self.registry=runtime,registry
        self.turns=[]

    def ask(self,question,*,thinking=0,max_new=128,max_tools=4,request_id=None,model_answer=False,on_event=None):
        if not 0<=max_tools<=20:
            raise ValueError("도구 호출 상한은 0~20회입니다.")
        rid=request_id or uuid4().hex
        check_id(rid)
        if len(rid)>80:raise ValueError("요청 ID는 80자 이내로 지정해 주세요.")
        activity=Activity(self.runtime,on_event,self.turns,question,thinking)
        activity.send("status", text="요청을 확인하고 있어요")
        # Validate the full user input and requested budgets before an action can mutate state.
        self.runtime.input(self.turns,question,self.registry.document,"",thinking,max_new)
        plan=agenda(question,bool(self.registry.document),bool(self.registry.results))
        research=any(s.allowed[0] in ("web.search","paper.search","wiki.search","news.search") for s in plan) and bool(
            re.search(r"조사|근거|비교|출처|종합|요약|research|compare|evidence|summari[sz]e",question,re.I))
        hint=activity.opening(plan,max_tools)
        trace=[]
        routing=[]
        seen=set()
        opened_urls=set()
        stop="complete"
        index=0
        while True:
            subsequent=index>=len(plan)
            if subsequent:
                if not research or not trace:
                    break
                used_names={item["tool"] for item in trace}
                unread=[row["index"] for row in self.registry.results if row["url"] not in opened_urls]
                permitted=["web.open"] if unread else []
                permitted.extend(name for name in research_tools(question) if name not in used_names)
                permitted=tuple(permitted)
                if not permitted:break
                step=Step(question,permitted)
            else:
                step=plan[index]
            if len(trace)>=max_tools:
                stop="tool_limit"
                break
            index+=1
            view=selection_view(step.request, question, [p.request for p in plan[index:]], self.turns)
            observed=observed_values(self.registry)
            if hint:observed.append("계획 "+hint[:120])
            schemas=[SPECS[n] for n in step.allowed]
            decision=predict(self.runtime.policy,view,schemas,observed)
            call=next(iter(decision["tool_calls"]),{})
            name=call.get("name") or step.preferred
            route="model" if call.get("name")==name else "explicit_intent"
            if name is None and not subsequent and len(step.allowed)>1:
                name=required_read_tool(self.runtime.policy,view,schemas,observed)
                route="model_required"
            routing.append({"phase":"followup" if subsequent else "request","status":decision["status"],"choice":name})
            if name is None:
                if subsequent:
                    stop="model_finished"
                    break
                continue
            if name not in step.allowed:
                raise ValueError("모델이 선택한 도구가 이번 요청 범위를 벗어났습니다.")
            args={}
            item={"tool":name,"selection":route,"model_status":decision["status"],"phase":routing[-1]["phase"]}
            key=f"tool-{len(trace)+1}"
            started=monotonic()
            invoked=False
            try:
                guess=call.get("arguments",{})
                carried=relative_args(name,step.request,self.registry.recent)
                args=carried if carried is not None else sourced_args(name,step.request,self.registry,guess)
                item["arguments_source"]="observation" if carried is not None else ("model" if route=="model" and args==guess else "request")
                if subsequent and name=="web.open" and args["index"] not in unread:
                    args={"index":unread[0]}
                    item["arguments_source"]="observation"
                item["arguments"]=args
                checked(name,args)
                signature=(name,json.dumps(args,sort_keys=True,ensure_ascii=False))
                opened_url=None
                if name=="web.open" and args["index"]<=len(self.registry.results):
                    opened_url=self.registry.results[args["index"]-1]["url"]
                    signature=(name,opened_url)
                if signature in seen:
                    stop="repeated_call"
                    break
                seen.add(signature)
                activity.send("tool.start", id=key, name=name, arguments=args, selection=route,
                              arguments_source=item["arguments_source"])
                invoked=True
                value=self.registry.call(name,args,f"{rid}-{len(trace)+1}")
                if opened_url:
                    opened_urls.add(opened_url)
                item.update(ok=True,result=value)
            except (ValueError, KeyError, OSError, ET.ParseError) as exc:
                item.update(ok=False,error=str(exc))
                stop="tool_error"
            trace.append(item)
            activity.send("tool.end", id=key, name=name, invoked=invoked, ok=item["ok"],
                          arguments=args, result=item.get("result"), error=item.get("error"),
                          elapsed_ms=round((monotonic()-started)*1000))
            if not item["ok"]:break
            review=activity.after_tool(item,[p.request for p in plan[index:]])
            if review:
                hint=review
        evidence=observation_text(trace)
        extracted=evidence_answer(trace,question)
        use_tools=bool(extracted) and not model_answer
        activity.send("status", text="답변을 작성하고 있어요")
        on_text=(lambda text: activity.send("answer.delta", text=text)) if on_event and not use_tools else None
        generated,usage=self.runtime.answer(self.turns,question,self.registry.document,evidence,thinking-activity.used,max_new,on_text=on_text)
        answer=extracted if use_tools else generated
        if use_tools:
            activity.send("answer.delta", text=answer)
        self.turns.append((question,answer))
        return {"request_id":rid,"answer":answer,"answer_source":"tools" if use_tools else "model","model_answer":generated,
                "tools":trace,"routing":routing,"stop":stop,"usage":dict(usage,thinking_budget=thinking,
                   thinking_tokens=activity.used+usage["thinking_tokens"],planning_tokens=activity.used,planning_input_tokens=activity.inputs,
                   observation_brief_tokens=activity.observation_tokens,
                   answer_draft_tokens=usage["thinking_tokens"],tool_calls=len(trace),max_tools=max_tools)}

