"""Ground one function call in a supplied schema, a user request, and observed values."""
from dataclasses import dataclass
from datetime import date,datetime
import hashlib
import json
import math
import random
import re

import torch
from torch.nn import functional as F

from .data import EOS,REF,escape
from .world import QUOTED

PRIMITIVES={"string","integer","number","boolean"}
NAME=re.compile(r"[\w.-]{1,80}")
NUMBER=re.compile(r"(?<![A-Za-z0-9_.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TOKEN=re.compile(r"[\w@.+:/-]+",re.UNICODE)


def compact(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def value_key(value):
    if isinstance(value,list): return ("array",tuple(value_key(x) for x in value))
    if type(value) in (int,float): return ("number",value)
    return (type(value).__name__,value)


@dataclass
class Field:
    name: str
    description: str
    kind: str
    rule: dict
    required: bool


@dataclass
class Function:
    name: str
    description: str
    fields: list


@dataclass
class Choice:
    tokens: list
    values: list


def valid_value(value,rule):
    kind=rule["type"]
    if kind=="string":
        correct=isinstance(value,str) and rule.get("minLength",0)<=len(value)<=min(1200,rule.get("maxLength",1200))
        if correct and rule.get("format") in ("date","date-time"):
            try:
                (date if rule["format"]=="date" else datetime).fromisoformat(value)
            except ValueError:
                return False
    elif kind=="boolean":
        correct=isinstance(value,bool)
    elif kind in ("number","integer"):
        correct=type(value) in (int,float) and (type(value) is int or math.isfinite(value)) and (kind=="number" or int(value)==value)
        correct=correct and rule.get("minimum",-math.inf)<=value<=rule.get("maximum",math.inf)
    elif kind=="array":
        correct=isinstance(value,list) and rule.get("minItems",0)<=len(value)<=min(32,rule.get("maxItems",32))
        correct=correct and all(valid_value(x,rule["items"]) for x in value)
    else:
        return False
    return correct and ("enum" not in rule or any(value_key(item)==value_key(value) for item in rule["enum"]))


def check_rule(rule,allow_array=True):
    if not isinstance(rule,dict) or not isinstance(rule.get("type"),str) or rule["type"] not in (PRIMITIVES|({"array"} if allow_array else set())):
        raise ValueError("문자열·숫자·불리언 및 해당 값의 배열 스키마를 사용해 주세요.")
    accepted={"type","description","title","default","examples","enum","format","minimum","maximum",
              "minLength","maxLength","minItems","maxItems","items"}
    if rule.keys()-accepted: raise ValueError("지원하지 않는 스키마 제약이 있습니다.")
    for name in ("minimum","maximum","minLength","maxLength","minItems","maxItems"):
        if name in rule and (type(rule[name]) not in (float,int) or type(rule[name]) is float and not math.isfinite(rule[name])):
            raise ValueError("스키마 범위에는 유한한 수를 사용해 주세요.")
        if name in rule and name not in ("minimum","maximum") and (type(rule[name]) is not int or rule[name]<0):
            raise ValueError("길이와 개수는 0 이상의 정수여야 합니다.")
    for low,high in (("minimum","maximum"),("minLength","maxLength"),("minItems","maxItems")):
        if low in rule and high in rule and rule[low]>rule[high]: raise ValueError("스키마의 범위 순서를 확인해 주세요.")
    if rule.get("format") not in (None,"date","date-time"):
        raise ValueError("날짜 형식은 date 또는 date-time을 사용해 주세요.")
    if rule["type"]=="array": check_rule(rule.get("items"),False)
    if "enum" in rule:
        if not isinstance(rule["enum"],list) or not 1<=len(rule["enum"])<=28:
            raise ValueError("enum 값은 1~28개를 지정해 주세요.")
        if not all(valid_value(x,{k:v for k,v in rule.items() if k!="enum"}) for x in rule["enum"]):
            raise ValueError("enum의 값과 스키마 자료형이 다릅니다.")


def normalize(tools):
    if not isinstance(tools,list) or not 1<=len(tools)<=12: raise ValueError("함수는 1~12개를 지정해 주세요.")
    functions=[]
    seen=set()
    for wrapper in tools:
        if not isinstance(wrapper,dict): raise ValueError("함수 스키마는 JSON 객체여야 합니다.")
        if "function" in wrapper and wrapper.get("type","function")!="function": raise ValueError("function 유형이 필요합니다.")
        obj=wrapper.get("function",wrapper)
        if not isinstance(obj,dict): raise ValueError("function 객체를 확인해 주세요.")
        name=obj.get("name","")
        if not isinstance(name,str) or not NAME.fullmatch(name) or name in seen:
            raise ValueError("함수 이름이 비어 있거나 중복되거나 너무 깁니다.")
        seen.add(name)
        schema=obj.get("parameters",{"type":"object","properties":{}})
        if not isinstance(schema,dict) or schema.get("type","object")!="object":
            raise ValueError("함수 매개변수는 object여야 합니다.")
        if schema.keys()-{"type","properties","required","description","title","additionalProperties","$schema"}:
            raise ValueError("지원하지 않는 객체 스키마 제약이 있습니다.")
        props=schema.get("properties",{})
        required=schema.get("required",[])
        if not isinstance(props,dict) or len(props)>8 or not isinstance(required,list) or any(not isinstance(x,str) or x not in props for x in required):
            raise ValueError("속성은 최대 8개이며 필수 속성 이름이 정의되어야 합니다.")
        fields=[]
        for key,rule in props.items():
            if not isinstance(key,str) or not NAME.fullmatch(key): raise ValueError("속성 이름을 확인해 주세요.")
            check_rule(rule)
            fields.append(Field(key,str(rule.get("description",""))[:320],rule["type"],rule,key in required))
        functions.append(Function(name,str(obj.get("description",""))[:420],fields))
    return functions


def numbers(text):
    result=[]
    for m in NUMBER.finditer(text):
        literal=m.group().replace(",","")
        result.append(float(literal) if "." in literal else int(literal))
    return result


def candidate_values(request,field,observed):
    rule=field.rule
    if "enum" in rule: possible=list(rule["enum"])
    elif field.kind=="boolean": possible=[False,True]
    elif field.kind in ("integer","number"):
        possible=[*numbers(request),*observed]
        for x in observed:
            if isinstance(x,str) and NUMBER.fullmatch(x.strip()): possible.extend(numbers(x.strip()))
    elif field.kind=="array":
        possible=list(observed)
        for match in re.finditer(r"\[[^\[\]]{0,500}\]",request):
            try: possible.append(json.loads(match.group()))
            except ValueError: pass
        if rule["items"]["type"] in ("integer","number"):
            if ns:=numbers(request): possible.append(ns)
        elif quoted:=QUOTED.findall(request): possible.append(quoted)
    else:
        quoted=QUOTED.findall(request)
        direct=re.findall(r"(?i)(?<!\w)"+re.escape(field.name)+r"\s*[:=]\s*([^,;\n]{1,160})",request)
        dates=re.findall(r"\d{4}-\d{2}-\d{2}(?:T[\d:+.Z-]+)?|(?<![A-Za-z0-9:])(?:[01]?\d|2[0-3]):[0-5]\d(?![0-9:])",request)
        proper=re.findall(r"\b[A-Z][a-zA-Z]{1,}(?: [A-Z][a-zA-Z]{1,}){0,3}\b",request)
        words=[m.group().strip(".") for m in TOKEN.finditer(request)]
        stems=[re.sub(r"(?:이라는|이라고|에서는|으로는|부터는|까지는|에는|인데|이고|에서|으로|부터|까지|에게|이야|야|의|에|로|을|를|은|는)$","",w) for w in words]
        codes=re.findall(r"[A-Za-z]{1,8}-[0-9]{2,}",request)
        snippets=re.findall(r"[A-Za-z]+(?: [A-Za-z]+){1,5}(?=[가-힣])",request)
        possible=[*quoted,*dates,*codes,*direct,*observed,*snippets,*proper,*stems,*words]
        for size in (2,3,4):
            possible.extend(" ".join([*words[i:i+size-1],stems[i+size-1]]) for i in range(len(words)-size+1))
    unique={}
    for value in possible:
        if value is None or not valid_value(value,rule): continue
        if field.kind=="integer": value=int(value)
        unique.setdefault(value_key(value),value)
        if len(unique)>=28: break
    ordered=list(unique.values())
    seed=hashlib.blake2b((request+field.name).encode(),digest_size=8).digest()
    random.Random(seed).shuffle(ordered)
    return [None,*ordered]


def make_choice(tok,context,question,subject,labels,values,observed):
    limit=max(16,min(100,(context-48)//max(1,len(labels))))
    prefix=tok.encode("<|system|>"+escape(subject[:440])+EOS).ids
    options=[]
    for i,label in enumerate(labels):
        options.extend([tok.token_to_id(REF[i]),*tok.encode(escape(label)).ids[:limit]])
    metadata=compact(observed)[:450] if observed else ""
    end=tok.encode("<|user|>"+escape(question[:1600])+"\n관측 "+escape(metadata)+EOS+"<|choose|>").ids
    return Choice((prefix+options+end)[-context:],values)


def route_choice(tok,context,question,functions,observed):
    labels=["호출 없음 / none"]
    for f in functions:
        labels.append(f.name+" "+f.description+" ("+", ".join(s.name for s in f.fields)+")")
    return make_choice(tok,context,question,"요청에 필요한 함수 / choose the function",labels,
                       [None,*[f.name for f in functions]],observed)


def field_choice(tok,context,question,fun,field,observed,values=None):
    if values is None: values=candidate_values(question,field,observed)
    subject=f"{fun.name} {fun.description[:100]}\n인자 / parameter {field.name} ({field.kind}) {field.description}"
    labels=["제공되지 않음 / missing",*[compact(x) for x in values[1:]]]
    return make_choice(tok,context,question,subject,labels,values,observed)


def field_predictions(policy,request,fun,observed,calibrated):
    args=(policy.tok,policy.model.config.context,request,fun)
    inputs=[]
    fields=[]
    for field in fun.fields:
        visible=candidate_values(request,field,observed)
        size=len(visible)
        orders=[tuple(range(size))]
        if calibrated and size>2:
            rest=list(range(1,size))
            half=len(rest)//2
            orders.extend([(0,*reversed(rest)),(0,*rest[half:],*rest[:half])])
        order_maps=[]
        for order in dict.fromkeys(orders):
            values=[visible[i] for i in order]
            order_maps.append((len(inputs),[order.index(i) for i in range(size)]))
            inputs.append(field_choice(*args,field,observed,values))
        fields.append((visible,order_maps))
    if not inputs: return []
    probabilities=choice_logits(policy,inputs).softmax(-1)
    predicted=[]
    for values,order_maps in fields:
        aligned=[probabilities[row,indices] for row,indices in order_maps]
        index=int(torch.stack(aligned).mean(0).argmax())
        predicted.append(values[index])
    return predicted


def choice_logits(policy,choices):
    seq=[torch.as_tensor(c.tokens,device=policy.device) for c in choices]
    ids=torch.nn.utils.rnn.pad_sequence(seq,batch_first=True,padding_value=policy.pad)
    last=torch.tensor([len(s)-1 for s in seq],device=policy.device)
    h=policy.model.features(ids)[torch.arange(len(seq),device=policy.device),last]
    logits=F.linear(h,policy.model.embed.weight.index_select(0,policy.refs)).float()
    counts=torch.tensor([len(c.values) for c in choices],device=policy.device)[:,None]
    return logits.masked_fill(torch.arange(len(policy.refs),device=policy.device)[None,:]>=counts,-1e6)


def supervised(tok,context,example):
    functions=normalize(example["tools"])
    q,obs=example["request"],example.get("observed",[])
    first=route_choice(tok,context,q,functions,obs)
    name=example["name"]
    rows=[(first,first.values.index(name))]
    if name is None: return rows
    fun=next(f for f in functions if f.name==name)
    for field in fun.fields:
        choice=field_choice(tok,context,q,fun,field,obs)
        wanted=example["arguments"].get(field.name)
        key=value_key(wanted)
        labels=[value_key(v) for v in choice.values]
        if key in labels: rows.append((choice,labels.index(key)))
    return rows


def train_choices(policy,examples,scaler,weight,chunk):
    rows=[row for example in examples for row in supervised(policy.tok,policy.model.config.context,example)]
    total=torch.zeros((),device=policy.device)
    for start in range(0,len(rows),chunk):
        choices,indices=zip(*rows[start:start+chunk])
        target=torch.tensor(indices,device=policy.device)
        partial=F.cross_entropy(choice_logits(policy,choices),target,reduction="sum")/len(rows)
        scaler.scale(partial*weight).backward()
        total+=partial.detach()
    return total,len(rows)


@torch.inference_mode()
def predict(policy,request,tools,observed=None,*,field_ensemble=True):
    if not isinstance(request,str) or not request.strip() or len(request)>2400: raise ValueError("요청은 1~2,400자로 입력해 주세요.")
    if observed is None: observed=[]
    if not isinstance(observed,list) or len(observed)>12 or len(compact(observed))>1500:
        raise ValueError("관측값은 최대 12개, 합계 1,500자까지 사용합니다.")
    if any(isinstance(v,dict) or isinstance(v,list) and any(isinstance(i,(list,dict)) for i in v) for v in observed):
        raise ValueError("관측에는 원시값 또는 원시값의 배열을 사용해 주세요.")
    functions=normalize(tools)
    args=policy.tok,policy.model.config.context,request
    choice=route_choice(*args,functions,observed)
    index=int(choice_logits(policy,[choice]).argmax(1)[0])
    if not index: return {"status":"no_call","tool_calls":[],"missing":[]}
    fun=functions[index-1]
    values=field_predictions(policy,request,fun,observed,field_ensemble)
    arguments={}
    missing=[]
    for field,value in zip(fun.fields,values):
        if value is not None: arguments[field.name]=value
        elif field.required: missing.append(field.name)
    if missing: return {"status":"missing_arguments","function":fun.name,"tool_calls":[],"missing":missing}
    return {"status":"call","tool_calls":[{"name":fun.name,"arguments":arguments}],"missing":[]}


def assess(policy,examples,details=False,*,field_ensemble=True):
    results=[]
    for x in examples:
        obs=x.get("observed",[])
        prediction=predict(policy,x["request"],x["tools"],obs,field_ensemble=field_ensemble)
        functions=normalize(x["tools"])
        fun=next((f for f in functions if f.name==x["name"]),None)
        missing=sorted(f.name for f in fun.fields if f.required and f.name not in x["arguments"]) if fun else []
        call=next(iter(prediction["tool_calls"]),{})
        predicted_name=call.get("name",prediction.get("function"))
        right_name=predicted_name==x["name"]
        reachable=True
        for f in fun.fields if fun else ():
            if f.name in x["arguments"]:
                possible=candidate_values(x["request"],f,obs)
                reachable &= value_key(x["arguments"][f.name]) in {value_key(v) for v in possible}
        status="no_call" if fun is None else "missing_arguments" if missing else "call"
        actual=call.get("arguments",{})
        exact=right_name and prediction["status"]==status and sorted(prediction["missing"])==missing
        if status=="call":
            exact=exact and set(actual)==set(x["arguments"]) and all(value_key(actual[k])==value_key(v) for k,v in x["arguments"].items())
        row=dict(correct=exact,name_correct=right_name,reachable=reachable,expected_status=status,novel=bool(x.get("novel")))
        if details: row.update(example=x,actual=prediction)
        results.append(row)
    counts={k:sum(int(r[k]) for r in results) for k in ("correct","name_correct","reachable")}
    return dict(counts,total=len(results),exact_rate=counts["correct"]/max(1,len(results))),results
