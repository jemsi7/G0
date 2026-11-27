"""Deterministic personal tools and held-out, stateful learning environments."""
import ast
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal, DecimalException, localcontext
import operator
import random
import re

from .data import ACTION_NAMES

ARITY = {"chat":0,"finish":0,"calc":1,"note.read":1,"note.write":2,"note.list":0,"task.add":1,"task.done":1,"task.list":0}
OPS = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul, ast.Div:operator.truediv, ast.Mod:operator.mod}
QUOTED = re.compile(r"""["“‘'「『《]([^"”’'」』》\n]{1,240})["”’'」』》]""")
EXPR = re.compile(r"(?<![\d.])[-−+]?[\d(][\d.,() \t]*(?:[+*/%×÷−-][\d.,() \t]+)+")
SPLIT = re.compile(r"\s*(?:[;；\n]|[.!?。](?=\s|$)|(?:그\s*다음(?:에는|에)?|그런\s*뒤(?:에)?|이어서|마지막으로|그리고|then|after that|finally)[,，]?\s*)\s*", re.I)


@dataclass
class State:
    notes: dict = field(default_factory=dict)
    tasks: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Call:
    name: str
    args: tuple = ()


@dataclass
class Observation:
    call: Call
    ok: bool
    value: str


def calculate(text):
    if not isinstance(text,str) or len(text)>128:
        raise ValueError("수식은 128자까지 입력할 수 있습니다.")
    text=text.strip().translate(str.maketrans({"×":"*","÷":"/","−":"-",",":None}))
    if not re.fullmatch(r"[\d+*/%().\s-]+",text):
        raise ValueError("숫자와 사칙연산 기호로 수식을 적어 주세요.")
    try:
        node=ast.parse(text,mode="eval")
    except (SyntaxError,ValueError) as e:
        raise ValueError("수식의 괄호와 연산자를 확인해 주세요.") from e
    if len(list(ast.walk(node)))>64:
        raise ValueError("수식이 너무 깁니다.")
    def visit(n):
        if isinstance(n,ast.Constant) and type(n.value) in (int,float):
            return Decimal(ast.get_source_segment(text,n))
        if isinstance(n,ast.UnaryOp) and type(n.op) in (ast.UAdd,ast.USub):
            v=visit(n.operand)
            return v if isinstance(n.op,ast.UAdd) else -v
        if isinstance(n,ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](visit(n.left),visit(n.right))
        raise ValueError("지원하는 사칙연산으로 적어 주세요.")
    try:
        with localcontext() as ctx:
            ctx.prec=24
            result=visit(node.body)
    except (DecimalException, ZeroDivisionError) as e:
        raise ValueError("0으로 나누거나 표현 범위를 넘는 계산입니다.") from e
    if not result.is_finite() or abs(result)>Decimal("1e30"):
        raise ValueError("계산 범위를 넘었습니다.")
    return format(result.normalize(),"f") if result else "0"


def execute(state, call):
    name,args=call.name,call.args
    if name not in ARITY or name in ("chat","finish") or len(args)!=ARITY[name]:
        return Observation(call,False,"도구 호출 형식을 확인해 주세요.")
    if any(not isinstance(v,str) or not v.strip() or len(v)>1500 for v in args):
        return Observation(call,False,"비어 있거나 너무 긴 인자입니다.")
    if args and name not in ("calc",) and len(args[0])>240:
        return Observation(call,False,"제목은 240자까지 입력할 수 있습니다.")
    if name=="calc":
        try: value=calculate(args[0])
        except ValueError as e: return Observation(call,False,str(e))
    elif name=="note.read":
        if args[0] not in state.notes: return Observation(call,False,"해당 메모가 없습니다.")
        value=state.notes[args[0]]
    elif name=="note.write":
        state.notes[args[0]]=args[1]
        value=args[1]
    elif name=="note.list": value=" · ".join(state.notes) or "메모가 없습니다."
    elif name=="task.list": value=" · ".join(("☑ " if done else "☐ ")+s for s,done in state.tasks.items()) or "할 일이 없습니다."
    elif name=="task.add":
        state.tasks.setdefault(args[0],False)
        value=args[0]
    else:
        if args[0] not in state.tasks: return Observation(call,False,"해당 할 일이 없습니다.")
        state.tasks[args[0]]=True
        value=args[0]
    return Observation(call,True,value)


def segments(request):
    # Ignore punctuation/connectives inside quoted arguments. No action or goal enters this split.
    quotes=[]
    def shield(m):
        quotes.append(m.group(0))
        return f"\x00{len(quotes)-1}\x00"
    masked=QUOTED.sub(shield,request.replace("\x00","\ufffd"))
    def recover(s): return re.sub("\x00(\\d+)\x00",lambda m:quotes[int(m.group(1))],s)
    return [recover(seg).strip(" ,，") for seg in SPLIT.split(masked) if seg.strip(" ,，")]


def candidates(request, state, history):
    quoted=QUOTED.findall(request)
    # Free-form titles and content, e.g. "메모 제목: 입금, 내용: 금요일".
    labelled=re.findall(r"(?:제목|내용|할 일|메모 이름)\s*[:=]\s*([^,;\n]{1,140})",request)
    expr=[s.strip().rstrip(".,") for s in EXPR.findall(request)]
    bare=[]
    patterns=(
        r"^(.{1,100}?)(?:을|를)?\s*할\s*일(?:로|에| 목록에)\s*(?:추가|등록|넣|올려)",
        r"^할\s*일\s*(?:추가|등록)?\s*[:：]\s*(.+)$",
        r"^할\s*일(?: 목록)?에\s+(.{1,100}?)(?:을|를)?\s*(?:추가|등록|넣|올려)",
        r"^(.{1,100}?)(?:\s*할\s*일|\s*작업)?(?:을|를)?\s*(?:완료(?:로|해|했| 처리)|끝낸 것으로)",
        r"^(?:메모\s*)?(.{1,100}?)(?:이라는|라는|이란|란)\s*메모",
        r"^(.{1,100}?)\s*메모(?:를|을)?\s*(?:열|읽|찾|보여)",
        r"^(.{1,100}?)\s*메모에\s+(.{1,240}?)(?:이라고|라고|을|를)?\s*(?:적어|써\s*줘|저장|기록|남겨)",
    )
    for part in segments(request):
        for pattern in patterns:
            match=re.search(pattern,part)
            if match: bare.extend(s.strip(" '‘’“”\"") for s in match.groups())
    observations=[h.value for h in reversed(history) if h.ok and h.call.name in ("calc","note.read","note.write")]
    stored=[*state.notes,*state.tasks]
    mentioned=[s for s in stored if s in request]
    values=quoted+expr+labelled+observations+mentioned+bare+stored
    return list(dict.fromkeys(v for v in values if v and len(v)<=1500))[:30]


TITLES = {
    "train":(["예산","기차표","도시락","작업실","정기권","노트","정원","우편","수업","장보기","박물관","식비"],["정리","정산","사본","기록","합계","확인","제출","준비"]),
    "dev":(["카페","재료","출장","영수증","곡물","음료"],["메모","점검","금액","전달","최종"]),
    "test":(["도서관","봄소풍","연습실","택시비","원고","수영장","전시회","꽃시장"],["장부","요약","결산","검토","반영","보관"]),
}
PHRASES = {
 "calc":(["{0} 계산해 줘","수식 {0}의 값을 구해 줘","{0}의 결과를 알려 줘"],["{0} 값을 계산해 봐"],["{0}을 계산기로 풀어 줘","계산이 필요해. {0}"]),
 "calc_prev":(["방금 읽은 수식을 계산해 줘","그 내용의 계산값을 구해 줘"],["읽은 식의 값을 계산해"],["거기에 적힌 식을 계산해 줘","꺼낸 수식의 답을 구해 줘"]),
 "note.read":(["{0} 메모를 읽어 줘","메모 {0}를 열어 줘","{0}의 메모 내용을 찾아 줘"],["메모 {0}의 내용을 알려 줘"],["{0}에 적어 둔 메모를 꺼내 줘","메모 제목 {0}를 열람해 줘"]),
 "note.write":(["{0} 메모에 {1} 적어 줘","제목 {0}로 {1} 메모를 남겨 줘","{1} 내용을 {0}에 기록해 줘"],["메모 {0}에 {1}을 기입해"],["{0}라는 이름으로 {1} 내용을 보관해 줘","{1}을 {0} 메모에 써 둬"]),
 "write_prev":(["방금 결과를 {0} 메모에 저장해 줘","그 값을 {0}에 메모해 줘"],["그 결과를 {0} 제목으로 남겨"],["나온 값을 {0} 메모로 보관해 줘","직전 결과를 {0}에 옮겨 적어 줘"]),
 "note.list":(["메모 목록을 보여 줘","저장된 메모들을 나열해 줘"],["메모 제목을 모두 보여 줘"],["가지고 있는 메모 제목을 훑어 줘","내 메모가 어떤 게 있는지 알려 줘"]),
 "task.add":(["할 일에 {0} 추가해 줘","{0}를 할 일로 등록해 줘","{0} 할 일을 새로 만들어 줘"],["{0}를 할 일 목록에 넣어"],["해야 할 일로 {0}를 올려 줘","{0}를 할 일 목록에 적어 줘"]),
 "task.done":(["할 일 {0}를 완료 처리해 줘","{0} 작업을 끝낸 것으로 표시해 줘"],["할 일 {0}를 완료해"],["{0} 할 일을 마쳤다고 체크해 줘","끝난 일 {0}에 완료 표시해 줘"]),
 "task.list":(["할 일 목록을 보여 줘","내 할 일을 나열해 줘"],["지금 할 일을 전부 보여 줘"],["해야 할 일이 뭐가 있는지 펼쳐 줘","등록한 할 일을 쭉 보여 줘"]),
}
CONTENT=["금요일까지 회신","창가 자리","회의 후 검토","서류 두 장","영수증 첨부","일정을 확인","파란 표지","출발 전에 챙기기"]

TRAIN_PHRASING={
    "note.list":("내가 넣어 둔 메모들이 뭐였지","메모장의 항목 이름만 쭉 적어줄래","작성한 메모들을 한눈에 보고 싶어",
                 "기록해 놓은 것들 제목만 알려줘","메모장에 어떤 항목들이 남았어","내용을 펼칠 필요 없이 메모 이름을 나열해줘",
                 "내 기록 목록 부탁해","작성한 노트가 몇 개 있는데 제목들이 궁금해"),
    "note.read":("{0}란 이름의 기록에 뭐라고 쓰여 있어","적어 놓은 {0} 본문 좀 확인하자","원본 {0}의 내용을 가져와",
                 "노트 중에서 {0} 하나만 보여줄래","{0}에는 무슨 내용이 있지","{0}에 남긴 글을 보고 싶어"),
    "note.write":("{0}라는 제목 아래 {1}라고 써둘래","기록할 내용은 {1}, 노트 이름은 {0}야","메모장에 {0} 항목을 두고 {1}로 채워줘",
                  "{0}에 들어갈 본문은 {1}야","{1}라고 기억해 둬, 메모 이름은 {0}야","{0} 노트를 {1}로 갱신해줘"),
    "task.add":("{0}도 해야 하니 목록에 넣어둘래","내 할 일에 새 항목 {0} 하나 만들어","할 거리가 하나 더 있어, {0}",
                "{0}를 해야 할 것으로 체크해 둬","아직 해야 하는 {0} 건을 등록해","작업 목록에 {0} 한 줄 부탁해"),
    "task.done":("{0}는 다 했으니 끝난 항목으로 바꿔","할 거리에 있는 {0} 건을 마감해","{0} 옆에 완료 표시 부탁해",
                 "{0} 항목의 상태를 마침으로 변경해줘","{0}는 이제 처리했어, 체크해 줄래","작업 {0}를 끝낸 목록으로 보내줘"),
    "task.list":("할 거리가 지금 뭐가 있지","등록해 놓은 작업들 이름을 적어줘","지금 내 작업 목록 좀 볼래","어떤 할 일을 적어뒀는지 확인하고 싶어"),
    "calc":("{0} 값이 얼마인지 구해볼래","이 연산의 답이 필요해, {0}","계산기에 {0}를 넣어봐","{0} 결과가 몇이야"),
    "calc_prev":("그 식의 숫자 결과가 필요해","앞에서 가져온 수식대로 연산해줘","조금 전 확인한 내용으로 답을 구해","읽은 값이 수식이니까 풀어볼래"),
    "write_prev":("얻은 수치를 {0}에 기록해두자","{0}에는 직전 답을 담아줘","방금 나온 값으로 {0} 내용을 채워","앞에서 구한 결과를 {0}에 써둘래"),
}


@dataclass
class Episode:
    request: str
    initial: State
    calls: list
    final: State
    effects: list
    family: str = ""
    goal_chains: tuple = ()


def episode(split,seed,level=1):
    if level>=3 and seed%4==0:
        return conditional_episode(split,seed,level)
    r=random.Random(seed)
    titles,words=TITLES[split]
    a,b,c=r.sample(titles,3)
    src=a+" "+r.choice(words)
    dest=b+" "+r.choice(words)
    task=c+" "+r.choice(words)
    formula=f"{r.randint(8,790)} {r.choice(['+','-','*'])} {r.randint(2,37)}"
    value=calculate(formula)
    base=State({src:formula},{})
    phrase_index={"train":0,"dev":1,"test":2}[split]
    terms = []
    def add(kind,name,args,display):
        forms=PHRASES[kind][phrase_index]
        if split=="train" and r.random()<.62: forms=TRAIN_PHRASING[kind]
        text=r.choice(forms).format(*(f"‘{x}’" for x in display))
        terms.append((text,Call(name,tuple(args))))
    def single(name):
        if name=="calc": add("calc",name,[formula],[formula])
        elif name=="note.read": add(name,name,[src],[src])
        elif name=="note.write":
            content=r.choice(CONTENT)+f" {r.randint(1,100)}"
            add(name,name,[dest,content],[dest,content])
        elif name=="task.add": add(name,name,[task],[task])
        elif name=="task.done": base.tasks[task]=False; add(name,name,[task],[task])
        else: add(name,name,[],[])
    if level<=1:
        single(r.choice(ACTION_NAMES[2:]))
    else:
        add("note.read","note.read",[src],[src])
        add("calc_prev","calc",[formula],[])
        if level>=3:
            add("write_prev","note.write",[dest,value],[dest])
        if level>=4:
            single("task.add")
        extra=[("note.read",Call("note.read",(dest,)),[dest]),("task.list",Call("task.list"),[]),
               ("task.done",Call("task.done",(task,)),[task]),("note.list",Call("note.list"),[])]
        r.shuffle(extra)
        for kind,call,shown in extra[:max(0,level-4)]:
            add(kind,kind,call.args,shown)
        if level>8:
            title=src+" "+r.choice(words)
            content=r.choice(CONTENT)
            add("note.write","note.write",[title,content],[title,content])
            if level>=10: add("note.read","note.read",[title],[title])
        if level>10:
            extra_src=src+" 2"
            other_formula=f"{r.randint(5,320)} + {r.randint(4,91)}"
            base.notes[extra_src]=other_formula
            value2=calculate(other_formula)
            next_title=dest+" 2"
            tail=[("note.read","note.read",[extra_src],[extra_src]),("calc_prev","calc",[other_formula],[]),
                  ("write_prev","note.write",[next_title,value2],[next_title]),("note.read","note.read",[next_title],[next_title]),
                  ("task.add","task.add",[task+" 2"],[task+" 2"]),("task.list","task.list",[],[])]
            for kind,name,args,display in tail[:level-10]: add(kind,name,args,display)
    if level>=4 and r.random()<.5:
        # Independent operation may precede a lookup, while data dependencies retain their order.
        item=terms.pop(3)
        terms.insert(r.randrange(0,3),item)
    sep=r.choice(["; ",". 그리고 ",". 그다음 ", "\n", ". 이어서 "])
    request=sep.join(t for t,_ in terms)
    state=deepcopy(base)
    calls=[c_ for _,c_ in terms]
    obs=[execute(state,call) for call in calls]
    if not all(x.ok for x in obs): raise AssertionError("invalid demonstration")
    return Episode(request,base,calls,state,obs)


def conditional_episode(split,seed,level):
    r=random.Random(seed)
    names,words=TITLES[split]
    first,second,third=r.sample(names,3)
    source=first+" "+r.choice(words)
    archive=second+" "+r.choice(words)
    alert=third+" "+r.choice(words)
    threshold=r.choice([30,50,100,150])
    total=threshold+r.choice([-12,-5,-1,0,1,7,14])
    delta=r.randint(2,15)
    formula=f"{total-delta} + {delta}"
    initial=State({source:formula},{})
    quoted=lambda name:"‘"+name+"’"
    qsrc,qar,qalert=map(quoted,(source,archive,alert))
    reverse=r.random()<.5
    if split=="train":
        lookup=f"메모 {qsrc}의 수식을 읽어 줘"
        calc="꺼낸 식을 계산해 줘"
        if reverse:
            condition=r.choice([f"값이 {threshold} 미만이면 할 일에 {qalert}를 넣고 나머지 경우엔 {qar}에 결과를 메모해 줘",
                                f"{threshold}원 미만일 때는 {qalert} 건을 할 일로 등록하고, 같은 값이거나 더 크면 {qar} 메모에 그 액수를 남겨",
                                f"결과가 {threshold}보다 작다면 {qalert} 작업을 만들고, 아니면 결산 메모 {qar}에 그 값을 담아"])
        else:
            condition=r.choice([f"계산 결과가 {threshold} 이상이면 할 일 {qalert}를 추가하고 미만이면 결과를 {qar} 메모에 저장해 줘",
                                f"{threshold}원 이상인 경우 {qalert} 건을 작업 목록에 올리고 그 아래면 {qar}에 액수를 기록해",
                                f"합계가 {threshold}보다 작을 때는 {qar} 메모에 그 값을, 나머지는 할 일에 {qalert}를 등록해"])
    else:
        lookup=f"{qsrc} 메모 내용을 열어 줘"
        calc="방금 가져온 수식을 계산해"
        condition=(f"그 값이 {threshold} 이상일 때만 {qalert}를 할 일로 만들고, 작으면 {qar}에 그 값을 써 줘"
                   if not reverse else f"그 값이 {threshold} 미만이면 {qalert}를 할 일로 만들고, 그렇지 않으면 {qar}에 그 값을 저장해")
    terms=[lookup,calc,condition]
    calls=[Call("note.read",(source,)),Call("calc",(formula,)),
           Call("task.add",(alert,)) if ((total>=threshold) != reverse) else Call("note.write",(archive,str(total)))]
    i=2
    while len(calls)<level:
        title=first+" "+str(i)
        copy=second+" "+str(i)
        todo=third+" "+str(i)
        expr=f"{r.randint(2,70)} * {r.randint(2,11)}"
        initial.notes[title]=expr
        pairs=[(f"{quoted(title)} 메모도 읽어 줘",Call("note.read",(title,))),
               ("방금 읽은 식을 계산해 줘",Call("calc",(expr,))),
               (f"그 답을 {quoted(copy)}에 메모해 줘",Call("note.write",(copy,calculate(expr)))),
               (f"{quoted(todo)}를 할 일로 추가해 줘",Call("task.add",(todo,))),
               (f"할 일 {quoted(todo)}를 완료해 줘",Call("task.done",(todo,))),
               ("메모 목록을 보여 줘",Call("note.list"))]
        for q,c in pairs[:level-len(calls)]:
            terms.append(q); calls.append(c)
        i+=1
    state=deepcopy(initial)
    obs=[execute(state,c) for c in calls]
    if not all(o.ok for o in obs): raise AssertionError("invalid conditional world")
    return Episode(r.choice(["; ",". 그리고 ","\n"]).join(terms),initial,calls,state,obs)


def unrequested_changes(ep,history):
    notes,tasks=ep.initial.notes.copy(),ep.initial.tasks.copy()
    expected={o.call for o in ep.effects}
    changes=overwrites=0
    for o in history:
        if not o.ok or o.call.name not in ("note.write","task.add","task.done"): continue
        name=o.call.name
        key=o.call.args[0]
        unexpected=o.call not in expected
        if name=="note.write":
            changed=notes.get(key)!=o.value
            overwrites+=int(unexpected and changed and key in notes)
            notes[key]=o.value
        elif name=="task.add":
            changed=key not in tasks
            tasks.setdefault(key,False)
        else:
            changed=tasks.get(key) is False
            tasks[key]=True
        changes+=int(unexpected and changed)
    return changes,overwrites


def verdict(ep,state,history,ended):
    if ep.goal_chains:
        positions=[0]*len(ep.goal_chains)
        allowed_writes=set()
        clean=True
        for obs in history:
            if not obs.ok:
                clean=False
                continue
            effect=(obs.call,obs.value)
            advanced=False
            for i,chain in enumerate(ep.goal_chains):
                if positions[i]<len(chain) and chain[positions[i]]==effect:
                    positions[i]+=1
                    advanced=True
                    break
            if obs.call.name in ("note.write","task.add","task.done"):
                if advanced: allowed_writes.add(effect)
                elif effect not in allowed_writes: clean=False
        covered=sum(positions)
        count=sum(map(len,ep.goal_chains))
        return bool(ended and clean and covered==count and state==ep.final),covered/count
    # Each requested observable effect must exist, including reads whose results never mutate storage.
    expected=[(v.call,v.value) for v in ep.effects]
    actual=[(v.call,v.value) for v in history if v.ok]
    correct_prefix=0
    for a,b in zip(actual,expected):
        if a!=b: break
        correct_prefix+=1
    complete=(ended and state==ep.final and actual==expected and len(history)==len(expected))
    return complete,correct_prefix/max(1,len(expected))
