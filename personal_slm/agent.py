"""One policy call per step. All input candidates are visible text or observed tool outputs."""
from dataclasses import dataclass
from codecs import utf_8_decode
from functools import lru_cache
import math
import random
import re
from decimal import Decimal, InvalidOperation

import torch
from torch.nn import functional as F
from tokenizers.decoders import ByteLevel

from .data import ACT, ACTION_NAMES, EOS, REF, escape
from .world import ARITY, Call, State, candidates, execute, segments


@dataclass
class Frame:
    tokens: list
    values: list
    argument_slots: dict | None = None
    grounded_writes: tuple | None = None


def frame(tok, request, state, history, context=1024, previous=(), *, slot_rng=None, hide_focus=False):
    context_obs = [*previous[-3:], *history]
    values=candidates(request,state,context_obs)
    if slot_rng is not None: slot_rng.shuffle(values)
    slots={s:REF[i] for i,s in enumerate(values)}
    literals=re.compile("|".join(re.escape(s) for s in sorted(slots,key=len,reverse=True))) if slots else None
    def compact(text):
        return literals.sub(lambda m:slots[m.group(0)],text) if literals else text
    parts=segments(request)
    completed=sum(o.ok for o in history)
    focus=parts[completed] if completed<len(parts) else ""
    prompt="<|user|>"+compact(escape(request[:2200]))+EOS+"<|state|>"
    past=" ".join(ACT[ACTION_NAMES.index(o.call.name)]+":"+
                  ",".join(slots.get(s,"?") for s in o.call.args)+("="+slots.get(o.value,escape(o.value[:34])) if o.ok else "=오류")
                  for o in history[-12:])
    bank=" ".join(REF[i]+escape(value[:38]) for i,value in enumerate(values))
    names=" ".join(slots[k] for k in state.notes if k in slots)
    tasks=" ".join(slots[k]+("✓" if state.tasks[k] else "") for k in state.tasks if k in slots)
    recent=" ".join(slots.get(o.value,escape(o.value[:34])) for o in previous[-3:] if o.ok)
    comparison=""
    threshold=re.search(r"(-?[0-9]+(?:\.[0-9]+)?)\s*(?:원\s*)?(?:이상|미만|이하|초과|보다\s*(?:작|크))",focus)
    if threshold and context_obs and context_obs[-1].ok:
        try:
            value,bound=Decimal(context_obs[-1].value),Decimal(threshold.group(1))
            comparison=" 관측값 "+("작음" if value<bound else "같음" if value==bound else "큼")
        except InvalidOperation: pass
    cue="" if hide_focus else compact(escape(focus))+comparison
    text=(prompt+"\n메모 "+names+"\n할 일 "+tasks+"\n인자 "+bank+"\n이전 "+recent+"\n실행 "+past+
          "\n현재 "+cue+"\n<|choose|>"+REF[30]+REF[31])
    # A referenced missing title remains a legal request and receives an error
    # from the actual tool. Only names and prior tool outputs are visible here.
    visible={o.value for o in context_obs if o.ok and o.call.name in ("note.read","calc","note.write")}
    titles={v for v in values if len(v)<=240 and (v in request or v in visible)}
    shown={o.value for o in context_obs if o.ok}
    used={v for o in context_obs if o.ok for v in o.call.args}
    listings=[o.value for o in context_obs if o.ok and o.call.name in ("note.list","task.list")]
    grounded=tuple(i for i,v in enumerate(values) if v in request or v in shown or
                   (v in state.notes or v in state.tasks) and any(v in listed for listed in listings))
    targets=tuple(i for i,v in enumerate(values) if len(v)<=240 and (i in grounded or v in used))
    allowed={
        "calc":tuple(i for i,v in enumerate(values) if len(v)<=128 and re.search(r"\d",v) and re.fullmatch(r"[\d\s.,()+*/%×÷−-]+",v)),
        "note.read":tuple(i for i,v in enumerate(values) if v in state.notes or v in titles),
        "task.done":targets,"task.add":targets,"note.write":targets,
    }
    return Frame(tok.encode(text).ids[-context:],values,allowed,grounded)


class Policy:
    def __init__(self,model,tok):
        self.model,self.tok=model,tok
        self.device=next(model.parameters()).device
        self.actions=torch.tensor([tok.token_to_id(s) for s in ACT],device=self.device)
        self.refs=torch.tensor([tok.token_to_id(s) for s in REF[:30]],device=self.device)
        self.pad=tok.token_to_id("<|pad|>")

    def logits(self,frames):
        seqs=[torch.tensor(f.tokens,device=self.device) for f in frames]
        ids=torch.nn.utils.rnn.pad_sequence(seqs,batch_first=True,padding_value=self.pad)
        last=torch.tensor([len(s)-1 for s in seqs],device=self.device)
        h=self.model.features(ids)
        rows=torch.arange(len(frames),device=self.device)
        act=F.linear(h[rows,last-2],self.model.embed.weight.index_select(0,self.actions)).float()
        # Persistent writes require grounded titles, and notes also need a body.
        blocked_actions=[]
        for f in frames:
            blocked=set()
            if f.grounded_writes is not None:
                blocked={name for name in ("task.add","task.done","note.write") if not (f.argument_slots or {}).get(name)}
                if not f.grounded_writes: blocked.add("note.write")
            blocked_actions.append([name in blocked for name in ACTION_NAMES])
        act=act.masked_fill(torch.tensor(blocked_actions,device=self.device),-1e6)
        weights=self.model.embed.weight.index_select(0,self.refs)
        one=F.linear(h[rows,last-1],weights).float()
        two=F.linear(h[rows,last],weights).float()
        counts=torch.tensor([max(1,len(f.values)) for f in frames],device=self.device)
        invalid=torch.arange(len(self.refs),device=self.device)[None,:]>=counts[:,None]
        return act,one.masked_fill(invalid,-1e6),two.masked_fill(invalid,-1e6)

    def condition_arguments(self,frames,names,heads):
        action,first,second=heads
        first_blocked=[]; second_blocked=[]
        for f,name in zip(frames,names):
            allowed=(f.argument_slots or {}).get(name)
            first_blocked.append([bool(allowed) and i not in allowed for i in range(len(self.refs))])
            allowed_body=f.grounded_writes if name=="note.write" else None
            second_blocked.append([bool(allowed_body) and i not in allowed_body for i in range(len(self.refs))])
        return (action,first.masked_fill(torch.tensor(first_blocked,device=self.device),-1e6),
                second.masked_fill(torch.tensor(second_blocked,device=self.device),-1e6))

    def teach(self,frames,calls):
        logits=self.condition_arguments(frames,[c.name for c in calls],self.logits(frames))
        indices=[]
        for f,c in zip(frames,calls):
            indices.append([ACTION_NAMES.index(c.name)]+[f.values.index(v) for v in c.args]+[-100]*(2-len(c.args)))
        labels=torch.tensor(indices,device=self.device)
        losses=[F.cross_entropy(logits[0],labels[:,0])]
        for i in (1,2):
            if (labels[:,i]!=-100).any():
                losses.append(F.cross_entropy(logits[i],labels[:,i],ignore_index=-100))
        return torch.stack(losses).mean()

    def choose(self,frames,temperature=0.,*,heads=None):
        if heads is None: heads=self.logits(frames)
        def draw(logits):
            dist=torch.distributions.Categorical(logits=logits/max(temperature,.05) if temperature else logits)
            ids=dist.sample() if temperature else logits.argmax(1)
            return ids.detach().tolist(),dist.log_prob(ids),dist.entropy()
        tool,lp0,e0=draw(heads[0])
        names=[ACTION_NAMES[i] for i in tool]
        _,one,two=self.condition_arguments(frames,names,heads)
        arg1,lp1,e1=draw(one)
        arg2,lp2,e2=draw(two)
        calls=[]
        for row,(f,name) in enumerate(zip(frames,names)):
            args=tuple(f.values[idx] if f.values else "" for idx in (arg1[row],arg2[row])[:ARITY[name]])
            calls.append(Call(name,args))
        arity=torch.tensor([len(c.args) for c in calls],device=self.device)
        lp=lp0+(arity>0)*lp1+(arity>1)*lp2
        entropy=e0+(arity>0)*e1+(arity>1)*e2
        return calls,lp,entropy


@lru_cache(maxsize=3)
def token_bytes(tok):
    if not isinstance(tok.decoder,ByteLevel): return None
    direct=[*range(33,127),*range(161,173),*range(174,256)]
    table={chr(b):b for b in direct}
    for offset,b in enumerate(i for i in range(256) if i not in direct):
        table[chr(256+offset)]=b
    return tuple(bytes(table[c] for c in tok.id_to_token(i)) for i in range(tok.get_vocab_size()))


def next_text_token(scores,raw_tokens,pending,stops,remaining):
    first=int(scores.argmax())
    if raw_tokens is None: return first,b""
    def next_prefix(i):
        if i in stops: return None if pending else b""
        raw=pending+raw_tokens[i]
        try: decoded,consumed=utf_8_decode(raw,"strict",False)
        except UnicodeDecodeError: return None
        if any(c=="\ufffd" or ord(c)<32 and c not in "\n\r\t" or 127<=ord(c)<=159 for c in decoded):
            return None
        tail=raw[consumed:]
        if tail:
            if len(tail)>=2 and tail[0]==237 and tail[1]>=160: return None
            length=2 if tail[0]<224 else 3 if tail[0]<240 else 4
            if length-len(tail)>remaining: return None
        return tail
    tail=next_prefix(first)
    if tail is not None: return first,tail
    for i in scores.argsort(descending=True).tolist():
        tail=next_prefix(i)
        if tail is not None and math.isfinite(float(scores[i])): return i,tail
    raise ValueError("no valid text continuation")


@torch.inference_mode()
def generate(model,tok,turns,max_new=140):
    prompt="".join(f"<|{role}|>"+escape(text)+EOS for role,text in turns if role in ("user","assistant"))
    ids=tok.encode(prompt+"<|assistant|>").ids
    answer=[]
    device=next(model.parameters()).device
    end=tok.token_to_id(EOS)
    role_ids={tok.token_to_id("<|"+s+"|>") for s in ["user","assistant","state","system","choose","pad"]}
    stops=role_ids|{end}
    raw_tokens=token_bytes(tok)
    pending=b""
    cache=None
    limit=max(1, model.config.context-min(max_new,model.config.context//2))
    ids=ids[-limit:]
    for position in range(max_new):
        if cache is not None and cache[0][0].shape[2]>=model.config.context:
            cache=None
            ids=ids[-limit:]
        x=torch.tensor([ids if cache is None else ids[-1:]],device=device)
        logits,cache=model.decode(x,cache)
        scores=logits[0].float()
        # Suppress repeated trigrams in open-ended answers.
        if len(answer)>=3 and not pending:
            blocked=[answer[i+2] for i in range(len(answer)-2) if answer[i:i+2]==answer[-2:]]
            if blocked: scores[blocked]=-float("inf")
        scores[[tok.token_to_id(s) for s in ACT+REF]]=-float("inf")
        nxt,pending=next_text_token(scores,raw_tokens,pending,stops,max_new-position-1)
        if nxt in stops: break
        ids.append(nxt)
        answer.append(nxt)
    return tok.decode(answer).strip()


def describe(history):
    if not history: return "요청을 조금 더 구체적으로 적어 주세요."
    if not history[-1].ok: return history[-1].value
    phrases=[]
    for h in history:
        n,a=h.call.name,h.call.args
        if not h.ok: continue
        if n=="calc": phrases.append(f"{a[0]} = {h.value}")
        elif n=="note.read": phrases.append(f"메모 ‘{a[0]}’\n{h.value}")
        elif n=="note.write": phrases.append(f"‘{a[0]}’ 메모에 저장했습니다.\n{h.value}")
        elif n=="task.add": phrases.append(f"‘{a[0]}’ 항목을 할 일에 등록했습니다.")
        elif n=="task.done": phrases.append(f"‘{a[0]}’ 항목을 완료로 표시했습니다.")
        else: phrases.append(h.value)
    return "\n".join(phrases)


@torch.inference_mode()
def respond(policy,state,request,prior=(),limit=20,previous=()):
    history=[]
    policy.model.eval()
    for _ in range(limit):
        f=frame(policy.tok,request,state,history,policy.model.config.context,previous)
        calls,_,_=policy.choose([f])
        call=calls[0]
        if call.name=="chat" and not history:
            answer=generate(policy.model,policy.tok,[*prior,("user",request)])
            return answer or "질문을 한 문장으로 다시 적어 주세요.",history
        if call.name in ("chat","finish"):
            return describe(history),history
        if history and call==history[-1].call:
            return describe(history)+"\n같은 호출이 반복되어 여기서 멈췄습니다.",history
        obs=execute(state,call)
        history.append(obs)
        if not obs.ok:
            return describe(history),history
    return describe(history)+"\n한 번에 실행할 수 있는 단계에 도달했습니다.",history
