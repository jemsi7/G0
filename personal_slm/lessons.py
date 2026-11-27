"""Supervised dialogues, checkable explanatory steps, and realistic tool demonstrations."""
from copy import deepcopy
from pathlib import Path
import random
import re
import json

import numpy as np
import torch
from torch.nn import functional as F

from .agent import frame
from .goals import training_episode
from .practical import turns as practical_turns
from .data import encode_chat,question_fingerprint
from .world import CONTENT, TITLES, Call, Observation, State, calculate, execute


DIALOGUES=[
 ("안녕","안녕하세요. 무엇을 도와드릴까요?"),("반가워","반갑습니다. 오늘 어떤 일을 함께할까요?"),
 ("고마워","도움이 되었다니 기쁩니다."),("할 수 있는 일을 알려 줘","대화와 계산을 하고, 메모를 읽거나 저장하고, 할 일을 등록하고 완료할 수 있습니다."),
 ("내 메모는 어디에 저장돼?","메모와 할 일은 이 컴퓨터에 저장됩니다."),("자기소개 해 줘","저는 이 컴퓨터에서 실행되는 개인 비서입니다. 궁금한 것을 묻거나 메모와 할 일을 맡겨 주세요."),
 ("회의를 짧게 진행하려면 어떻게 해?","결정할 안건을 먼저 공유하세요. 각 안건에 시간을 정하고 마지막에는 담당자와 다음 행동을 확인하면 좋습니다."),
 ("일기를 시작하고 싶어","오늘 기억나는 일 하나, 그때 느낀 점 하나, 내일 해 볼 일 하나를 적어 보세요."),
 ("물 마시는 습관을 들이고 싶어","책상에 물컵을 두고 식사나 휴식처럼 이미 하는 일과 함께 물을 마셔 보세요."),
 ("새 책을 읽을 시간을 만들고 싶어","매일 같은 시간에 짧게 읽을 분량을 정해 보세요. 잠들기 전 다섯 쪽처럼 부담이 작은 목표로 시작할 수 있습니다."),
 ("What can you help with?","I can answer questions, calculate, save notes, and keep track of tasks."),
 ("Hello","Hello! What would you like to work on?"),("Thanks for your help","You're welcome."),
]


class ChatBank:
    def __init__(self,root,split):
        self.groups={"ko":[],"en":[]}
        self.worked=[]
        self.excluded={}
        self.concise=[]
        self.reading=None
        self.reading_draws=0
        reading_path=Path(root)/"grounded-reading-v1.npz"
        if split=="train" and reading_path.is_file():
            from .data import sha
            manifest=json.loads((Path(root)/"grounded-reading-source.json").read_text())
            if manifest["split"]!="train" or sha(reading_path)!=manifest["data_sha256"] or sha(Path(root)/"tokenizer.json")!=manifest["tokenizer_sha256"]:
                raise ValueError("incompatible grounded reading training data")
            with np.load(reading_path,allow_pickle=False) as file:
                data={k:file[k] for k in ("ids","mask","offsets")}
            sizes=np.diff(data["offsets"])
            order=np.argsort(sizes)
            self.reading=(data,order,sizes[order])
        sealed=set()
        fingerprints=Path(root)/"sealed-questions.json"
        if split=="train":
            from tokenizers import Tokenizer
            tok=Tokenizer.from_file(str(Path(root)/"tokenizer.json"))
            user,end=tok.token_to_id("<|user|>"),tok.token_to_id("<|end|>")
        if split=="train" and fingerprints.exists():
            from .data import sha
            manifest=json.loads(fingerprints.read_text())
            if manifest["tokenizer"]!=sha(Path(root)/"tokenizer.json"): raise ValueError("question fingerprints have a different tokenizer")
            sealed=set(manifest["fingerprints"])
        if split=="train" and (Path(root)/"gsm8k-train.jsonl.gz").is_file():
            from .mathdata import rows
            self.worked=rows(root,"train")
        for f in sorted(Path(root).glob(f"*.{split}.npz")):
            with np.load(f,allow_pickle=False) as b:
                data={k:b[k] for k in ("ids","mask","offsets")}
            if sealed:
                offsets=data["offsets"]
                keep=np.ones(len(offsets)-1,dtype=bool)
                ids=data["ids"]
                for pos in np.flatnonzero(ids==user):
                    window=ids[pos+1:pos+65]
                    stop=np.flatnonzero(window==end)
                    if question_fingerprint(window[:stop[0]] if len(stop) else window) in sealed:
                        keep[np.searchsorted(offsets,pos,side="right")-1]=False
                self.excluded[f.name]=int((~keep).sum())
                if not keep.any(): continue
                if not keep.all(): data["allowed"]=np.flatnonzero(keep)
            if len(data["offsets"])>1:
                self.groups[f.name[:2]].append(data)
                if split=="train" and f.name.startswith("ko-"):
                    offsets=data["offsets"]; last=offsets[1:]-1; sizes=np.diff(offsets)
                    eligible=(sizes>=18)&(sizes<=360)&(data["ids"][last]==end)&(data["mask"][last]!=0)
                    indices=np.flatnonzero(eligible)
                    if "allowed" in data: indices=np.intersect1d(indices,data["allowed"],assume_unique=True)
                    if len(indices): self.concise.append((data,indices))
        if not all(self.groups.values()):
            raise ValueError("both Korean and English public conversation banks are required")

    def sample(self,rng,limit):
        for _ in range(60):
            lang="ko" if rng.random()<.79 else "en"
            b=rng.choice(self.groups[lang])
            offsets=b["offsets"]
            allowed=b.get("allowed")
            i=int(allowed[rng.randrange(len(allowed))]) if allowed is not None else rng.randrange(len(offsets)-1)
            s,e=map(int,offsets[i:i+2])
            ids=b["ids"][s:e]
            mask=b["mask"][s:e].astype(bool)
            positives=np.flatnonzero(mask)
            if not len(positives): continue
            start=0 if positives[0]<limit-10 else max(0,int(positives[0])-limit//2)
            current=mask[start:start+limit]
            if current[1:].any(): return ids[start:start+limit].tolist(),current.tolist()
        raise RuntimeError("unable to sample an assistant text")

    def short_korean(self,tok,rng,limit):
        assistant=tok.token_to_id("<|assistant|>")
        for _ in range(18 if self.concise else 0):
            bank,options=rng.choice(self.concise)
            i=int(options[rng.randrange(len(options))])
            lo,hi=map(int,bank["offsets"][i:i+2])
            if hi-lo>limit: continue
            ids=bank["ids"][lo:hi]
            turns=np.flatnonzero(ids==assistant)
            if not len(turns) or not 8<=len(ids)-turns[-1]-2<=165: continue
            text=tok.decode(ids[turns[-1]+1:-1].tolist())
            if len(re.findall("[가-힣]",text))<8 or re.search(r"인공지능 언어 모델|AI 언어 모델|실시간 정보.{0,10}없|죄송하지만|저는 인공|https?://|```",text): continue
            return ids.tolist(),bank["mask"][lo:hi].astype(bool).tolist()
        return None

    def reading_sample(self,rng,limit):
        if self.reading is None: return None
        data,order,sizes=self.reading
        eligible=int(np.searchsorted(sizes,limit,side="right"))
        if not eligible: return None
        idx=int(order[rng.randrange(eligible)])
        lo,hi=map(int,data["offsets"][idx:idx+2])
        self.reading_draws+=1
        return data["ids"][lo:hi].tolist(),data["mask"][lo:hi].astype(bool).tolist()

    def public_question(self,tok,rng):
        user,end=tok.token_to_id("<|user|>"),tok.token_to_id("<|end|>")
        for _ in range(5):
            ids,_=self.sample(rng,360)
            if user not in ids: continue
            first=ids.index(user)+1
            if end not in ids[first:]: continue
            q=tok.decode(ids[first:ids.index(end,first)]).strip()
            if 5<=len(q)<=330 and not re.search(r"할\s*일|메모|계산|to-?do|calculate|my notes?",q,re.I):
                return q
        return rng.choice(DIALOGUES)[0]


def reasoning(rng,split="train"):
    names=["민지","태현","다은","선우","나린","유진"] if split=="train" else ["은솔","가온","한별","시후"]
    name=rng.choice(names)
    a,b,c=rng.randrange(2,40),rng.randrange(2,18),rng.randrange(2,16)
    kind=rng.randrange(11)
    if kind==0:
        q=f"{name}가 {a}원짜리 물건을 {b}개 샀고 배송비는 {c}원이야. 지출을 식과 함께 설명해 줘."
        total=a*b+c
        ans=f"물건값은 {a} × {b} = {a*b}원입니다. 여기에 배송비 {c}원을 더하면 총 {total}원입니다."
    elif kind==1:
        q=f"상자 {b}개에 연필이 {c}자루씩 있어. {a}자루를 더 넣으면 모두 몇 자루인지 과정을 적어 줘."
        total=b*c+a
        ans=f"처음에는 {b} × {c} = {b*c}자루입니다. {a}자루를 더하므로 모두 {total}자루입니다."
    elif kind==2:
        start=8*60+a
        minutes=b*3+c
        end=start+minutes
        q=f"오전 {start//60}시 {start%60}분에 출발해 {minutes}분이 걸려. 도착 시간을 구해 줘."
        total=f"{end//60}시 {end%60}분"
        ans=f"출발 시각을 분으로 바꾸면 {start}분입니다. {minutes}분을 더하면 {end}분이므로 도착 시간은 {total}입니다."
    elif kind==3:
        other=[n for n in names if n!=name]
        second,third=rng.sample(other,2)
        q=f"{name}가 {second}보다 먼저 도착했고 {third}는 {second}보다 늦게 왔어. 가장 늦게 도착한 사람은 누구야?"
        total=third
        ans=f"도착 순서는 {name}, {second}, {third}입니다. 따라서 가장 늦은 사람은 {third}입니다."
    elif kind==4:
        c=min(c,a+b)
        q=f"A box contains {a} cards. I add {b} more, then remove {c}. How many cards remain? Show the arithmetic."
        total=a+b-c
        ans=f"After adding the cards there are {a} + {b} = {a+b}. Removing {c} leaves {a+b} - {c} = {total} cards."
    elif kind==5:
        q=f"{name}의 예산은 {a*b+c}원이고 {a}원짜리 표를 {b}장 사야 해. 남은 금액과 근거를 알려 줘."
        total=c
        ans=f"표 값은 {a} × {b} = {a*b}원입니다. 예산에서 빼면 {a*b+c} - {a*b} = {c}원이 남습니다."
    elif kind==6:
        people=a*b+c
        total=(people+b-1)//b
        q=f"한 차량에는 {b}명까지 탈 수 있어. {people}명이 모두 가려면 차량이 적어도 몇 대 필요할까?"
        full,left=divmod(people,b)
        ans=f"{people}명을 {b}명씩 나누면 차 {full}대가 가득 차고 {left}명이 남습니다. 필요한 차는 모두 {total}대입니다."
    elif kind==7:
        base=a*100
        discount=rng.choice([10,20,25,30,50])
        total=(base-base*discount//100)*b+c
        q=f"정가 {base}원인 공책을 {discount}% 할인해 {b}권 사고 포장비 {c}원을 한 번 냈어. 얼마를 지불했어?"
        ans=f"한 권 할인액은 {base*discount//100}원이고 할인가는 {base-base*discount//100}원입니다. {b}권의 값에 포장비를 더하면 {total}원입니다."
    elif kind==8:
        both=min(a,b,c)
        total=a+b-both
        q=f"수강생 중 산책 모임에는 {a}명, 독서 모임에는 {b}명이 있고 두 모임에 모두 드는 사람은 {both}명이야. 적어도 한 모임에 든 사람은 몇 명일까?"
        ans=f"두 모임 인원을 더하면 {a+b}명이지만 겹치는 {both}명은 두 번 세었습니다. 한 번씩 세면 {a+b} - {both} = {total}명입니다."
    elif kind==9:
        threshold=rng.choice([30,50,90])
        amount=threshold+rng.randint(-12,12)
        total="무료" if amount>=threshold else "유료"
        q=f"배송 규칙은 {threshold}점 이상이면 무료이고 그 미만이면 유료야. {name}는 {amount-c}점에서 {c}점을 더 얻었어. 어떤 배송 항목에 해당해?"
        ans=f"현재 점수는 {amount-c} + {c} = {amount}점입니다. 기준 {threshold}점과 비교한 결과 배송은 {total}입니다."
    else:
        names2=rng.sample(names,3)
        places=["강당","자료실","정문","창고","전시장","사무실"] if split=="train" else ["시청","도서관","회의실","광장","교실","중앙역"]
        rooms=rng.sample(places,3)
        pairs=list(zip(names2,rooms))
        target=rng.choice(names2)
        total=dict(pairs)[target]
        rng.shuffle(pairs)
        note=" ".join(f"{n} 담당 장소는 {v}." for n,v in pairs)
        q=f"열쇠는 점검 담당자에게 받기로 했고 점검 담당자는 {target}야. 안내문에는 다음과 같이 쓰여 있어. {note} 어디로 가야 해?"
        ans=f"열쇠를 받을 사람은 {target}입니다. 안내문에서 그 사람의 담당 장소를 찾으면 {total}입니다."
    return q,ans,str(total)


def conversation(tok,bank,rng,limit,reason_share):
    p=rng.random()
    if p<reason_share:
        if bank.worked and rng.random()<.30:
            problem=rng.choice(bank.worked)
            q,a=problem["question"],problem["answer"]
        else: q,a,_=reasoning(rng)
    else:
        mix=(p-reason_share)/(1-reason_share)
        if bank.reading is not None and mix<.16:
            item=bank.reading_sample(rng,limit)
            if item is not None: return item
        if bank.reading is not None:
            mix=(mix-.16)/.84 if mix>=.16 else rng.random()
        if mix<.24:
            return encode_chat(tok,practical_turns(rng),limit)
        if mix<.52:
            short=bank.short_korean(tok,rng,limit)
            if short is not None: return short
        if .52<=mix<.57: q,a=rng.choice(DIALOGUES)
        else: return bank.sample(rng,limit)
    return encode_chat(tok,[("user",q),("assistant",a)],limit)


def response_loss(model,rows,device):
    # All ignored positions are dropped before the expensive vocabulary projection.
    width=max(len(ids) for ids,_ in rows)
    inputs=torch.zeros((len(rows),width),dtype=torch.long)
    masks=torch.zeros((len(rows),width),dtype=torch.bool)
    for i,(ids,mask) in enumerate(rows):
        inputs[i,:len(ids)]=torch.as_tensor(ids)
        masks[i,:len(ids)]=torch.as_tensor(mask)
    inputs,masks=inputs.to(device),masks.to(device)
    active=masks[:,1:]
    hidden=model.features(inputs[:,:-1])
    logits=F.linear(hidden[active],model.embed.weight)
    return F.cross_entropy(logits,inputs[:,1:][active]),int(active.sum())


def demonstration(tok,rng,context,level=8,bank=None):
    def training_frame(request,state,history,previous=()):
        return frame(tok,request,state,history,context,previous,
                     slot_rng=rng if rng.random()<.45 else None,hide_focus=rng.random()<.16)
    if rng.random()<.23:
        if bank is not None and rng.random()<.65: q=bank.public_question(tok,rng)
        elif rng.random()<.5: q,_=rng.choice(DIALOGUES)
        else: q,_,_=reasoning(rng)
        return training_frame(q,State(),[]),Call("chat")
    if rng.random()<.14:
        words,ends=TITLES["train"]
        title=rng.choice(words)+" "+rng.choice(ends)
        text=rng.choice(CONTENT)
        expr=f"-{rng.randint(2,80)} + {rng.randint(12,130)}"
        cases=[
            (f"{title} 메모에 {text}라고 적어 줘",Call("note.write",(title,text))),
            (f"메모 제목: {title}, 내용: {text}",Call("note.write",(title,text))),
            (f"할 일에 {title} 추가해 줘",Call("task.add",(title,))),
            (f"{title} 작업을 완료해 줘",Call("task.done",(title,))),
            (f"{title} 메모를 읽어 줘",Call("note.read",(title,))),
            (f"{expr} 계산해 봐",Call("calc",(expr,))),
        ]
        q,call=rng.choice(cases)
        notes={"항목 "+str(i):str(i) for i in range(rng.randrange(40))}
        notes[title]=expr
        return training_frame(q,State(notes,{title:False}),[]),call
    if rng.random()<.08:
        if rng.random()<.5:
            x=str(rng.randint(13,670))
            title=rng.choice(["요약","일정","수첩","기록"])
            prev=Observation(Call("calc",(f"{x}+0",)),True,x)
            request=f"방금 결과를 ‘{title}’에 메모해 줘"
            return training_frame(request,State(),[],[prev]),Call("note.write",(title,x))
        expr=f"{rng.randint(5,112)}+{rng.randint(1,42)}"
        prev=Observation(Call("note.read",("비용",)),True,expr)
        return training_frame("그 메모에 적힌 수식을 계산해 줘",State({"비용":expr}),[],[prev]),Call("calc",(expr,))
    ep=training_episode(rng,rng.randint(1,level))
    state=deepcopy(ep.initial)
    if rng.random()<.42:
        state.notes["연락처 확인"]=str(rng.randint(10,400))
        state.tasks["일정 확인"]=False
    request=ep.request
    if rng.random()<.5:
        request=request.replace("해 줘",rng.choice(["해줄래","해 주세요","해줘","해 주면 좋겠어"]))
    if rng.random()<.3:
        request=request.replace("‘",'"').replace("’",'"')
    if rng.random()<.25: request=rng.choice(["부탁할게. ","오늘은 ","가능하면 "])+request
    pos=rng.randrange(len(ep.calls)+1)
    hist=[execute(state,c) for c in ep.calls[:pos]]
    target=ep.calls[pos] if pos<len(ep.calls) else Call("finish")
    return training_frame(request,state,hist),target
