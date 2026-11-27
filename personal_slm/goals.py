"""Goal-directed personal workflows with independent subgoals and hidden source data."""
from copy import deepcopy
import random

from .world import CONTENT, TITLES, Call, Episode, State, calculate, episode, execute


FAMILIES=("amount","handoff","review")
TEMPLATES={
    "amount":{
        "train":("다음 견적을 정산해 줘. {pairs}. 장부마다 원본 식의 최종 금액만 담아 줘.",
                 "원본과 결산 메모의 짝은 {pairs}야. 결산 메모에 계산이 끝난 액수가 있으면 돼.",
                 "지출 장부를 마무리할 거야. {pairs}. 원자료의 수식을 풀어서 각 결산 항목에는 금액 하나만 보관해줘.",
                 "적어둔 비용을 건마다 확정해 줘. 원본에서 결과로 이어지는 짝은 {pairs}야."),
        "dev":("견적 원장 마감 부탁해. {pairs}. 오른쪽 장부에 각 건의 확정 금액이 필요해.",),
    },
    "handoff":{
        "train":("인계표별 안내를 보관해 줘. {pairs}. 표의 내용은 원문 메모의 제목이야. 보관본에는 안내 원문이 들어가야 해.",
                 "인계표와 보관함을 이렇게 짝지었어. {pairs}. 각 표가 가리키는 안내문을 해당 보관함에 남겨 줘.",
                 "안내 기록을 이관하려고 해. {pairs}. 표에는 원문 위치만 있어서, 보관본은 그 위치에 실제 적힌 안내문으로 채워줘.",
                 "다음 인계 자료의 원문을 모아줘. {pairs}. 각 표에 나온 메모의 글을 짝에 맞게 보관해."),
        "dev":("인계 정리를 맡아 줘. {pairs}. 표에 적힌 제목이 가리키는 메모의 본문이 각 보관본에 필요해.",),
    },
    "review":{
        "train":("견적을 건별로 검토해 줘. {pairs}. 금액이 {limit}원 이상인 건은 확인 할 일만 등록하고, 미만인 건은 장부에 금액만 남겨.",
                 "견적표의 기준은 {limit}원이야. {pairs}. 기준에 못 미치면 장부에 실제 금액을 쓰고, 기준 이상이면 확인 할 일을 만들어 줘.",
                 "이번 비용 건들을 나눠서 처리해줘. {pairs}. {limit}원보다 적은 액수만 장부에 적고, 나머지는 확인 작업으로 등록해.",
                 "장부 마감 기준이 {limit}원이야. {pairs}. 기준 금액부터 별도 확인 작업이 필요하고 그 아래 금액만 장부에 남기면 돼."),
        "dev":("견적 분류 부탁해. {pairs}. {limit}원부터는 확인 할 일로 넘기고, 그 아래는 장부에 확정액을 남겨 줘.",),
    },
}


def goal_episode(split,seed,level,family=None):
    rng=random.Random(seed)
    if split not in TITLES or not 3<=level<=16:
        raise ValueError("goal workflows require a known split and a horizon from 3 to 16")
    family=family or rng.choice(FAMILIES)
    if family not in FAMILIES: raise ValueError("unknown goal workflow")
    count=min(4,level//3)
    marks=min(count,level-3*count)
    nouns,qualifiers=TITLES[split]
    names=iter(rng.sample([n+" "+q for n in nouns for q in qualifiers],count*4+marks+2))
    decoy,untouched=next(names),next(names)
    base=State({decoy:rng.choice(CONTENT)},{untouched:False})
    limit=rng.randrange(12,161)*5
    changes=rng.sample(range(5,49),count)
    pairs=[]
    marked=[]
    groups=[]
    for i in range(count):
        source,destination,linked,followup=(next(names) for _ in range(4))
        calls=[Call("note.read",(source,))]
        pair=f"‘{source}’ → ‘{destination}’"
        if family=="handoff":
            body=f"{rng.choice(CONTENT)} ({rng.randrange(100,999)})"
            base.notes[source]=linked
            base.notes[linked]=body
            calls.extend([Call("note.read",(linked,)),Call("note.write",(destination,body))])
        else:
            delta=rng.randint(2,min(55,limit-1))
            value=(limit+rng.choice([-delta,-1,0,1,delta])) if family=="review" else rng.randint(50,65000)
            if rng.random()<.5: formula=f"{value+changes[i]} - {changes[i]}"
            else: formula=f"{value-changes[i]} + {changes[i]}"
            base.notes[source]=formula
            calls.append(Call("calc",(formula,)))
            if family=="review":
                pair=f"원본 ‘{source}’, 장부 ‘{destination}’, 확인 할 일 ‘{followup}’"
            if family=="review" and value>=limit:
                calls.append(Call("task.add",(followup,)))
            else:
                calls.append(Call("note.write",(destination,calculate(formula))))
        if i<marks:
            marker=next(names)
            base.tasks[marker]=False
            marked.append(f"‘{source}’ 건의 기존 할 일 ‘{marker}’")
            calls.append(Call("task.done",(marker,)))
        pairs.append(pair)
        groups.append(calls)
    # State insertion order must not reveal where any source points.
    base.notes=dict(rng.sample(list(base.notes.items()),len(base.notes)))
    base.tasks=dict(rng.sample(list(base.tasks.items()),len(base.tasks)))
    if split=="test":
        from .heldout_prompts import GOAL_PROMPTS
        templates=GOAL_PROMPTS[family]
    else:
        templates=TEMPLATES[family][split]
    request=rng.choice(templates).format(pairs=" / ".join(pairs),limit=limit)
    if marked:
        request+=" 처리 후 "+", ".join(marked)+"도 완료 표시해 줘."
    final=deepcopy(base)
    effects=[]
    chains=[]
    for calls in groups:
        observations=[execute(final,call) for call in calls]
        if not all(o.ok for o in observations): raise ValueError("invalid goal demonstration")
        effects.extend(observations)
        chains.append(tuple((o.call,o.value) for o in observations))
    return Episode(request,base,[o.call for o in effects],final,effects,family,tuple(chains))


def training_episode(rng,level):
    use_goal=level>=3 and rng.random()<.32
    seed=rng.getrandbits(55)
    return goal_episode("train",seed,level) if use_goal else episode("train",seed,level)


def eval_goal(split,index):
    level=(6,8,9,12,16)[index%5]
    return goal_episode(split,(9510000 if split=="dev" else 9750000)+index,level,FAMILIES[index%len(FAMILIES)])
