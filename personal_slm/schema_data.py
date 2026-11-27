"""Public, split-preserving function examples and bilingual personal-assistant schemas."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
import re

from .data import save_json,sha
from .schema_call import normalize,valid_value

REPO="HuggingFaceTB/smoltalk"
REVISION="5feaf2fd3ffca7c237fc38d1861bc30365d48ffa"
BENIGN=re.compile(r"sum|product|integer|number|digit|round|fraction|average|mean|median|factor|divis|matrix|array|string|word|text|letter|vowel|palindrome|sort|convert|temperature|weather|distance|calendar|date|year|month|time|color|length|area|volume|weight|rectangle|circle|angle|triangle|geometry|percent|gcd|lcm|fibonacci|factorial|polynomial|sequence|recipe|sport|movie|music|book|library|currency|flight")
EXCLUDE=re.compile(r"encrypt|decrypt|cipher|credential|password|secret|attack|weapon|exploit|payload|shell|cmd|network|sql|file|url|credit_card|ip_address|virus")


def read_rows(root,split):
    with gzip.open(Path(root)/f"schemas-{split}.jsonl.gz","rt",encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def public_case(messages):
    by_role={m["role"]:m["content"] for m in messages}
    sys=by_role.get("system","")
    q=by_role.get("user","").strip()
    output=by_role.get("assistant","")
    if not q or len(q)>900 or "<tools>" not in sys or "<tool_call>" not in output: return
    try:
        advertised=json.loads(sys.split("<tools>",1)[1].split("</tools>",1)[0])
        calls=json.loads(output.split("<tool_call>",1)[1].split("</tool_call>",1)[0])
        if not isinstance(calls,list) or len(calls)!=1: return
        call=calls[0]
        name,args=call["name"],call["arguments"]
        if not isinstance(args,dict): return
        tools=[]
        for t in advertised:
            fn=t.get("function",t).get("name","").lower()
            if not BENIGN.search(fn) or EXCLUDE.search(fn): continue
            try: normalize([t])
            except (ValueError,TypeError): continue
            tools.append(t)
        parsed=normalize(tools)
        fun=next((f for f in parsed if f.name==name),None)
        if fun is None or set(args)-{f.name for f in fun.fields}: return
        if any(f.required and f.name not in args or f.name in args and not valid_value(args[f.name],f.rule) for f in fun.fields): return
    except (KeyError,TypeError,ValueError,AttributeError,OverflowError):
        return
    return dict(request=q,tools=tools,name=name,arguments=args)


def prepare(root,cache):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    root.mkdir(parents=True,exist_ok=True)
    receipt=root/"schemas-source.json"
    if receipt.exists():
        data=json.loads(receipt.read_text())
        if data["revision"]==REVISION and all(sha(root/x["file"])==x["sha256"] for x in data["splits"].values()): return data
    splits={}
    held=set()
    for split in ("test","train"):
        file=f"data/apigen-80k/{split}-00000-of-00001.parquet"
        raw=Path(hf_hub_download(REPO,file,repo_type="dataset",revision=REVISION,token=False,cache_dir=str(cache)))
        parquet=pq.ParquetFile(raw)
        dest=root/f"schemas-{split}.jsonl.gz"
        temp=dest.with_suffix(".partial")
        accepted=0
        with gzip.open(temp,"wt",encoding="utf-8") as f:
            for batch in parquet.iter_batches(batch_size=128):
                for row in batch.to_pylist():
                    example=public_case(row["messages"])
                    if not example: continue
                    key=hashlib.blake2b(" ".join(example["request"].casefold().split()).encode(),digest_size=16).digest()
                    if split=="test": held.add(key)
                    elif key in held: continue
                    f.write(json.dumps(example,ensure_ascii=False,separators=(",",":"))+"\n")
                    accepted+=1
        if not accepted: raise ValueError("no supported public function examples")
        temp.replace(dest)
        splits[split]=dict(count=accepted,source_rows=parquet.metadata.num_rows,source=file,source_sha256=sha(raw),file=dest.name,sha256=sha(dest))
    result=dict(repository=REPO,revision=REVISION,selection="single call with supported benign schemas; test inputs excluded from training",splits=splits)
    save_json(receipt,result)
    return result


# A question and its English/Korean paraphrases share semantic fields, never a permanent tool index.
# The last three domains are held out from this synthetic training curriculum.
DOMAINS=[
 ("weather","도시와 날짜에 해당하는 날씨 예보 / Weather forecast for a city on a day",("city","day"),
  "{day} {city} 날씨를 알려 줘.","What is the weather in {city} on {day}?","{city} 쪽으로 {day}에 나갈 건데 기상 예보를 찾아 줘."),
 ("route","두 지점 사이 교통편 검색 / Find a route from an origin to a destination",("origin","destination"),
  "{origin}에서 {destination}까지 가는 길을 찾아 줘.","Find a route from {origin} to {destination}.","도착지는 {destination}이고 출발지는 {origin}이야. 이동 경로를 조회해 줘."),
 ("meeting","행사 제목과 날짜로 달력에 일정 추가 / Add an event to the calendar",("subject","day"),
  "달력의 {day}에 {subject} 일정을 등록해 줘.","Add {subject} to my calendar for {day}.","일정 이름은 {subject}, 날짜는 {day}야. 캘린더에 넣어 줘."),
 ("book","서명으로 도서관 책 검색 / Search a library catalogue by book title",("title",),
  "도서관에서 {title} 책을 찾아 줘.","Find the book {title} in the library.","빌리려는 책이 {title}인데 소장 자료를 찾아볼래?"),
 ("timer","분 단위 타이머 설정 / Set a countdown in minutes",("minutes",),
  "{minutes}분짜리 타이머를 시작해 줘.","Start a timer for {minutes} minutes.","지금부터 {minutes}분이 지나면 울리게 맞춰 줘."),
 ("remind","시각에 할 일을 알려 주는 알림 등록 / Set a reminder at a time",("subject","clock"),
  "{clock}에 {subject} 하라고 알림을 맞춰 줘.","Remind me about {subject} at {clock}.","{subject} 건을 잊지 않게 {clock}에 알려줘."),
 ("translate","문구를 지정한 언어로 번역 / Translate a phrase into a target language",("phrase","language"),
  "{phrase} 문구를 {language}(으)로 번역해 줘.","Translate {phrase} into {language}.","{language}로 말하려면 {phrase}를 어떻게 옮기는지 조회해 줘."),
 ("currency","출발 통화에서 도착 통화로 금액 환산 / Convert an amount between currencies",("amount","source_ccy","dest_ccy"),
  "{amount} {source_ccy}를 {dest_ccy}로 환산해 줘.","Convert {amount} {source_ccy} to {dest_ccy}.","받고 싶은 통화는 {dest_ccy}야. {source_ccy} {amount}의 환산값을 찾아 줘."),
 ("parcel","운송장 식별자로 배송 상태 조회 / Track a parcel with a tracking code",("tracking",),
  "운송장 {tracking}의 배송 상태를 확인해 줘.","Track shipment {tracking}.","택배가 어디쯤 왔는지 봐 줘. 조회 번호는 {tracking}이야."),
 ("music","곡 제목으로 음악 재생 시간 조회 / Look up a song duration by title",("title",),
  "{title} 노래의 재생 시간이 궁금해.","Look up the duration of the song {title}.","음악 목록에 있는 {title} 곡이 얼마나 긴지 확인해 줘."),
 ("sort","숫자 배열을 원하는 방향으로 정렬 / Sort numbers in ascending or descending order",("values","descending"),
  "{values}를 {descending} 정렬해 줘.","Sort {values} in {descending} order.","목록 {values}의 숫자 순서를 {descending} 방향으로 바꿔 줘."),
 ("room","인원 및 프로젝터 조건에 맞는 회의실 찾기 / Search for a meeting room by capacity and projector",("people","projector"),
  "{people}명이 쓸 회의실을 찾아 줘. 프로젝터는 {projector}.","Find a meeting room for {people} people. A projector is {projector}.","회의 장소가 필요해. 참석 인원은 {people}명이고 프로젝터는 {projector}."),
 ("distance","두 지점 사이 도보 거리 조회 / Estimate the walking distance between two locations",("origin","destination"),
  "{origin}에서 {destination}까지 도보 거리를 조회해 줘.","What is the walking distance from {origin} to {destination}?","{destination}까지 얼마나 걸어야 해? 출발은 {origin}이야."),
 ("study","날짜와 인원으로 스터디룸 예약 / Reserve a study room for a date and number of people",("day","people"),
  "{day}에 {people}명이 쓸 공부방을 예약해 줘.","Reserve a study room for {people} people on {day}.","공부할 공간을 잡아 줘. 날짜는 {day}, 인원은 {people}명이야."),
 ("museum","도시의 박물관 전시 안내 조회 / Look up museum exhibitions in a city",("city",),
  "{city}의 박물관 전시를 조회해 줘.","Find museum exhibitions in {city}.","{city}에서 볼 수 있는 전시를 찾아 줘."),
]
FIELDS={
 "city":("string","검색할 도시 / city"),"origin":("string","출발지 / origin"),"destination":("string","도착지 / destination"),
 "day":("string","날짜 / calendar date"),"clock":("string","시각 / time of day"),"subject":("string","일정·알림 내용 / event or reminder subject"),
 "title":("string","제목 / title"),"minutes":("integer","지속 시간(분) / duration in minutes"),"phrase":("string","번역할 원문 / source phrase"),
 "language":("string","도착 언어 / target language"),"amount":("number","환산할 수량 / original amount"),
 "source_ccy":("string","기준 통화 / source currency"),"dest_ccy":("string","환산 후 통화 / destination currency"),
 "tracking":("string","운송장 번호 / tracking identifier"),"values":("array","정렬할 숫자 목록 / list of numbers"),
 "descending":("boolean","내림차순이면 참 / true for descending"),"people":("integer","이용 인원 / number of people"),
 "projector":("boolean","프로젝터 필요 여부 / projector required"),
}
TRAIN_ALTERNATES={
    "weather":"외출 전에 {city}의 일기예보를 확인해 줘. 날짜는 {day}야.",
    "route":"가는 곳은 {destination}이고 출발하는 곳은 {origin}인데 교통편을 알아봐 줘.",
    "meeting":"새 일정 {subject}를 {day}로 캘린더에 넣어 줘.",
    "book":"서가에서 {title}라는 책의 소장 여부를 알아봐 줘.",
    "timer":"지금부터 {minutes}분 동안만 시간을 재 줘.",
    "remind":"할 일을 잊을 것 같아. {subject}라고 {clock}에 알려 줘.",
    "translate":"이 말의 {language} 번역이 필요해. 원문은 {phrase}야.",
    "currency":"금액은 {amount}야. {source_ccy}에서 {dest_ccy}로 통화를 바꿔 계산해 줘.",
    "parcel":"택배 조회를 부탁해. 번호는 {tracking}이야.",
    "music":"음악 {title}의 길이가 얼마나 되는지 검색해 줘.",
    "sort":"이 숫자들의 순서를 {descending}(으)로 바꿔 줘. {values}",
    "room":"{people}인용 회의실을 찾아 줘. 빔프로젝터는 {projector}.",
}


TRAIN_VARIANTS={
    "weather":("나들이할 곳은 {city}, 날짜는 {day}야. 그곳의 일기예보를 확인해 줘.",
               "{city} 지역의 예보가 필요해. 기준일은 {day}로 해줘."),
    "route":("먼저 갈 곳을 말할게. 목적지는 {destination}, 떠나는 곳은 {origin}야. 교통편을 알아봐줘.",
             "{destination}행으로 다니는 길을 알아보자. 여정은 {origin}에서 시작해.",
             "길을 안내해줘. 시작 지점 {origin}, 마지막 지점 {destination}."),
    "meeting":("내 캘린더에 {subject} 항목을 만들자. 예정일은 {day}야.",
               "잡아 둘 날짜가 {day}야. 행사명 {subject}로 달력에 기입해줘."),
    "book":("서명 {title}에 해당하는 책이 소장돼 있는지 확인하고 싶어.",
            "도서 검색을 부탁해. 찾는 책의 이름은 {title}야."),
    "timer":("{minutes}분 동안 시간을 재줘. 끝나면 타이머가 울리면 돼.",
             "카운트다운 한 번 걸어줘. 지속 시간은 {minutes}분."),
    "remind":("할 내용이 {subject}야. {clock}에 잊지 않도록 알려줄래?",
              "알림을 하나 만들어줘. 알려줄 일은 {subject}, 울릴 때는 {clock}."),
    "translate":("결과 언어는 {language}야. 원문 {phrase}를 그 언어로 바꿔줘.",
                 "이 말을 옮겨 적어 줘. 번역할 말은 {phrase}, 번역본의 언어는 {language}."),
    "currency":("바꾸고 나면 {dest_ccy}로 받고 싶어. 보유한 금액은 {amount} {source_ccy}야. 환산해줘.",
                "{dest_ccy} 단위로 계산해줘. 지금 손에 있는 건 {source_ccy} {amount}이야.",
                "환전할 항목이야. 원래 단위 {source_ccy}, 바뀔 단위 {dest_ccy}, 금액 {amount}."),
    "parcel":("배송 현황을 알아보자. 물건에 붙은 송장 번호는 {tracking}이야.",
              "{tracking} 소포가 지금 어디에 있는지 배송 조회를 부탁해."),
    "music":("재생 길이를 알려줘. 듣는 곡의 이름은 {title}야.",
             "노래 정보에서 {title}의 러닝타임을 찾아줘."),
    "sort":("정렬 방향은 {descending}으로 정했어. 이 수열을 정리해줘. {values}",
            "주어진 숫자는 {values}야. 결과 순서는 {descending}으로 맞춰줘."),
    "room":("프로젝터는 {projector}. 들어갈 사람은 {people}명이야. 회의할 방을 알아봐줘.",
            "모임 공간을 찾아줘. 빔 장비는 {projector}, 인원수는 {people}."),
}
TRAIN_DESCRIPTIONS={
    "weather":"지정한 지역·날짜의 일기예보를 가져옵니다.",
    "route":"출발 장소에서 목적지로 이동하는 교통 경로를 안내합니다.",
    "meeting":"지정한 날에 제목이 있는 일정을 캘린더에 등록합니다.",
    "book":"책 이름을 이용해 도서관 소장 목록을 조회합니다.",
    "timer":"입력한 분만큼 카운트다운을 시작합니다.",
    "remind":"정해 둔 시각에 할 내용을 알려 주는 알림을 만듭니다.",
    "translate":"원문을 원하는 언어로 옮깁니다.",
    "currency":"기준 통화의 수량을 지정한 결과 통화의 가치로 바꿉니다.",
    "parcel":"운송장 코드로 배송 중인 물품의 상태를 확인합니다.",
    "music":"곡명을 받아 노래가 재생되는 시간을 찾습니다.",
    "sort":"주어진 배열의 값을 지정한 정렬 방향에 따라 나열합니다.",
    "room":"사용 인원과 영상 장비 조건에 맞는 회의 공간을 찾습니다.",
}


def synthetic(split,rng,force_novel=False):
    if split not in ("train","dev","test"): raise ValueError("unknown schema split")
    english=split=="train" and rng.random()<.24
    domain=rng.choice(DOMAINS[-3:] if force_novel else DOMAINS[:-3])
    choices=[domain,*rng.sample([d for d in DOMAINS[:-3] if d!=domain],rng.randint(1,4))]
    if rng.random()<.13: choices.remove(domain)
    rng.shuffle(choices)
    schemas=[]
    field_names={}
    target_name=None
    for i,d in enumerate(choices):
        alias=split!="train" or rng.random()<.72
        name=f"operation_{rng.randint(10000,99999)}_{i}" if alias else d[0]
        properties={}; required=[]
        order=list(d[2]); rng.shuffle(order)
        for j,label in enumerate(order):
            key=f"input_{rng.randrange(100)}_{j}" if alias and rng.random()<.65 else label
            kind,desc=FIELDS[label]
            rule={"type":kind,"description":desc}
            if label=="values": rule["items"]={"type":"integer"}
            if label in ("source_ccy","dest_ccy"): rule["enum"]=["KRW","USD","EUR","JPY","GBP"]
            if label=="language": rule["enum"]=["한국어","영어","프랑스어","일본어","Spanish","English","French","Korean"]
            if label=="day": rule["format"]="date"
            properties[key]=rule
            if rng.random()<.85: required.append(key)
            if d==domain: field_names[label]=key
        description=TRAIN_DESCRIPTIONS.get(d[0],d[1]) if split=="train" and rng.random()<.35 else d[1]
        schemas.append({"type":"function","function":{"name":name,"description":description,"parameters":{
            "type":"object","properties":properties,"required":required}}})
        if d==domain: target_name=name
    locs=(["Boston","Berlin","Busan","Lima","Seoul","Oslo"] if english else
          ["부산","서울","광주","강릉","전주","대전"] if split=="train" else ["춘천","세종","인천","군산","목포","울산"])
    if split=="train":
        locs=locs+(["Durham","Portland","Austin","York","Riga","Nice"] if english else
                   ["원주","김해","구미","진주","평택","서산","경주","천안","충주","여주","제천","광양","속초","무주"])
    a,b=rng.sample(locs,2)
    currencies=rng.sample(["KRW","USD","EUR","JPY","GBP"],2)
    subjects=["team lunch","draft review","art club"] if english else (["도시락 준비","문서 점검","회의 정리"] if split=="train" else ["작품 포장","수영 등록","서가 정리"])
    title=rng.choice(["별의 기록","긴 오후","어느 계절"] if split=="train" else ["두 번째 산책","파란 기차","먼 도시"])
    if split=="train" and rng.random()<.82:
        first=rng.choice(["낯선","오래된","다섯 번째","사라진","한낮의","비밀의","북쪽","오월의","골목 안","저녁의"])
        last=rng.choice(["악보","바다","새벽 편지","필름 한 장","서랍","마당","작은 불빛","약속","마지막 여행","수채화"])
        title=first+" "+last
    if split=="train" and not english:
        subjects=subjects+[rng.choice(["발표","인쇄물","영상","책상","도면","전구","꽃병","빗물통"])+" "+
                           rng.choice(["검토","교체","정돈","확인","전달","포장"]) for _ in range(5)]
    vals=dict(city=a,origin=a,destination=b,day=f"2027-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}",
              clock=f"{rng.randint(7,22):02d}:{rng.choice([0,15,30,45]):02d}",subject=rng.choice(subjects),title=title,
              phrase=rng.choice(["See you soon","다음 주에 만나요","좋은 하루 보내세요"]),language=rng.choice(["French","English"] if english else ["영어","일본어","프랑스어"]),
              amount=rng.randint(20,8500),source_ccy=currencies[0],dest_ccy=currencies[1],
              tracking=f"TR-{rng.randrange(10000,99999)}",minutes=rng.randint(3,95),people=rng.randint(2,60),
              values=rng.sample(range(1,45),rng.randint(2,5)),descending=rng.choice([True,False]),projector=rng.choice([True,False]))
    display={k:(json.dumps(v) if isinstance(v,list) else str(v)) for k,v in vals.items()}
    display["descending"]=("descending" if english else "내림차순") if vals["descending"] else ("ascending" if english else "오름차순")
    display["projector"]=("required" if english else "필요해") if vals["projector"] else ("unnecessary" if english else "필요 없어")
    for k in ("subject","title","phrase","city","origin","destination","tracking"):
        if rng.random()<.62: display[k]="‘"+display[k]+"’"
    obs=[]; omitted=None
    variable=rng.choice(domain[2])
    draw=rng.random()
    if draw<.12:
        omitted=variable
        display[variable]="unspecified" if english else "아직 미정"
    elif draw<.25:
        obs=[vals[variable]]
        display[variable]="the previous result" if english else "방금 확인한 값"
    if split=="test":
        from .heldout_prompts import HELD_PROMPTS
        phrasing=HELD_PROMPTS[domain[0]]
    else:
        phrasing=domain[4] if english else domain[3] if split=="train" else domain[5]
    if split=="train" and not english:
        phrasing=rng.choice((phrasing,TRAIN_ALTERNATES.get(domain[0],phrasing),*TRAIN_VARIANTS.get(domain[0],())))
    q=phrasing.format(**display)
    if target_name is None and rng.random()<.25:
        q=rng.choice(["오늘 해 볼 만한 취미를 추천해 줘.","짧은 인사말을 한 문장 써 줘.","How can I focus on reading?"])
    args={field_names[k]:vals[k] for k in domain[2] if k!=omitted} if target_name else {}
    return dict(request=q,tools=schemas,observed=obs,name=target_name,arguments=args,novel=force_novel)


def sample_training(rng,public):
    if not public or rng.random()>.35: return synthetic("train",rng)
    case=rng.choice(public).copy()
    tools=list(case["tools"])
    def name(t): return t.get("function",t)["name"]
    names={name(t) for t in tools}
    for other in rng.sample(public,min(3,len(public))):
        t=rng.choice(other["tools"])
        if len(tools)<5 and name(t) not in names:
            tools.append(t); names.add(name(t))
    rng.shuffle(tools)
    return dict(case,tools=tools)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True); p.add_argument("--cache",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(prepare(a.data,a.cache)))
