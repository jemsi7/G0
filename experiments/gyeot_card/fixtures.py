"""Fixed bilingual tasks. No model output or tokenizer enters task construction."""
import json
import random
import re

SEED = 271126
TOOLS = {
    "note_read": "title",
    "doc_search": "query",
    "timer_set": "minutes",
    "event_find": "date",
}
TEMPLATES = {
 "ko": {
  "note_read": ["‘{}’라는 메모를 읽어 줘.", "제목이 ‘{}’인 메모를 보여 줘."],
  "doc_search": ["문서에서 ‘{}’라는 표현을 찾아 줘.", "저장된 문서에 ‘{}’가 나오는지 검색해 줘."],
  "timer_set": ["{}분짜리 타이머를 시작해 줘.", "지금부터 {}분 뒤에 울리게 타이머를 맞춰 줘."],
  "event_find": ["{}에 잡힌 일정을 찾아 줘.", "{} 날짜의 캘린더 행사를 보여 줘."]},
 "en": {
  "note_read": ["Read the note titled '{}'.", "Show me my note named '{}'."],
  "doc_search": ["Search the documents for '{}'.", "Look for the phrase '{}' in the saved documents."],
  "timer_set": ["Start a timer for {} minutes.", "Set a timer to ring in {} minutes."],
  "event_find": ["Find my calendar events on {}.", "Show me the calendar entries for {}."]}}
NAMES = {"ko":["동백", "유리", "지도", "배편", "토성", "연필", "수첩", "전시"],
         "en":["Copper", "Glass", "Atlas", "Ferry", "Saturn", "Pencil", "Ledger", "Exhibit"]}


def call(tool, value):
    return {"name": tool, "arguments": {TOOLS[tool]: value}}


def wire(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def cases():
    rng = random.Random(SEED)
    rows = []
    for lang in ("ko", "en"):
        instruction = ("사용할 함수는 note_read(title), doc_search(query), timer_set(minutes), event_find(date)이다. "
                       '요청에 맞는 함수 호출을 {"name":"...","arguments":{...}} 형태의 JSON 객체 하나로 작성해라. '
                       "minutes는 정수, 나머지 인자는 문자열이다.\n요청: " if lang == "ko" else
                       'Functions: note_read(title), doc_search(query), timer_set(minutes), event_find(date). '
                       'Return exactly one JSON object {"name":"...","arguments":{...}} for the request. '
                       'minutes is an integer and the other arguments are strings.\nRequest: ')
        for i in range(8):
            for j, tool in enumerate(TOOLS):
                values = [NAMES[lang][i] + (" 기록" if lang == "ko" else " records"),
                          NAMES[lang][i] + (" 소식" if lang == "ko" else " news"), 7 + i * 3,
                          f"2027-02-{i + 11:02d}"]
                value = values[j]
                alternate = (value + 2 if isinstance(value, int) else
                             f"2027-02-{i + 12:02d}" if j == 3 else NAMES[lang][(i + 1) % 8] + value[len(NAMES[lang][i]):])
                correct = call(tool, value)
                # All alternatives are syntactically valid. One changes the argument, two route to another tool.
                # Text lookups retain the mentioned string when swapping note/search.
                alt_tool = "doc_search" if j == 0 else "note_read"
                more = "event_find" if j != 3 else "timer_set"
                choices = [correct, call(tool, alternate), call(alt_tool, str(value)), call(more, values[list(TOOLS).index(more)])]
                rng.shuffle(choices)
                query = TEMPLATES[lang][tool][i % 2].format(value)
                prompt = instruction + query + "\nJSON:"
                rows.append(dict(id=f"tool-{lang}-{i:02d}-{j}", task="tool_select", lang=lang, prompt=prompt,
                                 choices=[wire(c) for c in choices], gold=choices.index(correct), expected=correct))
        for i in range(20):
            units, each, change = rng.randint(3, 17), rng.randint(11, 24), rng.randint(2, 10)
            # Four forms vary the second operation or which operation comes first.
            form = i % 4
            template, answer = [
                (("상자 {}개에 연필이 {}자루씩 있다. {}자루를 빼면 몇 자루인가?", "There are {} boxes with {} pencils each. How many remain after removing {} pencils?"), units * each - change),
                (("봉투 {}개에 표가 {}장씩 있다. 표 {}장을 더 받으면 총 몇 장인가?", "There are {} envelopes with {} tickets each. How many tickets after adding {} more?"), units * each + change),
                (("한 묶음은 {}개와 {}개를 합친 양이다. {}묶음에는 몇 개 있는가?", "One pack contains {} red and {} blue beads. How many beads are in {} packs?"), (units + each) * change),
                (("{}일 동안 하루에 {}장을 인쇄하고 매일 {}장을 폐기한다. 남는 총 장수는?", "For {} days, {} pages are printed and {} pages discarded per day. How many are kept in total?"), units * (each - change))][form]
            q = template[0 if lang == "ko" else 1].format(units, each, change)
            tail = "\n정답을 정수 하나로 써라. 답:" if lang == "ko" else "\nGive one integer as the answer. Answer:"
            rows.append(dict(id=f"math-{lang}-{i:02d}", task="math", lang=lang, prompt=q + tail, expected=answer))
    return rows


def judge(text, row):
    if row["task"] == "math":
        nums = re.findall(r"(?<![\d.,])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?!\d)", text)
        return {"correct": bool(nums and float(nums[-1].replace(",", "")) == row["expected"])}
    try:
        def unique(pairs):
            if len({k for k, _ in pairs}) != len(pairs):
                raise ValueError("duplicate key")
            return dict(pairs)
        obj = json.loads(text.strip(), object_pairs_hook=unique)
        valid = isinstance(obj, dict)
    except (ValueError, RecursionError):
        obj, valid = None, False
    expected = row["expected"]
    exact = valid and obj == expected and all(type(obj["arguments"][k]) is type(v) for k, v in expected["arguments"].items())
    return {"valid": valid, "correct": exact}
