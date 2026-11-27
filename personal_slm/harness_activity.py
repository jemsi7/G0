"""Emit user-facing model commentary and tool lifecycle events as work happens."""

TOOL_LABELS = {
    "calc":"계산", "doc.find":"문서 검색", "web.search":"웹 검색", "web.open":"원문 읽기",
    "wiki.search":"백과 검색", "paper.search":"논문 검색", "news.search":"뉴스 검색",
    "clock.now":"시각 확인", "note.read":"메모 읽기", "note.write":"메모 저장",
    "note.list":"메모 목록 확인", "task.add":"할 일 등록", "task.done":"할 일 완료", "task.list":"할 일 확인",
}


def observed_fact(item):
    name, result = item["tool"], item["result"]
    if name == "calc":
        return f'계산 결과는 {result["expression"]} = {result["value"]}입니다.'
    if "results" in result:
        return f'검색 결과 {len(result["results"])}개를 받았어요.'
    if "matches" in result:
        return f'문서에서 일치하는 구절 {len(result["matches"])}개를 찾았어요.'
    if "datetime" in result:
        return result["zone"] + " · " + result["datetime"]
    if "title" in result:
        return f'「{result["title"][:90]}」 원문을 읽었어요.'
    return TOOL_LABELS.get(name, name) + " 완료 · " + str(result.get("value",""))[:100]


class Activity:
    def __init__(self, runtime, listener, turns, question, budget):
        self.runtime = runtime
        self.listener = listener
        self.turns = turns
        self.question = question
        self.budget = budget
        self.used = 0
        self.inputs = 0
        self.observation_tokens = 0
        self.snippets = 0

    def send(self, kind, **fields):
        if self.listener:
            self.listener({"type": kind, **fields})

    def snippet(self, title, summary, prompt, limit):
        if limit <= 0:
            return ""
        ids = self.runtime.encode(prompt)
        room = self.runtime.context - limit - 8
        if len(ids) > room:
            prompt = self.runtime.tok.decode(ids[:room // 2] + ids[-(room // 2):])
        self.snippets += 1
        key = f"snippet-{self.snippets}"
        self.send("snippet.start", id=key, title=title, summary=summary)
        on_text = (lambda text: self.send("snippet.delta", id=key, text=text)) if self.listener else None
        text, usage = self.runtime.answer(self.turns, prompt, max_new=limit, on_text=on_text)
        self.used += usage["output_samples"]
        self.inputs += usage["input_tokens"]
        self.send("snippet.end", id=key, tokens=usage["output_tokens"])
        return text

    def opening(self, plan, max_tools):
        if not (plan and max_tools) and not self.listener:
            return ""
        actions = [TOOL_LABELS.get(s.preferred, "자료 조사") for s in plan]
        if actions and max_tools:
            if len(actions)>1 and len(set(actions))==1:
                summary = f"{actions[0]} 작업을 {len(actions)}단계로 이어서 진행할게요."
            else:
                summary = "요청한 순서로 진행할게요. " + " → ".join(actions[:8])
        elif plan:
            summary = "이번 요청의 도구 호출 한도는 0회입니다."
        else:
            summary = "이전 대화와 이번 요청을 읽고 답변을 준비할게요."
        self.send("status", text="계획 확인 중", summary=summary)
        prompt = ("예정된 동작을 사용자에게 한 문장으로 알려 주세요."
                  f"\n사용자 요청 {self.question[:480]}\n확인한 단계 {summary}")
        return self.snippet("모델 계획", "", prompt, min(32, self.budget // 3))

    def after_tool(self, item, pending):
        if not self.listener:
            return ""
        remaining = self.budget - self.used
        cap = min(24, remaining // (min(3, len(pending)) + 2))
        progress = pending[0] if pending else "확인된 결과로 답변 작성"
        fact = observed_fact(item)
        prompt = ("작업 기록을 한 문장으로 정리해 주세요."
                  f"\n도구가 확인한 사실: {fact}\n다음 작업: {progress[:180]}")
        before = self.used
        text = self.snippet("결과 검토", fact, prompt, cap)
        self.observation_tokens += self.used - before
        return text
