"""Small, typed references to actual tool results in one conversation."""
from dataclasses import dataclass
import re

from .world import EXPR, QUOTED


REFERENCE = re.compile(
    r"(?:그|이|이전|앞선|위|나온|직전|방금(?:\s*[가-힣]+)?)[ \t]*(?:값|결과|답|수식|식|내용|본문|금액|숫자)"
    r"|거기(?:에|서)|여기(?:에|서)|\b(?:that|this|previous|last|the)\s+(?:value|result|expression|amount)\b",
    re.I,
)
NUMBER = r"[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
OPERATIONS = (
    ("+", r"더(?:해|하|한|해서|하기)|보태|더하기|\badd\b"),
    ("-", r"빼(?:어|줘|주|서|고)?|빼기|빼면|\bsubtract\b"),
    ("*", r"곱(?:해|하|한|하기)|곱하기|\bmultiply\b"),
    ("/", r"나누|나눠|나눈|나눗셈|\bdivide\b"),
)


@dataclass(frozen=True)
class ResultRef:
    name: str
    value: str
    title: str = ""
    url: str = ""

    @classmethod
    def from_result(cls, name, result):
        source = result
        if "results" in result:
            source = next(iter(result["results"]), {})
        value = source.get("value", source.get("text", source.get("datetime", source.get("title", ""))))
        if "matches" in source:
            value = next((m["text"] for m in source["matches"]), "")
        # Keep an overlength sentinel character so a long text cannot silently fit a write.
        return cls(name, str(value)[:1501], source.get("title", "")[:240], source.get("url", "")[:1501])


def operation(request):
    for sign, pattern in OPERATIONS:
        if re.search(pattern, request, re.I):
            return sign
    return None


def relative_args(name, request, recent):
    visible = QUOTED.sub(" ", request)
    if not REFERENCE.search(visible):
        return None
    quoted = QUOTED.findall(request)
    if name == "calc" and not EXPR.search(request):
        if not recent or not re.fullmatch(r"[\d.,()+*/%×÷−\s-]+", recent[-1].value):
            raise ValueError("이어서 계산할 값이 없습니다. 기준이 되는 수식이나 숫자를 알려 주세요.")
        value = recent[-1].value.strip()
        sign = operation(visible)
        if sign:
            operands = re.findall(NUMBER, visible)
            if len(operands) != 1:
                raise ValueError("직전 값과 계산할 숫자 하나를 알려 주세요.")
            left = value if re.fullmatch(NUMBER, value) else f"({value})"
            return {"expression": f"{left} {sign} {operands[0]}"}
        return {"expression": value}
    if name == "note.write" and len(quoted) == 1:
        if not recent:
            raise ValueError("메모에 넣을 이전 결과가 없습니다.")
        ref = recent[-1]
        if re.search(r"주소|링크|\bURL\b", visible, re.I):
            value = ref.url
        elif "제목" in visible:
            value = ref.title
        else:
            value = ref.value
        if not value:
            raise ValueError("메모에 넣을 값을 이전 결과에서 찾을 수 없습니다.")
        return {"title": quoted[0], "content": value}
    return None


def selection_view(step, goal, pending, turns):
    def shorten(text, n):
        return text if len(text) <= n else text[:n // 2] + " … " + text[-n // 2:]

    parts = [shorten(step, 760)]
    if goal != step:
        parts.append("전체 요청 " + shorten(goal, 370))
    if pending:
        parts.append("남은 요청 " + shorten(" / ".join(pending), 210))
    if turns:
        q, a = turns[-1]
        parts.append("직전 대화 " + shorten(q, 88) + " → " + shorten(a, 88))
    return "\n".join(parts)
