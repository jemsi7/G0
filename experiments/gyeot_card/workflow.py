"""Bounded bilingual settlement episodes with executable tools and an oracle-path diagnostic."""

import argparse
import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .fixtures import SEED

MAX_CALLS = 8
STAGES = ("read_spec", "read_first", "read_second", "compute", "write", "finish")
REQUESTS = {
    "ko": (
        "{ticket} 명세를 열고 두 자료를 순서대로 읽어 주세요. 조건에 맞는 정산값을 지정 장부에 한 번 기록한 뒤 종료하세요.",
        "{ticket} 정산을 부탁합니다. 명세의 첫 자료와 둘째 자료를 차례로 읽고, 조건에 따른 결과를 대상 장부에 한 번만 쓴 뒤 마쳐 주세요.",
        "{ticket}의 명세를 확인하고 자료 둘을 적힌 순서로 조회하세요. 조건대로 계산한 값을 지정된 장부에 한 차례 기록하고 끝내세요.",
        "{ticket} 접수 건을 처리해 주세요. 명세에 나온 두 자료를 순서대로 읽고, 계산 규칙을 적용해 대상 장부에 한 번 기록한 후 종료하세요.",
    ),
    "en": (
        "Open specification {ticket}. Read its two documents in order, apply its conditional rule, write the result once to the named ledger, then finish.",
        "Please settle case {ticket}. Read its specification and both documents in the given order. Apply the rule, record the result once in the target ledger and finish.",
        "Handle settlement {ticket}. Check its specification, read the first document then the second, calculate as instructed, write once to its ledger and finish.",
        "Process ticket {ticket}. Read its instructions and the two documents in sequence. Compute the conditional settlement, record it once in the designated ledger and finish.",
    ),
}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


@dataclass(frozen=True)
class Case:
    id: str
    lang: str
    request: str
    ticket: str
    other_ticket: str
    first: str
    second: str
    extra: str
    target: str
    other_key: str
    x: int
    y: int
    extra_number: int
    previous_balance: int
    threshold: int
    if_true: str

    @property
    def spec(self):
        return {"A": self.first, "B": self.second, "A>=": self.threshold,
                "true": self.if_true, "false": opposite(self.if_true), "target": self.target}

    @property
    def op(self):
        return self.if_true if self.x >= self.threshold else opposite(self.if_true)

    @property
    def result(self):
        return calculate(self.op, self.x, self.y)


def opposite(op):
    return {"add": "sub", "sub": "add"}[op]


def calculate(op, x, y):
    if op == "add":
        return x + y
    if op == "sub":
        return x - y
    raise ValueError(f"Unknown operation {op}")


def cases():
    rng = random.Random(SEED)
    ticket_ids = rng.sample(range(100, 1000), 80)
    doc_ids = rng.sample(range(100, 1000), 120)
    ledger_ids = rng.sample(range(100, 1000), 80)
    result = []
    for index in range(40):
        lang = "ko" if index < 20 else "en"
        local = index % 20
        ticket = f"T{ticket_ids[2 * index]}"
        x, y = rng.randint(35, 96), rng.randint(2, 29)
        # Equal true/false branches and equal output operators within each language.
        threshold = x - rng.randint(0, 9) if local % 2 == 0 else x + rng.randint(1, 9)
        result.append(Case(
            id=f"workflow:{lang}:{local:02}", lang=lang,
            request=REQUESTS[lang][local % 4].format(ticket=ticket),
            ticket=ticket, other_ticket=f"T{ticket_ids[2 * index + 1]}",
            first=f"D{doc_ids[3 * index]}", second=f"D{doc_ids[3 * index + 1]}",
            extra=f"D{doc_ids[3 * index + 2]}", target=f"L{ledger_ids[2 * index]}",
            other_key=f"L{ledger_ids[2 * index + 1]}", x=x, y=y,
            extra_number=rng.randint(100, 200), previous_balance=rng.randint(200, 300),
            threshold=threshold, if_true="add" if local % 4 < 2 else "sub"))
    return result


def call(name, *args):
    return f"{name}({','.join(map(str, args))})"


@dataclass
class Game:
    case: Case
    stage: int = 0
    calls: int = 0
    writes: int = 0
    side_effect: bool = False
    finished: bool = False
    ledger: dict = field(default_factory=dict)
    logs: list = field(default_factory=list)
    seen: dict = field(default_factory=dict)

    def __post_init__(self):
        self.ledger[self.case.other_key] = self.case.previous_balance

    @property
    def terminal(self):
        return self.finished or self.calls >= MAX_CALLS

    @property
    def correct(self):
        c = self.case
        return (self.finished and self.stage == 5 and not self.side_effect and self.writes == 1
                and self.ledger == {c.other_key: c.previous_balance, c.target: c.result})

    def expected(self):
        c = self.case
        if self.stage == 0:
            return ("spec", c.ticket)
        if self.stage == 1:
            return ("doc", c.first)
        if self.stage == 2:
            return ("doc", c.second)
        if self.stage == 3:
            return ("calc", c.op, c.x, c.y)
        if self.stage == 4:
            return ("put", c.target, c.result)
        return ("finish",)

    def menu(self):
        """Use only public identifiers, returned values and the exposed workflow phase."""
        c = self.case
        finish = ("finish",)
        if self.stage == 0:
            actions = [("spec", c.ticket), ("spec", c.other_ticket), ("put", c.other_key, 0), finish]
        elif self.stage == 1:
            actions = [("doc", c.first), ("doc", c.second), ("put", c.other_key, 0), finish]
        elif self.stage == 2:
            actions = [("doc", c.first), ("doc", c.second), ("doc", c.extra), finish]
        elif self.stage == 3:
            x, y = self.seen[c.first], self.seen[c.second]
            actions = [("calc", op, x, b) for op in ("add", "sub") for b in (y, y + 1)]
        elif self.stage == 4:
            x, y = self.seen[c.first], self.seen[c.second]
            actions = [("put", key, value) for key in (c.target, c.other_key) for value in (x + y, x - y)]
        else:
            value = self.ledger[c.target]
            actions = [finish, ("doc", c.first), ("put", c.target, value), ("put", c.other_key, value)]
        random.Random(f"{SEED}/{c.id}/{self.stage}/{self.calls}").shuffle(actions)
        return actions

    def frame(self):
        if self.terminal:
            raise RuntimeError("No choices after completion or the call limit")
        menu = self.menu()
        names = [call(*action) for action in menu]
        obs = "\n".join(self.logs) if self.logs else "-"
        if self.case.lang == "ko":
            prompt = f"{self.case.request}\n관측 기록:\n{obs}\n가능한 호출: {' | '.join(names)}\n다음 호출:"
        else:
            prompt = f"{self.case.request}\nObservations:\n{obs}\nAvailable calls: {' | '.join(names)}\nNext call:"
        # This reference remains outside the scoring batch; run() substitutes a constant placeholder.
        row = dict(id=f"{self.case.id}/{self.calls}", task="tool_select", lang=self.case.lang,
                   prompt=prompt, choices=names, gold=menu.index(self.expected()))
        return row, menu

    def step(self, selected):
        if self.terminal:
            raise RuntimeError("Attempted to execute a closed episode")
        if selected not in self.menu():
            raise ValueError(f"Action outside the four candidates: {selected}")
        c = self.case
        expected = self.expected()
        kind, *args = selected
        if kind == "spec":
            observation = compact(c.spec) if args[0] == c.ticket else "missing"
        elif kind == "doc":
            ref = args[0]
            documents = {c.first: c.x, c.second: c.y, c.extra: c.extra_number}
            self.seen[ref] = documents[ref]
            observation = str(self.seen[ref])
        elif kind == "calc":
            observation = str(calculate(*args))
        elif kind == "put":
            key, value = args
            if self.ledger.get(key) != value and (self.stage != 4 or selected != expected):
                self.side_effect = True
            self.ledger[key] = value
            self.writes += 1
            observation = "saved"
        elif kind == "finish":
            self.finished = True
            observation = "closed"
        else:
            raise ValueError(f"Unknown action {kind}")
        if self.stage < 5 and selected == expected:
            self.stage += 1
        self.calls += 1
        self.logs.append(f"{call(*selected)}={observation}")
        return observation


def score_round(engine, rows):
    from .bench import eval_choices
    return eval_choices(engine, rows)


def run(engine, score=score_round, fixtures=None):
    batch = cases() if fixtures is None else fixtures
    states = [Game(c) for c in batch]
    guides = [Game(c) for c in batch]
    traces = {c.id: [] for c in batch}
    guide_traces = {c.id: [] for c in batch}
    # Evaluate identical actual/oracle contexts once, including the entire shared first decision.
    for _ in range(MAX_CALLS):
        pending = []
        unique = {}
        for guided, games in ((False, states), (True, guides)):
            for game in games:
                if game.terminal:
                    continue
                frame, menu = game.frame()
                fingerprint = hashlib.sha256(compact([frame["prompt"], frame["choices"]]).encode()).hexdigest()
                if fingerprint not in unique:
                    unique[fingerprint] = dict(frame, id=fingerprint, gold=0)
                pending.append((guided, game, frame, menu, fingerprint))
        if not pending:
            break
        predictions = {r["id"]: r for r in score(engine, list(unique.values()))}
        if predictions.keys() != unique.keys():
            raise ValueError("A decision frame was missing from the batch scorer")
        for guided, game, frame, menu, fingerprint in pending:
            r = predictions[fingerprint]
            idx = r["pred"]
            phase = game.stage
            entry = dict(stage=STAGES[phase], step=game.calls + 1, choices=frame["choices"],
                         gold=frame["gold"], pred=idx, scores=r["scores"], cut=r["cut"],
                         prompt_sha256=fingerprint)
            chosen = frame["gold"] if guided else idx
            entry["executed"] = chosen
            entry["observation"] = game.step(menu[chosen])
            entry["ledger"] = dict(game.ledger)
            (guide_traces if guided else traces)[game.case.id].append(entry)
    rows = []
    for state, guide in zip(states, guides, strict=True):
        c = state.case
        diagnostic = guide_traces[c.id]
        if not state.terminal or not guide.correct or len(diagnostic) != len(STAGES):
            raise RuntimeError("Incomplete episode or invalid guided reference")
        rows.append(dict(id=c.id, lang=c.lang, task="workflow", model=engine.name, sha256=engine.sha,
                         fixture_sha256=hashlib.sha256(compact(asdict(c)).encode()).hexdigest(),
                         correct=state.correct, side_effect=state.side_effect, writes=state.writes,
                         steps=state.calls, closed=state.finished, completed_stages=state.stage,
                         guide=[r["pred"] == r["gold"] for r in diagnostic],
                         trace=traces[c.id], guide_trace=diagnostic))
    return rows


def main():
    from .bench import Backend, MODELS, write_json
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--gyeot-path", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    engine = Backend(args.model, args.cache, args.device, args.gyeot_path)
    with torch.inference_mode():
        rows = run(engine)
    out = args.data / "raw" / args.model
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "workflow.jsonl", rows, lines=True)
    print(f"{args.model} workflow: {len(rows)} episodes; {sum(len(r['guide']) for r in rows)} guided decisions",
          flush=True)


if __name__ == "__main__":
    main()
