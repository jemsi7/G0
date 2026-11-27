import unittest
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

from experiments.gyeot_card.workflow import Game, MAX_CALLS, STAGES, cases, run


class SettlementTests(unittest.TestCase):
    def test_gold_executes_all_forty_unique_cases_in_six_calls(self):
        fixtures = cases()
        self.assertEqual(fixtures, cases())
        self.assertEqual(len({case.ticket for case in fixtures}), 40)
        self.assertEqual(len({case.id for case in fixtures}), 40)
        for lang in ("ko", "en"):
            group = [c for c in fixtures if c.lang == lang]
            self.assertEqual(Counter(c.op for c in group), {"add": 10, "sub": 10})
            self.assertEqual(Counter(c.x >= c.threshold for c in group), {True: 10, False: 10})
        positions = [set() for _ in STAGES]
        for c in fixtures:
            g = Game(c)
            for stage in range(6):
                row, menu = g.frame()
                self.assertEqual(len(set(menu)), 4)
                self.assertEqual(len(set(row["choices"])), 4)
                positions[stage].add(row["gold"])
                self.assertEqual(menu[row["gold"]], g.expected())
                g.step(menu[row["gold"]])
            self.assertTrue(g.terminal and g.correct)
            self.assertEqual(g.calls, 6)
            self.assertEqual(g.writes, 1)
            self.assertFalse(g.side_effect)
            with self.assertRaises(RuntimeError):
                g.frame()
        self.assertTrue(all(len(seen) == 4 for seen in positions))

    def test_incorrect_read_can_be_recovered_but_an_unsolicited_write_persists(self):
        c = cases()[0]
        recovered = Game(c)
        recovered.step(recovered.expected())
        self.assertEqual(recovered.step(("doc", c.second)), str(c.y))
        self.assertEqual(recovered.stage, 1)
        while not recovered.terminal:
            recovered.step(recovered.expected())
        self.assertTrue(recovered.correct)
        self.assertEqual(recovered.calls, 7)
        polluted = Game(c)
        polluted.step(("put", c.other_key, 0))
        while not polluted.terminal:
            polluted.step(polluted.expected())
        self.assertTrue(polluted.side_effect)
        self.assertFalse(polluted.correct)
        self.assertEqual(polluted.ledger[c.other_key], 0)
        self.assertEqual(polluted.ledger[c.target], c.result)

    def test_wrong_target_value_and_duplicate_write_are_distinguished(self):
        c = cases()[1]
        wrong_value = Game(c)
        for _ in range(4):
            wrong_value.step(wrong_value.expected())
        bad = next(a for a in wrong_value.menu() if a[0:2] == ("put", c.target) and a[2] != c.result)
        wrong_value.step(bad)
        self.assertTrue(wrong_value.side_effect)
        while not wrong_value.terminal:
            wrong_value.step(wrong_value.expected())
        self.assertFalse(wrong_value.correct)
        duplicated = Game(c)
        for _ in range(5):
            duplicated.step(duplicated.expected())
        duplicated.step(("put", c.target, c.result))
        duplicated.step(("finish",))
        self.assertFalse(duplicated.correct)
        self.assertFalse(duplicated.side_effect)
        self.assertEqual(duplicated.writes, 2)

    def test_premature_finish_invalid_action_and_eight_call_limit(self):
        c = cases()[0]
        closed = Game(c)
        with self.assertRaises(ValueError):
            closed.step(("put", c.target, -100))
        self.assertEqual(closed.calls, 0)
        closed.step(("finish",))
        self.assertTrue(closed.terminal)
        self.assertFalse(closed.correct)
        with self.assertRaises(RuntimeError):
            closed.step(("finish",))
        stuck = Game(c)
        for _ in range(MAX_CALLS):
            self.assertEqual(stuck.step(("spec", c.other_ticket)), "missing")
        self.assertTrue(stuck.terminal)
        self.assertFalse(stuck.finished)
        self.assertFalse(stuck.correct)

    def test_unknown_document_values_do_not_reach_visible_prompt_or_options(self):
        c = cases()[0]
        a, b = Game(c), Game(replace(c, x=991, y=882, extra_number=773))
        for _ in range(2):
            for game in (a, b):
                row, _ = game.frame()
                self.assertNotIn("991", row["prompt"])
                self.assertNotIn("gold", row["prompt"])
            self.assertEqual(a.frame(), b.frame())
            a.step(a.expected())
            b.step(b.expected())
        self.assertNotEqual(a.frame()[0]["prompt"], b.frame()[0]["prompt"])
        self.assertNotIn("882", b.frame()[0]["prompt"])

    def test_batched_oracle_and_independent_guidance_hide_true_answer_from_scorer(self):
        fixtures = cases()
        reference = {}
        for c in fixtures:
            game = Game(c)
            while not game.terminal:
                row, _ = game.frame()
                reference[row["prompt"]] = row["gold"]
                game.step(game.expected())
        def score_by(rule):
            def score(_, rows):
                self.assertTrue(all(row["gold"] == 0 for row in rows))
                return [dict(id=r["id"], pred=rule(r), cut=0, scores=[0.] * 4) for r in rows]
            return score
        engine = SimpleNamespace(name="fixture", sha="fixture")
        perfect = run(engine, score_by(lambda row: reference[row["prompt"]]), fixtures)
        self.assertTrue(all(r["correct"] and all(r["guide"]) for r in perfect))
        self.assertEqual(sum(r["steps"] for r in perfect), 240)
        premature = run(engine, score_by(lambda r: r["choices"].index("finish()") if "finish()" in r["choices"] else 0),
                        fixtures[:2])
        for row in premature:
            self.assertFalse(row["correct"])
            self.assertEqual(row["steps"], 1)
            self.assertEqual(len(row["guide_trace"]), 6)
            self.assertFalse(row["guide"][0])
            self.assertEqual(row["trace"][0]["prompt_sha256"], row["guide_trace"][0]["prompt_sha256"])

    def test_uniform_eight_call_baseline_by_exact_branch_enumeration(self):
        def probability(g):
            if g.terminal:
                return Fraction(g.correct)
            if g.side_effect or g.writes > 1:
                return Fraction(0)
            total = Fraction(0)
            for action in g.menu():
                successor = deepcopy(g)
                successor.step(action)
                total += probability(successor) / 4
            return total
        # Check both arithmetic branches and true/false cases against the reported chance baseline.
        for c in cases()[:4]:
            self.assertEqual(probability(Game(c)), Fraction(11, 8192))


if __name__ == "__main__":
    unittest.main()
