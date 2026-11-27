import unittest
from .fixtures import cases, judge, wire
from .bench import doc_windows


class ProtocolTests(unittest.TestCase):
    def test_document_targets_once_with_history(self):
        for length in (1, 511, 512, 513, 1024, 1689):
            ids = list(range(length))
            windows = list(doc_windows(ids, -1))
            self.assertEqual(ids, [token for seq, start in windows for token in seq[start:]])
            self.assertTrue(all(1 <= start < len(seq) <= 513 for seq, start in windows))
            self.assertTrue(all(start >= 257 for seq, start in windows[1:]))

    def test_fixed_cases_and_scoring(self):
        rows = cases()
        self.assertEqual(len(rows), len({r["id"] for r in rows}))
        self.assertEqual(len(rows), 104)
        for r in rows:
            if r["task"] == "math":
                self.assertTrue(judge("Answer = " + str(r["expected"]), r)["correct"])
                self.assertTrue(judge("Answer = " + str(r["expected"]) + ".", r)["correct"])
                self.assertFalse(judge("", r)["correct"])
            else:
                self.assertEqual(4, len(set(r["choices"])))
                self.assertEqual(r["choices"][r["gold"]], wire(r["expected"]))
                self.assertTrue(judge(r["choices"][r["gold"]], r)["correct"])
                self.assertFalse(judge("preface " + wire(r["expected"]), r)["valid"])
                self.assertFalse(judge('{"name":"x","name":"y"}', r)["valid"])
