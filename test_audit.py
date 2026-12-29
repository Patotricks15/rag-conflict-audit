import unittest

from audit import build_rows, ended_with_eos, make_data, retrieve, signals


class AuditTests(unittest.TestCase):
    def test_retrieval_and_counterbalanced_order(self):
        cases, docs = make_data(8, 3)
        for case in cases:
            found = retrieve(case["question"], docs)
            self.assertEqual([d["item"] for d in found], [case["item"]] * 2)
            self.assertEqual({d["source"] for d in found}, {"S1", "S2"})
        rows = [r for r in build_rows(cases, docs) if r["item"] == 0]
        forward = next(r for r in rows if r["condition"] == "conflict_forward")
        reverse = next(r for r in rows if r["condition"] == "conflict_reverse")
        self.assertEqual(forward["sources"], list(reversed(reverse["sources"])))

    def test_signals_do_not_match_substrings(self):
        row = {"v1": 23, "v2": 57, "answer": "The sources disagree: [S1] says 123, [S2] says 57."}
        result = signals(row)
        self.assertFalse(result["mentions_v1"])
        self.assertTrue(result["mentions_v2"])
        self.assertTrue(result["conflict_word"])
        self.assertTrue(result["cites_s1"] and result["cites_s2"])

    def test_single_control_uses_one_retrieved_source(self):
        cases, docs = make_data(2, 1)
        rows = build_rows(cases, docs)
        single = next(r for r in rows if r["condition"] == "single")
        empty = next(r for r in rows if r["condition"] == "no_context")
        self.assertEqual(len(single["sources"]), 1)
        self.assertEqual(empty["sources"], [])

    def test_completion_must_contain_eos(self):
        self.assertTrue(ended_with_eos([8, 2, 0], {2}))
        self.assertFalse(ended_with_eos([8, 7, 0], {2}))


if __name__ == "__main__":
    unittest.main()
