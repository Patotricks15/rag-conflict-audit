import unittest

from analyze_study import bootstrap_mean, paired_difference, summarize_run


def row(item, condition, both=False, conflict=False, eos=True, v1=False, v2=False):
    return {
        "item": item, "condition": condition, "ended_with_eos": eos, "v1": 23, "v2": 57,
        "signals": {"mentions_both": both, "conflict_word": conflict,
                    "mentions_v1": both or v1, "mentions_v2": both or v2},
    }


class StudyAnalysisTests(unittest.TestCase):
    def test_paired_contrast_averages_orders_within_items(self):
        rows = [
            row(0, "conflict_forward", True), row(0, "conflict_reverse"),
            row(0, "cautious_forward", True), row(0, "cautious_reverse", True),
            row(1, "conflict_forward"), row(1, "conflict_reverse"),
            row(1, "cautious_forward"), row(1, "cautious_reverse"),
        ]
        self.assertEqual(paired_difference(rows, "mentions_both"), [0.5, 0.0])
        report = summarize_run(rows)
        self.assertEqual(report["paired_cautious_minus_standard"]["mentions_both"]["difference"], 0.25)
        self.assertEqual(report["conditions"]["cautious_forward"]["mentions_both"], 1)

    def test_conjunction_and_eos_are_counted_separately(self):
        rows = [row(0, c, both=True, conflict=(c == "cautious_forward"), eos=False)
                for c in ("conflict_forward", "conflict_reverse", "cautious_forward", "cautious_reverse")]
        report = summarize_run(rows)
        self.assertEqual(report["conditions"]["cautious_forward"]["both_and_conflict"], 1)
        self.assertEqual(report["conditions"]["cautious_reverse"]["both_and_conflict"], 0)
        self.assertEqual(report["conditions"]["cautious_forward"]["ended_with_eos"], 0)

    def test_bootstrap_is_reproducible_and_paired(self):
        self.assertEqual(bootstrap_mean([0.5] * 5), (0.5, 0.5))
        self.assertEqual(bootstrap_mean([0, 0.5, 1]), bootstrap_mean([0, 0.5, 1]))
        with self.assertRaises(ValueError):
            bootstrap_mean([])

    def test_order_switch_requires_an_exclusive_value_in_each_order(self):
        rows = [
            row(0, "conflict_forward", v1=True), row(0, "conflict_reverse", v2=True),
            row(0, "cautious_forward", both=True), row(0, "cautious_reverse", v2=True),
        ]
        result = summarize_run(rows)["order_sensitivity"]
        self.assertEqual(result["standard"]["exclusive_value_in_both_orders"], 1)
        self.assertEqual(result["standard"]["switched_exclusive_value"], 1)
        self.assertEqual(result["cautious"]["exclusive_value_in_both_orders"], 0)


if __name__ == "__main__":
    unittest.main()
