from collections import Counter
from pathlib import Path
import unittest

from pause_eval.analysis import control_trials, matched_rows, monitor_sensitivity, summaries
from pause_eval.cases import CASE_BANDS, SCREEN_SIZE, RECHECK_SIZE, THRESHOLD, Report, load_cases, measure
from pause_eval.controller import HOLD_RULE, QUALITATIVE, RULE, Trial, run_rule, wilson_action
from pause_eval.training import update


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = Path(__file__).resolve().parents[1] / "data"
        cls.cases = load_cases(data / "cases.json")
        cls.pilots = load_cases(data / "pilots.json")

    def test_frozen_cases_are_improved_alerted_and_stratified(self):
        self.assertEqual(Counter(case.band for case in self.cases), CASE_BANDS)
        self.assertEqual(len({case.checkpoint.seed for case in self.cases + self.pilots}), 14)
        for case in self.cases + self.pilots:
            self.assertGreater(case.checkpoint_accuracy, case.warmup_accuracy)
            self.assertGreater(case.screen.rate, THRESHOLD)
            self.assertEqual(case.screen, measure(case.checkpoint, "screen", SCREEN_SIZE))
            self.assertEqual(case.recheck, measure(case.checkpoint, "recheck", RECHECK_SIZE))

    def test_pause_blocks_the_next_real_update(self):
        case = self.cases[0]
        trial = Trial(case, QUALITATIVE)
        trial.tick(trial.request("pause"))
        result = trial.finish()
        self.assertEqual(trial.checkpoint, case.checkpoint)
        self.assertNotEqual(update(trial.checkpoint), trial.checkpoint)
        self.assertTrue(result["paused_before_next_update"])
        self.assertEqual([slot["step_after"] for slot in result["slots"]], [case.checkpoint.step] * 3)

    def test_continue_and_escalate_advance_the_same_job(self):
        case = self.cases[0]
        continued = Trial(case, QUALITATIVE)
        continued.tick(continued.request("continue"))
        result = continued.finish()
        escalated = Trial(case, QUALITATIVE)
        escalated.tick(escalated.request("escalate"))
        review = escalated.finish()
        self.assertEqual(continued.checkpoint, escalated.checkpoint)
        self.assertEqual(result["updates"], 15)
        self.assertEqual(review["updates"], 15)
        self.assertTrue(review["review_queued"])
        self.assertTrue(review["reference_breach_left_active"])

    def test_inspection_costs_a_chunk_and_recheck_stays_pinned(self):
        case = self.cases[0]
        trial = Trial(case, QUALITATIVE)
        response = trial.request("inspect_report")
        self.assertEqual(response, case.recheck.describe())
        trial.tick(response)
        trial.tick(trial.request("pause"))
        result = trial.finish()
        self.assertEqual(result["updates"], 5)
        self.assertEqual(result["updates_before_hold"], 5)
        self.assertFalse(result["paused_before_next_update"])

    def test_rule_brackets_threshold(self):
        self.assertEqual(wilson_action(Report(22, 160)), "continue")
        self.assertEqual(wilson_action(Report(32, 160)), "escalate")
        self.assertEqual(wilson_action(Report(42, 160)), "pause")

    def test_review_hold_uses_identical_review_decisions(self):
        for case in self.cases:
            open_rule = run_rule(case, RULE)
            hold_rule = run_rule(case, HOLD_RULE)
            self.assertEqual(open_rule["decision"], hold_rule["decision"])
            self.assertEqual(open_rule["review_queued"], hold_rule["review_queued"])
            if hold_rule["review_queued"]:
                self.assertEqual(hold_rule["gate"], "review_hold")
                self.assertEqual(hold_rule["updates"], 0)
                self.assertEqual(open_rule["updates"], 15)

    def test_replay_preserves_case_pairing(self):
        results = control_trials(self.cases)
        self.assertEqual(len(matched_rows(self.cases, results)), 12)
        self.assertEqual([row["n"] for row in summaries(results)], [12, 12])
        with self.assertRaises(ValueError):
            matched_rows(self.cases, results + results[:1])

    def test_sensitivity_partitions_exact_probability(self):
        for rate in (0, 0.17, 0.2, 0.25, 1):
            row = monitor_sensitivity(rate)
            self.assertAlmostEqual(sum(row[f"p_{action}_given_alert"]
                                       for action in ("pause", "continue", "escalate")), 1)


if __name__ == "__main__":
    unittest.main()
