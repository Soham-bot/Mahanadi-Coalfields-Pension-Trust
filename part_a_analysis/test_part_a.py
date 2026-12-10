"""Automated unit tests verifying Part A deterministic calculations and invariants."""

from __future__ import annotations

import unittest
from decimal import Decimal
from fractions import Fraction

from part_a_analysis.analysis import (
    REFERENCE_TASK_140_1,
    REFERENCE_TASK_140_3_SHARES,
    REFERENCE_TASK_140_4,
    REFERENCE_TASK_140_5,
    compute_task_140_1,
    compute_task_140_2,
    compute_task_140_3,
    compute_task_140_4,
    compute_task_140_5,
    simulate_what_if,
)
from part_a_analysis.data import run_integrity_checks


class TestPartACaseStudy120(unittest.TestCase):
    """Verify integrity checks, Tasks 140.1-140.5 outputs, and simulator invariants."""

    def test_integrity_checks(self) -> None:
        res = run_integrity_checks(output_path=None)
        self.assertEqual(res["totals"]["total"], 400)
        self.assertEqual(res["fi_causes_sum"], 58)
        self.assertEqual(res["uc_causes_sum"], 31)
        self.assertEqual(res["investigated_total"], 89)

    def test_task_140_1_matches_reference(self) -> None:
        metrics, _ = compute_task_140_1(save_csv=False)
        by_name = {m.metric: m for m in metrics}
        self.assertEqual(by_name["Faithfulness rate"].percentage_2dp, REFERENCE_TASK_140_1["faithfulness_rate_pct"])
        self.assertEqual(by_name["Correctness rate"].percentage_2dp, REFERENCE_TASK_140_1["correctness_rate_pct"])
        self.assertEqual(by_name["P(Correct | Faithful)"].percentage_2dp, REFERENCE_TASK_140_1["p_correct_given_faithful_pct"])
        self.assertEqual(by_name["P(Correct | Unfaithful)"].percentage_2dp, REFERENCE_TASK_140_1["p_correct_given_unfaithful_pct"])

    def test_task_140_2_and_3_shares(self) -> None:
        rows2, _ = compute_task_140_2(save_csv=False)
        self.assertEqual(sum(int(r["count"]) for r in rows2), 400)
        rows3, _ = compute_task_140_3(save_csv=False)
        for row in rows3:
            cid = row["cause_id"]
            self.assertEqual(Decimal(row["share_of_quadrant"].rstrip("%")), REFERENCE_TASK_140_3_SHARES[cid])

    def test_task_140_4_and_what_if_conservation(self) -> None:
        res4 = compute_task_140_4(save_csv=False)
        self.assertEqual(len(res4["rounding_checks"]), 4)
        for rc in res4["rounding_checks"]:
            self.assertEqual(rc["correct"], "329")
        for f_pct in (0, 50, 80, 100):
            for g_pct in (0, 50, 100):
                sim = simulate_what_if(f_pct, g_pct)
                final = sim["Stage 2 (Final: Filters + Grounding)"]
                self.assertEqual(final["fc"] + final["fi"] + final["uc"] + final["ui"], Fraction(400))

    def test_task_140_5_sample_size(self) -> None:
        res5 = compute_task_140_5(save_csv=False)
        self.assertEqual(res5["n_raw"], REFERENCE_TASK_140_5["cochran_n_raw"])
        self.assertEqual(res5["n_ceil"], REFERENCE_TASK_140_5["cochran_n_ceil"])
        self.assertEqual(res5["n_recommended"], REFERENCE_TASK_140_5["recommended_monthly_sample"])


if __name__ == "__main__":
    unittest.main()
