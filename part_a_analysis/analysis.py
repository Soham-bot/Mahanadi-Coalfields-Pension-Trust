"""Quantitative analysis for Case Study 120 (Part A: Tasks 140.1, 140.2, 140.3, 140.4, 140.5).

Uses exact Fraction / Decimal arithmetic (ROUND_HALF_UP) so every figure and
table cross-checks deterministically against the Case Study reference values.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP
from fractions import Fraction
from typing import Final

from part_a_analysis.data import (
    OUTPUTS_TABLES_DIR,
    TABLE_140_1,
    TABLE_140_2,
    compute_table_totals,
    run_integrity_checks,
)


REFERENCE_TASK_140_1: Final[dict[str, Decimal]] = {
    "faithfulness_rate_pct": Decimal("80.00"),
    "correctness_rate_pct": Decimal("73.25"),
    "p_correct_given_faithful_pct": Decimal("81.88"),
    "p_correct_given_unfaithful_pct": Decimal("38.75"),
    "agreement_rate_pct": Decimal("77.75"),
    "disagreement_rate_pct": Decimal("22.25"),
    "p_faithful_given_correct_pct": Decimal("89.42"),
    "p_faithful_given_incorrect_pct": Decimal("54.21"),
    "relative_risk_ratio_2dp": Decimal("2.11"),
}

REFERENCE_TASK_140_3_SHARES: Final[dict[str, Decimal]] = {
    "C1": Decimal("41.38"),  # 24/58 outdated circular
    "C2": Decimal("36.21"),  # 21/58 different pension scheme
    "C3": Decimal("22.41"),  # 13/58 missing exception
    "C4": Decimal("61.29"),  # 19/31 general knowledge
    "C5": Decimal("38.71"),  # 12/31 wrong citation
}

REFERENCE_TASK_140_4: Final[dict[str, Fraction | Decimal]] = {
    "stage1_fc": Fraction(298),
    "stage1_fi": Fraction(22),
    "stage1_uc": Fraction(31),
    "stage1_ui": Fraction(49),
    "stage2_fc": Fraction(627, 2),  # 313.5
    "stage2_fi": Fraction(93, 2),   # 46.5
    "stage2_uc": Fraction(31, 2),   # 15.5
    "stage2_ui": Fraction(49, 2),   # 24.5
    "final_faithfulness_pct": Decimal("90.00"),
    "final_correctness_pct": Decimal("82.25"),
    "correctness_gain_pp": Decimal("9.00"),
    "final_p_c_given_f_pct": Decimal("87.08"),
    "final_p_c_given_u_pct": Decimal("38.75"),
    "final_agreement_pct": Decimal("84.50"),
}

REFERENCE_TASK_140_5: Final[dict[str, Decimal | int]] = {
    "cochran_n_raw": Decimal("384.16"),
    "cochran_n_ceil": 385,
    "recommended_monthly_sample": 400,
}


def round_half_up(value: Fraction | Decimal | float | int, places: int) -> Decimal:
    """Round a numeric value using standard half-up rounding to `places` decimal places."""
    if isinstance(value, Fraction):
        dec = Decimal(value.numerator) / Decimal(value.denominator)
    else:
        dec = Decimal(str(value))
    quant = Decimal("1") if places == 0 else Decimal(f"1e-{places}")
    return dec.quantize(quant, rounding=ROUND_HALF_UP)


def pct_2dp(numerator: int | float | Fraction, denominator: int | float | Fraction) -> Decimal:
    """Return `100 * numerator / denominator` rounded half-up to 2 decimal places."""
    frac = Fraction(numerator) / Fraction(denominator)
    return round_half_up(frac * 100, 2)


@dataclass(frozen=True)
class RateMetric:
    """Structured representation of a computed rate, probability, or ratio."""

    category: str
    metric: str
    formula: str
    substitution: str
    numerator: int
    denominator: int
    simplified_fraction: str
    decimal_4dp: Decimal
    percentage_2dp: Decimal | None

    def as_csv_row(self) -> dict[str, str]:
        return {
            "category": self.category,
            "metric": self.metric,
            "formula": self.formula,
            "substitution": self.substitution,
            "fraction": f"{self.numerator}/{self.denominator}",
            "simplified_fraction": self.simplified_fraction,
            "decimal_4dp": f"{self.decimal_4dp:.4f}",
            "percentage_2dp": (
                f"{self.percentage_2dp:.2f}%"
                if self.percentage_2dp is not None
                else "N/A (ratio)"
            ),
            "value_2dp": (
                f"{self.percentage_2dp:.2f}%"
                if self.percentage_2dp is not None
                else f"{round_half_up(Fraction(self.numerator, self.denominator), 2):.2f}"
            ),
        }


def _make_metric(
    category: str,
    metric: str,
    formula: str,
    substitution: str,
    numerator: int,
    denominator: int,
    is_percentage: bool = True,
) -> RateMetric:
    frac = Fraction(numerator, denominator)
    return RateMetric(
        category=category,
        metric=metric,
        formula=formula,
        substitution=substitution,
        numerator=numerator,
        denominator=denominator,
        simplified_fraction=f"{frac.numerator}/{frac.denominator}",
        decimal_4dp=round_half_up(frac, 4),
        percentage_2dp=round_half_up(frac * 100, 2) if is_percentage else None,
    )


def _write_csv(path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compute_task_140_1(save_csv: bool = True) -> tuple[list[RateMetric], str]:
    """Compute Task 140.1 required rates, conditional probabilities, and supplementary metrics."""
    run_integrity_checks()
    totals = compute_table_totals(TABLE_140_1)

    fc = int(totals["fc"])
    fi = int(totals["fi"])
    uc = int(totals["uc"])
    ui = int(totals["ui"])
    faithful = int(totals["faithful"])
    unfaithful = int(totals["unfaithful"])
    correct = int(totals["correct"])
    incorrect = int(totals["incorrect"])
    total = int(totals["total"])

    m_faith = _make_metric(
        "Required (140.1a)",
        "Faithfulness rate",
        "Faithful / Total",
        f"({fc} + {fi}) / {total} = {faithful} / {total}",
        faithful,
        total,
    )
    m_corr = _make_metric(
        "Required (140.1a)",
        "Correctness rate",
        "Correct / Total",
        f"({fc} + {uc}) / {total} = {correct} / {total}",
        correct,
        total,
    )
    m_c_given_f = _make_metric(
        "Required (140.1b)",
        "P(Correct | Faithful)",
        "(Faithful & Correct) / Faithful",
        f"{fc} / {faithful}",
        fc,
        faithful,
    )
    m_c_given_u = _make_metric(
        "Required (140.1b)",
        "P(Correct | Unfaithful)",
        "(Unfaithful & Correct) / Unfaithful",
        f"{uc} / {unfaithful}",
        uc,
        unfaithful,
    )
    m_agree = _make_metric(
        "Supplementary",
        "Agreement rate",
        "((F & C) + (U & I)) / Total",
        f"({fc} + {ui}) / {total} = {fc + ui} / {total}",
        fc + ui,
        total,
    )
    m_disagree = _make_metric(
        "Supplementary",
        "Disagreement rate",
        "((F & I) + (U & C)) / Total",
        f"({fi} + {uc}) / {total} = {fi + uc} / {total}",
        fi + uc,
        total,
    )
    m_f_given_c = _make_metric(
        "Supplementary",
        "P(Faithful | Correct)",
        "(Faithful & Correct) / Correct",
        f"{fc} / {correct}",
        fc,
        correct,
    )
    m_f_given_i = _make_metric(
        "Supplementary",
        "P(Faithful | Incorrect)",
        "(Faithful & Incorrect) / Incorrect",
        f"{fi} / {incorrect}",
        fi,
        incorrect,
    )

    ratio_frac = Fraction(fc, faithful) / Fraction(uc, unfaithful)
    m_ratio = _make_metric(
        "Supplementary",
        "Ratio P(C|F) / P(C|U)",
        "P(Correct | Faithful) / P(Correct | Unfaithful)",
        f"({fc}/{faithful}) / ({uc}/{unfaithful})",
        ratio_frac.numerator,
        ratio_frac.denominator,
        is_percentage=False,
    )

    metrics = [
        m_faith,
        m_corr,
        m_c_given_f,
        m_c_given_u,
        m_agree,
        m_disagree,
        m_f_given_c,
        m_f_given_i,
        m_ratio,
    ]

    checks = {
        "faithfulness_rate_pct": m_faith.percentage_2dp,
        "correctness_rate_pct": m_corr.percentage_2dp,
        "p_correct_given_faithful_pct": m_c_given_f.percentage_2dp,
        "p_correct_given_unfaithful_pct": m_c_given_u.percentage_2dp,
        "agreement_rate_pct": m_agree.percentage_2dp,
        "disagreement_rate_pct": m_disagree.percentage_2dp,
        "p_faithful_given_correct_pct": m_f_given_c.percentage_2dp,
        "p_faithful_given_incorrect_pct": m_f_given_i.percentage_2dp,
        "relative_risk_ratio_2dp": round_half_up(ratio_frac, 2),
    }
    for key, observed in checks.items():
        expected = REFERENCE_TASK_140_1[key]
        if observed != expected:
            raise ValueError(f"Reference mismatch on {key}: computed={observed}, expected={expected}")

    if save_csv:
        _write_csv(
            OUTPUTS_TABLES_DIR / "task_140_1.csv",
            [
                "category",
                "metric",
                "formula",
                "substitution",
                "fraction",
                "simplified_fraction",
                "decimal_4dp",
                "percentage_2dp",
                "value_2dp",
            ],
            [m.as_csv_row() for m in metrics],
        )

    lines = ["TASK 140.1 - BASIC RATES & CONDITIONAL PROBABILITIES", "=" * 64]
    for item in metrics:
        pct_str = (
            f"{item.percentage_2dp:.2f}%"
            if item.percentage_2dp is not None
            else f"{round_half_up(Fraction(item.numerator, item.denominator), 2):.2f}x"
        )
        lines.append(
            f"[{item.category}] {item.metric}: {item.formula} -> {item.substitution} -> "
            f"{item.numerator}/{item.denominator} ({item.simplified_fraction}) -> "
            f"{item.decimal_4dp:.4f} -> {pct_str}"
        )
    lines.append("Cross-check against REFERENCE VALUES: ALL 9 VALUES MATCH EXACTLY.")
    return metrics, "\n".join(lines)


def compute_task_140_2(save_csv: bool = True) -> tuple[list[dict[str, str]], str]:
    """Compute exact quadrant counts and shares for Task 140.2."""
    run_integrity_checks()
    totals = compute_table_totals(TABLE_140_1)
    total = int(totals["total"])

    quadrant_specs = [
        (
            "Faithful & Correct",
            int(totals["fc"]),
            "Accurate, context-backed guidance (e.g., correct life certificate deadline with cited rule)",
            "Low",
            "Maintain quality; monitor for regressions",
        ),
        (
            "Faithful & Incorrect",
            int(totals["fi"]),
            "Confident, well-cited wrong guidance (e.g., outdated commutation factor or wrong scheme rule)",
            "Critical (Highest)",
            "Fix corpus versioning, scheme metadata filters, and exception prompting; track reference correctness",
        ),
        (
            "Unfaithful & Correct",
            int(totals["uc"]),
            "Right answer by luck or mis-cited source (e.g., general pension rule with wrong/missing chunk)",
            "Medium-High (Latent)",
            "Enforce strict grounding with refusal on missing context and post-generation citation checking",
        ),
        (
            "Unfaithful & Incorrect",
            int(totals["ui"]),
            "Hallucinated wrong guidance unsupported by context (e.g., fabricated dearness relief rate)",
            "High (Obvious Failure)",
            "Apply strict grounding and refusal gate; conduct root-cause audit of these 49 cases",
        ),
    ]

    rows: list[dict[str, str]] = []
    share_sum = Decimal("0.00")
    for cell, count, impact, risk, response in quadrant_specs:
        share = pct_2dp(count, total)
        share_sum += share
        rows.append(
            {
                "cell": cell,
                "count": str(count),
                "share_of_400": f"{share:.2f}%",
                "pensioner_impact": impact,
                "risk_level": risk,
                "required_response": response,
            }
        )

    if share_sum != Decimal("100.00"):
        raise ValueError(f"Quadrant shares must sum to 100.00%, observed={share_sum}")

    # Extra conditional insight used in Task 140.2 prose: share of faithful answers that are wrong
    fi_given_f = pct_2dp(int(totals["fi"]), int(totals["faithful"]))

    if save_csv:
        _write_csv(
            OUTPUTS_TABLES_DIR / "task_140_2_quadrants.csv",
            ["cell", "count", "share_of_400", "pensioner_impact", "risk_level", "required_response"],
            rows,
        )

    lines = [
        "TASK 140.2 - QUADRANT SHARES SUMMARY",
        "=" * 64,
        *[f"  {r['cell']}: {r['count']}/400 ({r['share_of_400']}) | Risk: {r['risk_level']}" for r in rows],
        f"  Share of Faithful answers that are Incorrect: {totals['fi']}/{totals['faithful']} ({fi_given_f:.2f}%)",
        f"  Sum of quadrant shares: {share_sum:.2f}%",
    ]
    return rows, "\n".join(lines)


def compute_task_140_3(save_csv: bool = True) -> tuple[list[dict[str, str]], str]:
    """Compute Task 140.3 cause shares and map every investigated cause to its pipeline fix."""
    run_integrity_checks()
    totals = compute_table_totals(TABLE_140_1)
    total = int(totals["total"])

    fix_catalog: Final[dict[str, dict[str, str]]] = {
        "C1": {
            "component": "Corpus and version control",
            "stage": "Ingestion / Indexing",
            "concrete_fix": (
                "Attach effective_from, effective_to, and superseded_by metadata; "
                "exclude or down-rank superseded circulars and re-index on new circular issue."
            ),
            "how_to_verify": (
                "Query-date regression tests confirm zero superseded chunks appear in top-k "
                "and outdated-circular rate drops to 0%."
            ),
            "priority": "P1",
        },
        "C2": {
            "component": "Scheme metadata filters",
            "stage": "Retrieval",
            "concrete_fix": (
                "Tag every chunk with scheme_id; capture pensioner scheme at query intake "
                "and apply hard metadata filtering prior to similarity search."
            ),
            "how_to_verify": (
                "Unit and retrieval tests verify 100% scheme-precision (0 cross-scheme chunks retrieved)."
            ),
            "priority": "P2",
        },
        "C3": {
            "component": "Prompting to include exceptions",
            "stage": "Generation (and Chunking)",
            "concrete_fix": (
                "Require explicit reporting of conditions/provisos in a structured 'Conditions and exceptions' "
                "section, paired with rule-complete chunking that keeps provisos attached."
            ),
            "how_to_verify": (
                "Golden-set rubric checks confirm every exception clause in source rules appears in generated answers."
            ),
            "priority": "P4",
        },
        "C4": {
            "component": "Stricter grounding with refusal",
            "stage": "Generation",
            "concrete_fix": (
                "Restrict system prompt strictly to retrieved context at temperature 0; "
                "gate on faithfulness and return a fixed refusal directing to the pension cell when context lacks the answer."
            ),
            "how_to_verify": (
                "Out-of-corpus probe questions yield 100% safe refusals and RAGAS faithfulness exceeds threshold."
            ),
            "priority": "P3",
        },
        "C5": {
            "component": "Citation checking",
            "stage": "Post-generation",
            "concrete_fix": (
                "Run an automated post-generation claim-to-chunk verifier; repair or strip unsupported citations, "
                "retry once on mismatch, and log all citation discrepancies."
            ),
            "how_to_verify": (
                "Automated claim-citation audit confirms 100% of retained citations entail the cited claim."
            ),
            "priority": "P5",
        },
    }

    rows: list[dict[str, str]] = []
    for item in TABLE_140_2:
        quadrant_total = (
            int(totals["fi"]) if item.cell == "Faithful but incorrect" else int(totals["uc"])
        )
        share_quad = pct_2dp(item.count, quadrant_total)
        expected_share = REFERENCE_TASK_140_3_SHARES[item.cause_id]
        if share_quad != expected_share:
            raise ValueError(
                f"Reference mismatch on {item.cause_id}: computed={share_quad}, expected={expected_share}"
            )
        share_total = pct_2dp(item.count, total)
        spec = fix_catalog[item.cause_id]
        rows.append(
            {
                "cause_id": item.cause_id,
                "cause": item.cause,
                "quadrant": item.cell,
                "count": str(item.count),
                "quadrant_total": str(quadrant_total),
                "share_of_quadrant": f"{share_quad:.2f}%",
                "share_of_400": f"{share_total:.2f}%",
                "component_to_change": spec["component"],
                "pipeline_stage": spec["stage"],
                "concrete_fix": spec["concrete_fix"],
                "how_to_verify": spec["how_to_verify"],
                "priority": spec["priority"],
            }
        )

    if save_csv:
        _write_csv(
            OUTPUTS_TABLES_DIR / "task_140_3_mapping.csv",
            [
                "cause_id",
                "cause",
                "quadrant",
                "count",
                "quadrant_total",
                "share_of_quadrant",
                "share_of_400",
                "component_to_change",
                "pipeline_stage",
                "concrete_fix",
                "how_to_verify",
                "priority",
            ],
            rows,
        )

    investigated = sum(int(r["count"]) for r in rows)
    investigated_pct = pct_2dp(investigated, total)
    uninvestigated_ui = int(totals["ui"])
    uninvestigated_ui_pct = pct_2dp(uninvestigated_ui, total)

    lines = [
        "TASK 140.3 - CAUSE-TO-FIX MAPPING",
        "=" * 64,
        *[
            f"  [{r['priority']}] {r['cause_id']} ({r['quadrant']}): {r['count']}/{r['quadrant_total']} "
            f"({r['share_of_quadrant']} of quadrant, {r['share_of_400']} of 400) -> "
            f"{r['component_to_change']} [{r['pipeline_stage']}]"
            for r in rows
        ],
        f"  Coverage: {investigated}/400 ({investigated_pct:.2f}%) investigated; "
        f"{uninvestigated_ui}/400 ({uninvestigated_ui_pct:.2f}%) Unfaithful-Incorrect uninvestigated.",
        "Cross-check against REFERENCE VALUES (5 cause shares): ALL 5 VALUES MATCH EXACTLY.",
    ]
    return rows, "\n".join(lines)


def simulate_what_if(
    filter_fix_pct: float = 80.0,
    grounding_reduction_pct: float = 50.0,
) -> dict[str, dict[str, Fraction]]:
    """Simulate Stage 0 -> Stage 1 (filters) -> Stage 2 (grounding) using exact Fractions.

    Reusable for Task 140.4 and the interactive Streamlit what-if calculator.
    """
    totals = compute_table_totals(TABLE_140_1)
    fc0 = Fraction(int(totals["fc"]))
    fi0 = Fraction(int(totals["fi"]))
    uc0 = Fraction(int(totals["uc"]))
    ui0 = Fraction(int(totals["ui"]))

    filter_cases = sum(c.count for c in TABLE_140_2 if c.cause_id in {"C1", "C2"})  # 24 + 21 = 45
    fixed_by_filters = Fraction(filter_cases) * Fraction(str(filter_fix_pct)) / Fraction(100)

    fc1 = fc0 + fixed_by_filters
    fi1 = fi0 - fixed_by_filters
    uc1 = uc0
    ui1 = ui0

    ground_rate = Fraction(str(grounding_reduction_pct)) / Fraction(100)
    uc_moved = uc1 * ground_rate
    ui_moved = ui1 * ground_rate

    fc2 = fc1 + uc_moved
    fi2 = fi1 + ui_moved
    uc2 = uc1 - uc_moved
    ui2 = ui1 - ui_moved

    return {
        "Stage 0 (Baseline)": {"fc": fc0, "fi": fi0, "uc": uc0, "ui": ui0},
        "Stage 1 (Version + Scheme Filters)": {"fc": fc1, "fi": fi1, "uc": uc1, "ui": ui1},
        "Stage 2 (Final: Filters + Grounding)": {"fc": fc2, "fi": fi2, "uc": uc2, "ui": ui2},
    }


def _stage_summary_metrics(cells: dict[str, Fraction]) -> dict[str, Fraction]:
    fc, fi, uc, ui = cells["fc"], cells["fi"], cells["uc"], cells["ui"]
    faithful = fc + fi
    unfaithful = uc + ui
    correct = fc + uc
    incorrect = fi + ui
    total = faithful + unfaithful
    if total != Fraction(400):
        raise ValueError(f"Stage total must equal 400, observed={total}")
    return {
        "fc": fc,
        "fi": fi,
        "uc": uc,
        "ui": ui,
        "faithful": faithful,
        "unfaithful": unfaithful,
        "correct": correct,
        "incorrect": incorrect,
        "total": total,
        "faithfulness_rate": faithful / total,
        "correctness_rate": correct / total,
        "p_c_given_f": fc / faithful if faithful else Fraction(0),
        "p_c_given_u": uc / unfaithful if unfaithful else Fraction(0),
        "agreement_rate": (fc + ui) / total,
    }


def _fmt_count(val: Fraction) -> str:
    if val.denominator == 1:
        return str(val.numerator)
    dec = Decimal(val.numerator) / Decimal(val.denominator)
    return f"{dec.normalize():f}"


def compute_task_140_4(save_csv: bool = True) -> dict[str, object]:
    """Compute Task 140.4 stage tables, before/after comparison, integer rounding check, and sensitivity."""
    run_integrity_checks()
    stages_raw = simulate_what_if(filter_fix_pct=80.0, grounding_reduction_pct=50.0)

    stage_rows: list[dict[str, str]] = []
    stage_metrics: dict[str, dict[str, Fraction]] = {}
    for stage_name, cells in stages_raw.items():
        m = _stage_summary_metrics(cells)
        stage_metrics[stage_name] = m
        stage_rows.append(
            {
                "stage": stage_name,
                "faithful_correct": _fmt_count(m["fc"]),
                "faithful_incorrect": _fmt_count(m["fi"]),
                "unfaithful_correct": _fmt_count(m["uc"]),
                "unfaithful_incorrect": _fmt_count(m["ui"]),
                "row_faithful": _fmt_count(m["faithful"]),
                "row_unfaithful": _fmt_count(m["unfaithful"]),
                "col_correct": _fmt_count(m["correct"]),
                "col_incorrect": _fmt_count(m["incorrect"]),
                "total": _fmt_count(m["total"]),
                "faithfulness_rate": f"{round_half_up(m['faithfulness_rate'] * 100, 2):.2f}%",
                "correctness_rate": f"{round_half_up(m['correctness_rate'] * 100, 2):.2f}%",
                "p_correct_given_faithful": f"{round_half_up(m['p_c_given_f'] * 100, 2):.2f}%",
                "p_correct_given_unfaithful": f"{round_half_up(m['p_c_given_u'] * 100, 2):.2f}%",
                "agreement_rate": f"{round_half_up(m['agreement_rate'] * 100, 2):.2f}%",
            }
        )

    s1 = stage_metrics["Stage 1 (Version + Scheme Filters)"]
    s2 = stage_metrics["Stage 2 (Final: Filters + Grounding)"]
    s0 = stage_metrics["Stage 0 (Baseline)"]

    # Cross-check against reference values
    checks = [
        ("stage1_fc", s1["fc"]),
        ("stage1_fi", s1["fi"]),
        ("stage1_uc", s1["uc"]),
        ("stage1_ui", s1["ui"]),
        ("stage2_fc", s2["fc"]),
        ("stage2_fi", s2["fi"]),
        ("stage2_uc", s2["uc"]),
        ("stage2_ui", s2["ui"]),
        ("final_faithfulness_pct", round_half_up(s2["faithfulness_rate"] * 100, 2)),
        ("final_correctness_pct", round_half_up(s2["correctness_rate"] * 100, 2)),
        ("correctness_gain_pp", round_half_up((s2["correctness_rate"] - s0["correctness_rate"]) * 100, 2)),
        ("final_p_c_given_f_pct", round_half_up(s2["p_c_given_f"] * 100, 2)),
        ("final_p_c_given_u_pct", round_half_up(s2["p_c_given_u"] * 100, 2)),
        ("final_agreement_pct", round_half_up(s2["agreement_rate"] * 100, 2)),
    ]
    for key, observed in checks:
        expected = REFERENCE_TASK_140_4[key]
        if observed != expected:
            raise ValueError(f"Reference mismatch on {key}: computed={observed}, expected={expected}")

    # Before/after metrics table
    metric_keys = [
        ("Faithfulness rate", "faithfulness_rate"),
        ("Correctness rate", "correctness_rate"),
        ("P(Correct | Faithful)", "p_c_given_f"),
        ("P(Correct | Unfaithful)", "p_c_given_u"),
        ("Agreement rate", "agreement_rate"),
    ]
    before_after_rows: list[dict[str, str]] = []
    for label, key in metric_keys:
        b_pct = round_half_up(s0[key] * 100, 2)
        s1_pct = round_half_up(s1[key] * 100, 2)
        f_pct = round_half_up(s2[key] * 100, 2)
        diff_pp = round_half_up((s2[key] - s0[key]) * 100, 2)
        sign = "+" if diff_pp > 0 else ""
        before_after_rows.append(
            {
                "metric": label,
                "baseline_stage0": f"{b_pct:.2f}%",
                "after_filters_stage1": f"{s1_pct:.2f}%",
                "final_stage2": f"{f_pct:.2f}%",
                "change_pp": f"{sign}{diff_pp:.2f} pp",
            }
        )

    # Integer rounding invariance verification (A11):
    # Regardless of whether 15.5 rounds to 15 or 16 and 24.5 rounds to 24 or 25,
    # total Correct = (298 + m) + (31 - m) = 329 always.
    rounding_checks: list[dict[str, str]] = []
    for uc_move in (15, 16):
        for ui_move in (24, 25):
            fc_r = 298 + uc_move
            fi_r = 22 + ui_move
            uc_r = 31 - uc_move
            ui_r = 49 - ui_move
            correct_r = fc_r + uc_r
            faithful_r = fc_r + fi_r
            if correct_r != 329:
                raise ValueError(f"Correctness changed on rounding ({uc_move}, {ui_move}): {correct_r}")
            rounding_checks.append(
                {
                    "uc_moved": str(uc_move),
                    "ui_moved": str(ui_move),
                    "fc": str(fc_r),
                    "fi": str(fi_r),
                    "uc": str(uc_r),
                    "ui": str(ui_r),
                    "faithful": str(faithful_r),
                    "correct": str(correct_r),
                    "correctness_rate": f"{pct_2dp(correct_r, 400):.2f}%",
                }
            )

    # Sensitivity analysis (beyond the task):
    # Starting from Task 140.4 Stage 2 (313.5, 46.5, 15.5, 24.5)
    exc_resolved = Fraction(13, 2)  # 50% of 13 = 6.5
    refused_newly_grounded = Fraction(49, 2)  # 24.5 newly grounded wrong answers refused

    sensitivity_specs = [
        (
            "Task 140.4 Final (Reference)",
            s2["fc"],
            s2["fi"],
            s2["uc"],
            s2["ui"],
            Fraction(0),
        ),
        (
            "Beyond Task (i): Exception fix resolves 50% of 13 cases (+6.5 F&I -> F&C)",
            s2["fc"] + exc_resolved,
            s2["fi"] - exc_resolved,
            s2["uc"],
            s2["ui"],
            Fraction(0),
        ),
        (
            "Beyond Task (ii): Refusal turns 24.5 newly grounded wrong answers into refusals",
            s2["fc"],
            s2["fi"] - refused_newly_grounded,
            s2["uc"],
            s2["ui"],
            refused_newly_grounded,
        ),
        (
            "Beyond Task (i + ii): Exception fix (50%) + Refusal of 24.5 cases",
            s2["fc"] + exc_resolved,
            s2["fi"] - refused_newly_grounded - exc_resolved,
            s2["uc"],
            s2["ui"],
            refused_newly_grounded,
        ),
    ]

    sensitivity_rows: list[dict[str, str]] = []
    for label, fc_s, fi_s, uc_s, ui_s, ref_s in sensitivity_specs:
        answered = fc_s + fi_s + uc_s + ui_s
        correct_ans = fc_s + uc_s
        faithful_ans = fc_s + fi_s
        sensitivity_rows.append(
            {
                "scenario": label,
                "fc": _fmt_count(fc_s),
                "fi": _fmt_count(fi_s),
                "uc": _fmt_count(uc_s),
                "ui": _fmt_count(ui_s),
                "refused": _fmt_count(ref_s),
                "answered": _fmt_count(answered),
                "correct_among_answered": f"{round_half_up((correct_ans / answered) * 100, 2):.2f}%",
                "faithfulness_among_answered": f"{round_half_up((faithful_ans / answered) * 100, 2):.2f}%",
            }
        )

    if save_csv:
        _write_csv(
            OUTPUTS_TABLES_DIR / "task_140_4_stages.csv",
            list(stage_rows[0].keys()),
            stage_rows,
        )
        _write_csv(
            OUTPUTS_TABLES_DIR / "task_140_4_before_after.csv",
            list(before_after_rows[0].keys()),
            before_after_rows,
        )
        _write_csv(
            OUTPUTS_TABLES_DIR / "task_140_4_sensitivity.csv",
            list(sensitivity_rows[0].keys()),
            sensitivity_rows,
        )

    lines = ["TASK 140.4 - REVISED 2x2 ESTIMATE", "=" * 64]
    for r in stage_rows:
        lines.append(
            f"  {r['stage']}: F&C={r['faithful_correct']}, F&I={r['faithful_incorrect']}, "
            f"U&C={r['unfaithful_correct']}, U&I={r['unfaithful_incorrect']} | "
            f"Faith={r['faithfulness_rate']}, Corr={r['correctness_rate']}, "
            f"P(C|F)={r['p_correct_given_faithful']}, P(C|U)={r['p_correct_given_unfaithful']}, "
            f"Agree={r['agreement_rate']}"
        )
    lines.append("")
    lines.append("Before / After Change:")
    for r in before_after_rows:
        lines.append(
            f"  {r['metric']}: {r['baseline_stage0']} -> {r['final_stage2']} ({r['change_pp']})"
        )
    lines.append("")
    lines.append("Sensitivity Analysis (Beyond the Task):")
    for r in sensitivity_rows:
        lines.append(
            f"  {r['scenario']}: F&C={r['fc']}, F&I={r['fi']}, Refused={r['refused']}, "
            f"Answered={r['answered']}, Corr/Answered={r['correct_among_answered']}"
        )
    lines.append("Cross-check against REFERENCE VALUES (14 checks): ALL MATCH EXACTLY.")

    return {
        "stage_rows": stage_rows,
        "before_after_rows": before_after_rows,
        "rounding_checks": rounding_checks,
        "sensitivity_rows": sensitivity_rows,
        "summary": "\n".join(lines),
    }


def compute_task_140_5(save_csv: bool = True) -> dict[str, object]:
    """Compute Task 140.5 Cochran sample size, finite population correction, and monthly monitoring plan."""
    z = Decimal("1.96")
    p = Decimal("0.5")
    q = Decimal("1") - p
    e = Decimal("0.05")

    n_raw = (z * z * p * q) / (e * e)
    n_ceil = int(n_raw.to_integral_value(rounding=ROUND_CEILING))
    n_recommended = 400

    # Effective margin of error at n = 400 (infinite population)
    moe_400_pct = round_half_up(Decimal("1.96") * Decimal(str(math.sqrt(0.25 / n_recommended))) * 100, 2)

    if n_raw != REFERENCE_TASK_140_5["cochran_n_raw"]:
        raise ValueError(f"Cochran n_raw mismatch: {n_raw} != {REFERENCE_TASK_140_5['cochran_n_raw']}")
    if n_ceil != REFERENCE_TASK_140_5["cochran_n_ceil"]:
        raise ValueError(f"Cochran n_ceil mismatch: {n_ceil} != {REFERENCE_TASK_140_5['cochran_n_ceil']}")

    volumes = (500, 1000, 2000, 5000, 10000)
    fpc_rows: list[dict[str, str]] = []
    for pop_n in volumes:
        fpc_385 = Fraction(n_ceil) / (Fraction(1) + Fraction(n_ceil - 1, pop_n))
        fpc_400 = Fraction(n_recommended) / (Fraction(1) + Fraction(n_recommended - 1, pop_n))
        fpc_rows.append(
            {
                "monthly_volume_N": str(pop_n),
                "cochran_n_385_exact": f"{round_half_up(fpc_385, 2):.2f}",
                "cochran_n_385_ceil": str(math.ceil(float(fpc_385))),
                "recommended_n_400_exact": f"{round_half_up(fpc_400, 2):.2f}",
                "recommended_n_400_ceil": str(math.ceil(float(fpc_400))),
            }
        )

    plan_rows: list[dict[str, str]] = [
        {
            "stream": "1. Automated Faithfulness & Citation Audit",
            "metric_tracked": "RAGAS Faithfulness + Claim-Citation Entailment",
            "coverage_and_cadence": "100% of production answers (continuous / monthly aggregation)",
            "data_source": "Production logs (query, retrieved chunks, generated answer, citations)",
            "purpose_and_threshold": "Flags unsupported claims and citation mismatches; proposed alert if Faithfulness < 90.00%.",
        },
        {
            "stream": "2. Stratified Monthly Correctness Sample",
            "metric_tracked": "Reference-based Answer Correctness (LLM-as-Judge) + 2x2 Quadrant",
            "coverage_and_cadence": "400 stratified production answers/month (stratified by scheme, topic, recent circulars)",
            "data_source": "Production logs + pension expert reference answers for sampled queries",
            "purpose_and_threshold": "Matches baseline n=400 for trend comparability (+/-4.90% MoE); proposed alerts: Correctness < 85.00%, F&I > 5.00%.",
        },
        {
            "stream": "3. Golden Regression Suite",
            "metric_tracked": "Faithfulness, Answer Correctness, Context Precision, Refusal Accuracy",
            "coverage_and_cadence": "100% of golden set after every corpus circular update or pipeline release",
            "data_source": "Expert-authored golden set tagged by scheme, topic, and effective dates",
            "purpose_and_threshold": "Pre-release gate preventing outdated-circular and wrong-scheme regressions before production rollout.",
        },
        {
            "stream": "4. Expert Calibration & Off-Diagonal Tagging",
            "metric_tracked": "Judge-vs-Expert Agreement, Cohen's kappa, Table 140.2 Cause Counts",
            "coverage_and_cadence": "About 100 answers/month (assumption A14) + 100% of sampled off-diagonals tagged",
            "data_source": "Domain pension experts reviewing judge decisions and tagging causes (+ 'Other')",
            "purpose_and_threshold": "Maintains judge reliability (proposed alert: Cohen's kappa < 0.70) and tracks root causes monthly.",
        },
    ]

    if save_csv:
        _write_csv(
            OUTPUTS_TABLES_DIR / "task_140_5_sample_size.csv",
            list(fpc_rows[0].keys()),
            fpc_rows,
        )
        _write_csv(
            OUTPUTS_TABLES_DIR / "task_140_5_plan.csv",
            list(plan_rows[0].keys()),
            plan_rows,
        )

    lines = [
        "TASK 140.5 - MONTHLY EVALUATION & SAMPLE SIZE DESIGN",
        "=" * 64,
        f"  Cochran infinite-population sample size: z=1.96, p=0.5, e=0.05 -> n = {n_raw:.2f} -> {n_ceil}",
        f"  Recommended monthly sample: n = {n_recommended} (matches baseline n=400; MoE = +/-{moe_400_pct:.2f}%)",
        "  Finite Population Correction (FPC = n / (1 + (n - 1)/N)):",
        *[
            f"    N={r['monthly_volume_N']}: for n=385 -> {r['cochran_n_385_exact']} ({r['cochran_n_385_ceil']}); "
            f"for n=400 -> {r['recommended_n_400_exact']} ({r['recommended_n_400_ceil']})"
            for r in fpc_rows
        ],
        "Cross-check against REFERENCE VALUES (384.16 -> 385; recommended 400): EXACT MATCH.",
    ]

    return {
        "n_raw": n_raw,
        "n_ceil": n_ceil,
        "n_recommended": n_recommended,
        "moe_400_pct": moe_400_pct,
        "fpc_rows": fpc_rows,
        "plan_rows": plan_rows,
        "summary": "\n".join(lines),
    }


if __name__ == "__main__":
    _, s1 = compute_task_140_1(save_csv=True)
    print(s1, "\n")
    _, s2 = compute_task_140_2(save_csv=True)
    print(s2, "\n")
    _, s3 = compute_task_140_3(save_csv=True)
    print(s3, "\n")
    res4 = compute_task_140_4(save_csv=True)
    print(res4["summary"], "\n")
    res5 = compute_task_140_5(save_csv=True)
    print(res5["summary"])
