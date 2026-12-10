"""Single source of truth for Case Study 120 (Tables 140.1 and 140.2) and integrity checks.

Case Study 120: Mahanadi Coalfields Pension Trust
Title: Faithful but Wrong, Correct but Unfaithful: A Two-by-Two Analysis of RAG Answers (CO5)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final


PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
OUTPUTS_TABLES_DIR: Final[Path] = PROJECT_ROOT / "outputs" / "tables"
OUTPUTS_FIGURES_DIR: Final[Path] = PROJECT_ROOT / "outputs" / "figures"

# Table 140.1: Faithfulness versus correctness for 400 answers
TABLE_140_1: Final[dict[str, dict[str, int]]] = {
    "Faithful": {"Correct": 262, "Incorrect": 58},
    "Unfaithful": {"Correct": 31, "Incorrect": 49},
}


@dataclass(frozen=True)
class OffDiagonalCause:
    """Single row from Table 140.2 describing an off-diagonal failure cause."""

    cause_id: str
    cell: str
    faithfulness: str
    correctness: str
    cause: str
    count: int


# Table 140.2: Investigation of the off-diagonal cells
TABLE_140_2: Final[tuple[OffDiagonalCause, ...]] = (
    OffDiagonalCause(
        cause_id="C1",
        cell="Faithful but incorrect",
        faithfulness="Faithful",
        correctness="Incorrect",
        cause="Retrieved an outdated circular",
        count=24,
    ),
    OffDiagonalCause(
        cause_id="C2",
        cell="Faithful but incorrect",
        faithfulness="Faithful",
        correctness="Incorrect",
        cause="Retrieved a rule from a different pension scheme",
        count=21,
    ),
    OffDiagonalCause(
        cause_id="C3",
        cell="Faithful but incorrect",
        faithfulness="Faithful",
        correctness="Incorrect",
        cause="Correct context, but an exception was left out",
        count=13,
    ),
    OffDiagonalCause(
        cause_id="C4",
        cell="Correct but unfaithful",
        faithfulness="Unfaithful",
        correctness="Correct",
        cause="Model used its general knowledge, which happened to be right",
        count=19,
    ),
    OffDiagonalCause(
        cause_id="C5",
        cell="Correct but unfaithful",
        faithfulness="Unfaithful",
        correctness="Correct",
        cause="Answer right, but the citation pointed to the wrong chunk",
        count=12,
    ),
)

DATA_LIMITATIONS: Final[tuple[str, ...]] = (
    "The 49 Unfaithful-and-Incorrect answers have no cause breakdown in Table 140.2.",
    "The 262 Faithful-and-Correct answers were not investigated for latent issues (such as redundant context or borderline phrasing).",
    "Case Study 120 header vs. Task 140.1-140.5 numbering discrepancy is preserved verbatim as instructed.",
)


def compute_table_totals(matrix: dict[str, dict[str, int]] | dict[str, dict[str, float]]) -> dict[str, float | int]:
    """Return row totals, column totals, and grand total for a 2x2 matrix."""
    fc = matrix["Faithful"]["Correct"]
    fi = matrix["Faithful"]["Incorrect"]
    uc = matrix["Unfaithful"]["Correct"]
    ui = matrix["Unfaithful"]["Incorrect"]
    return {
        "fc": fc,
        "fi": fi,
        "uc": uc,
        "ui": ui,
        "faithful": fc + fi,
        "unfaithful": uc + ui,
        "correct": fc + uc,
        "incorrect": fi + ui,
        "total": fc + fi + uc + ui,
    }


def run_integrity_checks(output_path: Path | None = None) -> dict[str, object]:
    """Validate Table 140.1 and Table 140.2 consistency and optionally save report."""
    totals = compute_table_totals(TABLE_140_1)

    fi_causes_sum = sum(c.count for c in TABLE_140_2 if c.cell == "Faithful but incorrect")
    uc_causes_sum = sum(c.count for c in TABLE_140_2 if c.cell == "Correct but unfaithful")
    investigated_total = fi_causes_sum + uc_causes_sum

    checks = [
        ("Grand total == 400", totals["total"] == 400, f"observed={totals['total']}"),
        ("Row total Faithful == 320", totals["faithful"] == 320, f"observed={totals['faithful']}"),
        ("Row total Unfaithful == 80", totals["unfaithful"] == 80, f"observed={totals['unfaithful']}"),
        ("Column total Correct == 293", totals["correct"] == 293, f"observed={totals['correct']}"),
        ("Column total Incorrect == 107", totals["incorrect"] == 107, f"observed={totals['incorrect']}"),
        (
            "Faithful-but-incorrect causes sum == 58",
            fi_causes_sum == TABLE_140_1["Faithful"]["Incorrect"],
            f"causes_sum={fi_causes_sum}, cell={TABLE_140_1['Faithful']['Incorrect']}",
        ),
        (
            "Correct-but-unfaithful causes sum == 31",
            uc_causes_sum == TABLE_140_1["Unfaithful"]["Correct"],
            f"causes_sum={uc_causes_sum}, cell={TABLE_140_1['Unfaithful']['Correct']}",
        ),
        (
            "Investigated off-diagonal total == 89",
            investigated_total == 89,
            f"observed={investigated_total}",
        ),
    ]

    for label, passed, detail in checks:
        if not passed:
            raise ValueError(f"Integrity check failed [{label}]: {detail}")

    lines = [
        "CASE STUDY 120 - DATA INTEGRITY CHECKS",
        "=" * 48,
        "Table 140.1 Verification:",
        f"  Faithful & Correct   : {totals['fc']}",
        f"  Faithful & Incorrect : {totals['fi']}",
        f"  Unfaithful & Correct : {totals['uc']}",
        f"  Unfaithful & Incorrect: {totals['ui']}",
        f"  Row Total Faithful   : {totals['faithful']}",
        f"  Row Total Unfaithful : {totals['unfaithful']}",
        f"  Col Total Correct    : {totals['correct']}",
        f"  Col Total Incorrect  : {totals['incorrect']}",
        f"  Grand Total          : {totals['total']}",
        "",
        "Table 140.2 Verification:",
        f"  Faithful-but-incorrect cause sum : {fi_causes_sum} (matches cell {totals['fi']})",
        f"  Correct-but-unfaithful cause sum : {uc_causes_sum} (matches cell {totals['uc']})",
        f"  Total investigated off-diagonals: {investigated_total}",
        "",
        "All Assertions:",
    ]
    for label, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        lines.append(f"  [{status}] {label} ({detail})")

    lines.extend(["", "Data Limitations Recorded:"])
    for idx, limitation in enumerate(DATA_LIMITATIONS, start=1):
        lines.append(f"  {idx}. {limitation}")

    report_text = "\n".join(lines) + "\n"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report_text, encoding="utf-8")

    return {
        "totals": totals,
        "fi_causes_sum": fi_causes_sum,
        "uc_causes_sum": uc_causes_sum,
        "investigated_total": investigated_total,
        "report_text": report_text,
    }


if __name__ == "__main__":
    result = run_integrity_checks(OUTPUTS_TABLES_DIR / "integrity_checks.txt")
    print(result["report_text"])
