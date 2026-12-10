"""Streamlit Demo Application for Case Study 120: Mahanadi Coalfields Pension Trust.

Three pages:
1. Ask the Helpdesk (Synthetic Part B demo: cached golden set + optional live query)
2. Case Study Analysis (Part A, n = 400, plus Task 140.4 live What-If calculator)
3. Evaluation Results (Part B, n = 30 synthetic demo: baseline vs improved, ablation, calibration)

Strictly separates Part A case-study figures (n = 400) from Part B synthetic demo
results (n = 30). Never stores API keys in source code (reads .env or st.secrets).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from part_a_analysis.analysis import (  # noqa: E402
    _fmt_count,
    _stage_summary_metrics,
    round_half_up,
    simulate_what_if,
)
from part_a_analysis.data import OUTPUTS_TABLES_DIR, TABLE_140_1, TABLE_140_2  # noqa: E402

PART_B_RESULTS_DIR = ROOT_DIR / "part_b_demo" / "results"
GOLDEN_SET_PATH = ROOT_DIR / "part_b_demo" / "questions" / "golden_set.csv"


def _bridge_streamlit_secrets_to_env() -> None:
    """Populate os.environ from st.secrets if running on Streamlit Cloud without .env."""
    try:
        if "GEMINI_API_KEY" in st.secrets and not os.getenv("GEMINI_API_KEY"):
            os.environ["GEMINI_API_KEY"] = str(st.secrets["GEMINI_API_KEY"])
        if "GEMINI_MODEL" in st.secrets and not os.getenv("GEMINI_MODEL"):
            os.environ["GEMINI_MODEL"] = str(st.secrets["GEMINI_MODEL"])
    except Exception:
        pass


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource
def get_pipelines():
    from part_b_demo.pipeline.baseline import BaselineRAGPipeline
    from part_b_demo.pipeline.improved import ImprovedRAGPipeline

    return BaselineRAGPipeline(), ImprovedRAGPipeline()


def _verdict_badge(quadrant: str) -> None:
    if quadrant == "Faithful & Correct":
        st.success(f"Verdict: {quadrant}")
    elif quadrant == "Faithful & Incorrect":
        st.error(f"Verdict: {quadrant} (High-risk misleading answer)")
    elif quadrant == "Unfaithful & Correct":
        st.warning(f"Verdict: {quadrant} (Right by luck / ungrounded)")
    else:
        st.error(f"Verdict: {quadrant}")


def _render_chunks(chunks: list[dict[str, Any]]) -> None:
    with st.expander(f"Retrieved Context Chunks ({len(chunks)})", expanded=False):
        for idx, ch in enumerate(chunks, start=1):
            st.markdown(
                f"**{idx}. `{ch.get('chunk_id')}` | `{ch.get('doc_id')}` "
                f"({ch.get('circular_no')}) | Scheme: `{ch.get('scheme')}` | "
                f"Similarity: `{ch.get('score', 0):.4f}`**"
            )
            st.caption(ch.get("text", ""))


def render_helpdesk_page() -> None:
    st.header("1. Ask the Helpdesk (Part B Demo)")
    st.info(
        "Synthetic data notice: All circulars, schemes (CRSS and CDFSS), and rules in this "
        "helpdesk demo are synthetic, created for academic demonstration only."
    )

    golden_df = load_csv(GOLDEN_SET_PATH)
    baseline_ans = {r["q_id"]: r for r in load_json(PART_B_RESULTS_DIR / "baseline_answers.json")}
    improved_ans = {r["q_id"]: r for r in load_json(PART_B_RESULTS_DIR / "improved_answers.json")}
    baseline_scores = load_csv(PART_B_RESULTS_DIR / "baseline_scores.csv").set_index("q_id")
    improved_scores = load_csv(PART_B_RESULTS_DIR / "improved_scores.csv").set_index("q_id")

    query_mode = st.radio(
        "Query Mode",
        [
            "Cached Golden Question (Instant, Zero API Quota)",
            "Live Custom Question (Uses .env / Streamlit Secrets)",
        ],
        horizontal=True,
    )

    pipeline_view = st.radio(
        "Pipeline View",
        ["Side-by-Side (Baseline vs Improved)", "Baseline (Naive)", "Improved (5 Fixes + Self-Check)"],
        horizontal=True,
    )

    if query_mode.startswith("Cached"):
        options = [
            f"{row.q_id} [{row.scheme}] ({row.target_cause}): {row.question}"
            for row in golden_df.itertuples()
        ]
        selected_label = st.selectbox("Select a Golden Question (n = 30)", options)
        q_id = selected_label.split(" ")[0]
        q_row = golden_df[golden_df["q_id"] == q_id].iloc[0]

        st.markdown(f"**Scheme:** `{q_row['scheme']}` | **Target Failure Mode:** `{q_row['target_cause']}` | **Expected Source:** `{q_row['expected_source_doc']}`")
        with st.expander("Expert Reference Answer", expanded=False):
            st.write(q_row["reference_answer"])

        b_item = baseline_ans[q_id]
        i_item = improved_ans[q_id]
        b_sc = baseline_scores.loc[q_id]
        i_sc = improved_scores.loc[q_id]

        def show_cached_card(title: str, item: dict[str, Any], sc: pd.Series) -> None:
            st.subheader(title)
            _verdict_badge(str(sc["quadrant"]))
            col1, col2, col3 = st.columns(3)
            col1.metric("Faithfulness Score", f"{float(sc['faithfulness_score']):.2f}")
            col2.metric("Claims Supported", f"{int(sc['supported_claims'])} / {int(sc['claims_count'])}")
            col3.metric("Citation Valid", "Yes" if bool(sc["citation_ok"]) else "No")
            st.markdown("**Answer:**")
            st.write(item["answer"])
            st.markdown(f"**Cited Sources:** `{', '.join(item['citations']) if item['citations'] else 'None (Refusal)'}`")
            if str(sc["predicted_cause"]) != "none":
                st.caption(f"Evaluated Cause: `{sc['predicted_cause']}` — {sc['correctness_reason']}")
            else:
                st.caption(f"Correctness Judge: {sc['correctness_reason']}")
            if "self_check_status" in item:
                st.caption(
                    f"Agentic Self-Check: `{item['self_check_status']}` "
                    f"(attempts={item.get('attempts', 1)})"
                )
            _render_chunks(item["retrieved_chunks"])

        if pipeline_view.startswith("Side-by-Side"):
            left, right = st.columns(2)
            with left:
                show_cached_card("Baseline (Naive RAG)", b_item, b_sc)
            with right:
                show_cached_card("Improved (5 Fixes + Self-Check)", i_item, i_sc)
        elif pipeline_view.startswith("Baseline"):
            show_cached_card("Baseline (Naive RAG)", b_item, b_sc)
        else:
            show_cached_card("Improved (5 Fixes + Self-Check)", i_item, i_sc)
    else:
        _bridge_streamlit_secrets_to_env()
        scheme = st.selectbox("Pensioner Scheme", ["CRSS", "CDFSS"])
        question = st.text_area(
            "Enter your pension question",
            placeholder="Example: What is the current commutation limit under CRSS and are there any exceptions?",
        )
        if st.button("Run Live Helpdesk Query", type="primary") and question.strip():
            with st.spinner("Running RAG pipeline..."):
                baseline_pipe, improved_pipe = get_pipelines()
                b_out = baseline_pipe.answer_question(question.strip(), scheme=scheme) if pipeline_view != "Improved (5 Fixes + Self-Check)" else None
                i_out = improved_pipe.answer_question(question.strip(), scheme=scheme) if pipeline_view != "Baseline (Naive)" else None

            def show_live_card(title: str, out: dict[str, Any], is_improved: bool) -> None:
                st.subheader(title)
                if is_improved:
                    status = out.get("self_check_status", "unknown")
                    if status in ("passed_first_try", "retried_and_passed"):
                        st.success(f"Self-Check Badge: Verified ({status}, attempts={out.get('attempts')})")
                    elif status in ("refusal_verified", "refusal_similarity_gate", "refused_after_retry"):
                        st.info(f"Self-Check Badge: Safe Refusal ({status})")
                    else:
                        st.warning(f"Self-Check Badge: {status}")
                else:
                    st.warning("Baseline Mode: No version control, scheme filter, or self-check")
                st.write(out["answer"])
                st.markdown(f"**Cited Sources:** `{', '.join(out['citations']) if out['citations'] else 'None'}`")
                _render_chunks(out["retrieved_chunks"])

            if pipeline_view.startswith("Side-by-Side") and b_out and i_out:
                left, right = st.columns(2)
                with left:
                    show_live_card("Baseline (Naive RAG)", b_out, False)
                with right:
                    show_live_card("Improved (5 Fixes + Self-Check)", i_out, True)
            elif b_out:
                show_live_card("Baseline (Naive RAG)", b_out, False)
            elif i_out:
                show_live_card("Improved (5 Fixes + Self-Check)", i_out, True)


def render_part_a_page() -> None:
    st.header("2. Case Study 120 Analysis (Part A, n = 400)")
    st.info(
        "Dataset notice: All figures on this page come strictly from Case Study 120 "
        "(Tables 140.1 and 140.2, n = 400) and are never mixed with Part B demo results."
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Table 140.1 – Baseline 2 x 2 Matrix")
        fc = TABLE_140_1["Faithful"]["Correct"]
        fi = TABLE_140_1["Faithful"]["Incorrect"]
        uc = TABLE_140_1["Unfaithful"]["Correct"]
        ui = TABLE_140_1["Unfaithful"]["Incorrect"]
        matrix_df = pd.DataFrame(
            {
                "Correct": [fc, uc, fc + uc],
                "Incorrect": [fi, ui, fi + ui],
                "Row Total": [fc + fi, uc + ui, fc + fi + uc + ui],
            },
            index=["Faithful", "Unfaithful", "Column Total"],
        )
        st.dataframe(matrix_df, use_container_width=True)

    with col_right:
        st.subheader("Task 140.1 – Rates & Conditional Probabilities")
        t1_df = load_csv(OUTPUTS_TABLES_DIR / "task_140_1.csv")
        st.dataframe(
            t1_df[["category", "metric", "simplified_fraction", "percentage_2dp"]],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Table 140.2 – Off-Diagonal Failure Causes (89 Investigated Answers)")
    cause_df = pd.DataFrame(
        [
            {"Quadrant": c.cell, "Cause": c.cause, "Count": c.count}
            for c in TABLE_140_2
        ]
    )
    fig, ax = plt.subplots(figsize=(8, 3.2))
    colors = ["#c0392b" if q == "Faithful but incorrect" else "#d68910" for q in cause_df["Quadrant"]]
    bars = ax.barh(cause_df["Cause"], cause_df["Count"], color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Count of Answers")
    ax.set_title("Case Study 120: Off-Diagonal Failure Causes (n = 89 investigated of 400)")
    for bar, val in zip(bars, cause_df["Count"]):
        ax.text(val + 0.4, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=9)
    ax.set_xlim(0, 28)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Task 140.4 – Interactive What-If Calculator")
    s_col1, s_col2 = st.columns(2)
    filter_fix_pct = s_col1.slider("Version & Scheme Filter Fix % (of 45 cases)", 0, 100, 80, step=5)
    grounding_red_pct = s_col2.slider("Stricter Grounding Unfaithful Reduction %", 0, 100, 50, step=5)

    sim_stages = simulate_what_if(
        filter_fix_pct=float(filter_fix_pct),
        grounding_reduction_pct=float(grounding_red_pct),
    )
    base_m = _stage_summary_metrics(sim_stages["Stage 0 (Baseline)"])
    final_m = _stage_summary_metrics(sim_stages["Stage 2 (Final: Filters + Grounding)"])

    m1, m2, m3, m4 = st.columns(4)
    faith_pct = float(round_half_up(final_m["faithfulness_rate"] * 100, 2))
    corr_pct = float(round_half_up(final_m["correctness_rate"] * 100, 2))
    pcf_pct = float(round_half_up(final_m["p_c_given_f"] * 100, 2))
    agree_pct = float(round_half_up(final_m["agreement_rate"] * 100, 2))

    m1.metric(
        "Final Faithfulness",
        f"{faith_pct:.2f}%",
        f"{faith_pct - float(round_half_up(base_m['faithfulness_rate'] * 100, 2)):+.2f} pp",
    )
    m2.metric(
        "Final Correctness",
        f"{corr_pct:.2f}%",
        f"{corr_pct - float(round_half_up(base_m['correctness_rate'] * 100, 2)):+.2f} pp",
    )
    m3.metric(
        "P(Correct | Faithful)",
        f"{pcf_pct:.2f}%",
        f"{pcf_pct - float(round_half_up(base_m['p_c_given_f'] * 100, 2)):+.2f} pp",
    )
    m4.metric(
        "Metric Agreement Rate",
        f"{agree_pct:.2f}%",
        f"{agree_pct - float(round_half_up(base_m['agreement_rate'] * 100, 2)):+.2f} pp",
    )

    stage_table_rows = []
    for stage_name, cells in sim_stages.items():
        sm = _stage_summary_metrics(cells)
        stage_table_rows.append(
            {
                "Stage": stage_name,
                "Faithful & Correct": _fmt_count(sm["fc"]),
                "Faithful & Incorrect": _fmt_count(sm["fi"]),
                "Unfaithful & Correct": _fmt_count(sm["uc"]),
                "Unfaithful & Incorrect": _fmt_count(sm["ui"]),
                "Faithfulness %": f"{round_half_up(sm['faithfulness_rate'] * 100, 2):.2f}%",
                "Correctness %": f"{round_half_up(sm['correctness_rate'] * 100, 2):.2f}%",
                "P(C|F) %": f"{round_half_up(sm['p_c_given_f'] * 100, 2):.2f}%",
            }
        )
    st.dataframe(pd.DataFrame(stage_table_rows), use_container_width=True, hide_index=True)


def render_part_b_results_page() -> None:
    st.header("3. Evaluation Results (Part B, Synthetic Demo n = 30)")
    st.info(
        "Synthetic data notice: Results below are measured on the 30 synthetic golden questions "
        "for academic demonstration. They are separate from Part A (n = 400)."
    )

    b_sum = load_json(PART_B_RESULTS_DIR / "baseline_summary.json")
    i_sum = load_json(PART_B_RESULTS_DIR / "improved_summary.json")
    comp_df = load_csv(PART_B_RESULTS_DIR / "baseline_vs_improved.csv")
    ablation_df = load_csv(PART_B_RESULTS_DIR / "ablation_summary.csv")
    cal_pre = load_json(PART_B_RESULTS_DIR / "calibration_pre_result.json")
    cal_post = load_json(PART_B_RESULTS_DIR / "calibration_result.json")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Baseline 2 x 2 Matrix (n = 30)")
        bm = b_sum["matrix"]
        st.dataframe(
            pd.DataFrame(
                {"Correct": [bm["fc"], bm["uc"]], "Incorrect": [bm["fi"], bm["ui"]]},
                index=["Faithful", "Unfaithful"],
            ),
            use_container_width=True,
        )
    with c2:
        st.subheader("Improved 2 x 2 Matrix (n = 30)")
        im = i_sum["matrix"]
        st.dataframe(
            pd.DataFrame(
                {"Correct": [im["fc"], im["uc"]], "Incorrect": [im["fi"], im["ui"]]},
                index=["Faithful", "Unfaithful"],
            ),
            use_container_width=True,
        )

    st.subheader("Baseline vs. Improved Comparison")
    st.dataframe(
        comp_df[["metric", "baseline", "improved", "delta"]],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Incremental Ablation Across the Five Fixes")
    st.dataframe(
        ablation_df[
            [
                "stage",
                "fc",
                "fi",
                "uc",
                "ui",
                "faithfulness_rate_pct",
                "correctness_rate_pct",
                "refusal_count",
                "outdated_circular_errors",
                "different_scheme_errors",
                "missing_exception_errors",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    ab_plot = ablation_df.copy()
    ab_plot["faith_num"] = ab_plot["faithfulness_rate_pct"].str.rstrip("%").astype(float)
    ab_plot["corr_num"] = ab_plot["correctness_rate_pct"].str.rstrip("%").astype(float)

    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    x = range(len(ab_plot))
    width = 0.35
    ax.bar([i - width / 2 for i in x], ab_plot["faith_num"], width=width, label="Faithfulness %", color="#2e86c1")
    ax.bar([i + width / 2 for i in x], ab_plot["corr_num"], width=width, label="Correctness %", color="#27ae60")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"Stage {i}" for i in x])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Part B Synthetic Demo: Incremental Ablation (n = 30)")
    ax.legend()
    for idx_v, (fv, cv) in enumerate(zip(ab_plot["faith_num"], ab_plot["corr_num"])):
        ax.text(idx_v - width / 2, fv + 1.5, f"{fv:.1f}%", ha="center", fontsize=8)
        ax.text(idx_v + width / 2, cv + 1.5, f"{cv:.1f}%", ha="center", fontsize=8)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Human-in-the-Loop Judge Calibration (10 Blind Questions)")
    cal_df = pd.DataFrame(
        [
            {
                "Judge Version": "Pre-Calibration (Initial Prompt)",
                "Sample n": cal_pre["n_calibrated"],
                "Faithfulness Agreement": f"{cal_pre['faithfulness_agreement_pct']:.2f}%",
                "Correctness Agreement": f"{cal_pre['correctness_agreement_pct']:.2f}%",
                "Correctness Cohen's Kappa": f"{cal_pre['correctness_cohens_kappa']:.4f}",
            },
            {
                "Judge Version": "Post-Calibration (Tightened Rubric)",
                "Sample n": cal_post["n_calibrated"],
                "Faithfulness Agreement": f"{cal_post['faithfulness_agreement_pct']:.2f}%",
                "Correctness Agreement": f"{cal_post['correctness_agreement_pct']:.2f}%",
                "Correctness Cohen's Kappa": f"{cal_post['correctness_cohens_kappa']:.4f}",
            },
        ]
    )
    st.dataframe(cal_df, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Mahanadi Coalfields Pension Trust — RAG Analysis (Case Study 120)",
        layout="wide",
    )
    st.sidebar.title("Case Study 120 Navigation")
    st.sidebar.caption("Mahanadi Coalfields Pension Trust | CO5")
    page = st.sidebar.radio(
        "Select Page",
        [
            "1. Ask the Helpdesk",
            "2. Case Study Analysis (Part A)",
            "3. Evaluation Results (Part B)",
        ],
    )
    if page.startswith("1."):
        render_helpdesk_page()
    elif page.startswith("2."):
        render_part_a_page()
    else:
        render_part_b_results_page()


if __name__ == "__main__":
    main()
