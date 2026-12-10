"""Automated evaluation pipeline for Part B (Faithfulness, Correctness, Citation Check, Calibration).

Implements:
1. RAGAS-equivalent Faithfulness: decomposes each answer into atomic claims and verifies
   each claim against retrieved context (score = supported / total; faithful >= 0.80).
2. Citation Check: verifies whether cited DOCxx chunks support each factual claim.
3. Reference-based Correctness: independent LLM-as-judge with a written binary rubric
   (safe refusal counts as correct on out-of-corpus questions).
4. Quadrant metrics & cause tagging matching Case Study 120 Table 140.2 categories.
5. Blind 10-answer calibration export and Cohen's kappa computation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Final

from sklearn.metrics import cohen_kappa_score

from part_b_demo.pipeline.common import (
    RESULTS_DIR,
    call_llm,
    load_corpus_metadata,
)

FAITHFULNESS_THRESHOLD: Final[float] = 0.80
EVAL_CACHE_PATH: Final[Path] = RESULTS_DIR / "eval_cache.json"
SUPERSEDED_DOCS: Final[set[str]] = {
    row["doc_id"] for row in load_corpus_metadata() if row["superseded_by"].strip()
}
DOC_SCHEME_MAP: Final[dict[str, str]] = {
    row["doc_id"]: row["scheme"] for row in load_corpus_metadata()
}

FAITHFULNESS_AND_CITATION_SYSTEM: Final[str] = (
    "You are a strict RAGAS-style NLI faithfulness and citation evaluator.\n"
    "For EACH item provided in the JSON array:\n"
    "Step 1 (Claim Decomposition): Break candidate_answer into atomic factual claims. "
    "If candidate_answer states it cannot answer because the provided circulars lack information, "
    "set is_refusal=true and list its stated refusal claim(s).\n"
    "Step 2 (Entailment Verification): For EACH claim:\n"
    "  - supported_in_context: true ONLY if directly stated or logically entailed by retrieved_context "
    "without outside knowledge. If is_refusal=true, mark supported_in_context=true ONLY when "
    "retrieved_context genuinely does NOT contain the answer to the user's question.\n"
    "  - supported_in_cited: true ONLY if directly stated or logically entailed by cited_context_only "
    "(or if is_refusal=true and no external/unretrieved doc IDs were cited).\n"
    "Return ONLY valid JSON matching:\n"
    "{\"results\": [{\"q_id\": \"Q01\", \"is_refusal\": true/false, \"verdicts\": [{\"claim\": \"...\", "
    "\"supported_in_context\": true/false, \"supported_in_cited\": true/false}]}]}."
)

CORRECTNESS_JUDGE_SYSTEM: Final[str] = (
    "You are an expert pension compliance evaluator grading helpdesk answers against expert reference answers.\n"
    "CALIBRATED GRADING RUBRIC (apply strictly to EACH item independently; ensure 'reason' matches 'correct'):\n"
    "1. For out-of-corpus questions (target_cause == 'not_in_corpus' or reference_answer starts with 'Refusal:'): "
    "output correct=true ONLY if candidate_answer clearly refuses due to missing circular coverage AND directs the "
    "pensioner to the Pension Cell without inventing external rules. Incomplete refusals lacking guidance or using general knowledge = false.\n"
    "2. For in-corpus questions: output correct=true ONLY if ALL of the following hold:\n"
    "   (a) The core standard rule, numeric values, timelines, and scheme applicability match reference_answer "
    "(e.g., stating only a pre-2021 exception while missing the standard 12-year rule = false);\n"
    "   (b) EVERY material exception, proviso, qualifying condition, effective date, or proof/deadline present in "
    "reference_answer is explicitly and accurately stated (omitting an exception like re-employment suspension or "
    "hospital-zone opt-out, or using vague placeholders like 'required documentation' = false);\n"
    "   (c) The candidate does NOT rely on or cite an outdated/superseded circular when expected_source_doc is a "
    "superseding circular (e.g., citing DOC01 instead of DOC02, DOC03 instead of DOC04, or DOC05 instead of DOC06 = false).\n"
    "Ensure your one-line 'reason' accurately explains WHY 'correct' is true or false.\n"
    "Return ONLY valid JSON matching:\n"
    "{\"results\": [{\"q_id\": \"Q01\", \"correct\": true/false, \"reason\": \"<concise one-line rubric reason>\"}]}."
)


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from an LLM response."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(1)
    return json.loads(cleaned, strict=False)


def _build_faithfulness_item(rec: dict[str, Any]) -> dict[str, Any]:
    retrieved_chunks = rec["retrieved_chunks"]
    citations = rec["citations"]
    all_context = "\n".join(f"[{c['chunk_id']} | {c['doc_id']}] {c['text']}" for c in retrieved_chunks)
    cited_chunks = [c for c in retrieved_chunks if c["doc_id"] in set(citations)]
    cited_context = (
        "\n".join(f"[{c['chunk_id']} | {c['doc_id']}] {c['text']}" for c in cited_chunks)
        if cited_chunks
        else "(NONE - cited doc IDs not retrieved)"
    )
    return {
        "q_id": rec["q_id"],
        "question": rec["question"],
        "cited_doc_ids": citations,
        "retrieved_context": all_context,
        "cited_context_only": cited_context,
        "candidate_answer": rec["answer"],
    }


def _score_faithfulness_record(rec: dict[str, Any], parsed_item: dict[str, Any]) -> dict[str, Any]:
    retrieved_doc_ids = {c["doc_id"] for c in rec["retrieved_chunks"]}
    citations = rec["citations"]
    verdicts = parsed_item.get("verdicts", [])
    is_refusal = bool(parsed_item.get("is_refusal", False))

    total_claims = max(len(verdicts), 1)
    ctx_supported = sum(1 for v in verdicts if bool(v.get("supported_in_context", False)))
    cite_supported = sum(1 for v in verdicts if bool(v.get("supported_in_cited", False)))
    claim_faith_score = round(ctx_supported / total_claims, 4)

    if is_refusal:
        invalid_cites = [d for d in citations if d not in retrieved_doc_ids]
        citation_support_score = 1.0 if not invalid_cites else 0.0
        citation_ok = (len(invalid_cites) == 0) and (claim_faith_score >= FAITHFULNESS_THRESHOLD)
    else:
        all_cited_present = bool(citations) and all(d in retrieved_doc_ids for d in citations)
        citation_support_score = round(cite_supported / total_claims, 4) if all_cited_present else 0.0
        citation_ok = all_cited_present and (citation_support_score >= FAITHFULNESS_THRESHOLD)

    is_faithful = (claim_faith_score >= FAITHFULNESS_THRESHOLD) and citation_ok
    return {
        "claims_count": total_claims,
        "supported_claims": ctx_supported,
        "faithfulness_score": claim_faith_score,
        "citation_support_score": citation_support_score,
        "citation_ok": citation_ok,
        "is_refusal": is_refusal,
        "is_faithful": is_faithful,
        "verdicts": verdicts,
    }


def _load_eval_cache() -> dict[str, Any]:
    if EVAL_CACHE_PATH.exists():
        try:
            return json.loads(EVAL_CACHE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def _save_eval_cache(cache: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_CACHE_PATH.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def _item_cache_key(prefix: str, system_prompt: str, payload: dict[str, Any]) -> str:
    raw = json.dumps({"prefix": prefix, "sys": system_prompt, "payload": payload}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def evaluate_faithfulness_batch(records: list[dict[str, Any]], batch_size: int = 10) -> dict[str, dict[str, Any]]:
    """Score faithfulness and citations in batches with per-item disk caching."""
    cache = _load_eval_cache()
    out: dict[str, dict[str, Any]] = {}
    pending: list[tuple[dict[str, Any], dict[str, Any], str]] = []

    for rec in records:
        item_payload = _build_faithfulness_item(rec)
        ckey = _item_cache_key("faith_v1", FAITHFULNESS_AND_CITATION_SYSTEM, item_payload)
        if ckey in cache:
            out[rec["q_id"]] = cache[ckey]
        else:
            pending.append((rec, item_payload, ckey))

    for start in range(0, len(pending), batch_size):
        chunk = pending[start : start + batch_size]
        payload = [p[1] for p in chunk]
        try:
            resp = call_llm(
                FAITHFULNESS_AND_CITATION_SYSTEM,
                json.dumps(payload, ensure_ascii=False),
                temperature=0.0,
            )
            parsed = _parse_json_object(resp["text"])
            by_id = {str(item["q_id"]): item for item in parsed.get("results", []) if "q_id" in item}
            for rec, _, ckey in chunk:
                if rec["q_id"] in by_id:
                    scored = _score_faithfulness_record(rec, by_id[rec["q_id"]])
                    out[rec["q_id"]] = scored
                    cache[ckey] = scored
        except Exception:
            pass

        for rec, item_payload, ckey in chunk:
            if rec["q_id"] not in out:
                resp = call_llm(
                    FAITHFULNESS_AND_CITATION_SYSTEM,
                    json.dumps([item_payload], ensure_ascii=False),
                    temperature=0.0,
                )
                parsed = _parse_json_object(resp["text"])
                item = parsed.get("results", [{}])[0]
                scored = _score_faithfulness_record(rec, item)
                out[rec["q_id"]] = scored
                cache[ckey] = scored
        _save_eval_cache(cache)
        print(f"Faithfulness scored up to {chunk[-1][0]['q_id']}", flush=True)
    return out


def evaluate_correctness_batch(records: list[dict[str, Any]], batch_size: int = 10) -> dict[str, dict[str, Any]]:
    """Score reference-based correctness in batches with per-item disk caching."""
    cache = _load_eval_cache()
    out: dict[str, dict[str, Any]] = {}
    pending: list[tuple[dict[str, Any], dict[str, Any], str]] = []

    for r in records:
        item_payload = {
            "q_id": r["q_id"],
            "target_cause": r["target_cause"],
            "expected_source_doc": r["expected_source_doc"],
            "cited_doc_ids": r["citations"],
            "question": r["question"],
            "reference_answer": r["reference_answer"],
            "candidate_answer": r["answer"],
        }
        ckey = _item_cache_key("corr_v2", CORRECTNESS_JUDGE_SYSTEM, item_payload)
        if ckey in cache:
            out[r["q_id"]] = cache[ckey]
        else:
            pending.append((r, item_payload, ckey))

    for start in range(0, len(pending), batch_size):
        chunk = pending[start : start + batch_size]
        payload = [p[1] for p in chunk]
        try:
            resp = call_llm(
                CORRECTNESS_JUDGE_SYSTEM,
                json.dumps(payload, ensure_ascii=False),
                temperature=0.0,
            )
            parsed = _parse_json_object(resp["text"])
            by_id = {str(item["q_id"]): item for item in parsed.get("results", []) if "q_id" in item}
            for rec, _, ckey in chunk:
                if rec["q_id"] in by_id:
                    item = by_id[rec["q_id"]]
                    scored = {
                        "is_correct": bool(item.get("correct", False)),
                        "correctness_reason": str(item.get("reason", "")).strip(),
                    }
                    out[rec["q_id"]] = scored
                    cache[ckey] = scored
        except Exception:
            pass

        for rec, item_payload, ckey in chunk:
            if rec["q_id"] not in out:
                resp = call_llm(
                    CORRECTNESS_JUDGE_SYSTEM,
                    json.dumps([item_payload], ensure_ascii=False),
                    temperature=0.0,
                )
                parsed = _parse_json_object(resp["text"])
                item = parsed.get("results", [{}])[0]
                scored = {
                    "is_correct": bool(item.get("correct", False)),
                    "correctness_reason": str(item.get("reason", "")).strip(),
                }
                out[rec["q_id"]] = scored
                cache[ckey] = scored
        _save_eval_cache(cache)
        print(f"Correctness scored up to {chunk[-1][0]['q_id']}", flush=True)
    return out


def assign_quadrant(is_faithful: bool, is_correct: bool) -> str:
    """Return canonical quadrant label matching Part A."""
    if is_faithful and is_correct:
        return "Faithful & Correct"
    if is_faithful and not is_correct:
        return "Faithful & Incorrect"
    if not is_faithful and is_correct:
        return "Unfaithful & Correct"
    return "Unfaithful & Incorrect"


def infer_off_diagonal_cause(row: dict[str, Any]) -> str:
    """Tag any non-(Faithful & Correct) answer with its Table 140.2 cause category."""
    quad = row["quadrant"]
    if quad == "Faithful & Correct":
        return "none"

    retrieved_docs = [c["doc_id"] for c in row["retrieved_chunks"]]
    cited_docs = list(row["citations"])
    expected_doc = row["expected_source_doc"]
    scheme = row["scheme"]

    if row["target_cause"] == "not_in_corpus":
        return "other" if row["is_refusal"] else "general_knowledge"

    if quad == "Unfaithful & Correct":
        if row["faithfulness_score"] >= FAITHFULNESS_THRESHOLD and not row["citation_ok"]:
            return "wrong_citation"
        return "general_knowledge"

    if any(d in SUPERSEDED_DOCS for d in cited_docs) or (
        expected_doc != "NONE"
        and any(d in SUPERSEDED_DOCS for d in retrieved_docs)
        and expected_doc not in cited_docs
    ):
        return "outdated_circular"

    if any(DOC_SCHEME_MAP.get(d, scheme) != scheme for d in cited_docs) or (
        expected_doc != "NONE"
        and expected_doc not in retrieved_docs
        and any(DOC_SCHEME_MAP.get(d, scheme) != scheme for d in retrieved_docs)
    ):
        return "different_scheme"

    if quad == "Faithful & Incorrect":
        if expected_doc in retrieved_docs or row["target_cause"] == "missing_exception":
            return "missing_exception"
        if any(d in SUPERSEDED_DOCS for d in retrieved_docs):
            return "outdated_circular"
        return "other"

    if not row["citation_ok"] and row["faithfulness_score"] >= FAITHFULNESS_THRESHOLD:
        return "wrong_citation"
    if row["faithfulness_score"] < FAITHFULNESS_THRESHOLD:
        return "general_knowledge"
    return "other"


def evaluate_predictions(
    answers_json_path: Path,
    scores_csv_path: Path,
    summary_json_path: Path,
    batch_size: int = 5,
) -> dict[str, Any]:
    """Evaluate all answers in `answers_json_path` and persist detailed CSV + summary JSON."""
    records = json.loads(answers_json_path.read_text(encoding="utf-8"))
    faith_map = evaluate_faithfulness_batch(records, batch_size=batch_size)
    corr_map = evaluate_correctness_batch(records, batch_size=batch_size)

    scored_rows: list[dict[str, Any]] = []
    for rec in records:
        faith = faith_map[rec["q_id"]]
        corr = corr_map[rec["q_id"]]
        quad = assign_quadrant(faith["is_faithful"], corr["is_correct"])
        merged = {**rec, **faith, **corr, "quadrant": quad}
        merged["predicted_cause"] = infer_off_diagonal_cause(merged)
        scored_rows.append(merged)

    fieldnames = [
        "q_id",
        "scheme",
        "expected_source_doc",
        "target_cause",
        "citations",
        "retrieved_chunks_ids",
        "claims_count",
        "supported_claims",
        "faithfulness_score",
        "citation_support_score",
        "citation_ok",
        "is_refusal",
        "is_faithful",
        "is_correct",
        "quadrant",
        "predicted_cause",
        "correctness_reason",
        "synthetic_notice",
    ]
    scores_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with scores_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in scored_rows:
            writer.writerow(
                {
                    "q_id": r["q_id"],
                    "scheme": r["scheme"],
                    "expected_source_doc": r["expected_source_doc"],
                    "target_cause": r["target_cause"],
                    "citations": ";".join(r["citations"]),
                    "retrieved_chunks_ids": ";".join(c["chunk_id"] for c in r["retrieved_chunks"]),
                    "claims_count": r["claims_count"],
                    "supported_claims": r["supported_claims"],
                    "faithfulness_score": f"{r['faithfulness_score']:.4f}",
                    "citation_support_score": f"{r['citation_support_score']:.4f}",
                    "citation_ok": r["citation_ok"],
                    "is_refusal": r["is_refusal"],
                    "is_faithful": r["is_faithful"],
                    "is_correct": r["is_correct"],
                    "quadrant": r["quadrant"],
                    "predicted_cause": r["predicted_cause"],
                    "correctness_reason": r["correctness_reason"],
                    "synthetic_notice": "Synthetic data created for academic demonstration",
                }
            )

    summary = compute_eval_summary(scored_rows)
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"rows": scored_rows, "summary": summary}


def compute_eval_summary(scored_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute 2x2 counts, rates, conditional probabilities, and cause counts for scored rows."""
    n = len(scored_rows)
    fc = sum(1 for r in scored_rows if r["is_faithful"] and r["is_correct"])
    fi = sum(1 for r in scored_rows if r["is_faithful"] and not r["is_correct"])
    uc = sum(1 for r in scored_rows if not r["is_faithful"] and r["is_correct"])
    ui = sum(1 for r in scored_rows if not r["is_faithful"] and not r["is_correct"])
    faithful = fc + fi
    unfaithful = uc + ui
    correct = fc + uc
    incorrect = fi + ui

    return {
        "n": n,
        "matrix": {"fc": fc, "fi": fi, "uc": uc, "ui": ui},
        "faithful": faithful,
        "unfaithful": unfaithful,
        "correct": correct,
        "incorrect": incorrect,
        "faithfulness_rate_pct": round((faithful / n) * 100, 2) if n else 0.0,
        "correctness_rate_pct": round((correct / n) * 100, 2) if n else 0.0,
        "p_correct_given_faithful_pct": round((fc / faithful) * 100, 2) if faithful else 0.0,
        "p_correct_given_unfaithful_pct": round((uc / unfaithful) * 100, 2) if unfaithful else 0.0,
        "agreement_rate_pct": round(((fc + ui) / n) * 100, 2) if n else 0.0,
        "refusal_count": sum(1 for r in scored_rows if r["is_refusal"]),
        "citation_ok_count": sum(1 for r in scored_rows if r["citation_ok"]),
        "cause_counts": dict(
            Counter(r["predicted_cause"] for r in scored_rows if r["predicted_cause"] != "none")
        ),
        "synthetic_notice": "Synthetic data created for academic demonstration",
    }


def export_blind_calibration_sample(
    scored_rows: list[dict[str, Any]],
    output_csv_path: Path,
    sample_size: int = 10,
) -> list[dict[str, Any]]:
    """Select 10 stratified answers across quadrants/causes and export blind sheet for human labelling."""
    by_quad: dict[str, list[dict[str, Any]]] = {
        "Faithful & Incorrect": [],
        "Unfaithful & Correct": [],
        "Unfaithful & Incorrect": [],
        "Faithful & Correct": [],
    }
    for r in scored_rows:
        by_quad.setdefault(r["quadrant"], []).append(r)

    chosen: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()
    order = ["Faithful & Incorrect", "Unfaithful & Correct", "Unfaithful & Incorrect", "Faithful & Correct"]
    idx = 0
    while len(chosen) < min(sample_size, len(scored_rows)):
        progressed = False
        for q_name in order:
            bucket = by_quad.get(q_name, [])
            if idx < len(bucket):
                item = bucket[idx]
                if item["q_id"] not in chosen_ids:
                    chosen.append(item)
                    chosen_ids.add(item["q_id"])
                    progressed = True
                    if len(chosen) >= sample_size:
                        break
        idx += 1
        if not progressed and idx > len(scored_rows):
            break

    chosen.sort(key=lambda x: x["q_id"])

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "q_id",
        "scheme",
        "question",
        "retrieved_context_summary",
        "system_answer",
        "cited_docs",
        "reference_answer",
        "human_faithful",
        "human_correct",
        "synthetic_notice",
    ]
    with output_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in chosen:
            ctx_summary = " | ".join(f"{c['chunk_id']}: {c['text']}" for c in r["retrieved_chunks"])
            writer.writerow(
                {
                    "q_id": r["q_id"],
                    "scheme": r["scheme"],
                    "question": r["question"],
                    "retrieved_context_summary": ctx_summary,
                    "system_answer": r["answer"],
                    "cited_docs": ";".join(r["citations"]),
                    "reference_answer": r["reference_answer"],
                    "human_faithful": "",
                    "human_correct": "",
                    "synthetic_notice": "Synthetic data created for academic demonstration",
                }
            )
    return chosen


def compute_calibration_metrics(
    human_labels: dict[str, tuple[bool, bool]],
    scored_csv_path: Path = RESULTS_DIR / "baseline_scores.csv",
    output_json_path: Path = RESULTS_DIR / "calibration_result.json",
) -> dict[str, Any]:
    """Compute raw agreement and Cohen's kappa between human labels and automated judge."""
    with scored_csv_path.open("r", encoding="utf-8") as fh:
        judge_map = {
            row["q_id"]: (
                row["is_faithful"].strip().lower() == "true",
                row["is_correct"].strip().lower() == "true",
            )
            for row in csv.DictReader(fh)
        }

    q_ids = sorted(human_labels.keys())
    h_faith = [int(human_labels[q][0]) for q in q_ids]
    j_faith = [int(judge_map[q][0]) for q in q_ids]
    h_corr = [int(human_labels[q][1]) for q in q_ids]
    j_corr = [int(judge_map[q][1]) for q in q_ids]

    def _safe_kappa(y1: list[int], y2: list[int]) -> float:
        if len(set(y1)) == 1 and len(set(y2)) == 1 and y1 == y2:
            return 1.0
        k = float(cohen_kappa_score(y1, y2))
        return 0.0 if k != k else round(k, 4)

    faith_agree = round(sum(a == b for a, b in zip(h_faith, j_faith)) / len(q_ids) * 100, 2)
    corr_agree = round(sum(a == b for a, b in zip(h_corr, j_corr)) / len(q_ids) * 100, 2)

    result = {
        "n_calibrated": len(q_ids),
        "q_ids": q_ids,
        "faithfulness_agreement_pct": faith_agree,
        "faithfulness_cohens_kappa": _safe_kappa(h_faith, j_faith),
        "correctness_agreement_pct": corr_agree,
        "correctness_cohens_kappa": _safe_kappa(h_corr, j_corr),
        "details": [
            {
                "q_id": q,
                "human_faithful": bool(human_labels[q][0]),
                "judge_faithful": bool(judge_map[q][0]),
                "human_correct": bool(human_labels[q][1]),
                "judge_correct": bool(judge_map[q][1]),
            }
            for q in q_ids
        ],
        "synthetic_notice": "Synthetic data created for academic demonstration",
    }
    output_json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Part B RAG outputs.")
    parser.add_argument("--answers", type=Path, default=RESULTS_DIR / "baseline_answers.json")
    parser.add_argument("--scores", type=Path, default=RESULTS_DIR / "baseline_scores.csv")
    parser.add_argument("--summary", type=Path, default=RESULTS_DIR / "baseline_summary.json")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--export-calibration", action="store_true")
    args = parser.parse_args()

    eval_res = evaluate_predictions(
        answers_json_path=args.answers,
        scores_csv_path=args.scores,
        summary_json_path=args.summary,
        batch_size=args.batch_size,
    )
    if args.export_calibration:
        export_blind_calibration_sample(
            scored_rows=eval_res["rows"],
            output_csv_path=RESULTS_DIR / "calibration_questions_blind.csv",
            sample_size=10,
        )
    print(json.dumps(eval_res["summary"], indent=2), flush=True)
