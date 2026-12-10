"""Unit tests for Part B synthetic corpus, version control, scheme filtering, and self-check loop."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from part_b_demo.pipeline.baseline import BaselineRAGPipeline
from part_b_demo.pipeline.improved import FIXED_REFUSAL_MESSAGE, ImprovedRAGPipeline


class TestPartBPipelines(unittest.TestCase):
    """Verify baseline vs improved retrieval and agentic loop invariants without spending LLM calls."""

    def test_version_control_excludes_superseded_docs(self) -> None:
        base = BaselineRAGPipeline()
        base_docs = {c.doc_id for c in base.chunks}
        self.assertTrue({"DOC01", "DOC03", "DOC05"}.issubset(base_docs))

        imp = ImprovedRAGPipeline()
        imp_docs = {c.doc_id for c in imp.chunks}
        self.assertTrue(imp_docs.isdisjoint({"DOC01", "DOC03", "DOC05"}))
        self.assertEqual(len(imp.chunks), 11)

    def test_scheme_filter_enforces_isolation(self) -> None:
        imp = ImprovedRAGPipeline()
        for scheme in ("CRSS", "CDFSS"):
            hits = imp.retrieve("What is the OPD medical allowance and bank update time?", scheme=scheme)
            self.assertTrue(all(h.chunk.scheme == scheme for h in hits))

    def test_similarity_gate_refusal(self) -> None:
        imp = ImprovedRAGPipeline()
        out = imp.answer_question("zqxjv completely unrelated query token", scheme="CRSS")
        self.assertEqual(out["answer"], FIXED_REFUSAL_MESSAGE)
        self.assertEqual(out["citations"], [])
        self.assertEqual(out["self_check_status"], "refusal_similarity_gate")

    def test_agentic_self_check_retry_and_fallback(self) -> None:
        imp = ImprovedRAGPipeline()
        # Case 1: first check fails, retry succeeds
        responses = iter([
            {"text": "Answer: 30% [DOC01].", "provider": "mock", "model": "mock", "cached": False},
            {"text": json.dumps({"passed": False, "faithfulness_ok": False, "citation_ok": False, "issues": "Use DOC02"}), "provider": "mock", "model": "mock", "cached": False},
            {"text": "Answer: 40% [DOC02].\n\nConditions and exceptions:\nVR <20 yrs capped at 25%.\n\nSources: DOC02", "provider": "mock", "model": "mock", "cached": False},
            {"text": json.dumps({"passed": True, "faithfulness_ok": True, "citation_ok": True, "issues": "none"}), "provider": "mock", "model": "mock", "cached": False},
        ])
        with patch("part_b_demo.pipeline.improved.call_llm", side_effect=lambda *a, **kw: next(responses)):
            out = imp.answer_question("What is the commutation limit under CRSS?", scheme="CRSS")
        self.assertEqual(out["attempts"], 2)
        self.assertEqual(out["self_check_status"], "retried_and_passed")
        self.assertEqual(out["citations"], ["DOC02"])

        # Case 2: both checks fail -> safe fallback refusal
        fail_responses = iter([
            {"text": "Answer: invented rule [DOC99].", "provider": "mock", "model": "mock", "cached": False},
            {"text": json.dumps({"passed": False, "faithfulness_ok": False, "citation_ok": False, "issues": "bad"}), "provider": "mock", "model": "mock", "cached": False},
            {"text": "Answer: still invented [DOC99].", "provider": "mock", "model": "mock", "cached": False},
            {"text": json.dumps({"passed": False, "faithfulness_ok": False, "citation_ok": False, "issues": "still bad"}), "provider": "mock", "model": "mock", "cached": False},
        ])
        with patch("part_b_demo.pipeline.improved.call_llm", side_effect=lambda *a, **kw: next(fail_responses)):
            out2 = imp.answer_question("What is the commutation limit under CRSS?", scheme="CRSS")
        self.assertEqual(out2["attempts"], 2)
        self.assertEqual(out2["self_check_status"], "refused_after_retry")
        self.assertEqual(out2["answer"], FIXED_REFUSAL_MESSAGE)
        self.assertEqual(out2["citations"], [])


if __name__ == "__main__":
    unittest.main()
