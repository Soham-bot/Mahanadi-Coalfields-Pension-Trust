# Two-Minute Project Explanation (Viva Script)
**Case Study 120: Mahanadi Coalfields Pension Trust (CO5)**  
**Student:** Soham Ahirrao | **Roll No.:** `150096724095`

---

> **"Good morning/afternoon. My project is Case Study 120: *Faithful but Wrong, Correct but Unfaithful: A Two-by-Two Analysis of RAG Answers* for the Mahanadi Coalfields Pension Trust.**
>
> **The core problem is a common misconception in RAG evaluation: teams assume that if an LLM is *faithful* to retrieved documents, its answer must be *correct*. When the Trust evaluated 400 pension helpdesk answers, faithfulness was 80.00% (`320/400`) and correctness was 73.25% (`293/400`), but they disagreed on 22.25% (`89/400`) of answers. Although faithful answers were more than twice as likely to be correct as unfaithful ones (`81.88%` vs. `38.75%`), 58 answers were *faithful yet wrong* — the most dangerous cell because pensioners act on them with false confidence — caused by outdated circulars (`24`), wrong-scheme rules (`21`), and omitted exceptions (`13`). Another 31 answers were *correct yet unfaithful*, relying on ungrounded general knowledge (`19`) or wrong citations (`12`), which leaves no verifiable audit trail.**
>
> **In Part A, I mapped all five failure causes to exact RAG pipeline fixes and modelled the Task 140.4 projection: applying 80% effective version and scheme filters lifts correctness by +9.00 percentage points to `82.25%`, whereas stricter grounding lifts faithfulness to `90.00%` without raising correctness unless paired with a real refusal path. For ongoing monitoring (Task 140.5), I designed a dual-metric plan combining 100% automated RAGAS faithfulness with monthly reference-based LLM-as-judge evaluation on `400` stratified answers (justified by Cochran's formula `n = 385` rounded to match the baseline).**
>
> **In Part B, to prove these mechanics live without fabricating real pension rules, I built a synthetic RAG helpdesk with 14 fictional circulars (`CRSS` and `CDFSS`) and 30 golden questions using FAISS, local `all-MiniLM-L6-v2` ONNX embeddings, Gemini, and a 3-page Streamlit app. After calibrating the LLM judge against 10 blind human-labelled questions — raising Cohen's kappa from `0.0000` to `1.0000` — our naive baseline reproduced the exact paradox: `96.67%` faithfulness but only `23.33%` correctness. Adding all five fixes incrementally (version control, scheme filtering, whole-circular exception chunking, strict refusal, and an agentic verification-retry loop) raised correctness to `100.00%` with `5` safe refusals. Thank you."**
