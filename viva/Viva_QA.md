# Viva Preparation Q&A (30 Likely Questions)
**Project:** Case Study 120 – Mahanadi Coalfields Pension Trust (*"Faithful but Wrong, Correct but Unfaithful: A Two-by-Two Analysis of RAG Answers"*, CO5)  
**Student:** Soham Ahirrao (Roll No. `150096724095`, Division: Jensen Huang, B.Tech CAC, Sem V, ITM Skills University)

---

### Part 1: Core Concepts & Case Study 120 (Part A, `n = 400`)

**Q1. What is the difference between faithfulness and correctness in RAG evaluation?**  
**Answer:** Faithfulness checks internal consistency: is every claim in the answer supported by the retrieved context chunks? Correctness checks external factual truth: does the answer match an expert's reference answer? A model can be 100% faithful to an outdated or wrong-scheme chunk and still give a completely wrong answer.

**Q2. What were the baseline faithfulness and correctness rates in Case Study 120?**  
**Answer:** Across the `400` evaluated answers, faithfulness was `80.00%` (`320/400`) and correctness was `73.25%` (`293/400`).

**Q3. Why wasn't `P(Correct | Faithful)` equal to `100%`?**  
**Answer:** `P(Correct | Faithful)` was `262/320 = 81.88%`. About `18.12%` (`58/320`, roughly 1 in 5) of faithful answers were wrong because the generator faithfully summarised flawed retrieval: `24` outdated circulars (`41.38%`), `21` different-scheme rules (`36.21%`), and `13` contexts where an exception was omitted (`22.41%`).

**Q4. How did `P(Correct | Faithful)` compare to `P(Correct | Unfaithful)`?**  
**Answer:** Faithful answers were correct `81.88%` (`262/320`) of the time, whereas unfaithful answers were correct only `38.75%` (`31/80`) of the time—a relative ratio of `2.11`. So faithfulness strongly helps correctness, but does not guarantee it.

**Q5. Why did the evaluation team's assumption that the two metrics would agree fail?**  
**Answer:** The agreement rate `(262 + 49)/400` was `77.75%`, leaving `22.25%` (`89/400`) disagreement (`58` faithful-but-wrong + `31` correct-but-unfaithful). Those `89` cases proved that faithfulness and correctness measure two distinct failure modes.

**Q6. Which of the four quadrants is most dangerous for a pensioner, and why?**  
**Answer:** **Faithful but incorrect (`58` answers, `14.50%`)**. Because the response is grounded in retrieved text and carries a real-looking citation, the pensioner trusts it and may act on wrong percentages, schemes, or deadlines.

**Q7. Why is "Correct but unfaithful" (`31` answers, `7.75%`) still an unacceptable risk?**  
**Answer:** It is right by luck rather than system design. Out of `31` cases, `19` (`61.29%`) came from the LLM's general knowledge (which is not updated when Trust circulars change and is right only `38.75%` of the time overall), and `12` (`38.71%`) cited the wrong chunk, destroying auditability for a regulated pension decision.

**Q8. Which metric catches the 58 faithful-but-wrong answers, and what explains why they failed?**  
**Answer:** **Reference-based answer correctness** (comparing against an expert reference answer) catches them. Diagnostic retrieval metrics like context precision, plus circular version and scheme checks, explain *why* upstream retrieval supplied the wrong context.

**Q9. What are the two data limitations in Tables 140.1 and 140.2?**  
**Answer:** First, the `49` unfaithful-and-incorrect answers have no cause breakdown in Table 140.2. Second, the `262` faithful-and-correct answers were not audited for subtle defects.

**Q10. How did you map each of the five Table 140.2 causes to pipeline fixes in Task 140.3?**  
**Answer:** Outdated circular (`24`) → corpus & version control at ingestion; different scheme (`21`) → pre-search scheme metadata filters at retrieval; omitted exception (`13`) → exception-preserving chunking and prompting at generation; general knowledge (`19`) → stricter grounding with refusal at generation; wrong citation (`12`) → post-generation citation checking.

**Q11. In Task 140.4, why did correctness rise from `73.25%` to `82.25%` (`+9.00 pp`), and which fix caused it?**  
**Answer:** Version and scheme filters resolved `80%` of their `45` cases (`36` answers), moving them from `Faithful & Incorrect` to `Faithful & Correct` (`293 -> 329` correct, `+9.00 pp`). All `+9.00 pp` came from those filters.

**Q12. Why did stricter grounding NOT raise correctness in Task 140.4, and why is that a warning sign?**  
**Answer:** Under Task 140.4, halving unfaithful answers moved `15.5` from `U&C -> F&C` and `24.5` from `U&I -> F&I`, keeping total correct answers at `329` while raising `F&I` back up to `46.5` and faithfulness to `90.00%`. Faithfulness rising without correctness rising means the model is now faithfully quoting weak or wrong chunks instead of refusing—proving grounding must include a real refusal path.

**Q13. What did your beyond-task sensitivity analysis show for Task 140.4?**  
**Answer:** Adding a `50%` exception fix (`6.5` more `F&C`) raised correctness to `83.88%`, and adding a refusal gate that converts the `24.5` newly grounded wrong answers into refusals raised correctness among answered questions to `87.62%` (`329/375.5`).

**Q14. Why must a production monitoring plan track BOTH metrics monthly?**  
**Answer:** Faithfulness alone misses all `58` faithful-but-wrong answers (stale/misfiltered retrieval); correctness alone misses the `31` correct-but-unfaithful answers (ungrounded luck or wrong citations). Tracking both places every answer into a quadrant tied to a specific engineering fix.

**Q15. Why did you choose `385` (recommended `400`) answers per month in Task 140.5?**  
**Answer:** By Cochran's sample-size formula `n = z^2 * p(1 - p) / e^2` at `95%` confidence (`z = 1.96`), conservative `p = 0.5`, and `5%` margin of error (`e = 0.05`), `n = 384.16`, which rounds up to `385`. Recommending `400` stratified answers/month matches the baseline study size so monthly waves stay directly comparable.

---

### Part 2: Synthetic Demo, Evaluation & Architecture (Part B, `n = 30`)

**Q16. Why does Part B use synthetic circulars (`CRSS` and `CDFSS`) instead of real Mahanadi Coalfields data?**  
**Answer:** Real pension trust circulars and the `400` production answers are not publicly available. Creating `14` controlled synthetic circulars and `30` golden questions lets us reproduce every failure cause deliberately and verify each fix without inventing real pension rules. All Part B results (`n = 30`) are kept strictly separate from Part A (`n = 400`).

**Q17. How do you compute faithfulness (RAGAS method) in code?**  
**Answer:** Because `torch` and `ragas` failed to install within local disk limits (`A17`), I implemented the exact RAGAS faithfulness algorithm in `evaluate.py`: decompose the generated answer into atomic factual claims using the LLM, verify each claim individually against the retrieved chunks, and compute `supported_claims / total_claims` (faithful if `>= 0.80`).

**Q18. How does metadata filtering work in your FAISS vector pipeline?**  
**Answer:** FAISS `IndexFlatIP` performs dense similarity search. Before building or querying the active index in `ImprovedRAGPipeline`, we filter chunk metadata by `superseded_by == ""` and `effective_from <= query_date <= effective_to` (version control) and `chunk.scheme == user_scheme` (scheme isolation), so out-of-date and wrong-scheme chunks can never enter top-k retrieval.

**Q19. Why did changing chunking from 340-char windows to whole-circular chunks make the biggest jump (`+60.00 pp`) in Part B ablation?**  
**Answer:** Baseline fixed-size chunking physically severed Section 1 (main entitlement rules) from Sections 2–3 (Conditions and Exceptions). Even after Stage 1 (version control) and Stage 2 (scheme filter) achieved `25/25` target document retrieval, Stage 2 correctness stayed at `23.33%` because exceptions were still truncated out of the retrieved chunks. Stage 3 kept each circular whole with mandatory exception prompting, jumping correctness from `23.33%` to `83.33%`.

**Q20. Why did Stage 4 (`+ Strict Grounding & Refusal`) lift correctness from `83.33%` to `100.00%`?**  
**Answer:** On the `5` out-of-corpus questions (`Q26–Q30`), Stage 3 noticed missing context without issuing the mandatory refusal redirecting the pensioner to the Pension Cell. Stage 4 added both a similarity gate (`0.35`) and an explicit refusal instruction (`FIXED_REFUSAL_MESSAGE`), converting all `5` into verified refusals.

**Q21. What makes Stage 5 ("Self-Check Loop") genuinely "agentic"?**  
**Answer:** Instead of a single-pass retrieve-and-generate chain, Stage 5 (`answer_question` in `improved.py`) runs a stateful generate → verify (`_self_check`) → decide/act loop: it checks claim grounding and citation validity (`cites_valid`), regenerates once with explicit verifier feedback (`check1["issues"]`) if verification fails, and falls back to `FIXED_REFUSAL_MESSAGE` (`refused_after_retry`) if the retry also fails.

**Q22. Why does an LLM-as-judge need human calibration?**  
**Answer:** An LLM judge may apply looser criteria than a domain expert. On our `10` blind baseline calibration questions (`Q01–Q09, Q19`), our initial judge had only `50.00%` agreement (`Cohen's kappa = 0.0000`) with my hand-labels because it marked partial answers correct even when they omitted binding exceptions or cited superseded circulars.

**Q23. What does Cohen's kappa measure, and what happened after calibration?**  
**Answer:** Cohen's kappa (`kappa`) measures inter-rater agreement beyond chance (`0.0` = chance level, `1.0` = perfect agreement). After tightening `CORRECTNESS_JUDGE_SYSTEM` to reject omitted exceptions, deadlines, and superseded docs, judge-human correctness agreement jumped from `50.00%` (`kappa = 0.0000`) to `100.00%` (`kappa = 1.0000`), and both Baseline (`23.33%`) and Improved (`100.00%`) were re-scored apples-to-apples.

**Q24. Why was baseline faithfulness `96.67%` in Part B (`29/30`) when correctness was only `23.33%`?**  
**Answer:** Because the baseline LLM (`temperature = 0.0`) mostly stayed faithful to whatever flawed or truncated chunks it retrieved! That reproduces the core Case Study 120 paradox live: high faithfulness (`96.67%`) masked terrible correctness (`23.33%`).

**Q25. Why did you set LLM temperature to `0.0` and use SHA-256 caching?**  
**Answer:** `temperature = 0.0` minimises stochastic variance so pension answers stay deterministic and grounded. SHA-256 caching in `llm_cache.json` and `eval_cache.json` makes experiments reproducible and keeps free-tier Gemini API usage low.

**Q26. How do you ensure API keys are never leaked?**  
**Answer:** All credentials live exclusively in `.env` (listed in `.gitignore`), never hardcoded in Python scripts, reports, or GitHub commits; our Step 14 QA script scans every file in the repository to verify zero key leakage.

**Q27. Why did you use `fastembed` (`all-MiniLM-L6-v2` ONNX) instead of PyTorch `sentence-transformers`?**  
**Answer:** Under local disk constraints (`~1.1 GiB` free), PyTorch could not fit cleanly, whereas `fastembed` runs the exact same `sentence-transformers/all-MiniLM-L6-v2` 384-dimensional embedding model locally and free via lightweight ONNX Runtime.

**Q28. What is the difference between `eval_cache.json` and `llm_cache.json`, and how did you prevent stale calibration scores?**  
**Answer:** `llm_cache.json` caches raw RAG answers keyed on `(system_prompt, user_prompt, temperature, model)`. `eval_cache.json` caches judge/faithfulness evaluations, and we clear/re-key whenever `CORRECTNESS_JUDGE_SYSTEM` changes, ensuring Baseline and Improved are always scored with the identical calibrated judge.

**Q29. What happens in your Streamlit app if the Gemini API quota runs out during a live demo?**  
**Answer:** Page 1 (`Ask the Helpdesk`) defaults to **Cached Golden Question** mode, which loads all 30 pre-evaluated Baseline and Improved comparisons offline with zero API calls, while Pages 2 and 3 run Part A What-If calculations and Part B charts completely locally.

**Q30. What are the main limitations of this project and what would you build next?**  
**Answer:** In Part A, the `49` unfaithful-incorrect answers lack a root-cause breakdown and `262` faithful-correct answers were not audited. In Part B, `14` short synthetic circulars allow whole-document chunking, whereas a production system with 50-page PDFs would need hierarchical parent-child chunking, automated date extraction from natural-language queries, and periodic human audits of the unfaithful-incorrect cell.
