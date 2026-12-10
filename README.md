# Case Study 120: Mahanadi Coalfields Pension Trust — RAG Faithfulness vs. Correctness Analysis

**Course:** LLMs, RAG & Agentic AI (CO5)  
**Program:** B.Tech CAC (Computer Science and Engineering), Third Year, Semester V  
**College / University:** ITM Skills University  
**Student:** Soham Ahirrao (Roll No. `150096724095`, Division: Jensen Huang)  
**Project Type:** Individual  

---

## Overview

This repository implements the complete end-to-end solution for **Case Study 120 (Mahanadi Coalfields Pension Trust)**:

- **Part A (`part_a_analysis/`):** Deterministic Python verification of Tables 140.1 and 140.2, rate and conditional-probability calculations (Task 140.1), quadrant interpretation (Task 140.2), cause-to-fix mapping (Task 140.3), before/after revised 2 x 2 estimation and sensitivity analysis (Task 140.4), monthly monitoring plan (Task 140.5), and publication-quality figures (`outputs/figures/`).
- **Part B (`part_b_demo/`):** A working RAG helpdesk demonstration on a **synthetic, fictional** pension corpus created specifically for academic demonstration, reproducing the baseline failures and measuring all five targeted fixes (including an agentic self-check loop), automated evaluation, judge calibration, and ablation.
- **Interactive App (`app/`):** A local Streamlit web application (`app/app.py`) with three pages: Ask the Helpdesk, Case Study Analysis (Part A with live what-if sliders), and Evaluation Results (Part B).
- **Report & Viva (`report/`, `viva/`):** Academic project report (`.docx` and `.pdf`) and viva preparation materials.

> **Important Notice:** All Part A calculations strictly use the case study tables (`n = 400`). All Part B circulars, rules, and datasets are **synthetic, created for this project** and must never be conflated with Part A figures or real pension rules.

---

## Project Structure

```text
mahanadi-rag-project/
├── app/                   # Streamlit application (3 pages)
├── outputs/
│   ├── figures/           # 300 dpi matplotlib charts
│   └── tables/            # Integrity logs, CSV tables, checklists
├── part_a_analysis/
│   ├── data.py            # Case study Tables 140.1 & 140.2 + integrity checks
│   ├── analysis.py        # Part A calculations and reference verification
│   └── charts.py          # Figure generation script
├── part_b_demo/
│   ├── corpus/            # Synthetic circulars + metadata.csv
│   ├── questions/         # 30-question synthetic golden set
│   ├── pipeline/          # Baseline and improved RAG pipelines
│   ├── evaluation/        # Automated faithfulness, correctness & calibration
│   └── results/           # Cached JSON/CSV outputs
├── presentation/          # Reserved directory (slides skipped per project scope)
├── report/                # Final DOCX and PDF report
├── viva/                  # Viva Q&A and 2-minute summary
├── .env.example           # Template for local API configuration
├── .gitignore
├── requirements.txt       # Pinned Python dependencies
└── README.md
```

---

## Setup & Reproduction

1. **Install pinned dependencies (Python 3.10+, verified on Python 3.14.3):**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   *(If running directly in an existing Python 3.10+ environment where disk space is constrained, `pip install --no-cache-dir -r requirements.txt` avoids duplicate cache storage.)*

2. **Configure environment variables locally (for live Part B queries):**
   ```bash
   cp .env.example .env
   # Add your Gemini API key (or Ollama settings) to .env; never commit .env
   ```

3. **Run Part A integrity checks and full analysis:**
   ```bash
   PYTHONPATH=. python3 part_a_analysis/data.py
   PYTHONPATH=. python3 part_a_analysis/analysis.py
   ```

4. **Run Part B Baseline RAG and automated evaluation (synthetic dataset):**
   ```bash
   PYTHONPATH=. python3 part_b_demo/pipeline/baseline.py
   PYTHONPATH=. python3 part_b_demo/evaluation/evaluate.py --export-calibration
   ```

5. **Run Part B Improved RAG pipeline and incremental ablation:**
   ```bash
   PYTHONPATH=. python3 part_b_demo/pipeline/improved.py --stages 1 2 3 4 5 --mode both
   ```

6. **Run the three-page Streamlit demo locally:**
   ```bash
   streamlit run app/app.py
   ```
   *(Cached golden-set results load offline with zero API calls; Live Custom Question mode reads `GEMINI_API_KEY` from `.env` locally or from Streamlit Community Cloud `st.secrets` if deployed later.)*

7. **Optional Streamlit Community Cloud Deployment:**
   - Push this repository (excluding `.env`, which is listed in `.gitignore`) to `https://github.com/Soham-bot/Mahanadi-Coalfields-Pension-Trust.git`.
   - In Streamlit Community Cloud, select `app/app.py` as the main file and add `GEMINI_API_KEY` and `GEMINI_MODEL = "gemini-3.5-flash-lite"` under **App Settings → Secrets**.


5. **Run Part B Improved RAG (5 fixes + agentic self-check) and ablation study:**
   ```bash
   PYTHONPATH=. python3 part_b_demo/pipeline/improved.py
   ```
