# VietPulse: Mining Actionable Public Feedback from Vietnamese Online Media

**Course:** IT4142E — Introduction to Data Science (HUST, 2026.1) — **Group 10**

## Practical Problem Solved
When Vietnamese online newsrooms (e.g., VnExpress) or content channels publish dozens of articles and videos on major public topics (traffic regulation, education reform, AI & IT employment, housing & fraud), thousands of reader comments accumulate across scattered threads. Editors, journalists, and researchers struggle to systematically extract:
- Which **concrete problems and pain points** readers repeatedly report,
- Which **actionable suggestions/solutions** readers propose,
- Which **unanswered questions** require follow-up reporting,
without drowning in casual chatter or losing valid complaints just because a reader used harsh phrasing.

**VietPulse** solves this end-to-end as an information-extraction and public-feedback mining web system:
1. **Orthogonal 2-Axis Annotation & Classification:**
   - **Axis 1 (Primary — Information Value & Role):** `0: Non-informative / Casual`, `1: Problem / Pain-Point Report`, `2: Actionable Suggestion`, `3: Question / Info Need`, `4: Experience / Argument`.
   - **Axis 2 (Auxiliary — Tone Filter):** `0: Civil` vs. `1: Hostile / Toxic` (kept independent so harsh comments that report real problems can still be analyzed rather than blindly discarded).
2. **Adaptive Sub-Issue Discovery & Utility Ranking:** Filters out casual chatter, automatically selects optimal cluster count `k*` via TF-IDF Silhouette maximization, and ranks representative quotes by **Information Utility** rather than raw likes alone.
3. **Rigorous Non-Circular Evaluation:** Evaluates strictly on **disjoint held-out Gold Benchmark posts**, reports **6-rater Fleiss' Kappa**, **200-seed Monte Carlo Random baselines**, and verifies generalization using **pure bag-of-words TF-IDF/LSA without hand-crafted lexicons**.

## Quickstart

### 1. Run End-to-End Pipeline
```bash
python run_pipeline.py
```

### 2. Launch Interactive Web Application
- **Option A — Zero-Install Local Web App (runs immediately with standard Python):**
```bash
python web_app.py
```
Open `http://127.0.0.1:8080` in your browser.

- **Option B — Streamlit Web App (for Streamlit Community Cloud):**
```bash
pip install -r requirements.txt
streamlit run app.py
```

### 3. Run Automated Verification Suite
```bash
python -m unittest discover -s tests -v
```
