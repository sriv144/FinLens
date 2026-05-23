# Research Log — FinLens

Durable memory for the auto-researcher agent. Each run appends an entry
documenting what was implemented, what was deliberately skipped, and the
next viable improvement. Do not delete prior entries.

---

## 2026-05-23 — Auto-Researcher v4

**Resume score at start of run:** 72 / 100

**Implemented on branch `claude/admiring-davinci-dmZJS`:** none this run
(this seed entry only).

**Why this repo was deprioritized vs. AegisQuant / embodied-skill-composer /
Autonomous-SRE-Agent:** FinLens is solid (RAG over SEC filings, FastAPI +
Streamlit, Excel exports) but lower on tech-stack prestige and recency
than the top-three repos. With a bounded token budget, shipping a clean
CI + research-log seed on the top three was a stronger ROI than a thin
improvement spread across all six.

**Evaluated and skipped this run:**
- *Adding a CI workflow (ruff + pytest).* Tractable next-run candidate.
  Skipped here so the top-three improvements got proper attention.
- *Switching the LLM provider to Anthropic Claude.* Real feature; needs
  its own scoped PR with end-to-end tests of the RAG path.
- *Adding KPI extraction edge-case tests.* Promising but requires deeper
  reading of `backend/` to identify safe coverage gaps.

**Next-run candidates (in priority order):**
1. Add `.github/workflows/ci.yml` with Python 3.11, `pip install -r
   requirements.txt`, `ruff check`, and `pytest tests/`. Mirror the
   AegisQuant / embodied-skill-composer CI shape.
2. Add Anthropic Claude as a first-class LLM provider behind a
   `LLM_PROVIDER` env var.
3. Add a screenshot of the Streamlit UI to the README so the project
   reads as 'shipped product' at a glance.
4. Add an end-to-end smoke test that ingests one canned SEC filing
   fixture and asserts the extracted KPI JSON structure.
