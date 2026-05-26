# Research Log

This log tracks autonomous-agent improvements (auto-researcher runs).
Each entry records what was implemented, why, what was skipped, and
candidates for future runs.

## 2026-05-26 — Auto-Researcher v4

**Resume score at run start:** 55/100
(FastAPI + RAG + KPI extraction over SEC filings, Streamlit UI,
0 GitHub stars, last commit 2026-05-11)

### Implemented (branch: `claude/admiring-davinci-DU4LA`)
- Bootstrap log entry only. No source changes shipped this run.

### Why deferred
- Token budget this run targeted the top 3 repos by resume score
  (AegisQuant, embodied-skill-composer, Autonomous-SRE-Agent),
  where a small CI addition has outsized recruiter signal.
- FinLens needs a deeper structural read (RAG pipeline, KPI
  extractor boundaries, Streamlit ↔ FastAPI seam) before any
  change can be made safely.

### Next-run candidates
- Read `src/` and the Streamlit + FastAPI surfaces; identify which
  RAG / KPI components are actually exercised by tests.
- Add a CI workflow once test boundaries are understood.
- README upgrade: architecture diagram, sample query output,
  Streamlit screenshots — the project is concrete enough to
  showcase but the current README does not sell it.
- Verify `.env.example` parity with runtime config reads.
- Migrate any non-Anthropic LLM calls to Claude.
