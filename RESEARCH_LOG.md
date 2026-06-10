# FinLens — Auto-Researcher Log

A cumulative record of automated research + implementation passes on this
repository. Each entry captures what was evaluated, what shipped, and what
was deferred so that future runs avoid duplicating work.

## 2026-06-10 — Auto-Researcher v4

**Resume-worthiness score at start of run:** 72 / 100
(tech 18, recency 22, completeness 14, stars 6, README 12)

**Branch:** `claude/admiring-davinci-0tcsmd`

### Implemented

- Seeded this `RESEARCH_LOG.md` so future automated passes can avoid
  duplicating work.

### Why this repo was not selected for code changes this run

FinLens placed 4th of 6 on resume-worthiness this pass. The top three
(AegisQuant, Embodied Skill Composer, Autonomous SRE Agent) received
the single high-leverage shipping improvement this run — a first-time
GitHub Actions CI pipeline — because they had a richer existing test
surface to convert into a green badge.

FinLens itself is a clean repo (FastAPI + Streamlit + RAG + SEC EDGAR
pipeline + Excel exports) and is a credible next-pass target.

### Evaluated and deliberately deferred

- **CI workflow (ruff + pytest).** Strong candidate. The `tests/`
  directory exists; an additive workflow would be safe. Deferred only
  on token-budget grounds this pass.
- **README polish:** a screenshot of the Streamlit dashboard, a
  one-paragraph "what makes this different from other SEC RAG demos"
  section, and a Mermaid architecture diagram. High visual-impact,
  zero runtime risk.
- **Anthropic Claude integration** as the default LLM for KPI
  extraction and citation grounding. Currently the RAG pipeline is
  not wired to a documented Claude path.
- **Cached-document layer** so re-querying the same 10-K does not
  re-embed. ChromaDB persistence is already declared in topics.

### Next-run candidates (priority order)

1. Add `.github/workflows/ci.yml` (ruff report-only + pytest strict
   against `tests/`).
2. Add a Mermaid architecture diagram + Streamlit screenshot to
   `README.md`.
3. Add an Anthropic Claude provider in `backend/` selectable via env
   var, parallel to whatever LLM is currently in use.
4. Persistent ChromaDB volume with a TTL-based eviction policy.
