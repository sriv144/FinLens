# Research Log

Living record of automated improvements made by the Auto-Researcher agent.

## 2026-06-11 — Auto-Researcher v4

**Resume score at start of run:** 68 / 100
- Tech prestige (RAG + FastAPI + Streamlit + ChromaDB + SEC EDGAR): 18/25
- Recency (updated 2026-05-11): 18/25
- Feature completeness (financial document intelligence pipeline): 15/20
- Stars (0): 3/15
- README quality: 14/15

### Implemented on `claude/admiring-davinci-07c8b9`
- **docs: seed RESEARCH_LOG** — establishes the auto-researcher's running memory for this repo. No code changes shipped this run.

### Why not implemented this run
- Token budget went to the higher-scoring repos (AegisQuant, embodied-skill-composer, Autonomous-SRE-Agent), which had clearer polish issues with safer fixes (garbage files, missing CI).
- FinLens is solid but lives in a crowded SEC-EDGAR-RAG genre; the highest-leverage next step is a distinguishing feature (multi-filing diff, agentic question answering across filings, structured KPI extraction with golden-set eval) rather than a generic CI patch.

### Evaluated and skipped
- **Add CI workflow** — reasonable candidate for next run.
- **Switch Anthropic Claude as the default LLM** — needs an evaluation harness over a fixed set of filings before flipping defaults.

### Next-run candidates
- Side-by-side filing diff (10-K year over year) with highlighted KPI deltas.
- Golden-set KPI eval harness (50 known KPIs across 10 filings) reported in README.
- CI workflow with ruff + pytest + a fixture-based RAG smoke test.
- Add a Streamlit screenshot to the README hero section.
- Anthropic Claude as default LLM with offline evaluator comparing OpenAI vs Anthropic on the golden set.
