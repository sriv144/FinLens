# Research Log

This log tracks autonomous-research / auto-improvement passes over the
repository. Each entry records what was scored, what was implemented,
and what was deliberately skipped, so future runs can avoid re-doing
work that has already shipped.

## 2026-06-02 — Auto-Researcher v4

### Resume-worthiness score at start of run

`79 / 100` — ranked #4 of 6.

Breakdown:

- Tech stack prestige: 20 / 25 — Parent-child chunking, HyDE query
  expansion, cross-encoder reranking, table-aware retrieval, and
  deterministic KPI extraction is a strong RAG stack.
- Commit recency: 19 / 25.
- Feature completeness: 18 / 20 — EDGAR ingestion, Q&A, YoY compare,
  metrics, Excel export, Streamlit UI, FastAPI backend with Swagger.
- Stars / visibility: 8 / 15.
- README quality: 14 / 15 — Clear API surface, example calls, test
  instructions, configuration table.

### Implemented on branch `claude/admiring-davinci-MN9a4`

- **ci: add `.github/workflows/ci.yml`.** Installs requirements,
  runs the `python -m compileall backend frontend tests` syntax pass
  exactly as documented in the README, and runs the unittest suite
  as an advisory step on Python 3.11 and 3.12. The unittest step is
  `continue-on-error: true` because the suite can reach the NVIDIA
  chat endpoint and SEC EDGAR; making CI hard-fail on transient
  external dependencies would generate false alarms.
- **docs: seed this `RESEARCH_LOG.md`.**

### Evaluated and skipped

- Making the unittest run a required CI gate. Skipped because the
  tests are not fully hermetic — they depend on `NVIDIA_API_KEY`
  and `EDGAR_USER_AGENT` and can hit the live NVIDIA / EDGAR
  endpoints. Queued behind a refactor that injects mocks.
- Adding `ruff` / `mypy`. Skipped to keep this commit additive only.
- Migrating the LLM client from the NVIDIA-hosted OpenAI-compatible
  endpoint to Claude. Skipped — same rationale as the SRE repo:
  changing the runtime LLM is a deliberate PR, not an auto edit.
- Touching any `backend/` or `frontend/` code. Skipped.

### Candidates for next run

1. Refactor the LLM service to use the Anthropic Claude SDK with
   prompt caching for the parent-child retrieval prompts; HyDE
   prompts in particular are a great cache fit.
2. Add a fully-mocked unit-test path so the unittest step in CI can
   become a required gate.
3. Containerize: Dockerfile for the FastAPI backend, a separate
   Streamlit Dockerfile, and a `docker-compose.yaml` that wires them
   together with a persistent Chroma volume.
4. Add a small evaluation harness comparing HyDE on / off and
   reranker on / off across a fixed set of SEC questions, published
   as a Markdown report.
5. README screenshots / GIF of the Streamlit UI to lift visibility
   score.
