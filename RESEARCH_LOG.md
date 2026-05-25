# Research Log

A running record of auto-researcher passes against this repo.

## 2026-05-25 -- Auto-Researcher v4

**Resume score at start:** 78/100. Substantive backend + frontend split,
good README, a full test suite. Loses points on onboarding friction
(README's only path was two terminals + venv), no Docker, no CI, no
license.

**Implemented on branch `claude/admiring-davinci-FVAfQ`:**

- `Dockerfile`: python:3.11-slim base, build-essential for PyMuPDF /
  lxml wheels, single-image strategy (the same image runs backend or
  frontend depending on the compose command).
- `docker-compose.yml`: backend on :8000 with a `/health` healthcheck,
  frontend depends_on backend `service_healthy`, shared named volume
  for `chroma_db/` and `uploads/` so vector DB state survives restarts.
- `.dockerignore` to keep image small (excludes chroma_db, uploads,
  caches, .git).
- `.github/workflows/ci.yml`: runs the unittest suite plus a docker
  build job that gates on tests passing.
- MIT `LICENSE`.
- Seeded `RESEARCH_LOG.md`.

**Why this was prioritized:** Onboarding friction was the single biggest
drag. `docker compose up` is the standard expectation for a
dual-process FastAPI + Streamlit app; without it reviewers bounce.

**Evaluated and skipped:**

- Migrating LLM provider from NVIDIA NIM to Anthropic Claude: would
  touch the entire `services/llm.py` surface plus tests and rerankers.
  Higher risk than this pass should carry.
- Adding eval harness with RAGAS metrics on a fixed 10-K corpus: real
  feature work, but requires fixtures and a corpus that aren't checked
  in. Better as a dedicated `eval/` pass.
- Rewriting tests to use pytest-style: the existing unittest suite is
  fine and reorganization buys nothing measurable.

**Next-run candidates:**

- RAGAS eval harness with checked-in fixtures.
- Provider abstraction (NVIDIA / Claude / OpenAI) gated by env.
- A `make` target wrapping the compose + ingest flow.
- Frontend: cache `/documents` so reranker doesn't re-warm on every
  page nav.
