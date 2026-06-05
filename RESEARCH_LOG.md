# Research Log

This file tracks Auto-Researcher passes against this repository: what was
implemented, what was evaluated and skipped, and what is queued for next run.

## 2026-06-05 — Auto-Researcher v4

**Resume score at start of run:** 69 / 100

FinLens already has one of the most polished READMEs in the portfolio
(6.7kb, full API table, tested quick-start, configuration matrix) and a
real unittest suite under `tests/`. The two visible gaps were a missing
LICENSE and no CI workflow. Both were added safely without touching
production code.

### Implemented (branch `claude/admiring-davinci-eZfYm`)

- `LICENSE` (MIT) so the repo is legally usable / forkable.
- `.github/workflows/ci.yml`:
    - **ruff** `E9,F63,F7,F82` over `backend/`, `frontend/`, `tests/` for
      real syntax and undefined-name bugs.
    - `python -m compileall` belt-and-braces import-time smoke check.

### Why this was prioritized

LICENSE + CI signal are the two universal trust markers reviewers scan
for first. Zero behavior changes, zero new runtime dependencies. The
existing unittest suite uses FastAPI's `TestClient` and depends on the
NVIDIA API client behavior — wiring those into CI without a fake
transport would produce a flaky red badge, so this run keeps CI to
static checks that pass deterministically.

### Evaluated and skipped

- **Run unittest in CI.** `tests/test_app.py` hits embedding / LLM /
  EDGAR paths that need real network and an `NVIDIA_API_KEY`. Adding it
  without service stubs guarantees a red badge. Deferred until a
  `tests/conftest.py` injects fakes for the NVIDIA client and EDGAR fetcher.
- **Add a Dockerfile / docker-compose.** Real value, but the backend
  uses sentence-transformers + a cross-encoder — baking those into an
  image is a non-trivial size decision (ship the models or download at
  boot?). Deferred to a dedicated branch.
- **Add an Anthropic provider option alongside NVIDIA.** Touches
  `backend/services/llm.py` and the prompt contract. Skipped here — not
  safe to ship blind.

### Candidates for next run

1. Wire unittest into CI behind a `tests/conftest.py` that mocks the
   NVIDIA client and EDGAR transport so the suite runs hermetically.
2. Add a `Dockerfile` for `backend/` plus a `docker-compose.yml`
   running backend + Streamlit frontend + a persistent Chroma volume.
3. Add an Anthropic provider behind `LLM_PROVIDER` env var; keep NVIDIA
   as the default to avoid breaking existing deployments.
4. Add a screenshot of the Streamlit dashboard to the README.
