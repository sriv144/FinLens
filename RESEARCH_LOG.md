# Research Log

This file tracks autonomous improvements made by the Auto-Researcher agent.
Each entry records what was implemented, what was evaluated and skipped,
and candidates queued for the next run, so we never repeat work.

## 2026-06-09 — Auto-Researcher v4

**Resume-worthiness score at start of run:** 70/100

**Branch:** `claude/admiring-davinci-rj6hm9`

### Implemented this run
- `.github/workflows/ci.yml` — first CI workflow. Deliberately conservative: installs `requirements.txt`, runs `ruff check .` in advisory mode, then `python -m compileall -q backend frontend tests` to catch import / syntax regressions. Does **not** invoke the unittest suite because the README documents that real ingestion/query paths require `NVIDIA_API_KEY` and `EDGAR_USER_AGENT` — a green CI signal needs to mean "safe to merge," not "flaky against external APIs."
- `RESEARCH_LOG.md` — seeded so future agent runs have memory of what's been tried.

### Why these were prioritized
- FinLens has a polished README, .env.example, and tests, but no CI. The cheapest credible badge is import-correctness on every push, which is also exactly the failure mode the maintainer is most likely to introduce while moving fast on retrieval / parsing code.
- Risk is low: nothing in CI hits the real LLM or EDGAR.

### Evaluated and skipped
- Running the full unittest suite (`python -m unittest discover -s tests`) — the test code may reach into LLM/EDGAR services without mocks. Needs a code-reading pass first before being safe to gate PRs on.
- README polish — already covers highlights, tech stack, API surface, example calls, configuration, and a manual smoke checklist. Hard to improve without churn.
- Dockerfile / docker-compose — high resume value but the backend + frontend split + ChromaDB on disk needs a deliberate volume layout.

### Next-run candidates
1. Audit `tests/test_app.py` for external calls; if fully mockable, promote CI from compileall to `python -m unittest discover -s tests`.
2. Add a `Dockerfile` + `docker-compose.yml` for one-command local up (backend + Streamlit + ChromaDB volume).
3. Add an example notebook / GIF of the Streamlit YoY-comparison flow to the README.
4. Pin `requirements.txt` minor versions to make CI deterministic.
