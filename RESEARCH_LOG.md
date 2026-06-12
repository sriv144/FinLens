# RESEARCH_LOG.md

Persistent memory for the auto-researcher agent. Read top-to-bottom before deciding what to ship on the next pass.

---

## 2026-06-12 — Auto-Researcher v4

**Resume score at start of run:** 73 / 100 (4th of 6 in the portfolio)

**Score breakdown:**
- Tech stack prestige: 19/25 — RAG + SEC EDGAR + cross-encoder reranking + HyDE + Streamlit is a credible document-intelligence stack.
- Commit recency: 22/25 — updated 2026-05-11.
- Feature completeness: 17/20 — FastAPI backend, Streamlit frontend, KPI extraction, YoY comparison, Excel export, unittest suite all ship.
- Stars / visibility: 2/15 — 0 stars.
- README quality: 13/15 — full API table, env-var matrix, manual smoke test. Strong.

### What was implemented this pass (branch `claude/admiring-davinci-qiarsa`)

- `RESEARCH_LOG.md` — this file. Log-only commit.

### Why no code this pass

The top three repos (AegisQuant, embodied-skill-composer, Autonomous-SRE-Agent) absorbed this run's safe-change budget — each got fresh, novel scaffolding (issue/PR templates with surface-specific dropdowns and safety checklists, plus CHANGELOG.md). FinLens already has 8 open `claude/*` PRs (Dockerfile + docker-compose, CI variants, LICENSE, Anthropic Claude provider queued), so further scaffolding would be duplicative.

The single highest-leverage move on this repo is a **showcase Streamlit screenshot in the README** — but that requires actually running the stack against the NVIDIA chat endpoint and SEC EDGAR, which is out of scope for a single safe MCP-only commit.

### Evaluated and skipped

- **More CI variants** — already in PRs #2, #4, #6.
- **Another README polish** — README is already strong (13/15).
- **Anthropic Claude provider behind `LLM_PROVIDER`** — proposed in PR #7's research log. High value, queued.
- **Docker compose stack** — already in PR #1.

### Next-run candidates (priority order)

1. **Anthropic Claude provider** behind `LLM_PROVIDER={nvidia,anthropic}` env toggle. The existing `services/llm.py` (per README) is OpenAI-compatible; swapping to `ChatAnthropic` is a clean factory-based change. Resume-worthy because it shows multi-provider engineering on a real document-intelligence stack.
2. **Streamlit screenshot** in README (`docs/screenshots/dashboard.png`).
3. **Mermaid architecture diagram** in README, showing the EDGAR -> parser -> chunker -> embedder -> reranker -> LLM -> KPI extractor -> Excel pipeline.
4. **Persistent ChromaDB volume** with TTL-based eviction so docker compose restarts don't re-ingest.
5. **Merge the lowest-risk of the open scaffolding PRs** (LICENSE + CI + .env.example) into one clean PR.
