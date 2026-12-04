# llm-router

LLM gateway with a built-in playground UI — routes generation requests across a fleet of model backends and serves a chat interface for internal use.

## Prerequisites

- Docker
- [uv](https://docs.astral.sh/uv/)
- Python 3.12
- Node >= 22
- [k6](https://k6.io/)

## Quickstart

In separate terminals:

```bash
make services   # start the backend fleet
make ui         # build the playground frontend
make dev        # start the router (serves the API and the UI)
```

Open http://localhost:8000.

Other targets:

```bash
make bench   # run the k6 load harness
make e2e     # run the Playwright end-to-end UI tests
```

## API

| Method | Path                                       | Description                              |
|--------|---------------------------------------------|-------------------------------------------|
| POST   | `/v1/generate`                               | Forward a single prompt to the backend fleet |
| POST   | `/v1/chat`                                   | Send a message to a conversation and get a reply |
| GET    | `/v1/info`                                   | App name, version, available models, and cache stats |
| GET    | `/v1/conversations?q=`                       | List conversations, optionally filtered by title |
| POST   | `/v1/conversations`                          | Create a conversation |
| PATCH  | `/v1/conversations/{id}`                     | Rename and/or pin/unpin a conversation |
| DELETE | `/v1/conversations/{id}`                     | Delete a conversation |
| GET    | `/v1/conversations/{id}/messages?limit=&before=` | List messages in a conversation, with optional pagination |
| GET    | `/v1/conversations/{id}/export`              | Download the conversation as a markdown transcript |

## Response cache

`/v1/generate` caches successful (200) upstream completions in memory, keyed by the exact `prompt` + `max_tokens`. Concurrent identical requests share one upstream call while that call is younger than `LLM_CACHE_COALESCE_MAX_S`. `/v1/chat` is not cached. `/v1/generate` reports the outcome in an `x-cache` response header (`hit`, `coalesced`, `miss`, `bypass`) and `/v1/info` returns counters under `cache`.

| Env var                 | Default | Meaning                                       |
|-------------------------|---------|-----------------------------------------------|
| `LLM_CACHE_MAX_ENTRIES` | `1024`  | LRU bound on cached completions; `0` disables |
| `LLM_CACHE_TTL_S`       | `300`   | Seconds a cached completion stays valid       |
| `LLM_CACHE_COALESCE_MAX_S` | `5`  | A request only joins an in-flight identical call younger than this; older ones are treated as stalled |

## Layout

- `app/` — FastAPI gateway: generate/chat/info routes, conversation store, markdown export, request logging middleware
- `bench/` — k6 load test script and weighted workload
- `docker-compose.yml` — backend fleet service definitions
- `frontend/` — React + TypeScript playground UI (Vite, Vitest, Testing Library, Playwright)
- `Makefile` — `make services` / `make ui` / `make dev` / `make bench` / `make e2e`
- `pyproject.toml` — Python project and dependencies (uv)
- `scripts/` — helper scripts (e2e stack bootstrap)
- `tests/` — backend unit tests (pytest)
- `uv.lock` — locked Python dependencies
