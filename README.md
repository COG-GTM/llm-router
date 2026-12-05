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
| GET    | `/v1/info`                                   | App name, version, and available models |
| GET    | `/v1/upstream/stats`                         | Request, hedge, and failover counters for the backend pool |
| GET    | `/v1/conversations?q=`                       | List conversations, optionally filtered by title |
| POST   | `/v1/conversations`                          | Create a conversation |
| PATCH  | `/v1/conversations/{id}`                     | Rename and/or pin/unpin a conversation |
| DELETE | `/v1/conversations/{id}`                     | Delete a conversation |
| GET    | `/v1/conversations/{id}/messages?limit=&before=` | List messages in a conversation, with optional pagination |
| GET    | `/v1/conversations/{id}/export`              | Download the conversation as a markdown transcript |

## Upstream routing and hedging

Each request goes to the replica with the lowest median recent latency x (requests in flight + 1); an idle replica with no sample in the last 5 s is probed. If an attempt has not answered after `HEDGE_DELAY_MS`, the same request is also sent to the best replica not yet tried and the first answer wins; the slower attempts are cancelled. An attempt that fails (transport error, 429 or 5xx) is replaced immediately.

| Variable             | Default | Meaning |
|----------------------|---------|---------|
| `HEDGE_DELAY_MS`     | `300`   | Wait before sending the request to another replica (minimum 5 ms) |
| `HEDGE_MAX_ATTEMPTS` | `3`     | Attempts per request including the first; `1` restores single-attempt behaviour |
| `HEDGE_BUDGET_RATIO` | `0.6`   | Average extra attempts (hedges and failovers) allowed per request; none are sent once it is spent. Unspent budget accumulates up to 10 attempts, and the pool starts with 10 |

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
