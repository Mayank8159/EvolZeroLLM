# EvolZero — An Emotional LLM Mind for the EvolZen Voxel World

An LLM-powered agent that **lives inside the [EvolZen](https://github.com/Mayank8159/EvolZeroLLM) 1×1 km voxel universe**, perceives its surroundings, develops **humanlike emotions** (PAD affect model), forms memories, learns durable facts, and acts to satisfy needs — served over **FastAPI**, deployed serverless on **AWS Lambda**.

```
                    ┌──────────────────────────────────────────────┐
   POST /tick ────► │                  MIND (Lambda)               │
   POST /chat       │                                              │
                    │  Perception ──► Appraisal ──► PAD Emotions   │
                    │       ▲              │             │         │
                    │       │              ▼             ▼         │
                    │  World        LLM Decision    Needs       │
                    │  Adapter      (cloud API)   (hunger/...)  │
                    │       │              │             │        │
                    │       ▼              ▼             ▼        │
                    │  voxel_meta.json   Action Exec   Memory ◄──┼── DynamoDB / SQLite
                    └──────────────────────────────────────────────┘
                                        │
                          OpenAI · Anthropic · Groq (pluggable)
```

## How it works

| Subsystem | Mechanism |
|---|---|
| 🌍 **World adapter** | Loads `voxel_meta.json` from the EvolZen substrate when present; falls back to the certified civic legend (hospital, school, market, park, farm belt...). Optionally queries raw `.npz` voxels locally. |
| 👁️ **Perception** | Converts position into symbolic sensor text: zone, nearest landmarks with bearing + distance, nearby houses. |
| ❤️ **Emotions** | PAD model (Pleasure–Arousal–Dominance). Events are appraised into impulses (`ate → +P`, `harsh_words → −P +A −D`), then exponentially decay toward a baseline. A mood label is derived from the circumplex (elated, serene, anxious, dejected...). |
| 🧠 **Decision loop** | Persona system prompt embeds current emotion + needs + surroundings + memories; cloud LLM returns strict JSON `{thought, speech, action}`. Actions: `move`, `go_to`, `explore`, `eat`, `rest`, `idle`. |
| 🕯️ **Memory** | Episodic events (with emotional snapshot) + semantic facts consolidated by periodic LLM reflection every 8 ticks. SQLite locally, DynamoDB on AWS. |
| ⚡ **Serverless** | FastAPI wrapped with Mangum → single Lambda function URL. State survives via DynamoDB, so instances stay stateless. |

## Quickstart (local)

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt

$env:LLM_PROVIDER="mock"          # offline demo brain
python scripts/local_sim.py --ticks 12 --reset --chat "hello friend"
```

Run the API:

```powershell
$env:LLM_PROVIDER="openai"; $env:LLM_API_KEY="sk-..."
uvicorn app.main:app --reload
# open http://127.0.0.1:8000/docs
```

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness + active provider/backend |
| GET | `/state` | full agent state (needs, PAD vector, mood, facts) |
| POST | `/tick` | advance one cognitive cycle |
| POST | `/chat` | talk to the agent — it feels and remembers you |
| GET | `/memories?limit=20` | recent episodic memory |
| POST | `/reset` | wipe mind state |

Example:

```bash
curl -X POST $MIND_URL/tick
curl -X POST $MIND_URL/chat -H "content-type: application/json" \
     -d '{"text": "you look happy today"}'
```

## Deploy to AWS Lambda (SAM)

```bash
sam build
sam deploy --guided --parameter-overrides LlmProvider=openai LlmApiKey=sk-...
```

Creates:

- `evolzero-mind-*` Lambda (arm64, Python 3.11, Function URL, CORS open)
- `evolzero-memory-*` DynamoDB table (on-demand, TTL on episodes)

The output `MindUrl` is your live API.

## Configuration

| Env | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `mock`, `openai`, `anthropic`, `groq`, `compat` |
| `LLM_API_KEY` | — | required for non-mock providers |
| `LLM_MODEL` | per provider | e.g. `gpt-4o-mini`, `claude-3-5-haiku-latest`, `llama-3.1-8b-instant` |
| `STATE_BACKEND` | `local` | `local` (SQLite) or `dynamodb` |
| `TABLE_NAME` | — | required when backend is dynamodb |
| `AGENT_NAME` | `Aria` | persona name |
| `WORLD_META_PATH` | `voxel_meta.json` | drop EvolZen's meta file here for real house data |
| `WORLD_NPZ_PATH` | `world_voxel_hires.npz` | optional raw voxel queries (local only) |

## Tests

```powershell
.\.venv\Scripts\pytest -q
```

Covers emotion math (decay/clamp/labels), action execution rules, memory round-trips, and all HTTP endpoints using the mock brain.

## Honest limits

- "Learning" = in-context memory + reflected semantic facts. No gradient updates or fine-tuning.
- The PAD engine models affect dynamics, not consciousness.
- Movement is grid-walk simplification; bake NavMesh from walkable IDs `3+4+13` for real pathing.

## Roadmap

- [ ] Multi-agent society (shared DynamoDB namespace per agent)
- [ ] Real pathfinding against the voxel substrate
- [ ] Streaming speech via WebSocket API Gateway
- [ ] Dream-cycle batch consolidation (scheduled Lambda)

MIT License © 2026.
