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
| 🎯 **World-adaptive RL** | The LLM proposes actions; a small tabular Q-learning policy (reward-driven) re-ranks and selects what actually executes, so behaviour **adapts to the world** over time without touching the black-box LLM weights. |
| 🌐 **Voxel substrate** | Movement and `eat` now check the `.npz` voxel world (`world_voxel_hires.npz`): unwalkable terrain blocks movement and feeds negative RL reward, food voxels enable eating, and a terrain summary is injected into the LLM's perception. |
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

### Live dashboard

Open the world and watch the LLM live (served by the same API — no build step):

```powershell
# with the API running:
Invoke-WebRequest http://127.0.0.1:8000/dashboard  # headless check
# then open in a browser:
#   http://127.0.0.1:8000/dashboard
```

The page renders the real 1 km × 1 km voxel world. It has two views:

- **2D Map** — a top-down render (built & cached once from `world_voxel_hires.npz`) with the agent's live position + trail (via an HTML canvas overlay), landmarks, and the known houses from `voxel_meta.json`. Fresh tiles are served by `/map.png`.
- **3D Free Cam** — a Minecraft-like WebGL view (three.js r128 from CDN) that builds the actual buildings as 3D blocks from `/map3d`. Use **left-drag to orbit, wheel to zoom, and `W A S D` + `Space`/`Shift` to fly** (a hand-rolled orbit/fly camera). The agent is a coloured sprite that **walks** between ticks on-screen at **≤ 20 km/h** of real time, oriented by its compass `heading`, and a **thinking bubble** floats above its head showing its latest behavioural message in the world itself.

Both views update every ~1.5 s via `/state` + `/memories`. The panel shows **needs bars** (hunger/energy/social), **PAD mood**, **RL stats**, and a scrolling **thought / speech / outcome** feed. Buttons let you **Step** one cognitive cycle, **Autoplay**, **Reset**, or **chat** with the agent directly from the browser.

The world runs on an **in-world clock & calendar** (starting **08:00 on 2000-01-01**, displayed in the header). A full day (~360 ticks) passes quickly; at **night (20:00–06:00)** the sky darkens, the agent's energy drains slower, and it is nudged to **sleep** — which fully restores energy — while a 🌙 night indicator shows in the dashboard.

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness + active provider/backend |
| GET | `/state` | full agent state (needs, PAD vector, mood, facts) |
| POST | `/tick` | advance one cognitive cycle (also returns the RL reward + policy snapshot) |
| POST | `/chat` | talk to the agent — it feels and remembers you |
| GET | `/memories?limit=20` | recent episodic memory |
| GET | `/rl` | reinforcement-learning stats (updates, total reward, exploration rate, Q-table size) |
| GET | `/world/lookup?x=..&z=..` | probe the `.npz` voxel world at a coordinate (material, walkable, food) |
| GET | `/map.png?scale=1..4` | top-down render of the whole 1 km × 1 km voxel world (surface materials, cached) |
| GET | `/map3d?cell_m=2..8&max_bodies=..` | 3D building bodies (`[x_cell, z_cell, mat, height]`) + material `palette` for the free-cam view |
| GET | `/map-info` | world dimensions, coverage, landmarks, house positions for the dashboard overlay |
| GET | `/dashboard` | live browser dashboard (2D map + 3D free cam, day/night, calendar, thinking box, controls) |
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

- "Learning" = in-context memory + reflected semantic facts + a lightweight tabular RL policy that re-ranks LLM proposals by accumulated world reward. The cloud LLM itself is not gradient-updated (no weights exposed).
- The PAD engine models affect dynamics, not consciousness.
- RL state/actions are coarsely discretised bins; the policy does not reach the expressiveness of full PPO over token logits.
- Walkability uses the **topmost (surface) voxel material** per column (roads/walk/concrete are walkable; building roofs/walls block movement and feed RL negative reward). It is a 2D ground proxy, not full 3D pathfinding.
- Movement is grid-walk simplification; bake NavMesh from walkable IDs `3+4+13` for real pathing.

## Roadmap

- [ ] Multi-agent society (shared DynamoDB namespace per agent)
- [ ] Real pathfinding against the voxel substrate
- [ ] Streaming speech via WebSocket API Gateway
- [ ] Dream-cycle batch consolidation (scheduled Lambda)

MIT License © 2026.
