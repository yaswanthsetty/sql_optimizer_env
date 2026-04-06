---
title: SQL Optimizer Env
emoji: "🤖"
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
pinned: false
---

# SQL Optimizer OpenEnv

Autonomous SQL query optimization and debugging simulator for OpenEnv Round 1.

## Overview

This environment simulates database reliability engineering workflows where an agent must debug, optimize, and submit a fixed SQL query against live SQLite databases across three task levels.

## Project Layout

- `server/app.py`: FastAPI/OpenEnv app and debug endpoints
- `server/environment.py`: Core environment loop and action routing
- `server/database.py`: SQLite temporary DB lifecycle and cost estimation
- `server/tasks.py`: Easy/Medium/Hard tasks with schema and seed generation
- `server/grader.py`: Deterministic final grading and partial dense reward helper
- `server/reward_utils.py`: Reward shaping primitives
- `client.py`: Async/sync HTTP client wrapper
- `inference.py`: Baseline evaluator with strict `[START]/[STEP]/[END]` logs
- `openenv.yaml`: OpenEnv descriptor

## Action Space

| Field | Type | Notes |
|---|---|---|
| command | string | `execute_query`, `explain_query`, `add_index`, `submit_fix` |
| sql | string? | SQL payload for execute/explain/submit |
| table | string? | Used by `add_index` |
| column | string? | Used by `add_index` |

## Observation Space

| Field | Type | Notes |
|---|---|---|
| done | bool | Episode completion flag |
| reward | float? | Accumulated reward |
| metadata | dict | Cost, errors, match count, index tracking |
| task_description | string | Human-readable task details |
| broken_query | string | Initial broken SQL |
| schema_info | string | DDL snapshot |
| last_execution_result | string | Last query result/error preview |
| last_explain_output | string | Last EXPLAIN QUERY PLAN output |
| step_count | int | Current step number |
| last_reward | float | Reward from most recent action |

## API Endpoints

Core OpenEnv contract endpoints:

- `POST /reset`
- `POST /step`
- `GET /state`
- `WS /ws` (persistent session used by OpenEnv `EnvClient`)

Auxiliary endpoints (non-core, provided for convenience/debugging):

- `GET /health`
- `POST /reset_with_task`
- `GET /grade`

## Tasks

- Easy: Broken JOIN in e-commerce aggregation.
- Medium: Correlated subquery rewritten to JOIN + GROUP BY.
- Hard: N+1-style correlated aggregation + missing index requirement.

## Reward Function

Final score is deterministic and clamped to `[0, 1]`:

- `0.4` result-set match (`frozenset(tuple(row))` for set semantics)
- `0.2` proportional cost improvement over baseline
- `0.1` no `SELECT *`
- `0.3/0.2/0.1` step efficiency for `<=3/<=5/<=8`
- `0.0` if syntax error, mismatch, or required hard-task index missing

Dense shaping includes syntax progress, row-match progress, cost improvements, index-scan transition rewards, and repetition penalties.

## Setup (Local)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Seed and run:

```bash
python -c "from server.environment import SQLOptimizerEnvironment as E; e=E(); e.reset(task_level='easy'); print('seeded and ready')"
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

## Docker

```bash
docker build -t sql_optimizer_env -f server/Dockerfile .
docker run -d -p 8000:8000 -e SQL_TASK=easy sql_optimizer_env
```

## Baseline Inference

```bash
# Required variables
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o-mini"
export HF_TOKEN="your_token"  # or OPENAI_API_KEY

python inference.py
```

The script prints only strict tags:

- `[START] task=... env=sql_optimizer model=...`
- `[STEP] step=... action=... reward=... done=... error=...`
- `[END] success=... steps=... score=... rewards=...`

## OpenEnv Validation

```bash
openenv validate
```

## Baseline Scores

Fill after running `python inference.py` against your deployed environment.

- Easy: _TBD_
- Medium: _TBD_
- Hard: _TBD_

## HF Space

Public URL: _TBD_

## Reproducibility

- Deterministic random seeds are used for synthetic data generation.
- Gold grading is stateless and idempotent.
- EXPLAIN plan parsing and cost estimation are deterministic.
