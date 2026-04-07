"""
SQL Optimizer Inference Script
==============================

MANDATORY environment variables (injected by hackathon validator):
    API_BASE_URL    The LiteLLM proxy endpoint for the LLM.
    API_KEY         The API key for the above proxy.
    MODEL_NAME      The model identifier to use for inference.

Optional:
    HF_TOKEN        Alias for API_KEY (fallback).
    OPENAI_API_KEY  Secondary fallback for API key.
    ENV_BASE_URL    URL of the running SQL Optimizer env (default: http://127.0.0.1:8000).

STDOUT FORMAT
The script emits exactly three line types per task:
    [START] task=<task_name> env=<benchmark> model=<model_name>
    [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>
"""
from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Optional

import httpx
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration — read from environment (injected by hackathon validator)
# ---------------------------------------------------------------------------

# PRIMARY: API_KEY is what the hackathon validator injects for the LiteLLM proxy
API_KEY: str = (
    os.getenv("API_KEY")
    or os.getenv("HF_TOKEN")
    or os.getenv("OPENAI_API_KEY")
    or ""
)

API_BASE_URL: str = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME: str = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"
ENV_BASE_URL: str = (os.getenv("ENV_BASE_URL") or "http://127.0.0.1:8000").rstrip("/")

TASKS = ["easy", "medium", "hard"]
TASK_MAX_STEPS = {"easy": 10, "medium": 12, "hard": 15}
BENCHMARK = "sql_optimizer"

# ---------------------------------------------------------------------------
# Logging helpers — emit lines exactly as required by the validator spec
# ---------------------------------------------------------------------------


def log_start(task: str, model: str) -> None:
    print(f"[START] task={task} env={BENCHMARK} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: list[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={rewards_str}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Environment HTTP client — plain httpx calls to the FastAPI server
# ---------------------------------------------------------------------------


class SQLEnvHTTPClient:
    """Thin HTTP wrapper around the FastAPI SQL Optimizer environment."""

    def __init__(self, base_url: str, timeout: float = 60.0) -> None:
        self._base = base_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout)

    def health(self) -> dict:
        return self._client.get(f"{self._base}/health").json()

    def reset(self, task_level: str) -> dict:
        resp = self._client.post(
            f"{self._base}/reset_with_task",
            json={"task": task_level},
        )
        resp.raise_for_status()
        return resp.json()

    def step(self, command: str, sql: Optional[str] = None,
             table: Optional[str] = None, column: Optional[str] = None) -> dict:
        payload: dict[str, Any] = {"command": command}
        if sql is not None:
            payload["sql"] = sql
        if table is not None:
            payload["table"] = table
        if column is not None:
            payload["column"] = column
        resp = self._client.post(f"{self._base}/step", json=payload)
        resp.raise_for_status()
        return resp.json()

    def grade(self) -> float:
        resp = self._client.get(f"{self._base}/grade")
        resp.raise_for_status()
        data = resp.json()
        return float(data.get("score", 0.0))

    def close(self) -> None:
        self._client.close()


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------


def _build_prompt(obs: dict[str, Any]) -> str:
    """Build the user prompt sent to the LLM at each step."""
    return (
        "You are an expert SQL optimizer working in a live SQLite environment.\n"
        "Reply with ONLY a JSON object — no markdown fences, no prose.\n\n"
        "Available commands:\n"
        '  {"command":"execute_query","sql":"<SQL>"}\n'
        '  {"command":"explain_query","sql":"<SQL>"}\n'
        '  {"command":"add_index","table":"<table>","column":"<col>"}\n'
        '  {"command":"submit_fix","sql":"<SQL>"}\n\n'
        f"Task description:\n{obs.get('task_description', '')}\n\n"
        f"Database schema:\n{obs.get('schema_info', '')}\n\n"
        f"Broken query:\n{obs.get('broken_query', '')}\n\n"
        f"Last execution result:\n{obs.get('last_execution_result', '')}\n\n"
        f"Last EXPLAIN output:\n{obs.get('last_explain_output', '')}\n\n"
        f"Step: {obs.get('step_count', 0)}  |  Last reward: {obs.get('last_reward', 0.0):.2f}\n\n"
        "Strategy: Fix the broken query using the action commands above. "
        "Start by executing to see the error, then fix column/join issues, "
        "and call submit_fix once the query is correct."
    )


def _parse_llm_response(text: str) -> dict[str, Any]:
    """Parse LLM response into an action dict."""
    raw = (text or "").strip()
    if not raw:
        return {"command": "execute_query", "sql": ""}

    # Strip markdown fences
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json|sql)?", "", raw).strip()
        raw = re.sub(r"```$", "", raw).strip()

    # Try direct JSON parse
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    # Try extracting JSON object from prose
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(raw[start: end + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    # Fallback: treat entire text as SQL to execute
    return {"command": "execute_query", "sql": raw}


def _get_llm_action(
    llm_client: OpenAI,
    obs: dict[str, Any],
    max_tokens: int = 400,
) -> tuple[dict[str, Any], Optional[str]]:
    """Call the LLM and return (action_dict, error_string_or_None)."""
    try:
        completion = llm_client.chat.completions.create(
            model=MODEL_NAME,
            temperature=0.1,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": "Return strict JSON only. No markdown, no explanation."},
                {"role": "user", "content": _build_prompt(obs)},
            ],
        )
        response_text = completion.choices[0].message.content or ""
        action = _parse_llm_response(response_text)
        return action, None
    except Exception as exc:
        err = str(exc).replace("\n", " ")
        return {"command": "execute_query", "sql": ""}, err


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def run() -> int:
    # Validate required environment variables
    if not API_KEY:
        print(
            "[ERROR] No API key found. Set API_KEY (or HF_TOKEN / OPENAI_API_KEY) "
            "and API_BASE_URL before running.",
            file=sys.stderr,
            flush=True,
        )
        for task in TASKS:
            log_start(task=task, model=MODEL_NAME)
            log_step(1, "execute_query", -0.10, True, "missing_api_key")
            log_end(False, 1, 0.0, [-0.10])
        return 1

    # Initialize OpenAI client pointing to the LiteLLM proxy
    llm_client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    max_tokens = 512 if "/" in MODEL_NAME else 300

    # Connect to the environment
    env = SQLEnvHTTPClient(ENV_BASE_URL)
    try:
        env.health()
    except Exception as exc:
        err_msg = str(exc).replace("\n", " ")
        for task in TASKS:
            log_start(task=task, model=MODEL_NAME)
            log_step(1, "execute_query", -0.10, True, f"env_unreachable: {err_msg}")
            log_end(False, 1, 0.0, [-0.10])
        env.close()
        return 1

    try:
        for task in TASKS:
            rewards: list[float] = []
            success = False
            steps_used = 0
            score = 0.0

            log_start(task=task, model=MODEL_NAME)

            try:
                obs = env.reset(task_level=task)

                for step in range(1, TASK_MAX_STEPS[task] + 1):
                    # Get action from LLM
                    action, llm_error = _get_llm_action(llm_client, obs, max_tokens)

                    cmd = str(action.get("command", "execute_query"))
                    sql = action.get("sql") if isinstance(action.get("sql"), str) else None
                    table = action.get("table") if isinstance(action.get("table"), str) else None
                    col = action.get("column") if isinstance(action.get("column"), str) else None

                    # Execute action in environment
                    step_err: Optional[str] = llm_error
                    reward = -0.10
                    done = False

                    try:
                        obs = env.step(command=cmd, sql=sql, table=table, column=col)
                        reward = float(obs.get("last_reward", 0.0))
                        done = bool(obs.get("done", False))

                        # Surface SQLite errors from observation
                        last_res = str(obs.get("last_execution_result", ""))
                        if last_res.startswith("SQLiteError:") and not step_err:
                            step_err = last_res.replace("\n", " ")
                    except Exception as exc:
                        step_err = str(exc).replace("\n", " ")
                        done = False

                    rewards.append(reward)
                    steps_used = step
                    log_step(step=step, action=cmd, reward=reward, done=done, error=step_err)

                    if done:
                        success = True
                        break

            except Exception as exc:
                steps_used = max(steps_used, 1)
                err_text = str(exc).replace("\n", " ")
                if not rewards:
                    rewards.append(-0.10)
                log_step(1, "execute_query", -0.10, True, err_text)

            finally:
                try:
                    score = env.grade()
                    score = max(0.0, min(1.0, score))
                except Exception:
                    pos_total = sum(r for r in rewards if r > 0)
                    score = max(0.0, min(1.0, pos_total))

                log_end(
                    success=success,
                    steps=steps_used,
                    score=score,
                    rewards=rewards,
                )

    finally:
        env.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
