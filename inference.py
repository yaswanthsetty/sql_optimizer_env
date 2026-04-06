from __future__ import annotations

import json
import os
import re
from typing import Any

from openai import OpenAI

from client import SQLOptimizerClient
TASKS = ["easy", "medium", "hard"]
TASK_MAX_STEPS = {"easy": 10, "medium": 12, "hard": 15}


def parse_llm_response(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if not raw:
        return {"command": "execute_query", "sql": ""}

    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json|sql)?", "", raw).strip()
        raw = re.sub(r"```$", "", raw).strip()

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    code_match = re.findall(r"```(?:sql)?\n(.*?)```", text or "", flags=re.S | re.I)
    if code_match:
        return {"command": "execute_query", "sql": code_match[0].strip()}

    return {"command": "execute_query", "sql": raw}


def _prompt(obs: dict[str, Any]) -> str:
    return (
        "You are optimizing SQL in a live SQLite environment. Reply with JSON only.\n"
        "Format: {\"command\":\"execute_query|explain_query|add_index|submit_fix\",\"sql\":\"...\",\"table\":null,\"column\":null}.\n"
        "Task description:\n"
        f"{obs.get('task_description','')}\n\n"
        "Schema:\n"
        f"{obs.get('schema_info','')}\n\n"
        "Broken query:\n"
        f"{obs.get('broken_query','')}\n\n"
        "Last execution result:\n"
        f"{obs.get('last_execution_result','')}\n\n"
        "Last explain output:\n"
        f"{obs.get('last_explain_output','')}\n\n"
        f"Step count: {obs.get('step_count',0)}\n"
        f"Last reward: {obs.get('last_reward',0.0)}\n"
        "Prioritize correctness first, then reduce scan-heavy plans."
    )


def _error_from_obs(obs: dict[str, Any]) -> str | None:
    result = str(obs.get("last_execution_result", ""))
    if result.startswith("SQLiteError:"):
        return result.replace("\n", " ")
    return None


def run() -> int:
    api_base_url = os.getenv("API_BASE_URL")
    model_name = os.getenv("MODEL_NAME", "")
    base_lower = (api_base_url or "").lower()
    if "huggingface" in base_lower or "router" in base_lower:
        token = os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY")
    elif "openai.com" in base_lower:
        token = os.getenv("OPENAI_API_KEY") or os.getenv("HF_TOKEN")
    else:
        token = os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY")
    env_url = os.getenv("ENV_BASE_URL", "http://127.0.0.1:8000")
    max_tokens = 512 if "/" in model_name else 300

    llm_client = OpenAI(base_url=api_base_url, api_key=token) if api_base_url and token and model_name else None

    try:
        env_context = SQLOptimizerClient(env_url).sync()
        env_context.connect()
    except Exception as exc:
        connect_error = str(exc).replace("\n", " ")
        for task in TASKS:
            print(f"[START] task={task} env=sql_optimizer model={model_name}")
            print(f"[STEP] step=1 action=execute_query reward=-0.10 done=true error={connect_error}")
            print("[END] success=false steps=1 score=0.00 rewards=-0.10")
        return 0

    with env_context as env:
        for task in TASKS:
            rewards: list[float] = []
            success = False
            steps_used = 0
            print(f"[START] task={task} env=sql_optimizer model={model_name}")

            try:
                obs_result = env.reset(task_level=task)
                obs_obj = obs_result.observation.model_dump()

                for step in range(1, TASK_MAX_STEPS[task] + 1):
                    action: dict[str, Any] = {"command": "execute_query", "sql": ""}
                    action_error: str | None = None

                    if llm_client is None:
                        action_error = "llm_unavailable"
                    else:
                        try:
                            completion = llm_client.chat.completions.create(
                                model=model_name,
                                temperature=0.2,
                                max_tokens=max_tokens,
                                messages=[
                                    {"role": "system", "content": "Return strict JSON only."},
                                    {"role": "user", "content": _prompt(obs_obj)},
                                ],  # type: ignore[arg-type]
                            )
                            response_text = completion.choices[0].message.content or ""
                            action = parse_llm_response(response_text)
                        except Exception as exc:
                            action_error = str(exc).replace("\n", " ")

                    action_command = str(action.get("command", "execute_query"))
                    action_sql = action.get("sql") if isinstance(action.get("sql"), str) else ""
                    action_table = action.get("table") if isinstance(action.get("table"), str) else None
                    action_column = action.get("column") if isinstance(action.get("column"), str) else None

                    try:
                        step_result = env.step(
                            {
                                "command": action_command,
                                "sql": action_sql,
                                "table": action_table,
                                "column": action_column,
                            }
                        )
                        obs_obj = step_result.observation.model_dump()
                        reward = float(obs_obj.get("last_reward", 0.0))
                        done = bool(obs_obj.get("done", False))
                        err = action_error or _error_from_obs(obs_obj)
                    except Exception as exc:
                        reward = -0.1
                        done = False
                        err = action_error or str(exc).replace("\n", " ")

                    steps_used = step
                    rewards.append(reward)
                    done_str = "true" if done else "false"
                    err_str = "null" if err is None else err
                    print(
                        f"[STEP] step={step} action={action_command} reward={reward:.2f} "
                        f"done={done_str} error={err_str}"
                    )

                    if done:
                        success = True
                        break
            except Exception as exc:
                steps_used = 1
                rewards.append(-0.1)
                error_text = str(exc).replace("\n", " ")
                print("[STEP] step=1 action=execute_query reward=-0.10 done=true error=" + error_text)
            finally:
                try:
                    score = float(env.grade())
                    score = max(0.0, min(1.0, score))
                except Exception:
                    score = max(0.0, min(1.0, sum(rewards)))
                rewards_str = ",".join(f"{r:.2f}" for r in rewards)
                print(
                    f"[END] success={'true' if success else 'false'} steps={steps_used} "
                    f"score={score:.2f} rewards={rewards_str}"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
