from __future__ import annotations

import json
import os
import re
from typing import Any

from openai import OpenAI

from client import SQLOptimizerClient
from models import SQLAction


TASKS = ["easy", "medium", "hard"]
TASK_MAX_STEPS = {"easy": 10, "medium": 12, "hard": 15}


def parse_llm_response(text: str) -> SQLAction:
    raw = (text or "").strip()
    if not raw:
        return SQLAction(command="execute_query", sql="SELECT 1;")

    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json|sql)?", "", raw).strip()
        raw = re.sub(r"```$", "", raw).strip()

    try:
        parsed = json.loads(raw)
        return SQLAction.model_validate(parsed)
    except Exception:
        pass

    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            return SQLAction.model_validate(parsed)
        except Exception:
            pass

    code_match = re.findall(r"```(?:sql)?\n(.*?)```", text or "", flags=re.S | re.I)
    if code_match:
        return SQLAction(command="execute_query", sql=code_match[0].strip())

    return SQLAction(command="execute_query", sql=raw)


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
    if (api_base_url or "").lower().find("openai.com") >= 0:
        token = os.getenv("OPENAI_API_KEY") or os.getenv("HF_TOKEN")
    else:
        token = os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY")
    env_url = os.getenv("ENV_BASE_URL", "http://127.0.0.1:8000")

    if not api_base_url or not token or not model_name:
        return 1

    client = OpenAI(base_url=api_base_url, api_key=token)
    env = SQLOptimizerClient(env_url).sync()

    for task in TASKS:
        rewards: list[float] = []
        print(f"[START] task={task} env=sql_optimizer model={model_name}")

        obs_obj = env.reset_with_task(task)
        success = False
        steps_used = 0

        for step in range(1, TASK_MAX_STEPS[task] + 1):
            obs = obs_obj.model_dump()
            completion = client.chat.completions.create(
                model=model_name,
                temperature=0.2,
                max_tokens=300,
                messages=[
                    {"role": "system", "content": "Return strict JSON only."},
                    {"role": "user", "content": _prompt(obs)},
                ],
            )
            response_text = completion.choices[0].message.content or ""
            action = parse_llm_response(response_text)
            obs_obj = env.step(action)
            steps_used = step

            reward = float(obs_obj.last_reward)
            rewards.append(reward)
            err = _error_from_obs(obs_obj.model_dump())
            done_str = "true" if obs_obj.done else "false"
            err_str = "null" if err is None else err
            print(
                f"[STEP] step={step} action={action.command} reward={reward:.2f} "
                f"done={done_str} error={err_str}"
            )

            if obs_obj.done:
                success = True
                break

        try:
            score = env.grade()
        except Exception:
            score = sum(rewards)
            score = max(0.0, min(1.0, score))

        rewards_str = ",".join(f"{r:.2f}" for r in rewards)
        print(f"[END] success={'true' if success else 'false'} steps={steps_used} score={score:.2f} rewards={rewards_str}")

    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
