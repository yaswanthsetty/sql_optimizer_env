from __future__ import annotations

import logging
import os
import re
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from openenv.core.env_server import Environment
except Exception:  # pragma: no cover
    from core.env_server import Environment

from models import SQLAction, SQLObservation, SQLState
from server.database import (
    compute_cost_estimate,
    create_temp_db,
    get_gold_result,
    init_db_for_task,
    schema_info,
)
from server.grader import final_grade, partial_reward, strict_score
from server.reward_utils import (
    cost_improvement,
    index_benefit,
    repetition_penalty,
    row_match_progress,
    syntax_progress,
)
from server.tasks import get_task


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def _safe_ident(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", name)


class SQLOptimizerEnvironment(Environment):
    SUPPORTS_CONCURRENT_SESSIONS = False

    def __init__(self) -> None:
        super().__init__()
        self._task_level = os.getenv("SQL_TASK", "easy").lower()
        self._episode_id = ""
        self._task: Dict[str, Any] = {}
        self._db_path: str = ""
        self._conn: Optional[sqlite3.Connection] = None
        self._master_paths: Dict[str, str] = {}
        self._step_count = 0
        self._accumulated_reward = 0.0
        self._last_reward = 0.0
        self._last_execution_result = ""
        self._last_explain_output = ""
        self._last_error = ""
        self._history: list[dict] = []
        self._indexes_created: list[str] = []
        self._baseline_cost = 0.0
        self._current_cost = 0.0
        self._done = False
        self._final_score = 0.0
        self._gold_result: tuple[tuple, ...] = tuple()
        self._explain_cache: Dict[str, str] = {}
        self._previous_observation: Optional[SQLObservation] = None

    def _prepare_master(self, level: str) -> str:
        if level in self._master_paths:
            return self._master_paths[level]

        task = get_task(level)
        path, conn = create_temp_db()
        try:
            init_db_for_task(conn, task)
            task["gold_result"] = get_gold_result(conn, task["gold_query"])
            task["baseline_cost"] = compute_cost_estimate(conn, task["broken_query"])
            conn.commit()
            conn.close()
        except Exception:
            conn.close()
            raise

        self._master_paths[level] = path
        logger.info("Prepared master DB for task level=%s at %s", level, path)
        return path

    def _clone_master_for_episode(self, master_path: str) -> tuple[str, sqlite3.Connection]:
        fd, ep_path = tempfile.mkstemp(prefix="sqlopt_episode_", suffix=".db")
        os.close(fd)
        Path(ep_path).write_bytes(Path(master_path).read_bytes())
        conn = sqlite3.connect(ep_path, isolation_level=None)
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        return ep_path, conn

    def reset(self, seed: int | None = None, episode_id: str | None = None, task_level: str | None = None, **kwargs: Any) -> SQLObservation:
        try:
            if self._conn is not None:
                self._conn.close()
        except Exception:
            pass

        self._episode_id = episode_id or f"{self._task_level}-{os.getpid()}-{id(self)}"
        self._step_count = 0
        self._accumulated_reward = 0.0
        self._last_reward = 0.0
        self._last_execution_result = "Environment reset"
        self._last_explain_output = ""
        self._last_error = ""
        self._history = []
        self._indexes_created = []
        self._done = False
        self._final_score = 0.0
        self._explain_cache = {}
        self._gold_result = tuple()
        self._baseline_cost = 0.0
        self._current_cost = 0.0

        if task_level:
            self._task_level = task_level.lower()

        self._task = {
            "description": "",
            "broken_query": "",
            "gold_query": "",
            "gold_result": [],
            "baseline_cost": 0.0,
            "max_steps": 10,
        }

        try:
            self._task = get_task(self._task_level)
            master = self._prepare_master(self._task_level)
            self._db_path, self._conn = self._clone_master_for_episode(master)
            self._gold_result = tuple(tuple(r) for r in self._task.get("gold_result", []))
            self._baseline_cost = float(self._task.get("baseline_cost", 0.0))
            self._current_cost = self._baseline_cost
            error = ""
        except Exception as exc:
            self._last_error = str(exc)
            self._last_execution_result = f"ResetError: {exc}"
            self._conn = None
            error = self._last_error

        obs = self._build_observation(done=False, step_reward=0.0, error=error)
        self._previous_observation = obs
        return obs

    def _get_explain(self, sql: str) -> str:
        assert self._conn is not None
        key = sql.strip()
        if key in self._explain_cache:
            return self._explain_cache[key]
        rows = self._conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
        explain_text = "\n".join(f"{r[0]}|{r[1]}|{r[2]}|{r[3]}" for r in rows)
        self._explain_cache[key] = explain_text
        return explain_text

    def _execute_rows(self, sql: str) -> list[tuple]:
        assert self._conn is not None
        rows = self._conn.execute(sql).fetchall()
        return [tuple(r) for r in rows]

    def _build_observation(self, done: bool, step_reward: float, error: str, rows: Optional[list[tuple]] = None, action: Optional[SQLAction] = None) -> SQLObservation:
        rows = rows or []
        match_count = len(frozenset(rows).intersection(frozenset(self._gold_result))) if rows else 0
        repeated = bool(action and repetition_penalty(self._history, action.model_dump()) < 0)
        try:
            current_schema = schema_info(self._conn) if self._conn else ""
        except Exception:
            current_schema = ""

        metadata = {
            "episode_id": self._episode_id,
            "task_level": self._task_level,
            "cost": self._current_cost,
            "baseline_cost": self._baseline_cost,
            "error": error,
            "rows_preview": rows[:10],
            "match_count": match_count,
            "repeated_sql": repeated,
            "indexes_created": list(self._indexes_created),
        }
        return SQLObservation(
            done=done,
            reward=round(self._accumulated_reward, 4),
            metadata=metadata,
            task_description=self._task.get("description", ""),
            broken_query=self._task.get("broken_query", ""),
            schema_info=current_schema,
            last_execution_result=self._last_execution_result,
            last_explain_output=self._last_explain_output,
            step_count=self._step_count,
            last_reward=round(step_reward, 4),
        )

    def step(self, action: SQLAction | dict, timeout_s: float | None = None, **kwargs: Any) -> SQLObservation:
        if self._done:
            return self._build_observation(done=True, step_reward=0.0, error=self._last_error)

        try:
            parsed_action = action if isinstance(action, SQLAction) else SQLAction.model_validate(action)
        except Exception as exc:
            self._step_count += 1
            self._last_error = str(exc)
            self._last_execution_result = f"ActionError: {exc}"
            self._last_reward = -0.1
            self._accumulated_reward += self._last_reward
            obs = self._build_observation(done=False, step_reward=self._last_reward, error=self._last_error)
            self._previous_observation = obs
            return obs

        self._step_count += 1
        step_reward = 0.0
        current_rows: list[tuple] = []
        old_error = self._last_error
        old_cost = self._current_cost
        explain_before = self._last_explain_output
        error = ""

        try:
            if parsed_action.command == "execute_query":
                sql = (parsed_action.sql or "").strip()
                current_rows = self._execute_rows(sql)
                self._last_execution_result = str(current_rows[:50])
                self._last_explain_output = self._get_explain(sql)
                self._current_cost = compute_cost_estimate(self._conn, sql)
            elif parsed_action.command == "explain_query":
                sql = (parsed_action.sql or "").strip()
                self._last_explain_output = self._get_explain(sql)
                self._current_cost = compute_cost_estimate(self._conn, sql)
                self._last_execution_result = "EXPLAIN completed"
            elif parsed_action.command == "add_index":
                table = _safe_ident(parsed_action.table or "")
                column = _safe_ident(parsed_action.column or "")
                idx_name = f"idx_{table}_{column}"
                if not table or not column:
                    raise ValueError("table and column are required for add_index")
                assert self._conn is not None
                self._conn.execute(f"CREATE INDEX IF NOT EXISTS {idx_name} ON {table}({column})")
                self._indexes_created.append(idx_name)
                self._last_execution_result = f"Created index {idx_name}"
                self._last_explain_output = self._last_explain_output or ""
            elif parsed_action.command == "submit_fix":
                sql = (parsed_action.sql or "").strip()
                required_idx = self._task.get("required_index")
                # Early termination: exact SQL + matching result gets full reward.
                if sql == self._task["gold_query"]:
                    try:
                        rows = self._execute_rows(sql)
                        if frozenset(rows) == frozenset(self._gold_result):
                            self._final_score = strict_score(1.0)
                            self._last_reward = self._final_score
                            self._accumulated_reward = self._final_score
                            self._done = True
                            self._last_execution_result = str(rows[:50])
                            self._last_explain_output = self._get_explain(sql)
                            obs = self._build_observation(
                                done=True,
                                step_reward=self._final_score,
                                error="",
                                rows=rows,
                                action=parsed_action,
                            )
                            self._history.append(
                                {
                                    "step": self._step_count,
                                    "action": parsed_action.command,
                                    "sql": sql,
                                    "reward": self._final_score,
                                    "error": "",
                                }
                            )
                            self._previous_observation = obs
                            return obs
                    except Exception:
                        pass

                self._final_score = final_grade(
                    submitted_sql=sql,
                    conn=self._conn,
                    gold_rows=list(self._gold_result),
                    baseline_cost=int(self._baseline_cost),
                    steps_used=self._step_count,
                    required_index=required_idx,
                )
                self._last_reward = self._final_score
                self._accumulated_reward = self._final_score
                self._done = True
                try:
                    current_rows = self._execute_rows(sql)
                    self._last_execution_result = str(current_rows[:50])
                    self._last_explain_output = self._get_explain(sql)
                except Exception as exc:
                    self._last_execution_result = f"SQLiteError: {exc}"
                    self._last_explain_output = ""
                obs = self._build_observation(done=True, step_reward=self._last_reward, error="", rows=current_rows, action=parsed_action)
                self._history.append({"step": self._step_count, "action": parsed_action.command, "sql": sql, "reward": self._last_reward, "error": ""})
                self._previous_observation = obs
                return obs
        except Exception as exc:
            error = str(exc)
            self._last_execution_result = f"SQLiteError: {error}"
            self._last_error = error
            step_reward -= 0.1

        new_error = "" if not error else error
        self._last_error = new_error

        # Dense reward shaping.
        step_reward += syntax_progress(old_error, new_error)
        step_reward += row_match_progress(current_rows, list(self._gold_result))
        step_reward += cost_improvement(old_cost, self._current_cost)
        step_reward += index_benefit(explain_before, self._last_explain_output)
        step_reward += repetition_penalty(self._history, parsed_action.model_dump())

        obs = self._build_observation(done=False, step_reward=step_reward, error=new_error, rows=current_rows, action=parsed_action)
        step_reward += partial_reward(self._previous_observation, obs, parsed_action)

        self._last_reward = step_reward
        self._accumulated_reward += step_reward
        obs = self._build_observation(done=False, step_reward=step_reward, error=new_error, rows=current_rows, action=parsed_action)

        self._history.append(
            {
                "step": self._step_count,
                "action": parsed_action.command,
                "sql": parsed_action.sql,
                "table": parsed_action.table,
                "column": parsed_action.column,
                "reward": round(step_reward, 4),
                "error": new_error,
                "cost": self._current_cost,
            }
        )

        if self._step_count >= int(self._task.get("max_steps", 10)) and not self._done:
            self._done = True
            self._last_reward = min(self._last_reward, 0.1)
            self._accumulated_reward = strict_score(self._accumulated_reward)
            self._final_score = strict_score(self._accumulated_reward)
            obs = self._build_observation(done=True, step_reward=self._last_reward, error=new_error, rows=current_rows, action=parsed_action)

        self._previous_observation = obs
        return obs

    @property
    def state(self) -> SQLState:
        return SQLState(
            episode_id=self._episode_id,
            step_count=self._step_count,
            task_level=self._task_level,
            ground_truth_query=self._task.get("gold_query", ""),
            gold_result_set=list(self._gold_result),
            baseline_cost=float(self._baseline_cost),
            indexes_created=list(self._indexes_created),
            history=list(self._history),
        )

    @property
    def grade(self) -> float:
        return float(strict_score(self._final_score))

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
