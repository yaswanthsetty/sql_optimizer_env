from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel


class SQLAction(BaseModel):
    command: Literal["execute_query", "explain_query", "add_index", "submit_fix"]
    sql: Optional[str] = None
    table: Optional[str] = None
    column: Optional[str] = None


class SQLReward(BaseModel):
    value: float
    cumulative: Optional[float] = None


class SQLObservation(BaseModel):
    done: bool
    reward: Optional[float] = None
    metadata: Dict[str, Any]
    task_description: str
    broken_query: str
    schema_info: str
    last_execution_result: str
    last_explain_output: str
    step_count: int
    last_reward: float


class SQLState(BaseModel):
    episode_id: str
    step_count: int
    task_level: str
    ground_truth_query: str
    gold_result_set: List[tuple]
    baseline_cost: float
    indexes_created: List[str]
    history: List[Dict]
