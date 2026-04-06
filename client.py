from __future__ import annotations

from typing import Any, Dict

from openenv.core.client_types import StepResult
from openenv.core.env_client import EnvClient

from models import SQLAction, SQLObservation, SQLState


class SQLOptimizerClient(EnvClient[SQLAction, SQLObservation, SQLState]):
    """Typed OpenEnv client for SQL optimizer environment."""

    def _step_payload(self, action: SQLAction) -> Dict[str, Any]:
        if isinstance(action, dict):
            action = SQLAction.model_validate(action)
        return action.model_dump(exclude_none=True)

    def _parse_result(self, payload: Dict[str, Any]) -> StepResult[SQLObservation]:
        observation_payload = payload.get("observation", payload)
        observation = SQLObservation.model_validate(observation_payload)
        reward = payload.get("reward", observation.reward)
        done = bool(payload.get("done", observation.done))
        return StepResult(observation=observation, reward=reward, done=done)

    def _parse_state(self, payload: Dict[str, Any]) -> SQLState:
        return SQLState.model_validate(payload)
