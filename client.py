from __future__ import annotations

import asyncio
from typing import Any, Dict, Generic, Optional, TypeVar

import httpx

try:
    from openenv.core.env_client import EnvClient as HTTPEnvClient  # type: ignore
except Exception:  # pragma: no cover
    try:
        from core.http_env_client import HTTPEnvClient  # type: ignore
    except Exception:  # pragma: no cover
        class HTTPEnvClient:  # type: ignore
            pass

from models import SQLAction, SQLObservation, SQLState

A = TypeVar("A")
O = TypeVar("O")


class SQLOptimizerClient(HTTPEnvClient, Generic[A, O]):
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=120.0)

    def _step_payload(self, action: SQLAction) -> Dict[str, Any]:
        return action.model_dump()

    def _parse_result(self, payload: Dict[str, Any]) -> SQLObservation:
        if "observation" in payload:
            return SQLObservation.model_validate(payload["observation"])
        return SQLObservation.model_validate(payload)

    def _parse_state(self, payload: Dict[str, Any]) -> SQLState:
        return SQLState.model_validate(payload)

    async def step(self, action: SQLAction) -> SQLObservation:
        resp = await self._client.post("/step", json=self._step_payload(action))
        resp.raise_for_status()
        return self._parse_result(resp.json())

    async def reset_with_task(self, task: str) -> SQLObservation:
        resp = await self._client.post("/reset_with_task", json={"task": task})
        resp.raise_for_status()
        return self._parse_result(resp.json())

    async def reset(self) -> SQLObservation:
        resp = await self._client.post("/reset", json={})
        resp.raise_for_status()
        return self._parse_result(resp.json())

    async def grade(self) -> float:
        resp = await self._client.get("/grade")
        resp.raise_for_status()
        return float(resp.json().get("score", 0.0))

    async def state(self) -> SQLState:
        resp = await self._client.get("/state")
        resp.raise_for_status()
        return self._parse_state(resp.json())

    async def execute(self, sql: str) -> SQLObservation:
        return await self.step(SQLAction(command="execute_query", sql=sql))

    async def explain(self, sql: str) -> SQLObservation:
        return await self.step(SQLAction(command="explain_query", sql=sql))

    async def add_index(self, table: str, column: str) -> SQLObservation:
        return await self.step(SQLAction(command="add_index", table=table, column=column))

    async def submit(self, sql: str) -> SQLObservation:
        return await self.step(SQLAction(command="submit_fix", sql=sql))

    async def aclose(self) -> None:
        await self._client.aclose()

    def sync(self) -> "SQLOptimizerClientSync":
        return SQLOptimizerClientSync(self)


class SQLOptimizerClientSync:
    def __init__(self, async_client: SQLOptimizerClient) -> None:
        self._async_client = async_client

    def _run(self, coro):
        return asyncio.run(coro)

    def step(self, action: SQLAction) -> SQLObservation:
        return self._run(self._async_client.step(action))

    def reset_with_task(self, task: str) -> SQLObservation:
        return self._run(self._async_client.reset_with_task(task))

    def reset(self) -> SQLObservation:
        return self._run(self._async_client.reset())

    def grade(self) -> float:
        return self._run(self._async_client.grade())

    def state(self) -> SQLState:
        return self._run(self._async_client.state())

    def execute(self, sql: str) -> SQLObservation:
        return self._run(self._async_client.execute(sql))

    def explain(self, sql: str) -> SQLObservation:
        return self._run(self._async_client.explain(sql))

    def add_index(self, table: str, column: str) -> SQLObservation:
        return self._run(self._async_client.add_index(table, column))

    def submit(self, sql: str) -> SQLObservation:
        return self._run(self._async_client.submit(sql))

    def close(self) -> None:
        self._run(self._async_client.aclose())
