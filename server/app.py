from __future__ import annotations

import logging
from contextlib import suppress
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from models import SQLAction, SQLObservation
from server.environment import SQLOptimizerEnvironment

logger = logging.getLogger(__name__)


class ResetTaskRequest(BaseModel):
    task: Literal["easy", "medium", "hard"]


_ENV_SINGLETON = SQLOptimizerEnvironment()


def _env_factory() -> SQLOptimizerEnvironment:
    return _ENV_SINGLETON


def _build_base_app() -> FastAPI:
    return FastAPI(title="SQL Optimizer Env", version="1.0.0")


app = _build_base_app()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/reset")
def reset_default() -> dict[str, Any]:
    obs = _ENV_SINGLETON.reset()
    return obs.model_dump()


@app.post("/step")
def step(action: SQLAction) -> dict[str, Any]:
    try:
        obs = _ENV_SINGLETON.step(action)
        return obs.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.websocket("/ws")
async def websocket_session(websocket: WebSocket) -> None:
    await websocket.accept()
    env = SQLOptimizerEnvironment()

    try:
        while True:
            message = await websocket.receive_json()
            msg_type = message.get("type")
            data = message.get("data") or {}

            if msg_type == "reset":
                obs = env.reset(**data)
                await websocket.send_json(
                    {
                        "type": "observation",
                        "data": {
                            "observation": obs.model_dump(),
                            "reward": obs.reward,
                            "done": obs.done,
                        },
                    }
                )
            elif msg_type == "step":
                action = SQLAction.model_validate(data)
                obs = env.step(action)
                await websocket.send_json(
                    {
                        "type": "observation",
                        "data": {
                            "observation": obs.model_dump(),
                            "reward": obs.reward,
                            "done": obs.done,
                        },
                    }
                )
            elif msg_type == "state":
                await websocket.send_json(
                    {
                        "type": "state",
                        "data": env.state.model_dump(),
                    }
                )
            elif msg_type == "grade":
                await websocket.send_json(
                    {
                        "type": "grade",
                        "data": {"score": float(env.grade)},
                    }
                )
            elif msg_type == "close":
                break
            else:
                await websocket.send_json(
                    {
                        "type": "error",
                        "data": {
                            "message": f"Unknown message type: {msg_type}",
                            "code": "UNKNOWN_TYPE",
                        },
                    }
                )
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        with suppress(Exception):
            await websocket.send_json(
                {
                    "type": "error",
                    "data": {"message": str(exc), "code": "EXECUTION_ERROR"},
                }
            )
    finally:
        env.close()
        with suppress(Exception):
            await websocket.close()


@app.get("/state")
def state() -> dict[str, Any]:
    return _ENV_SINGLETON.state.model_dump()


@app.post("/reset_with_task")
def reset_with_task(payload: ResetTaskRequest) -> dict[str, Any]:
    try:
        obs = _ENV_SINGLETON.reset(task_level=payload.task)
        return obs.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/grade")
def grade() -> dict[str, float]:
    return {"score": _ENV_SINGLETON.grade}


def main() -> None:
    import uvicorn

    uvicorn.run("server.app:app", host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
