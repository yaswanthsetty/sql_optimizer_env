from __future__ import annotations

import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple


def create_temp_db() -> Tuple[str, sqlite3.Connection]:
    fd, path = tempfile.mkstemp(prefix="sqlopt_", suffix=".db")
    os.close(fd)
    conn = sqlite3.connect(path, isolation_level=None)
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    return path, conn


def init_db_for_task(conn: sqlite3.Connection, task_data: Dict[str, Any]) -> None:
    conn.executescript(task_data["schema_ddl"])
    seed_fn = task_data["seed_data"]
    seed_fn(conn)


def get_gold_result(conn: sqlite3.Connection, gold_query: str) -> List[tuple]:
    rows = conn.execute(gold_query).fetchall()
    return [tuple(r) for r in rows]


def compute_cost_estimate(conn: sqlite3.Connection, sql: str) -> int:
    try:
        rows = conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
    except sqlite3.Error:
        return 10_000

    cost = 0
    for row in rows:
        detail = str(row[3]).upper()
        if "SCAN" in detail:
            cost += 10
        if "SEARCH" in detail:
            cost += 4
        if "USING INDEX" in detail:
            cost -= 2
        if "TEMP B-TREE" in detail:
            cost += 5
    return max(1, cost)


def schema_info(conn: sqlite3.Connection) -> str:
    rows = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type IN ('table', 'index') AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY type, name"
    ).fetchall()
    return "\n\n".join(r[0] for r in rows)


def clone_db_file(source: str, target: str) -> None:
    src_path = Path(source)
    dst_path = Path(target)
    dst_path.write_bytes(src_path.read_bytes())
