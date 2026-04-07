from __future__ import annotations

import sqlite3
from typing import List, Optional


def strict_score(value: float) -> float:
    """Clamp scores to strict open interval (0, 1)."""
    v = max(0.0, min(1.0, float(value)))
    if v <= 0.0:
        return 0.01
    if v >= 1.0:
        return 0.99
    return v


def _query_has_order_by(sql: str) -> bool:
    return " ORDER BY " in f" {sql.upper()} "


def _index_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    rows = conn.execute(f"PRAGMA index_list('{table}')").fetchall()
    for row in rows:
        idx_name = row[1]
        cols = conn.execute(f"PRAGMA index_info('{idx_name}')").fetchall()
        if any(c[2] == column for c in cols):
            return True
    return False


def final_grade(
    submitted_sql: str,
    conn: sqlite3.Connection,
    gold_rows: List[tuple],
    baseline_cost: int,
    steps_used: int,
    required_index: Optional[tuple] = None,
) -> float:
    """
    Returns score in [0.0, 1.0].
    - 0.0 if syntax error or result mismatch.
    - 0.4 for exact result set match.
    - up to 0.2 for cost improvement.
    - 0.1 for no SELECT *.
    - up to 0.3 for step efficiency (<=3 steps -> 0.3, <=5 -> 0.2, <=8 -> 0.1).
    - 0.0 if required index not created (hard task).
    """
    try:
        submitted_rows = [tuple(r) for r in conn.execute(submitted_sql).fetchall()]
    except sqlite3.Error:
        return strict_score(0.0)

    if _query_has_order_by(submitted_sql):
        result_match = submitted_rows == list(gold_rows)
    else:
        result_match = frozenset(submitted_rows) == frozenset(tuple(r) for r in gold_rows)

    if not result_match:
        return strict_score(0.0)

    if required_index is not None:
        table, column = required_index
        if not _index_exists(conn, table, column):
            return strict_score(0.0)

    score = 0.4

    try:
        explain_rows = conn.execute(f"EXPLAIN QUERY PLAN {submitted_sql}").fetchall()
        current_cost = sum(1 for r in explain_rows if "SCAN" in str(r[3]).upper())
    except sqlite3.Error:
        current_cost = baseline_cost

    if baseline_cost > 0:
        improvement = max(0.0, (baseline_cost - current_cost) / baseline_cost)
        score += min(0.2, 0.2 * improvement)

    if "SELECT *" not in submitted_sql.upper():
        score += 0.1

    if steps_used <= 3:
        score += 0.3
    elif steps_used <= 5:
        score += 0.2
    elif steps_used <= 8:
        score += 0.1

    return strict_score(score)


def partial_reward(previous_obs, new_obs, action) -> float:
    reward = 0.0

    old_err = previous_obs.metadata.get("error", "") if previous_obs else ""
    new_err = new_obs.metadata.get("error", "") if new_obs else ""
    if old_err and not new_err:
        reward += 0.05

    prev_match = int(previous_obs.metadata.get("match_count", 0)) if previous_obs else 0
    new_match = int(new_obs.metadata.get("match_count", 0)) if new_obs else 0
    if new_match > prev_match:
        reward += min(0.2, (new_match - prev_match) * 0.02)

    prev_cost = float(previous_obs.metadata.get("cost", 0.0)) if previous_obs else 0.0
    new_cost = float(new_obs.metadata.get("cost", 0.0)) if new_obs else 0.0
    if action.command == "add_index" and prev_cost > 0 and new_cost > 0 and new_cost < prev_cost:
        reward += 0.03

    if new_obs.metadata.get("repeated_sql", False):
        reward -= 0.02

    return reward
