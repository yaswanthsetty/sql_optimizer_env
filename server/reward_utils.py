from __future__ import annotations

from typing import Sequence


def syntax_progress(old_error: str, new_error: str) -> float:
    if old_error and not new_error:
        return 0.1
    return 0.0


def row_match_progress(current_rows: Sequence[tuple], gold_rows: Sequence[tuple]) -> float:
    if not current_rows or not gold_rows:
        return 0.0
    current_set = frozenset(tuple(r) for r in current_rows)
    gold_set = frozenset(tuple(r) for r in gold_rows)
    matches = len(current_set.intersection(gold_set))
    return min(0.2, matches * 0.01)


def cost_improvement(old_cost: float, new_cost: float) -> float:
    if old_cost <= 0:
        return 0.0
    reduction = (old_cost - new_cost) / old_cost
    if reduction >= 0.5:
        return 0.1
    if reduction >= 0.2:
        return 0.05
    return 0.0


def index_benefit(explain_output_before: str, explain_output_after: str) -> float:
    before = (explain_output_before or "").upper()
    after = (explain_output_after or "").upper()
    if "SCAN" in before and "USING INDEX" in after:
        return 0.1
    return 0.0


def repetition_penalty(action_history: Sequence[dict], current_action: dict) -> float:
    sql = (current_action.get("sql") or "").strip().lower()
    if not sql:
        return 0.0
    for item in action_history[-3:]:
        if (item.get("sql") or "").strip().lower() == sql:
            return -0.05
    return 0.0
