from __future__ import annotations

import math
from statistics import mean, pstdev
from typing import Any, Optional, Sequence


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Convert an optional numeric value into a finite float."""

    try:
        if value is None:
            return default
        result = float(value)
        if math.isnan(result) or math.isinf(result):
            return default
        return result
    except (TypeError, ValueError):
        return default


def _zscore(values: Sequence[float]) -> list[float]:
    """Population z-score with a zero fallback for constant values."""

    if not values:
        return []
    mu = mean(values)
    sigma = pstdev(values)
    if sigma <= 1e-12:
        return [0.0 for _ in values]
    return [(value - mu) / sigma for value in values]


def _payload_metric(payload: dict[str, Any], field: str) -> float:
    """Read selector-visible metrics from payload, metrics, or evidence."""

    metrics = payload.get("metrics") or {}
    evidence = payload.get("evidence") or {}
    return _safe_float(payload.get(field, metrics.get(field, evidence.get(field))))


def _annotate(payloads: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add query-local visible features used by the balanced selector."""

    rows = [dict(payload) for payload in payloads]
    by_source: dict[str, list[int]] = {}
    sizes: list[float] = []
    for idx, row in enumerate(rows):
        by_source.setdefault(str(row.get("source") or "greedy"), []).append(idx)
        sizes.append(max(1.0, _safe_float(row.get("community_size"), 1.0)))

    median_size = sorted(sizes)[len(sizes) // 2] if sizes else 0.0
    for indices in by_source.values():
        source_scores = [_safe_float(rows[idx].get("score")) for idx in indices]
        source_z = _zscore(source_scores)
        for local_idx, row_idx in enumerate(indices):
            rows[row_idx]["_source_score_z"] = source_z[local_idx]

    for row in rows:
        size = max(1.0, _safe_float(row.get("community_size"), 1.0))
        too_small = 1.0 if size < 40.0 else 0.5 if size < median_size else 0.0
        row["_log_size"] = math.log(size + 1.0)
        row["_too_small_penalty"] = too_small
    return rows


def balanced_score(payload: dict[str, Any]) -> tuple[float, ...]:
    """Score one candidate with the main balanced selector.

    This is the v1 selector restored as the main online rank1 rule:
    source_z(score) + 0.5 * internal_edge_ratio + 0.1 * log(size + 1)
    - 0.8 * too_small_penalty.

    It intentionally does not use labels, F1/oracle metrics, multi-support,
    dominant-support, semantic witness fields, conductance, or boundary leakage.
    Those fields remain available for evaluation and explanation only.
    """

    value = (
        _safe_float(payload.get("_source_score_z"))
        + 0.5 * _payload_metric(payload, "internal_edge_ratio")
        + 0.1 * _safe_float(payload.get("_log_size"))
        - 0.8 * _safe_float(payload.get("_too_small_penalty"))
    )
    return (
        value,
        _payload_metric(payload, "internal_edge_ratio"),
        _safe_float(payload.get("_log_size")),
        _safe_float(payload.get("score")),
        -_payload_metric(payload, "conductance"),
    )


def select_balanced(payloads: Sequence[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Select one rank1 candidate with the balanced selector."""

    rows = rank_balanced(payloads)
    if not rows:
        return None
    selected = rows[0]
    score_tuple = balanced_score(selected)
    selected["selector"] = "balanced_selector_v1"
    selected["selector_score"] = score_tuple[0]
    selected["selector_trace"] = {
        "source_z_score": _safe_float(selected.get("_source_score_z")),
        "internal_edge_ratio": _payload_metric(selected, "internal_edge_ratio"),
        "log_size": _safe_float(selected.get("_log_size")),
        "too_small_penalty": _safe_float(selected.get("_too_small_penalty")),
        "score": _safe_float(selected.get("score")),
        "balanced_score": score_tuple[0],
    }
    return selected


def rank_balanced(payloads: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return candidates sorted by the main balanced selector."""

    rows = _annotate(payloads)
    for row in rows:
        score_tuple = balanced_score(row)
        row["selector"] = "balanced_selector_v1"
        row["selector_score"] = score_tuple[0]
        row["selector_trace"] = {
            "source_z_score": _safe_float(row.get("_source_score_z")),
            "internal_edge_ratio": _payload_metric(row, "internal_edge_ratio"),
            "log_size": _safe_float(row.get("_log_size")),
            "too_small_penalty": _safe_float(row.get("_too_small_penalty")),
            "score": _safe_float(row.get("score")),
            "balanced_score": score_tuple[0],
        }
    return sorted(rows, key=balanced_score, reverse=True)


def _node_jaccard(left: set[int], right: set[int]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _community_record(result: Any, row: dict[str, Any], rank: int, reason: str) -> dict[str, Any]:
    metrics = row.get("metrics") or {}
    nodes = sorted(int(node) for node in result.community)
    return {
        "rank": rank,
        "nodes": nodes,
        "size": len(nodes),
        "source": row.get("source"),
        "concept_id": row.get("concept_id"),
        "online_score": row.get("score"),
        "conductance": metrics.get("conductance"),
        "internal_edge_ratio": metrics.get("internal_edge_ratio"),
        "selection_reason": reason,
    }


def select_community_set(
    results: Sequence[Any],
    payloads: Sequence[dict[str, Any]],
    prediction_m: int,
    max_community_size: int,
    output_budget: int,
    duplicate_threshold: float = 0.8,
    max_communities: Optional[int] = None,
) -> dict[str, Any]:
    """Convert the balanced candidate order into an online community set.

    The first output is the highest-ranked candidate that satisfies the size and
    node budgets (paper Algorithm 4), not an unconditional rank1. Remaining
    outputs follow that candidate's concept order, with cumulative node-budget
    and node-Jaccard duplicate constraints. The adapter never accepts GT or
    true T. ``max_communities`` is the system limit ``M_max``; when omitted the
    caller's ``prediction_m`` is the only bound.
    """

    if len(results) != len(payloads):
        raise ValueError("results and payloads must have equal length")
    indexed = [dict(row, _candidate_index=index) for index, row in enumerate(payloads)]
    ranked = rank_balanced(indexed)
    reference_c1 = select_balanced(payloads)
    limit = int(prediction_m) if max_communities is None else min(int(prediction_m), int(max_communities))
    target_m = max(0, limit)
    empty = {
        "requested_m": int(prediction_m),
        "max_communities": max_communities,
        "actual_m": 0,
        "candidate_count": len(payloads),
        "duplicate_skipped": 0,
        "limited_distinct_output": target_m > 0,
        "c1_community_nodes": [],
        "predicted_communities": [],
        "selection_trace": [],
        "c1_node_equal": reference_c1 is None,
        "c1_payload_equal": reference_c1 is None,
        "c1_rank": None,
        "gt_t_accessed": False,
    }
    if not ranked or reference_c1 is None or target_m == 0:
        return empty

    # Paper Algorithm 4 keeps the highest-ranked feasible candidate rather than
    # dropping the query when rank1 violates the size or node budget.
    c1 = None
    c1_result = None
    c1_nodes: set[int] = set()
    c1_rank = 0
    for rank, row in enumerate(ranked, start=1):
        candidate = set(int(node) for node in results[int(row["_candidate_index"])].community)
        if len(candidate) > max_community_size or len(candidate) > output_budget:
            continue
        c1, c1_result, c1_nodes, c1_rank = row, results[int(row["_candidate_index"])], candidate, rank
        break
    if c1 is None:
        empty["selection_trace"] = [{"action": "no_feasible_candidate", "candidate_count": len(ranked)}]
        return empty

    c1_reason = "balanced_selector_v1_rank1" if c1_rank == 1 else f"balanced_selector_v1_rank{c1_rank}_feasible"
    selected = [_community_record(c1_result, c1, 1, c1_reason)]
    selected_nodes = [c1_nodes]
    used_nodes = len(c1_nodes)
    used_sources = {str(c1.get("source"))}
    trace: list[dict[str, Any]] = [{
        "action": "keep_c1",
        "concept_id": c1.get("concept_id"),
        "source": c1.get("source"),
        "selector_trace": c1.get("selector_trace"),
        "rank": c1_rank,
    }]
    if c1_rank > 1:
        trace.insert(0, {"action": "skip_infeasible_rank1", "skipped_ranks": c1_rank - 1})
    concepts = list((c1.get("evidence") or {}).get("query_selected_concepts") or [])[:target_m]
    if not concepts:
        concepts = list(dict.fromkeys(row.get("concept_id") for row in ranked))[:target_m]
    duplicate_skipped = 0

    for concept_id in concepts:
        if len(selected) >= target_m:
            break
        if concept_id == c1.get("concept_id"):
            continue
        rows = [row for row in ranked if row.get("concept_id") == concept_id]
        rows.sort(
            key=lambda row: balanced_score(row) + (str(row.get("source")) not in used_sources,),
            reverse=True,
        )
        for row in rows:
            result = results[int(row["_candidate_index"])]
            nodes = set(int(node) for node in result.community)
            if len(nodes) > max_community_size or used_nodes + len(nodes) > output_budget:
                trace.append({"action": "skip_budget", "concept_id": concept_id, "size": len(nodes)})
                continue
            overlap = max(_node_jaccard(nodes, old) for old in selected_nodes)
            if overlap >= duplicate_threshold:
                duplicate_skipped += 1
                trace.append({"action": "skip_duplicate", "concept_id": concept_id, "node_jaccard": overlap})
                continue
            selected.append(_community_record(result, row, len(selected) + 1, "concept_stratified_non_duplicate"))
            selected_nodes.append(nodes)
            used_nodes += len(nodes)
            used_sources.add(str(row.get("source")))
            trace.append({"action": "keep_concept", "concept_id": concept_id, "source": row.get("source")})
            break

    keys = ("source", "concept_id", "score", "community_size", "selector_score")
    return {
        "requested_m": int(prediction_m),
        "max_communities": max_communities,
        "actual_m": len(selected),
        "candidate_count": len(payloads),
        "duplicate_skipped": duplicate_skipped,
        "limited_distinct_output": len(selected) < target_m,
        "c1_community_nodes": sorted(c1_nodes),
        "predicted_communities": selected,
        "selection_trace": trace,
        "c1_rank": c1_rank,
        "c1_node_equal": sorted(c1_nodes) == selected[0]["nodes"],
        "c1_payload_equal": tuple(c1.get(key) for key in keys) == tuple(reference_c1.get(key) for key in keys),
        "gt_t_accessed": False,
    }
