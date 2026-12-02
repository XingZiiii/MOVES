from __future__ import annotations

from dataclasses import asdict
from collections import deque
from typing import Any, Optional

from moves.data import DatasetBundle
from moves.graph import GraphCSR
from moves.metrics import hungarian_f1
from moves.search import SearchResult, StrictCommunitySearcher
from moves.selector import rank_balanced, select_balanced, select_community_set
from moves.utils import safe_div


PROTOCOL_STANDARD = {
    # Canonical reporting contract for all later experiments. Raw avg_f1 is
    # intentionally kept as a compatibility field, not as the only conclusion.
    "primary_metrics": [
        "raw_pseudo_f1",
        "lcc_f1",
        "query_component_f1",
        "filtered_f1",
        "conductance",
        "density",
        "internal_edge_ratio",
        "boundary_leakage",
    ],
    "constrained_metrics": [
        "best_raw_f1_under_conductance_0p7",
        "best_raw_f1_under_conductance_0p8",
        "best_lcc_f1_under_conductance_0p7",
        "best_lcc_f1_under_conductance_0p8",
    ],
    "pareto_objectives": {
        "maximize": ["raw_pseudo_f1", "internal_edge_ratio"],
        "minimize": ["conductance"],
    },
    "alignment_labels": ["label-aligned", "structure-aligned", "both-aligned", "conflicting"],
    "reporting_rule": "Do not use avg_f1 alone as the main conclusion.",
}


def _components(graph: GraphCSR, nodes_raw: set[int]) -> list[set[int]]:
    """Split a node set into graph-connected components."""

    remaining = {int(node) for node in nodes_raw}
    components: list[set[int]] = []
    while remaining:
        seed = remaining.pop()
        seen = {seed}
        queue: deque[int] = deque([seed])
        while queue:
            u = queue.popleft()
            for v_raw in graph.neighbors(u):
                v = int(v_raw)
                if v in remaining:
                    remaining.remove(v)
                    seen.add(v)
                    queue.append(v)
        components.append(seen)
    return components


def _label_sets(graph: GraphCSR, target: Optional[tuple[int, ...]], query_nodes: tuple[int, ...]) -> dict[str, set[int]]:
    """Create raw and cleaned pseudo-label variants for protocol evaluation."""

    raw = set() if target is None else {int(node) for node in target}
    components = _components(graph, raw)
    lcc = set(max(components, key=lambda comp: (len(comp), -min(comp)))) if components else set()
    query_set = {int(node) for node in query_nodes}
    query_component: set[int] = set()
    filtered: set[int] = set()
    for component in components:
        if component & query_set:
            query_component.update(component)
        if len(component) >= 3:
            filtered.update(component)
    return {
        "raw_pseudo": raw,
        "lcc": lcc,
        "query_component": query_component,
        "filtered": filtered,
    }


def _overlap_metrics(community: set[int], label: set[int], prefix: str) -> dict[str, Any]:
    """Compute precision/recall/F1/Jaccard against one label variant."""

    inter = len(community & label)
    precision = safe_div(inter, len(community))
    recall = safe_div(inter, len(label))
    f1 = safe_div(2 * precision * recall, precision + recall)
    return {
        f"{prefix}_precision": precision,
        f"{prefix}_recall": recall,
        f"{prefix}_f1": f1,
        f"{prefix}_jaccard": safe_div(inter, len(community | label)),
        f"{prefix}_intersection": inter,
        f"{prefix}_label_size": len(label),
    }


def _protocol_metrics(result: SearchResult, labels: dict[str, set[int]]) -> dict[str, Any]:
    """Attach protocol metrics to one search result payload."""

    community = {int(node) for node in result.community}
    metrics = asdict(result.metrics)
    protocol = {
        "conductance": metrics["conductance"],
        "density": metrics["density"],
        "internal_edge_ratio": metrics["internal_edge_ratio"],
        "boundary_leakage": metrics["boundary_leakage"],
        "connected": metrics["connected"],
        "community_size": metrics["size"],
        "num_internal_edges": metrics["num_internal_edges"],
        "num_boundary_edges": metrics["num_boundary_edges"],
    }
    for label_key, label in labels.items():
        protocol.update(_overlap_metrics(community, label, label_key))
    return protocol


def result_payload(result: SearchResult, labels: Optional[dict[str, set[int]]] = None) -> dict[str, Any]:
    """Serialize a SearchResult for JSON reports."""

    metrics = asdict(result.metrics)
    protocol = _protocol_metrics(result, labels) if labels is not None else {}
    metrics.update(protocol)
    return {
        "concept_id": result.concept_id,
        "score": result.score,
        "community_size": len(result.community),
        "candidate_size": result.candidate_size,
        "frontier_steps": result.frontier_steps,
        "latency_ms": result.latency_ms,
        "community_preview": sorted(result.community)[:50],
        "source": result.source,
        "metrics": metrics,
        "evaluation_protocol": protocol,
        "modality_weights": result.modality_weights,
        "evidence": result.evidence,
        **result.extra,
    }


# Compatibility for archived experiment runners.
_result_payload = result_payload


def _best_by_f1(results: list[SearchResult]) -> Optional[SearchResult]:
    if not results:
        return None
    return max(results, key=lambda item: float(item.metrics.f1 or 0.0))


def _average(results: list[SearchResult], name: str) -> float:
    if not results:
        return 0.0
    return sum(float(getattr(r.metrics, name) or 0.0) for r in results) / len(results)


def _average_attr(results: list[SearchResult], name: str) -> float:
    if not results:
        return 0.0
    return sum(float(getattr(r, name) or 0.0) for r in results) / len(results)


def _aggregate(results: list[SearchResult]) -> dict[str, float]:
    return {
        "avg_size": _average(results, "size"),
        "avg_target_size": _average(results, "target_size"),
        "avg_intersection": _average(results, "intersection"),
        "avg_precision": _average(results, "precision"),
        "avg_recall": _average(results, "recall"),
        "avg_conductance": _average(results, "conductance"),
        "avg_density": _average(results, "density"),
        "avg_internal_edge_ratio": _average(results, "internal_edge_ratio"),
        "avg_boundary_leakage": _average(results, "boundary_leakage"),
        "avg_jaccard": _average(results, "jaccard"),
        "avg_f1": _average(results, "f1"),
        "avg_candidate_size": _average_attr(results, "candidate_size"),
        "avg_latency_ms": _average_attr(results, "latency_ms"),
    }


def _payload_metric(payload: dict[str, Any], name: str) -> float:
    metrics = payload.get("metrics", {})
    evidence = payload.get("evidence", {})
    return float(metrics.get(name) or payload.get(name) or evidence.get(name) or 0.0)


def _average_payload(payloads: list[dict[str, Any]], name: str) -> float:
    if not payloads:
        return 0.0
    return sum(_payload_metric(payload, name) for payload in payloads) / len(payloads)


def _protocol_aggregate(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "num_queries": len(payloads),
        "avg_raw_pseudo_precision": _average_payload(payloads, "raw_pseudo_precision"),
        "avg_raw_pseudo_recall": _average_payload(payloads, "raw_pseudo_recall"),
        "avg_raw_pseudo_f1": _average_payload(payloads, "raw_pseudo_f1"),
        "avg_raw_pseudo_jaccard": _average_payload(payloads, "raw_pseudo_jaccard"),
        "avg_lcc_f1": _average_payload(payloads, "lcc_f1"),
        "avg_query_component_f1": _average_payload(payloads, "query_component_f1"),
        "avg_filtered_f1": _average_payload(payloads, "filtered_f1"),
        "avg_conductance": _average_payload(payloads, "conductance"),
        "avg_density": _average_payload(payloads, "density"),
        "avg_internal_edge_ratio": _average_payload(payloads, "internal_edge_ratio"),
        "avg_boundary_leakage": _average_payload(payloads, "boundary_leakage"),
        "avg_dominant_support": _average_payload(payloads, "dominant_support"),
        "multi_support_rate_at_0p5": _average_payload(payloads, "multi_support_at_0p5"),
        "connected_ratio": (
            sum(1.0 if payload.get("metrics", {}).get("connected") else 0.0 for payload in payloads) / len(payloads)
            if payloads else 0.0
        ),
        "selected": [_compact_payload(payload) for payload in payloads],
    }


def _compact_payload(payload: dict[str, Any]) -> dict[str, Any]:
    metrics = payload.get("metrics", {})
    return {
        "concept_id": payload.get("concept_id"),
        "source": payload.get("source"),
        "score": payload.get("score"),
        "selector_score": payload.get("selector_score"),
        "community_size": payload.get("community_size"),
        "alignment_label": payload.get("alignment_label"),
        "raw_pseudo_f1": metrics.get("raw_pseudo_f1"),
        "lcc_f1": metrics.get("lcc_f1"),
        "query_component_f1": metrics.get("query_component_f1"),
        "filtered_f1": metrics.get("filtered_f1"),
        "conductance": metrics.get("conductance"),
        "density": metrics.get("density"),
        "internal_edge_ratio": metrics.get("internal_edge_ratio"),
        "boundary_leakage": metrics.get("boundary_leakage"),
        "dominant_support": payload.get("evidence", {}).get("dominant_support"),
        "second_support": payload.get("evidence", {}).get("second_support"),
        "top2_support_gap": payload.get("evidence", {}).get("top2_support_gap"),
        "multi_support_at_0p5": payload.get("evidence", {}).get("multi_support_at_0p5"),
        "multi_support_at_0p6": payload.get("evidence", {}).get("multi_support_at_0p6"),
        "num_supported_concepts_at_0p5": payload.get("evidence", {}).get("num_supported_concepts_at_0p5"),
        "num_supported_concepts_at_0p6": payload.get("evidence", {}).get("num_supported_concepts_at_0p6"),
    }


def _best_payload(payloads: list[dict[str, Any]], metric_name: str) -> Optional[dict[str, Any]]:
    if not payloads:
        return None
    return max(
        payloads,
        key=lambda payload: (
            _payload_metric(payload, metric_name),
            -_payload_metric(payload, "conductance"),
            _payload_metric(payload, "internal_edge_ratio"),
            float(payload.get("score") or 0.0),
        ),
    )


def _structure_score(payload: dict[str, Any]) -> float:
    return (
        _payload_metric(payload, "internal_edge_ratio")
        + _payload_metric(payload, "density")
        - _payload_metric(payload, "conductance")
        + (0.1 if payload.get("metrics", {}).get("connected") else 0.0)
    )


def _best_structure_payload(payloads: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if not payloads:
        return None
    return max(payloads, key=_structure_score)


def _pareto_frontier(payloads: list[dict[str, Any]], f1_name: str = "raw_pseudo_f1") -> list[dict[str, Any]]:
    """Return candidates not dominated on F1, conductance, and internal ratio."""

    frontier: list[dict[str, Any]] = []
    for payload in payloads:
        f1 = _payload_metric(payload, f1_name)
        conductance = _payload_metric(payload, "conductance")
        internal = _payload_metric(payload, "internal_edge_ratio")
        dominated = False
        for other in payloads:
            if other is payload:
                continue
            other_f1 = _payload_metric(other, f1_name)
            other_conductance = _payload_metric(other, "conductance")
            other_internal = _payload_metric(other, "internal_edge_ratio")
            at_least_as_good = other_f1 >= f1 and other_conductance <= conductance and other_internal >= internal
            strictly_better = other_f1 > f1 or other_conductance < conductance or other_internal > internal
            if at_least_as_good and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(payload)
    return sorted(
        (_compact_payload(payload) for payload in frontier),
        key=lambda payload: (
            -float(payload.get(f1_name) or payload.get("raw_pseudo_f1") or 0.0),
            float(payload.get("conductance") or 0.0),
            -float(payload.get("internal_edge_ratio") or 0.0),
        ),
    )


def _assign_alignment_labels(payloads: list[dict[str, Any]]) -> None:
    """Classify candidates relative to their query's top-r distribution."""

    if not payloads:
        return
    f1_values = sorted(_payload_metric(payload, "raw_pseudo_f1") for payload in payloads)
    conductance_values = sorted(_payload_metric(payload, "conductance") for payload in payloads)
    internal_values = sorted(_payload_metric(payload, "internal_edge_ratio") for payload in payloads)
    f1_q75 = f1_values[int((len(f1_values) - 1) * 0.75)]
    conductance_q25 = conductance_values[int((len(conductance_values) - 1) * 0.25)]
    internal_q75 = internal_values[int((len(internal_values) - 1) * 0.75)]
    for payload in payloads:
        label_aligned = _payload_metric(payload, "raw_pseudo_f1") >= f1_q75
        structure_aligned = (
            _payload_metric(payload, "conductance") <= conductance_q25
            and _payload_metric(payload, "internal_edge_ratio") >= internal_q75
        )
        if label_aligned and structure_aligned:
            alignment = "both-aligned"
        elif label_aligned:
            alignment = "label-aligned"
        elif structure_aligned:
            alignment = "structure-aligned"
        else:
            alignment = "conflicting"
        payload["alignment_label"] = alignment
        payload.setdefault("metrics", {})["alignment_label"] = alignment


def _alignment_counts(payloads: list[dict[str, Any]]) -> dict[str, int]:
    counts = {label: 0 for label in PROTOCOL_STANDARD["alignment_labels"]}
    for payload in payloads:
        label = str(payload.get("alignment_label") or "conflicting")
        counts[label] = counts.get(label, 0) + 1
    return counts


def _report_alignment_label(payloads: list[dict[str, Any]]) -> str:
    if not payloads:
        return "conflicting"
    counts = _alignment_counts(payloads)
    label_ratio = safe_div(counts["label-aligned"] + counts["both-aligned"], len(payloads))
    structure_ratio = safe_div(counts["structure-aligned"] + counts["both-aligned"], len(payloads))
    if label_ratio >= 0.5 and structure_ratio >= 0.5:
        return "both-aligned"
    if label_ratio >= 0.5:
        return "label-aligned"
    if structure_ratio >= 0.5:
        return "structure-aligned"
    return "conflicting"


def _edge_set(graph: GraphCSR, nodes: set[int]) -> set[tuple[int, int]]:
    return {tuple(edge) for edge in graph.induced_edges(nodes)}


def _jaccard(left: set[Any], right: set[Any]) -> float:
    return safe_div(len(left & right), len(left | right))


def _support_vector(evidence: dict[str, Any]) -> dict[str, float]:
    vector = evidence.get("support_vector") or {}
    return {str(key): float(value or 0.0) for key, value in vector.items()}


def _top_m_overlap_view(
    graph: GraphCSR,
    results: list[SearchResult],
    payloads: list[dict[str, Any]],
    m: int,
    duplicate_jaccard_threshold: float,
) -> dict[str, Any]:
    """Select display-only overlapping communities without using labels."""

    if not results or not payloads:
        return {"status": "empty_candidate_pool", "communities": []}
    ranked = rank_balanced(payloads)
    by_key = {
        (payload.get("source"), payload.get("concept_id"), payload.get("score"), payload.get("community_size")): idx
        for idx, payload in enumerate(payloads)
    }
    selected: list[dict[str, Any]] = []
    selected_nodes: list[set[int]] = []
    rank1_nodes: set[int] | None = None
    rank1_edges: set[tuple[int, int]] | None = None
    skipped_duplicates = 0
    for row in ranked:
        key = (row.get("source"), row.get("concept_id"), row.get("score"), row.get("community_size"))
        idx = by_key.get(key)
        if idx is None:
            continue
        nodes = {int(node) for node in results[idx].community}
        if selected_nodes and max(_jaccard(nodes, other) for other in selected_nodes) >= duplicate_jaccard_threshold:
            skipped_duplicates += 1
            continue
        edges = _edge_set(graph, nodes)
        if rank1_nodes is None:
            rank1_nodes = nodes
            rank1_edges = edges
        rank1_nodes_safe = rank1_nodes or set()
        rank1_edges_safe = rank1_edges or set()
        metrics = row.get("metrics") or {}
        evidence = row.get("evidence") or {}
        community = {
            "rank": len(selected) + 1,
            "source": row.get("source"),
            "concept_id": row.get("concept_id"),
            "score": row.get("score"),
            "selector_score": row.get("selector_score"),
            "selector_trace": row.get("selector_trace"),
            "community_size": len(nodes),
            "community_nodes": sorted(nodes),
            "dominant_concept": evidence.get("dominant_concept"),
            "support_vector": _support_vector(evidence),
            "conductance": metrics.get("conductance"),
            "internal_edge_ratio": metrics.get("internal_edge_ratio"),
            "boundary_leakage": metrics.get("boundary_leakage"),
            "node_overlap_with_rank1": len(nodes & rank1_nodes_safe),
            "edge_overlap_with_rank1": len(edges & rank1_edges_safe),
            "node_jaccard_with_rank1": _jaccard(nodes, rank1_nodes_safe),
            "edge_jaccard_with_rank1": _jaccard(edges, rank1_edges_safe),
            "offline_metrics": {
                "raw_pseudo_f1": metrics.get("raw_pseudo_f1"),
                "lcc_f1": metrics.get("lcc_f1"),
                "query_component_f1": metrics.get("query_component_f1"),
                "filtered_f1": metrics.get("filtered_f1"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
            },
        }
        selected.append(community)
        selected_nodes.append(nodes)
        if len(selected) >= m:
            break
    status = "ok" if len(selected) >= min(m, len(payloads)) else "limited_distinct_candidates"
    return {
        "status": status,
        "m_requested": m,
        "m_returned": len(selected),
        "duplicate_jaccard_threshold": duplicate_jaccard_threshold,
        "selection_rule": "balanced selector order plus candidate-level node-Jaccard duplicate filter; labels/F1/oracle are not used",
        "rank1_unchanged": True,
        "skipped_duplicates": skipped_duplicates,
        "communities": selected,
    }

def _protocol_summary(per_query_payloads: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate score-selected, oracle, constrained, and Pareto protocol views."""

    query_payloads = [query for query in per_query_payloads if query.get("top_r_results")]
    score_best = [query["top_r_results"][0] for query in query_payloads]
    best_raw = [_best_payload(query["top_r_results"], "raw_pseudo_f1") for query in query_payloads]
    best_lcc = [_best_payload(query["top_r_results"], "lcc_f1") for query in query_payloads]
    best_query_component = [_best_payload(query["top_r_results"], "query_component_f1") for query in query_payloads]
    best_filtered = [_best_payload(query["top_r_results"], "filtered_f1") for query in query_payloads]
    best_structure = [_best_structure_payload(query["top_r_results"]) for query in query_payloads]
    balanced = [
        select_balanced(query["top_r_results"])
        for query in query_payloads
    ]
    all_payloads = [payload for query in query_payloads for payload in query["top_r_results"]]

    def constrained(metric_name: str, threshold: float) -> dict[str, Any]:
        selected = [
            _best_payload(
                [payload for payload in query["top_r_results"] if _payload_metric(payload, "conductance") <= threshold],
                metric_name,
            )
            for query in query_payloads
        ]
        present = [payload for payload in selected if payload is not None]
        summary = _protocol_aggregate(present)
        summary["coverage"] = safe_div(len(present), len(query_payloads))
        return summary

    return {
        "standard": PROTOCOL_STANDARD,
        "main_reporting_note": "Use best_by_balanced_selector as the main online rank1 result; report protocol metrics together and do not use avg_f1 alone.",
        "best_by_score": _protocol_aggregate(score_best),
        "best_by_raw_pseudo_f1": _protocol_aggregate([payload for payload in best_raw if payload is not None]),
        "best_by_lcc_f1": _protocol_aggregate([payload for payload in best_lcc if payload is not None]),
        "best_by_query_component_f1": _protocol_aggregate([
            payload for payload in best_query_component if payload is not None
        ]),
        "best_by_filtered_f1": _protocol_aggregate([payload for payload in best_filtered if payload is not None]),
        "best_by_structure": _protocol_aggregate([payload for payload in best_structure if payload is not None]),
        "best_by_balanced_selector": _protocol_aggregate([
            payload for payload in balanced if payload is not None
        ]),
        "best_by_evidence_aware_selector": _protocol_aggregate([
            payload for payload in balanced if payload is not None
        ]),
        "best_raw_f1_under_conductance_0p7": constrained("raw_pseudo_f1", 0.7),
        "best_raw_f1_under_conductance_0p8": constrained("raw_pseudo_f1", 0.8),
        "best_lcc_f1_under_conductance_0p7": constrained("lcc_f1", 0.7),
        "best_lcc_f1_under_conductance_0p8": constrained("lcc_f1", 0.8),
        "pareto_frontier_raw_pseudo": _pareto_frontier(all_payloads, "raw_pseudo_f1"),
        "alignment_counts": _alignment_counts(all_payloads),
        "score_best_alignment_counts": _alignment_counts(score_best),
        "alignment_label": _report_alignment_label(score_best),
    }


def estimate_concept_utility(per_query_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Estimate concept usefulness from completed search results.

    This is a diagnostic proxy only. It should not be interpreted as supervised
    concept quality because labels are pseudo labels and structure is included.
    """

    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    for query_payload in per_query_results:
        for result in query_payload["top_r_results"]:
            concept_id = int(result["concept_id"])
            metrics = result["metrics"]
            # Proxy utility emphasizes structural compactness and query relevance under weak pseudo labels.
            utility = (
                float(metrics.get("internal_edge_ratio") or 0.0)
                + float(metrics.get("density") or 0.0)
                + float(metrics.get("precision") or 0.0)
                - float(metrics.get("conductance") or 0.0)
            )
            sums[concept_id] = sums.get(concept_id, 0.0) + utility
            counts[concept_id] = counts.get(concept_id, 0) + 1
    utility = {str(k): sums[k] / counts[k] for k in sorted(sums)}
    return {"concept_utility": utility, "concept_counts": {str(k): counts[k] for k in sorted(counts)}}


def _mean_metric(records: list[dict[str, Any]], key: str) -> float:
    values = [float(record[key]) for record in records if record.get(key) is not None]
    return sum(values) / len(values) if values else 0.0


def _community_set_view(
    graph: GraphCSR,
    results: list[SearchResult],
    payloads: list[dict[str, Any]],
    targets: list[set[int]],
    max_communities: int,
    duplicate_threshold: float,
    max_community_size: int,
    output_budget: int,
) -> dict[str, Any]:
    """Select the online community set and score it without feeding it back."""

    if not results or not payloads:
        return {"status": "empty_candidate_pool", "hungarian_f1": None, "predicted_communities": []}
    selection = select_community_set(
        results,
        payloads,
        max_communities,
        int(max_community_size),
        int(output_budget),
        duplicate_threshold,
        max_communities=max_communities,
    )
    predicted = [set(int(node) for node in entry["nodes"]) for entry in selection["predicted_communities"]]
    reference = [set(target) for target in targets if target]
    f1 = hungarian_f1(predicted, reference) if predicted and reference else None
    sizes = [len(nodes) for nodes in predicted]
    selected = selection["predicted_communities"]
    return {
        "hungarian_f1": f1,
        "predicted_communities": [
            {
                key: entry[key]
                for key in ("rank", "size", "source", "concept_id", "conductance", "internal_edge_ratio", "selection_reason")
            }
            for entry in selected
        ],
        "predicted_sizes": sizes,
        "mean_size": (sum(sizes) / len(sizes)) if sizes else 0.0,
        "mean_conductance": _mean_metric(selected, "conductance"),
        "mean_internal_edge_ratio": _mean_metric(selected, "internal_edge_ratio"),
        "actual_m": selection["actual_m"],
        "c1_rank": selection["c1_rank"],
        "candidate_count": selection["candidate_count"],
        "duplicate_skipped": selection["duplicate_skipped"],
        "selection_trace": selection["selection_trace"],
        "gt_t_accessed": False,
    }


def _community_set_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the online community-set view across queries."""

    scored = [float(row["hungarian_f1"]) for row in rows if row.get("hungarian_f1") is not None]
    if not rows:
        return {"queries_scored": 0, "avg_hungarian_f1": None}
    return {
        "queries_scored": len(scored),
        "avg_hungarian_f1": (sum(scored) / len(scored)) if scored else None,
        "avg_communities": sum(float(row["actual_m"]) for row in rows) / len(rows),
        "avg_size": sum(float(row["mean_size"]) for row in rows) / len(rows),
        "avg_conductance": _mean_metric(rows, "mean_conductance"),
        "avg_internal_edge_ratio": _mean_metric(rows, "mean_internal_edge_ratio"),
        "avg_candidate_count": sum(float(row["candidate_count"]) for row in rows) / len(rows),
    }


def evaluate_queries(
    bundle: DatasetBundle,
    searcher: StrictCommunitySearcher,
    max_queries: int,
    return_top_m: Optional[bool] = None,
    top_m: Optional[int] = None,
    duplicate_jaccard_threshold: float = 0.8,
) -> dict[str, Any]:
    """Run search on dataset queries and build the canonical report payload.

    The reference community never reaches the searcher: candidates are produced
    online, the paper's community-set selection turns them into at most
    ``M_max`` distinct outputs, and labels are only used afterwards for scoring.
    """

    search_config = searcher.config
    selection_enabled = (
        bool(search_config.community_set_evaluation) if return_top_m is None else bool(return_top_m)
    )
    community_cap = int(search_config.max_communities) if top_m is None else int(top_m)
    per_query: list[dict[str, Any]] = []
    best_by_score: list[SearchResult] = []
    set_rows: list[dict[str, Any]] = []

    for query in bundle.queries[:max_queries]:
        query_nodes = tuple(int(node) for node in query.query_nodes)
        labels = _label_sets(bundle.graph, query.target_community, query_nodes)
        if search_config.efficient_policy:
            results = searcher.search_efficient(query.qid, query_nodes)
            profile = searcher.last_efficient_profile or {}
            policy = profile.get("policy") or {}
            ledger = profile.get("work_ledger") or {}
            efficient_view = {
                "budget": ledger.get("budget"),
                "total_work": ledger.get("total_work"),
                "executed_sources": len(policy.get("executed_sources") or []),
                "skipped_sources": len(policy.get("skipped_sources") or []),
                "conditional_not_triggered": len(policy.get("conditional_not_triggered") or []),
            }
        else:
            results = searcher.search(query.qid, query_nodes)
            efficient_view = None
        result_payloads = [result_payload(result, labels) for result in results]
        _assign_alignment_labels(result_payloads)
        balanced_best = select_balanced(result_payloads)
        top_m_view = (
            _top_m_overlap_view(bundle.graph, results, result_payloads, community_cap, duplicate_jaccard_threshold)
            if selection_enabled else None
        )
        community_set = _community_set_view(
            bundle.graph,
            results,
            result_payloads,
            list(query.target_communities) or ([set(query.target_community)] if query.target_community else []),
            community_cap,
            duplicate_jaccard_threshold,
            int(search_config.max_community_size),
            int(search_config.output_budget),
        ) if selection_enabled else {"status": "community_set_evaluation_disabled", "hungarian_f1": None}
        if community_set.get("hungarian_f1") is not None:
            set_rows.append(community_set)
        score_best = results[0] if results else None
        if score_best is not None:
            best_by_score.append(score_best)
        per_query.append({
            "qid": query.qid,
            "query_nodes": list(query.query_nodes),
            "target_size": None if query.target_community is None else len(query.target_community),
            "top_r_results": result_payloads,
            "best_by_score": result_payloads[0] if result_payloads else None,
            "best_by_balanced_selector": balanced_best,
            "best_by_evidence_aware_selector": balanced_best,
            "best_by_f1": _best_payload(result_payloads, "raw_pseudo_f1"),
            "top_m_overlap_view": top_m_view,
            "community_set": community_set,
            "efficient_policy": efficient_view,
            "evaluation_protocol": {
                "best_by_balanced_selector": balanced_best,
                "best_by_evidence_aware_selector": balanced_best,
                "best_by_raw_pseudo_f1": _best_payload(result_payloads, "raw_pseudo_f1"),
                "best_by_lcc_f1": _best_payload(result_payloads, "lcc_f1"),
                "best_by_query_component_f1": _best_payload(result_payloads, "query_component_f1"),
                "best_by_filtered_f1": _best_payload(result_payloads, "filtered_f1"),
                "best_by_structure": _best_structure_payload(result_payloads),
                "pareto_frontier_raw_pseudo": _pareto_frontier(result_payloads, "raw_pseudo_f1"),
                "alignment_counts": _alignment_counts(result_payloads),
            },
        })

    protocol_summary = _protocol_summary(per_query)
    score_best = _aggregate(best_by_score)
    # Search runs without labels, so label-dependent fields are recomputed here
    # from the post-hoc protocol metrics instead of the empty search metrics.
    score_payloads = [query["best_by_score"] for query in per_query if query["best_by_score"]]
    score_best.update({
        "avg_target_size": _average_payload(score_payloads, "raw_pseudo_label_size"),
        "avg_intersection": _average_payload(score_payloads, "raw_pseudo_intersection"),
        "avg_precision": _average_payload(score_payloads, "raw_pseudo_precision"),
        "avg_recall": _average_payload(score_payloads, "raw_pseudo_recall"),
        "avg_f1": _average_payload(score_payloads, "raw_pseudo_f1"),
        "avg_jaccard": _average_payload(score_payloads, "raw_pseudo_jaccard"),
    })
    oracle_payloads = [query["best_by_f1"] for query in per_query if query["best_by_f1"]]
    oracle_best = {
        "num_queries": len(oracle_payloads),
        "avg_f1": _average_payload(oracle_payloads, "raw_pseudo_f1"),
        "avg_size": _average_payload(oracle_payloads, "community_size"),
        "avg_conductance": _average_payload(oracle_payloads, "conductance"),
        "avg_internal_edge_ratio": _average_payload(oracle_payloads, "internal_edge_ratio"),
    }
    return {
        "num_queries": len(per_query),
        "community_set": _community_set_summary(set_rows),
        "best_by_score": score_best,
        "oracle_best_by_f1": oracle_best,
        "evaluation_protocol": protocol_summary,
        "utility_estimate": estimate_concept_utility(per_query),
        "per_query": per_query,
        # Backward-compatible single-community view for quick terminal inspection.
        **score_best,
    }

