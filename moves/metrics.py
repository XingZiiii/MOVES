from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from statistics import mean
from typing import Any, Optional, Sequence, Set

from scipy.optimize import linear_sum_assignment

from moves.graph import GraphCSR
from moves.utils import safe_div


def pair_f1(prediction: Set[int], target: Set[int]) -> float:
    """Pairwise node-set F1 used by overlap-aware evaluation."""

    denominator = len(prediction) + len(target)
    return 1.0 if denominator == 0 else (2.0 * len(prediction & target) / denominator)


def node_jaccard(left: Set[int], right: Set[int]) -> float:
    """Exact node-set Jaccard with the canonical empty-set convention."""

    union = left | right
    return 1.0 if not union else len(left & right) / len(union)


def matched_pair_f1(predictions: Sequence[Set[int]], targets: Sequence[Set[int]]) -> list[float]:
    """Return deterministic maximum-weight Pair-F1 matches for one query."""

    if not predictions or not targets:
        return []
    matrix = [[pair_f1(prediction, target) for target in targets] for prediction in predictions]
    rows, columns = linear_sum_assignment(matrix, maximize=True)
    return [float(matrix[row][column]) for row, column in zip(rows, columns)]


def hungarian_f1(predictions: Sequence[Set[int]], targets: Sequence[Set[int]]) -> float:
    """Maximum-weight one-to-one matching F1, normalized by max(M, T)."""

    denominator = max(len(predictions), len(targets))
    return 1.0 if denominator == 0 else sum(matched_pair_f1(predictions, targets)) / denominator


def coverage_at_threshold(
    predictions: Sequence[Set[int]], targets: Sequence[Set[int]], threshold: float = 0.5
) -> float:
    """Fraction of GT communities covered by at least one prediction."""

    if not targets:
        return 1.0
    return mean(max((pair_f1(prediction, target) for prediction in predictions), default=0.0) >= threshold for target in targets)


def redundancy(predictions: Sequence[Set[int]]) -> float:
    """Mean pairwise node Jaccard among predicted communities."""

    pairs = list(combinations(predictions, 2))
    if not pairs:
        return 0.0
    return mean(node_jaccard(left, right) for left, right in pairs)


def community_set_metrics(predictions: Sequence[Set[int]], targets: Sequence[Set[int]]) -> dict[str, Any]:
    """Return the shared effectiveness and cardinality metrics for one query."""

    m, t = len(predictions), len(targets)
    pred_sizes = [len(nodes) for nodes in predictions]
    target_sizes = [len(nodes) for nodes in targets]
    avg_pred = mean(pred_sizes) if pred_sizes else 0.0
    avg_target = mean(target_sizes) if target_sizes else 0.0
    matching = [[pair_f1(prediction, target) for target in targets] for prediction in predictions]
    return {
        "hungarian_f1": hungarian_f1(predictions, targets),
        "coverage_at_0p5": coverage_at_threshold(predictions, targets, 0.5),
        "coverage_at_0p3": coverage_at_threshold(predictions, targets, 0.3),
        "redundancy": redundancy(predictions),
        "predicted_m": m,
        "gt_t": t,
        "abs_cardinality_error": abs(m - t),
        "exact_cardinality": m == t,
        "over_generated": m > t,
        "under_generated": m < t,
        "avg_predicted_size": avg_pred,
        "avg_gt_size": avg_target,
        "predicted_to_gt_size_ratio": safe_div(avg_pred, avg_target),
        "matching_pair_f1": matching,
        "matched_pair_f1": matched_pair_f1(predictions, targets),
        "predicted_community_sizes": pred_sizes,
        "gt_community_sizes": target_sizes,
    }


@dataclass(frozen=True)
class CommunityMetrics:
    """Label-consistency and structural quality metrics for one community."""

    size: int
    target_size: Optional[int]
    intersection: Optional[int]
    precision: Optional[float]
    recall: Optional[float]
    conductance: float
    density: float
    internal_edge_ratio: float
    boundary_leakage: float
    query_contained: bool
    connected: bool
    num_internal_edges: int
    num_boundary_edges: int
    avg_internal_degree: float
    avg_boundary_degree: float
    jaccard: Optional[float] = None
    f1: Optional[float] = None


def _is_connected(graph: GraphCSR, community: Set[int]) -> bool:
    """Check whether the induced community subgraph is connected."""

    if not community:
        return False
    seed = next(iter(community))
    return graph.connected_component_containing(community, [seed]) == community


def evaluate_community(
    graph: GraphCSR,
    community: Set[int],
    target: Optional[Sequence[int]] = None,
    query_nodes: Optional[Sequence[int]] = None,
) -> CommunityMetrics:
    """Evaluate a community against optional pseudo labels and graph structure.

    The conductance definition matches the project's protocol reports:
    ``boundary_edges / (2 * internal_edges + boundary_edges)``. This avoids
    mixing it with the alternative min-volume conductance formula.
    """

    if not community:
        return CommunityMetrics(
            size=0,
            target_size=None if target is None else len(target),
            intersection=None if target is None else 0,
            precision=None if target is None else 0.0,
            recall=None if target is None else 0.0,
            conductance=0.0,
            density=0.0,
            internal_edge_ratio=0.0,
            boundary_leakage=0.0,
            query_contained=False,
            connected=False,
            num_internal_edges=0,
            num_boundary_edges=0,
            avg_internal_degree=0.0,
            avg_boundary_degree=0.0,
        )
    internal_edges = 0
    boundary_edges = 0
    volume = 0
    for u in community:
        nbrs = graph.neighbors(u)
        volume += len(nbrs)
        for v_raw in nbrs:
            v = int(v_raw)
            if v in community:
                if u < v:
                    internal_edges += 1
            else:
                boundary_edges += 1
    possible = len(community) * (len(community) - 1) / 2.0
    conductance = safe_div(boundary_edges, (2 * internal_edges + boundary_edges))
    density = safe_div(internal_edges, possible)
    internal_ratio = safe_div(2 * internal_edges, volume)
    leakage = safe_div(boundary_edges, volume)

    jaccard = None
    f1 = None
    target_size = None
    intersection = None
    precision = None
    recall = None
    if target is not None:
        target_set = {int(n) for n in target}
        target_size = len(target_set)
        inter = len(community & target_set)
        intersection = inter
        union = len(community | target_set)
        precision = safe_div(inter, len(community))
        recall = safe_div(inter, len(target_set))
        jaccard = safe_div(inter, union)
        f1 = safe_div(2 * precision * recall, precision + recall)
    query_contained = False if query_nodes is None else set(int(n) for n in query_nodes).issubset(community)
    return CommunityMetrics(
        size=len(community),
        target_size=target_size,
        intersection=intersection,
        precision=precision,
        recall=recall,
        conductance=conductance,
        density=density,
        internal_edge_ratio=internal_ratio,
        boundary_leakage=leakage,
        query_contained=query_contained,
        connected=_is_connected(graph, community),
        num_internal_edges=internal_edges,
        num_boundary_edges=boundary_edges,
        avg_internal_degree=safe_div(2 * internal_edges, len(community)),
        avg_boundary_degree=safe_div(boundary_edges, len(community)),
        jaccard=jaccard,
        f1=f1,
    )
