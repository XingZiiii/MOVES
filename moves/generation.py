from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cmp_to_key
import sys
import time
from typing import Any, Callable, Iterator, Sequence

import torch

from moves.config import SearchConfig
from moves.data import FeatureStore, fused_feature_tensor
from moves.graph import GraphCSR
from moves.index import ConceptIndex
from moves.metrics import CommunityMetrics, evaluate_community
from moves.utils import safe_div


@dataclass
class GeneratedCandidate:
    """Online-visible candidate generated before selector/evaluation labels."""

    source: str
    concept_id: int
    community: set[int]
    score: float
    candidate_size: int
    frontier_steps: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryRuntime:
    """Per-query optional cache and lightweight profiling state."""

    cache_enabled: bool = False
    profile_enabled: bool = False
    caches: dict[str, dict[Any, Any]] = field(default_factory=lambda: defaultdict(dict))
    times: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    counts: Counter[str] = field(default_factory=Counter)
    weighted_edges: set[tuple[int, int, int]] = field(default_factory=set)
    cache_entry_count: int = 0
    estimated_cache_bytes: int = 0

    @staticmethod
    def _shallow_size(value: Any) -> int:
        """Estimate cache ownership without recursively walking graph-sized objects."""

        size = sys.getsizeof(value)
        if isinstance(value, torch.Tensor):
            return size + value.numel() * value.element_size()
        if isinstance(value, dict):
            return size + sum(sys.getsizeof(key) + sys.getsizeof(item) for key, item in value.items())
        if isinstance(value, (list, tuple, set, frozenset)):
            return size + sum(sys.getsizeof(item) for item in value)
        return size

    @contextmanager
    def timed(self, name: str) -> Iterator[None]:
        if not self.profile_enabled:
            yield
            return
        started = time.perf_counter()
        try:
            yield
        finally:
            self.times[name] += time.perf_counter() - started

    def count(self, name: str, amount: int = 1) -> None:
        if self.profile_enabled:
            self.counts[name] += amount

    def cached(self, name: str, key: Any, compute: Callable[[], Any]) -> Any:
        if not self.cache_enabled:
            return compute()
        cache = self.caches[name]
        if key in cache:
            self.count(f"{name}_cache_hits")
            return cache[key]
        self.count(f"{name}_cache_misses")
        value = compute()
        cache[key] = value
        if self.profile_enabled:
            self.cache_entry_count += 1
            self.estimated_cache_bytes += self._shallow_size(key) + self._shallow_size(value)
        return value

    def snapshot(self) -> dict[str, Any]:
        edge_calls = self.counts.get("edge_weight_calls", 0)
        edge_hits = self.counts.get("edge_weight_cache_hits", 0)
        return {
            "times": dict(self.times),
            "counts": dict(self.counts),
            "edge_weight_cache_hit_rate": safe_div(edge_hits, edge_calls),
            "unique_weighted_edge_count": len(self.weighted_edges),
            "query_cache_entry_count": self.cache_entry_count,
            "query_cache_estimated_bytes": self.estimated_cache_bytes,
            "query_cache_entries_by_name": {name: len(cache) for name, cache in self.caches.items()},
        }

    def release(self) -> None:
        """Drop every query-owned cache entry before the next query starts."""

        self.caches.clear()
        self.weighted_edges.clear()
        self.cache_entry_count = 0
        self.estimated_cache_bytes = 0


def fused_features(feature_store: FeatureStore) -> torch.Tensor:
    """Concatenate observed modalities into one normalized feature view for search."""

    return fused_feature_tensor(feature_store)


def concept_similarity(alpha: torch.Tensor, feature_store: FeatureStore, index: ConceptIndex) -> torch.Tensor:
    """Approximate concept similarity from activation co-occurrence.

    The main search path only needs a light redundancy penalty when selecting
    query concepts. Full prototype tensors are not available in ``ConceptIndex``,
    so activation-space cosine is used here.
    """

    activations = index.activations.float()
    concept = activations.T
    concept = concept / concept.norm(dim=1, keepdim=True).clamp_min(1.0e-12)
    return concept @ concept.T


def component_containing_queries(graph: GraphCSR, nodes: set[int], query_nodes: Sequence[int]) -> set[int]:
    """Return the query-containing component if all query nodes are present."""

    qset = {int(node) for node in query_nodes}
    if not qset.issubset(nodes):
        return set()
    comp = graph.connected_component_containing(nodes, [next(iter(qset))])
    return comp if qset.issubset(comp) else set()


class CoverageOrientedGenerator:
    """Generate greedy-compatible coverage candidates without using labels.

    It ports the validated debug simulator logic into the online search package:
    query-local concept selection, concept-conditioned diffusion, multi-scale
    prefixes, relaxed-boundary prefixes, and Jaccard de-duplication.
    """

    def __init__(
        self,
        graph: GraphCSR,
        feature_store: FeatureStore,
        index: ConceptIndex,
        alpha: torch.Tensor,
        config: SearchConfig,
        runtime: QueryRuntime,
        fused: torch.Tensor,
    ) -> None:
        self.graph = graph
        self.feature_store = feature_store
        self.index = index
        self.alpha = alpha.cpu()
        self.config = config
        self.fused = fused
        self.concept_sim = concept_similarity(self.alpha, feature_store, index)
        self.runtime = runtime

    def set_runtime(self, runtime: QueryRuntime) -> None:
        self.runtime = runtime

    def incremental_state(self, *, scope_nodes: set[int] | None = None, concept_id: int | None = None) -> Any | None:
        """Build the opt-in P56 trajectory state without changing default search."""

        if not self.config.incremental_structural_stats:
            return None
        from debug.p56_incremental_structural_stats import IncrementalStructuralState

        edge_weight = None
        if concept_id is not None:
            edge_weight = lambda u, v: self.edge_weight(u, v, int(concept_id))
        return IncrementalStructuralState(self.graph, scope_nodes=scope_nodes, edge_weight=edge_weight)

    def sync_incremental_state(self, state: Any | None, community: set[int]) -> Any | None:
        """Apply the exact membership delta for one trajectory candidate."""

        if state is None:
            return None
        tracked = (
            ("neighbor_visits", "incremental_neighbor_visits"),
            ("avoided_full_rescans", "incremental_avoided_full_rescans"),
            ("preview_add_count", "incremental_preview_add_count"),
            ("multi_node_component_delta_count", "incremental_multi_node_component_delta_count"),
        )
        before = {key: int(state.profile[key]) for key, _ in tracked}
        with self.runtime.timed("incremental_edge_extraction_time"):
            state.apply_difference(community - state.membership, state.membership - community)
        for key, runtime_key in tracked:
            self.runtime.count(runtime_key, int(state.profile[key]) - before[key])
        return state

    def incremental_metrics(
        self, state: Any | None, community: set[int], query_nodes: Sequence[int]
    ) -> CommunityMetrics | None:
        """Materialize global unweighted metrics from the current trajectory state."""

        if state is None or state.membership != community:
            return None
        snapshot = state.snapshot()
        values = snapshot.metrics()
        query_set = {int(node) for node in query_nodes}
        connected = bool(community) and self.graph.connected_component_containing(community, [next(iter(community))]) == community
        return CommunityMetrics(
            size=int(values["size"]),
            target_size=None,
            intersection=None,
            precision=None,
            recall=None,
            conductance=float(values["conductance"]),
            density=float(values["density"]),
            internal_edge_ratio=float(values["internal_edge_ratio"]),
            boundary_leakage=float(values["boundary_leakage"]),
            query_contained=query_set.issubset(community),
            connected=connected,
            num_internal_edges=int(values["num_internal_edges"]),
            num_boundary_edges=int(values["num_boundary_edges"]),
            avg_internal_degree=safe_div(2 * int(values["num_internal_edges"]), len(community)),
            avg_boundary_degree=safe_div(int(values["num_boundary_edges"]), len(community)),
        )

    def score_order(self, rows: list[Any]) -> list[Any]:
        """Stable score ordering with an exact fallback near numeric boundaries."""

        if not self.config.incremental_structural_stats:
            return sorted(rows, key=lambda row: row.score, reverse=True)
        from debug.p56_incremental_structural_stats import requires_exact_fallback

        def compare(left: Any, right: Any) -> int:
            left_score, right_score = float(left.score), float(right.score)
            if requires_exact_fallback(left_score, right_score):
                left_full = getattr(left, "_p56_full_score", None)
                right_full = getattr(right, "_p56_full_score", None)
                if left_full is not None and right_full is not None:
                    self.runtime.count("incremental_ambiguous_comparisons")
                    with self.runtime.timed("incremental_fallback_time"):
                        left_score, right_score = float(left_full()), float(right_full())
                    self.runtime.count("incremental_exact_fallbacks")
            return -1 if left_score > right_score else (1 if left_score < right_score else 0)

        return sorted(rows, key=cmp_to_key(compare))

    def remember_full_score(self, row: Any, resolver: Callable[[], float]) -> None:
        """Retain one lazy historical score callback for an ambiguous comparison."""

        if self.config.incremental_structural_stats:
            row._p56_full_score = resolver

    def edge_weight(self, u: int, v: int, concept_id: int) -> float:
        """Concept-conditioned weight for one real graph edge."""

        self.runtime.count("edge_weight_calls")
        key = (int(concept_id), min(int(u), int(v)), max(int(u), int(v)))
        if self.runtime.profile_enabled:
            self.runtime.weighted_edges.add(key)

        def compute() -> float:
            activation = float(self.index.activations[u, concept_id] * self.index.activations[v, concept_id])
            sim = float((1.0 + (self.fused[u] * self.fused[v]).sum().item()) * 0.5)
            return max(0.0, activation * sim)

        return self.runtime.cached("edge_weight", key, compute)

    def query_similarity(self, node: int, qset: set[int], concept_id: int) -> float:
        """Node relevance to the query and selected concept."""

        self.runtime.count("query_similarity_calls")
        key = (int(concept_id), int(node))

        def compute() -> float:
            sims = [float((self.fused[node] * self.fused[q]).sum().item()) for q in qset]
            return float(self.index.activations[node, concept_id].item()) + safe_div(sum(sims), len(sims))

        return self.runtime.cached("query_similarity", key, compute)

    def k_hop_nodes(self, query_nodes: Sequence[int], hops: int) -> set[int]:
        self.runtime.count("k_hop_calls")
        key = int(hops)
        with self.runtime.timed("query_local_pool_time"):
            return set(self.runtime.cached(
                "k_hop_nodes", key,
                lambda: self.graph.k_hop_neighbors(query_nodes, hops),
            ))

    def structural_metrics(self, community: set[int], query_nodes: Sequence[int], state: Any | None = None):
        self.runtime.count("evaluate_community_calls")
        key = frozenset(community)
        with self.runtime.timed("structural_metric_time"):
            incremental = self.incremental_metrics(state, community, query_nodes)
            if incremental is not None:
                self.runtime.count("incremental_structural_metric_calls")
                return incremental
            return self.runtime.cached(
                "structural_metrics", key,
                lambda: evaluate_community(self.graph, community, None, query_nodes=query_nodes),
            )

    def component(self, nodes: set[int], query_nodes: Sequence[int]) -> set[int]:
        self.runtime.count("component_bfs_calls")
        return component_containing_queries(self.graph, nodes, query_nodes)

    def query_local_edge_support(self, query_nodes: Sequence[int]) -> torch.Tensor:
        """Average per-concept support over true edges incident to query nodes."""

        num_concepts = int(self.index.activations.shape[1])
        support = torch.zeros(num_concepts, dtype=torch.float32)
        edge_count = 0
        for q_raw in query_nodes:
            q = int(q_raw)
            q_act = self.index.activations[q]
            for nbr_raw in self.graph.neighbors(q):
                nbr = int(nbr_raw)
                support += q_act * self.index.activations[nbr]
                edge_count += 1
        return support / float(edge_count) if edge_count else support

    def select_concepts(self, query_nodes: Sequence[int]) -> list[int]:
        """Select top query concepts from node activations and local edge support."""

        with self.runtime.timed("concept_selection_time"):
            q = torch.tensor([int(node) for node in query_nodes], dtype=torch.long)
            query_act = self.runtime.cached(
                "query_activation", "mean",
                lambda: self.index.activations[q].mean(dim=0),
            )
            edge_support = self.query_local_edge_support(query_nodes)
            score = (
                self.config.query_concept_lambda_q * query_act
                + self.config.query_concept_lambda_e * edge_support
            )
            score = score.masked_fill(~self.index.valid_concepts, -1.0e9)
            selected: list[int] = []
            count = min(self.config.query_concept_topk, int(self.index.valid_concepts.sum().item()))
            for _ in range(max(0, count)):
                current = score.clone()
                if selected:
                    penalty = torch.stack([self.concept_sim[:, k] for k in selected], dim=1).max(dim=1).values
                    current = current - 0.10 * penalty
                    current[selected] = -1.0e9
                concept_id = int(torch.argmax(current).item())
                if float(current[concept_id].item()) < -1.0e8:
                    break
                selected.append(concept_id)
            return selected

    def candidate_nodes(self, query_nodes: Sequence[int], concept_id: int, top_b_scale: float = 1.0) -> set[int]:
        """Collect query-local nodes and concept-index postings."""

        self.runtime.count("candidate_nodes_calls")
        with self.runtime.timed("candidate_node_time"):
            qset = {int(node) for node in query_nodes}
            candidates = self.k_hop_nodes(query_nodes, self.config.hops + 1)
            take = int(self.config.top_b * top_b_scale)
            for node_id, _ in self.index.inverted.get(concept_id, [])[:take]:
                candidates.add(int(node_id))
            candidates.update(qset)
            if len(candidates) > self.config.b_max:
                scored = [(self.query_similarity(node, qset, concept_id), node) for node in candidates]
                scored.sort(reverse=True)
                candidates = {node for _, node in scored[: self.config.b_max]}
                candidates.update(qset)
            return candidates

    def weighted_adjacency(
        self,
        candidates: set[int],
        concept_id: int,
    ) -> tuple[list[int], dict[int, int], list[list[tuple[int, float]]], list[float]]:
        """Build a sparse concept-conditioned adjacency inside candidates."""

        with self.runtime.timed("edge_weight_build_time"):
            nodes = sorted(candidates)
            pos = {node: idx for idx, node in enumerate(nodes)}
            adjacency: list[list[tuple[int, float]]] = [[] for _ in nodes]
            degree = [0.0 for _ in nodes]
            for u in nodes:
                ui = pos[u]
                for v_raw in self.graph.neighbors(u):
                    v = int(v_raw)
                    vi = pos.get(v)
                    if vi is None:
                        continue
                    weight = self.edge_weight(u, v, concept_id)
                    if weight <= 0:
                        continue
                    adjacency[ui].append((vi, weight))
                    degree[ui] += weight
            return nodes, pos, adjacency, degree

    def ppr(
        self,
        query_nodes: Sequence[int],
        nodes: list[int],
        pos: dict[int, int],
        adjacency: list[list[tuple[int, float]]],
        degree: list[float],
    ) -> list[float]:
        """Run personalized diffusion from query nodes on weighted adjacency."""

        with self.runtime.timed("diffusion_time"):
            n = len(nodes)

            def seed_distribution() -> tuple[list[int], list[float]]:
                seeds = [pos[int(q)] for q in query_nodes if int(q) in pos]
                restart = [0.0] * n
                if seeds:
                    for idx in seeds:
                        restart[idx] = 1.0 / len(seeds)
                return seeds, restart

            seeds, restart = self.runtime.cached(
                "query_seed_distribution", (tuple(int(q) for q in query_nodes), tuple(nodes)), seed_distribution,
            )
            if not seeds:
                return restart
            pi = list(restart)
            alpha = self.config.diffusion_restart_alpha
            for _ in range(self.config.diffusion_max_iter):
                nxt = [alpha * value for value in restart]
                for ui, nbrs in enumerate(adjacency):
                    if degree[ui] <= 0:
                        continue
                    mass = (1.0 - alpha) * pi[ui] / degree[ui]
                    if mass == 0:
                        continue
                    for vi, weight in nbrs:
                        nxt[vi] += mass * weight
                delta = sum(abs(a - b) for a, b in zip(nxt, pi))
                pi = nxt
                if delta < 1.0e-6:
                    break
            return pi

    def weighted_conductance(
        self,
        community: set[int],
        pos: dict[int, int],
        adjacency: list[list[tuple[int, float]]],
        state: Any | None = None,
    ) -> float:
        """Conductance under concept-conditioned edge weights."""

        cpos = {pos[node] for node in community if node in pos}
        if not cpos:
            return 1.0
        if state is not None:
            self.sync_incremental_state(state, community)
            snapshot = state.snapshot()
            return safe_div(
                snapshot.boundary_evidence_sum,
                2.0 * snapshot.internal_evidence_sum + snapshot.boundary_evidence_sum,
            )
        internal = 0.0
        boundary = 0.0
        for ui in cpos:
            for vi, weight in adjacency[ui]:
                if vi in cpos:
                    internal += 0.5 * weight
                else:
                    boundary += weight
        return safe_div(boundary, 2 * internal + boundary)

    def local_minimum(
        self,
        current_phi: float,
        previous_phi: float,
        current: set[int],
        previous: set[int] | None,
        pos: dict[int, int],
        adjacency: list[list[tuple[int, float]]],
    ) -> bool:
        """Preserve the historical diffusion decision near a float boundary."""

        right = previous_phi + 1.0e-9
        if not self.config.incremental_structural_stats:
            return current_phi <= right
        from debug.p56_incremental_structural_stats import requires_exact_fallback

        if not requires_exact_fallback(current_phi, right) or previous is None:
            return current_phi <= right
        self.runtime.count("incremental_ambiguous_comparisons")
        with self.runtime.timed("incremental_fallback_time"):
            current_phi = self.weighted_conductance(current, pos, adjacency)
            previous_phi = self.weighted_conductance(previous, pos, adjacency)
        self.runtime.count("incremental_exact_fallbacks")
        return current_phi <= previous_phi + 1.0e-9

    def visible_score(
        self,
        community: set[int],
        query_nodes: Sequence[int],
        concept_id: int,
        weighted_cond: float | None = None,
        state: Any | None = None,
    ) -> float:
        """Online score using concept/query relevance and structure only."""

        if not community:
            return -1.0e9
        metrics = self.structural_metrics(community, query_nodes, state)
        concept_rel = float(self.index.activations[list(community), concept_id].mean().item())
        qset = {int(q) for q in query_nodes}
        query_rel = safe_div(
            sum(self.query_similarity(node, qset, concept_id) for node in community),
            len(community),
        )
        conductance = metrics.conductance if weighted_cond is None else weighted_cond
        size_bonus = min(len(community), self.config.max_size) / max(1.0, float(self.config.max_size))
        return concept_rel + 0.35 * query_rel + 0.45 * metrics.internal_edge_ratio - 0.35 * conductance + 0.08 * size_bonus

    def dedupe(self, items: list[GeneratedCandidate], limit: int) -> list[GeneratedCandidate]:
        """Remove near-duplicate communities by Jaccard overlap."""

        with self.runtime.timed("dedup_time"):
            kept: list[GeneratedCandidate] = []
            exact_seen: set[frozenset[int]] = set()
            for item in self.score_order(items):
                signature = frozenset(item.community)
                if signature in exact_seen:
                    self.runtime.count("exact_duplicates")
                    if self.runtime.cache_enabled:
                        continue
                else:
                    exact_seen.add(signature)
                duplicate = False
                for prev in kept:
                    self.runtime.count("near_duplicate_comparisons")
                    overlap = safe_div(len(item.community & prev.community), len(item.community | prev.community))
                    if overlap >= self.config.dedup_jaccard_threshold:
                        duplicate = True
                        break
                if not duplicate:
                    kept.append(item)
                if len(kept) >= limit:
                    break
            return kept

    def ranked_nodes_by_query(self, candidates: set[int], query_nodes: Sequence[int], concept_id: int) -> list[int]:
        """Rank candidate nodes by query/concept relevance with a small degree bonus."""

        qset = {int(q) for q in query_nodes}
        scored = []
        for node in candidates:
            score = self.query_similarity(node, qset, concept_id)
            internal = sum(1 for nbr in self.graph.neighbors(node) if int(nbr) in candidates)
            scored.append((score + 0.03 * internal, node))
        scored.sort(reverse=True)
        ordered = [node for _, node in scored]
        for q in reversed(list(qset)):
            if q in ordered:
                ordered.remove(q)
            ordered.insert(0, q)
        return ordered

    def multi_scale_candidates(
        self, query_nodes: Sequence[int], selected_concepts: Sequence[int]
    ) -> list[GeneratedCandidate]:
        """Generate query-connected communities at multiple size budgets."""

        with self.runtime.timed("multi_scale_time"):
            rows: list[GeneratedCandidate] = []
            for concept_id in selected_concepts:
                candidates = self.candidate_nodes(query_nodes, int(concept_id), top_b_scale=1.2)
                ordered = self.ranked_nodes_by_query(candidates, query_nodes, int(concept_id))
                state = self.incremental_state()
                for budget in tuple(self.config.multi_scale_budgets):
                    prefix = set(ordered[: min(int(budget), len(ordered))])
                    community = self.component(prefix, query_nodes)
                    if not community:
                        community = {int(q) for q in query_nodes}
                    self.sync_incremental_state(state, community)
                    row = GeneratedCandidate(
                        source="multi_scale",
                        concept_id=int(concept_id),
                        community=community,
                        score=self.visible_score(community, query_nodes, int(concept_id), state=state),
                        candidate_size=len(candidates),
                        extra={"budget": int(budget)},
                    )
                    self.remember_full_score(
                        row,
                        lambda row=row: self.visible_score(row.community, query_nodes, row.concept_id),
                    )
                    rows.append(row)
            return self.dedupe(rows, limit=24)

    def diffusion_candidates(
        self, query_nodes: Sequence[int], selected_concepts: Sequence[int]
    ) -> list[GeneratedCandidate]:
        """Generate PPR sweep local-minimum and size-prefix candidates."""

        rows: list[GeneratedCandidate] = []
        size_levels = set(tuple(self.config.multi_scale_budgets) + (5, 15, 30, 60, 100, 180))
        beta = self.config.diffusion_sweep_beta
        for concept_id in selected_concepts:
            candidates = self.candidate_nodes(query_nodes, int(concept_id), top_b_scale=1.4)
            nodes, pos, adjacency, degree = self.weighted_adjacency(candidates, int(concept_id))
            pi = self.ppr(query_nodes, nodes, pos, adjacency, degree)
            order = sorted(range(len(nodes)), key=lambda idx: pi[idx] / ((degree[idx] + 1.0e-8) ** beta), reverse=True)
            qset = {int(q) for q in query_nodes}
            structural_state = self.incremental_state()
            weighted_state = self.incremental_state(scope_nodes=candidates, concept_id=int(concept_id))
            with self.runtime.timed("diffusion_sweep_time"):
                prefix: set[int] = set()
                prev_phi = 1.0
                prev_community: set[int] | None = None
                max_len = min(len(order), self.config.diffusion_max_sweep_size)
                for rank, idx in enumerate(order[:max_len], start=1):
                    prefix.add(nodes[idx])
                    if not qset.issubset(prefix):
                        continue
                    community = self.component(set(prefix), query_nodes)
                    if not community:
                        continue
                    self.sync_incremental_state(structural_state, community)
                    phi = self.weighted_conductance(community, pos, adjacency, weighted_state)
                    local_min = self.local_minimum(
                        phi, prev_phi, community, prev_community, pos, adjacency,
                    )
                    keep_size = rank in size_levels or len(community) in size_levels
                    prev_phi = phi
                    prev_community = set(community)
                    if local_min or keep_size:
                        row = GeneratedCandidate(
                            source="diffusion",
                            concept_id=int(concept_id),
                            community=community,
                            score=self.visible_score(
                                community, query_nodes, int(concept_id), weighted_cond=phi, state=structural_state,
                            ),
                            candidate_size=len(nodes),
                            extra={
                                "weighted_conductance": phi,
                                "sweep_rank": rank,
                                "diffusion_mass": sum(pi[pos[node]] for node in community if node in pos),
                            },
                        )
                        self.remember_full_score(
                            row,
                            lambda row=row, pos=pos, adjacency=adjacency: self.visible_score(
                                row.community,
                                query_nodes,
                                row.concept_id,
                                weighted_cond=self.weighted_conductance(row.community, pos, adjacency),
                            ),
                        )
                        rows.append(row)
        return self.dedupe(rows, limit=self.config.diffusion_top_m)

    def prune_boundary(
        self, community: set[int], query_nodes: Sequence[int], target_size: int, state: Any | None = None
    ) -> set[int]:
        """Peel boundary-heavy nodes while preserving query connectivity."""

        qset = {int(q) for q in query_nodes}
        current = set(community)
        self.sync_incremental_state(state, current)
        while len(current) > max(len(qset), target_size):
            self.runtime.count("prune_iterations")
            removable = [node for node in current if node not in qset]
            if not removable:
                break
            scored = []
            for node in removable:
                internal = sum(1 for nbr in self.graph.neighbors(node) if int(nbr) in current)
                boundary = self.graph.degree(node) - internal
                scored.append((safe_div(boundary + 1.0, internal + 1.0), node))
            scored.sort(reverse=True)
            trial = set(current)
            trial.remove(scored[0][1])
            comp = self.component(trial, query_nodes)
            if not comp:
                break
            old = self.structural_metrics(current, query_nodes, state)
            self.sync_incremental_state(state, comp)
            new = self.structural_metrics(comp, query_nodes, state)
            if new.conductance <= old.conductance + 0.05 or new.internal_edge_ratio >= old.internal_edge_ratio - 0.03:
                current = comp
            else:
                self.sync_incremental_state(state, current)
                break
        return current

    def relaxed_boundary_candidates(
        self, query_nodes: Sequence[int], selected_concepts: Sequence[int]
    ) -> list[GeneratedCandidate]:
        """Generate larger prefixes then lightly peel weak boundary nodes."""

        with self.runtime.timed("relaxed_boundary_time"):
            rows: list[GeneratedCandidate] = []
            for concept_id in selected_concepts:
                candidates = self.candidate_nodes(query_nodes, int(concept_id), top_b_scale=1.8)
                ordered = self.ranked_nodes_by_query(candidates, query_nodes, int(concept_id))
                state = self.incremental_state()
                for budget in tuple(self.config.relaxed_boundary_budgets):
                    prefix = set(ordered[: min(int(budget), len(ordered))])
                    community = self.component(prefix, query_nodes)
                    if not community:
                        continue
                    for target in tuple(self.config.relaxed_prune_targets):
                        with self.runtime.timed("prune_boundary_time"):
                            pruned = self.prune_boundary(community, query_nodes, int(target), state)
                        row = GeneratedCandidate(
                            source="relaxed_boundary",
                            concept_id=int(concept_id),
                            community=pruned,
                            score=self.visible_score(pruned, query_nodes, int(concept_id), state=state),
                            candidate_size=len(candidates),
                            extra={"budget": int(budget), "prune_target": int(target)},
                        )
                        self.remember_full_score(
                            row,
                            lambda row=row: self.visible_score(row.community, query_nodes, row.concept_id),
                        )
                        rows.append(row)
            return self.dedupe(rows, limit=24)

    def generate(self, query_nodes: Sequence[int]) -> tuple[list[int], list[GeneratedCandidate]]:
        """Generate all configured non-greedy coverage candidates."""

        selected = self.select_concepts(query_nodes)
        rows: list[GeneratedCandidate] = []
        if self.config.include_multi_scale:
            rows.extend(self.multi_scale_candidates(query_nodes, selected))
        if self.config.include_diffusion:
            rows.extend(self.diffusion_candidates(query_nodes, selected))
        if self.config.include_relaxed_boundary:
            rows.extend(self.relaxed_boundary_candidates(query_nodes, selected))
        for row in rows:
            self.runtime.count(f"raw_candidates_{row.source}")
        return selected, self.dedupe(rows, limit=max(self.config.top_r * 24, self.config.top_r))
