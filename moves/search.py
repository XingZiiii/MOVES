from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set

import torch

from moves.config import SearchConfig
from moves.data import FeatureStore
from moves.efficient import estimate_source_work
from moves.generation import CoverageOrientedGenerator, GeneratedCandidate, QueryRuntime, fused_features
from moves.graph import GraphCSR
from moves.index import ConceptIndex
from moves.metrics import CommunityMetrics, evaluate_community
from moves.utils import safe_div


@dataclass
class SearchResult:
    """One searched community candidate and its evaluation metadata."""

    qid: str
    query_nodes: tuple[int, ...]
    concept_id: int
    community: set[int]
    score: float
    metrics: CommunityMetrics
    modality_weights: dict[str, float]
    candidate_size: int
    frontier_steps: int
    latency_ms: float
    source: str = "greedy"
    evidence: dict[str, object] = field(default_factory=dict)
    extra: dict[str, object] = field(default_factory=dict)


class StrictCommunitySearcher:
    """Concept-guided greedy community search.

    The searcher first selects promising concepts for a query, gathers a bounded
    candidate node set, then greedily expands from the query nodes under a
    structural/concept/query score. It does not train or mutate model state.
    """

    def __init__(
        self,
        graph: GraphCSR,
        feature_store: FeatureStore,
        index: ConceptIndex,
        alpha: torch.Tensor,
        modality_names: list[str],
        config: SearchConfig,
        enable_exact_cache: bool = True,
        profile_runtime: bool = False,
        retain_runtime_trace: bool = False,
    ) -> None:
        self.graph = graph
        self.feature_store = feature_store
        self.index = index
        self.alpha = alpha.cpu()
        self.modality_names = modality_names
        self.config = config
        self.enable_exact_cache = enable_exact_cache
        self.profile_runtime = profile_runtime
        self.retain_runtime_trace = retain_runtime_trace
        self.runtime = QueryRuntime(enable_exact_cache, profile_runtime)
        self.last_runtime_profile: dict[str, object] = {}
        self.last_runtime_trace: dict[str, object] = {}
        self.last_efficient_profile: dict[str, object] = {}
        self.fused = fused_features(feature_store).cpu()
        self.coverage_generator = CoverageOrientedGenerator(
            graph,
            feature_store,
            index,
            alpha,
            config,
            self.runtime,
            self.fused,
        )

    def _select_concepts(self, query_nodes: Sequence[int]) -> list[int]:
        """Rank concepts by query activation blended with 1-hop context."""

        with self.runtime.timed("concept_selection_time"):
            q = torch.tensor([int(n) for n in query_nodes], dtype=torch.long)
            q_score = self.runtime.cached(
                "query_activation", "mean",
                lambda: self.index.activations[q].mean(dim=0),
            )
            self.runtime.count("k_hop_calls")
            with self.runtime.timed("query_local_pool_time"):
                neighbors = self.runtime.cached(
                    "k_hop_nodes", 1,
                    lambda: self.graph.k_hop_neighbors(query_nodes, 1),
                )
            neighbor_nodes = sorted(set(neighbors) - set(query_nodes))
            if neighbor_nodes:
                n = torch.tensor(neighbor_nodes, dtype=torch.long)
                n_score = self.index.activations[n].mean(dim=0)
                score = self.config.eta * q_score + (1.0 - self.config.eta) * n_score
            else:
                score = q_score
            score = score.masked_fill(~self.index.valid_concepts, -1.0e9)
            if self.config.min_utility > 0:
                utility_mask = self.index.utility >= self.config.min_utility
                filtered = score.masked_fill(~utility_mask, -1.0e9)
                if torch.isfinite(filtered).any() and float(filtered.max().item()) > -1.0e8:
                    score = filtered
            count = min(self.config.top_r, int(self.index.valid_concepts.sum().item()))
            if count <= 0:
                return []
            return [int(k) for k in torch.topk(score, k=count).indices.tolist()]

    def _candidate_nodes(self, query_nodes: Sequence[int], concept_id: int) -> set[int]:
        """Collect candidate nodes from query hops and the concept inverted index."""

        self.runtime.count("candidate_nodes_calls")
        with self.runtime.timed("candidate_node_time"):
            candidates = {int(n) for n in query_nodes}
            self.runtime.count("k_hop_calls")
            with self.runtime.timed("query_local_pool_time"):
                candidates.update(self.runtime.cached(
                    "k_hop_nodes", self.config.hops,
                    lambda: self.graph.k_hop_neighbors(query_nodes, self.config.hops),
                ))
            candidates.update(node_id for node_id, _ in self.index.inverted.get(concept_id, [])[: self.config.top_b])
            if len(candidates) > self.config.b_max:
                query_set = set(int(n) for n in query_nodes)
                scored = [(node, self._query_similarity(node, query_set, concept_id)) for node in candidates]
                scored.sort(key=lambda item: item[1], reverse=True)
                candidates = {node for node, _ in scored[: self.config.b_max]}
                candidates.update(query_set)
            return candidates

    def _query_similarity(self, node_id: int, query_nodes: Iterable[int], concept_id: int) -> float:
        """Score how compatible one node is with the query and concept."""

        self.runtime.count("query_similarity_calls")
        key = (int(concept_id), int(node_id))

        def compute() -> float:
            node_vec = self.fused[node_id]
            sims = [float((node_vec * self.fused[int(q)]).sum().item()) for q in query_nodes]
            activation = float(self.index.activations[node_id, concept_id].item())
            return activation + (sum(sims) / max(1, len(sims)))

        return self.runtime.cached("query_similarity", key, compute)

    def _edge_weight(self, u: int, v: int, concept_id: int) -> float:
        """Estimate concept-specific affinity for an observed graph edge."""

        self.runtime.count("edge_weight_calls")
        key = (int(concept_id), min(int(u), int(v)), max(int(u), int(v)))
        if self.runtime.profile_enabled:
            self.runtime.weighted_edges.add(key)

        def compute() -> float:
            activation = float(self.index.activations[u, concept_id] * self.index.activations[v, concept_id])
            sim = float((1.0 + (self.fused[u] * self.fused[v]).sum().item()) * 0.5)
            return max(0.0, activation * sim)

        return self.runtime.cached("edge_weight", key, compute)

    def _support_evidence(self, community: set[int], selected_concepts: Sequence[int]) -> dict[str, object]:
        """Compute edge-level support evidence over selected query concepts.

        This metadata is used by offline/protocol selectors. It only counts
        original graph edges; semantic node pairs that are not graph edges are
        never treated as witness edges.
        """

        with self.runtime.timed("evidence_time"):
            internal_by_concept: dict[str, float] = {}
            boundary_by_concept: dict[str, float] = {}
            support_vector: dict[str, float] = {}
            for concept_id in selected_concepts:
                internal = 0.0
                boundary = 0.0
                for u in community:
                    for v_raw in self.graph.neighbors(u):
                        v = int(v_raw)
                        weight = self._edge_weight(int(u), v, int(concept_id))
                        if v in community:
                            if int(u) < v:
                                internal += weight
                        else:
                            boundary += weight
                key = str(int(concept_id))
                internal_by_concept[key] = internal
                boundary_by_concept[key] = boundary
                support_vector[key] = safe_div(internal, internal + boundary)
        values = sorted(support_vector.values(), reverse=True)
        dominant = values[0] if values else 0.0
        second = values[1] if len(values) > 1 else 0.0
        num_supported = sum(1 for value in values if value >= 0.5)
        num_supported_0p6 = sum(1 for value in values if value >= 0.6)
        return {
            "query_selected_concepts": [int(k) for k in selected_concepts],
            "internal_support_by_concept": internal_by_concept,
            "boundary_support_by_concept": boundary_by_concept,
            "support_vector": support_vector,
            "dominant_support": dominant,
            "second_support": second,
            "top2_support_gap": dominant - second,
            "num_supported_concepts_at_0p5": num_supported,
            "num_supported_concepts_at_0p6": num_supported_0p6,
            "multi_support_at_0p5": num_supported >= 2,
            "multi_support_at_0p6": num_supported_0p6 >= 2,
        }

    def _score(self, community: set[int], candidates: set[int], query_nodes: Sequence[int], concept_id: int) -> float:
        """Score a candidate community using structure, concept, and query terms."""

        if not community:
            return 0.0
        internal = 0.0
        boundary = 0.0
        total = 0.0
        for u in community:
            for v_raw in self.graph.neighbors(u):
                v = int(v_raw)
                if v not in candidates:
                    continue
                w = self._edge_weight(u, v, concept_id)
                total += w
                if v in community:
                    internal += 0.5 * w
                else:
                    boundary += w
        s_struct = safe_div(internal, total)
        s_boundary = safe_div(boundary, total)
        s_concept = float(self.index.activations[list(community), concept_id].mean().item())
        q_set = set(int(n) for n in query_nodes)
        s_query = sum(self._query_similarity(v, q_set, concept_id) for v in community) / len(community)
        return (
            self.config.omega_s * s_struct
            + self.config.omega_c * s_concept
            + self.config.omega_q * s_query
            - self.config.omega_b * s_boundary
        )

    def _expand(self, query_nodes: Sequence[int], concept_id: int) -> tuple[set[int], float, int, int]:
        """Greedily add frontier nodes while the search score improves."""

        with self.runtime.timed("greedy_time"):
            candidates = self._candidate_nodes(query_nodes, concept_id)
            community = {int(n) for n in query_nodes}
            frontier: set[int] = set()
            for q in query_nodes:
                frontier.update(int(n) for n in self.graph.neighbors(int(q)) if int(n) in candidates)
            frontier.difference_update(community)
            current_score = self._score(community, candidates, query_nodes, concept_id)
            steps = 0
            for _ in range(self.config.max_steps):
                if not frontier or len(community) >= self.config.max_size:
                    break
                best_node: Optional[int] = None
                best_score = current_score
                for node in list(frontier):
                    score = self._score(community | {node}, candidates, query_nodes, concept_id)
                    if score > best_score:
                        best_score = score
                        best_node = node
                if best_node is None:
                    break
                steps += 1
                community.add(best_node)
                frontier.remove(best_node)
                for nbr_raw in self.graph.neighbors(best_node):
                    nbr = int(nbr_raw)
                    if nbr in candidates and nbr not in community:
                        frontier.add(nbr)
                current_score = best_score
            self.runtime.count("component_bfs_calls")
            connected = self.graph.connected_component_containing(community, query_nodes)
            return connected, self._score(connected, candidates, query_nodes, concept_id), len(candidates), steps

    def _result_from_candidate(
        self,
        qid: str,
        query_nodes: Sequence[int],
        candidate: GeneratedCandidate,
        selected_concepts: Sequence[int],
        target: Optional[Sequence[int]],
        latency_ms: float,
    ) -> SearchResult:
        """Materialize a generated candidate as a SearchResult."""

        with self.runtime.timed("materialization_time"):
            if target is None:
                metrics = self.coverage_generator.structural_metrics(candidate.community, query_nodes)
            else:
                metrics = evaluate_community(self.graph, candidate.community, target, query_nodes=query_nodes)
            modality_weights = {
                modality: float(self.alpha[candidate.concept_id, idx].item())
                for idx, modality in enumerate(self.modality_names)
            }
            result = SearchResult(
                qid=qid,
                query_nodes=tuple(int(n) for n in query_nodes),
                concept_id=candidate.concept_id,
                community=set(candidate.community),
                score=float(candidate.score),
                metrics=metrics,
                modality_weights=modality_weights,
                candidate_size=candidate.candidate_size,
                frontier_steps=candidate.frontier_steps,
                latency_ms=latency_ms,
                source=candidate.source,
                evidence=self._support_evidence(candidate.community, selected_concepts),
                extra=dict(candidate.extra),
            )
            full_score = getattr(candidate, "_p56_full_score", None)
            if full_score is not None:
                result._p56_full_score = full_score
            return result

    def search(self, qid: str, query_nodes: Sequence[int], target: Optional[Sequence[int]] = None) -> list[SearchResult]:
        """Run one query and release all exact-cache payloads before returning."""

        try:
            return self._search_with_runtime(qid, query_nodes, target)
        finally:
            self._release_runtime()

    def search_efficient(
        self,
        qid: str,
        query_nodes: Sequence[int],
        source_work_estimates: Optional[Mapping[str, int]] = None,
        target: Optional[Sequence[int]] = None,
    ) -> list[SearchResult]:
        """Run the budgeted search policy and release query state."""

        estimates = source_work_estimates if source_work_estimates is not None else self.source_work_estimates(query_nodes)
        try:
            return self._search_efficient_with_runtime(qid, query_nodes, estimates, target)
        finally:
            self._release_runtime()

    def source_work_estimates(self, query_nodes: Sequence[int]) -> dict[str, int]:
        """Point estimates that let the efficient policy admit sources by budget."""

        concepts = self._select_concepts(query_nodes)
        pool = max((len(self._candidate_nodes(query_nodes, concept)) for concept in concepts), default=0)
        return estimate_source_work(self, pool, len(concepts))

    def _release_runtime(self) -> None:
        runtime = self.runtime
        if self.profile_runtime and runtime.profile_enabled:
            self.last_runtime_profile = runtime.snapshot()
        if not self.retain_runtime_trace:
            self.last_runtime_trace = {}
        runtime.release()
        self.runtime = QueryRuntime()
        self.coverage_generator.set_runtime(self.runtime)

    def _search_efficient_with_runtime(
        self,
        qid: str,
        query_nodes: Sequence[int],
        source_work_estimates: Mapping[str, int],
        target: Optional[Sequence[int]] = None,
    ) -> list[SearchResult]:
        """Internal efficient entry retained for lazy final materialization."""

        from moves.efficient import search_with_efficient_policy

        return search_with_efficient_policy(self, qid, query_nodes, target, source_work_estimates)

    def _search_with_runtime(
        self,
        qid: str,
        query_nodes: Sequence[int],
        target: Optional[Sequence[int]] = None,
    ) -> list[SearchResult]:
        """Search top concept-conditioned communities for one query.

        Returns results sorted by the online score in descending order. The
        optional target is used only for offline metrics, not for selection.
        """

        total_started = time.perf_counter()
        self.runtime = QueryRuntime(self.enable_exact_cache, self.profile_runtime)
        self.coverage_generator.set_runtime(self.runtime)
        self.last_runtime_trace = {}
        results: list[SearchResult] = []
        selected_concepts = self._select_concepts(query_nodes)
        strict_concepts = list(selected_concepts)
        if self.config.generation_mode == "coverage_oriented":
            generation_started = time.perf_counter()
            with self.runtime.timed("coverage_generation_time"):
                coverage_concepts, generated = self.coverage_generator.generate(query_nodes)
            generation_latency_ms = (time.perf_counter() - generation_started) * 1000.0
            if coverage_concepts:
                selected_concepts = list(dict.fromkeys([*coverage_concepts, *selected_concepts]))
            for candidate in generated:
                results.append(self._result_from_candidate(
                    qid=qid,
                    query_nodes=query_nodes,
                    candidate=candidate,
                    selected_concepts=selected_concepts,
                    target=target,
                    latency_ms=generation_latency_ms,
                ))
            if self.retain_runtime_trace:
                self.last_runtime_trace["raw_candidates"] = [
                    {
                        "source": row.source,
                        "concept_id": row.concept_id,
                        "community": sorted(row.community),
                        "score": float(row.score),
                    }
                    for row in generated
                ]

        if not self.config.include_greedy and self.config.generation_mode == "coverage_oriented":
            results = self.coverage_generator.score_order(results)
            self.runtime.times["total_time"] = time.perf_counter() - total_started
            self.runtime.counts["selected_concept_count"] = len(selected_concepts)
            self.runtime.counts["final_candidate_count"] = len(results)
            self.last_runtime_profile = self.runtime.snapshot()
            self.last_runtime_trace.update({
                "strict_concepts": strict_concepts,
                "coverage_concepts": list(coverage_concepts),
                "selected_concepts": list(selected_concepts),
            })
            return results

        for concept_id in selected_concepts:
            start = time.perf_counter()
            community, score, candidate_size, frontier_steps = self._expand(query_nodes, concept_id)
            latency_ms = (time.perf_counter() - start) * 1000.0
            self.runtime.count("raw_candidates_greedy")
            if self.retain_runtime_trace:
                self.last_runtime_trace.setdefault("raw_candidates", []).append({
                    "source": "greedy",
                    "concept_id": int(concept_id),
                    "community": sorted(community),
                    "score": float(score),
                })
            candidate = GeneratedCandidate(
                source="greedy",
                concept_id=concept_id,
                community=community,
                score=score,
                candidate_size=candidate_size,
                frontier_steps=frontier_steps,
            )
            results.append(self._result_from_candidate(
                qid=qid,
                query_nodes=query_nodes,
                candidate=candidate,
                selected_concepts=selected_concepts,
                target=target,
                latency_ms=latency_ms,
            ))
        results = self.coverage_generator.score_order(results)
        self.runtime.times["total_time"] = time.perf_counter() - total_started
        self.runtime.counts["selected_concept_count"] = len(selected_concepts)
        self.runtime.counts["final_candidate_count"] = len(results)
        self.last_runtime_profile = self.runtime.snapshot()
        self.last_runtime_trace.update({
            "strict_concepts": strict_concepts,
            "coverage_concepts": list(coverage_concepts) if self.config.generation_mode == "coverage_oriented" else [],
            "selected_concepts": list(selected_concepts),
        })
        return results
