from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence
import warnings

import numpy as np
import torch

from moves.graph import GraphCSR


@dataclass
class EdgeBatch:
    """Positive graph edges and matched negative pairs for contrastive training."""

    positive: torch.Tensor  # shape: (batch_size, 2)
    random_negative: torch.Tensor  # shape: (batch_size, 2)
    hard_negative: torch.Tensor  # shape: (batch_size, 2)
    boundary_negative: torch.Tensor  # shape: (batch_size, 2)
    random_count: int
    hard_count: int
    boundary_count: int


@dataclass(frozen=True)
class StructuralSupportRecord:
    """One graph-only query-local 2-core used by the BE2 sampler."""

    query: int
    concept_id: int
    prefix_size: int
    pool: tuple[int, ...]
    core: tuple[int, ...]
    internal_edges: tuple[tuple[int, int], ...]
    boundary_edges: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class MatchedStructuralPair:
    """A same-query, same-concept internal/cut-edge training comparison."""

    query: int
    concept_id: int
    prefix_size: int
    internal_edge: tuple[int, int]
    boundary_edge: tuple[int, int]
    pool: tuple[int, ...]
    core: tuple[int, ...]
    stratum: tuple[tuple[int, int], tuple[int, int], int]


@dataclass
class MatchedStructuralBatch:
    """Classification negatives plus aligned internal/boundary ranking pairs."""

    internal: torch.Tensor
    boundary: torch.Tensor
    hard: torch.Tensor
    random: torch.Tensor
    concept_ids: torch.Tensor
    negative_weights: dict[str, float]
    provenance: list[MatchedStructuralPair]


class QueryLocalStructuralSupportExtractor:
    """Build deterministic graph-only structural cores for BE2 training.

    This extractor intentionally knows nothing about labels, evaluation
    communities, or method outcomes.  Concept ids are supplied by the frozen
    online top-r rule at the caller boundary and only select a latent score for
    an already-derived structural core.
    """

    def __init__(
        self,
        graph: GraphCSR,
        fused_features: torch.Tensor,
        concept_activations: torch.Tensor,
        *,
        excluded_nodes: Sequence[int] = (),
        prefixes: Sequence[int] = (40, 80, 160),
        ppr_restart_alpha: float = 0.15,
        ppr_iterations: int = 40,
    ) -> None:
        if fused_features.ndim != 2 or concept_activations.ndim != 2:
            raise ValueError("fused features and concept activations must be rank-2 tensors")
        if fused_features.shape[0] != graph.num_nodes or concept_activations.shape[0] != graph.num_nodes:
            raise ValueError("structural support tensors must align with graph node ids")
        self.graph = graph
        self.fused = fused_features.detach().cpu().float()
        self.activations = concept_activations.detach().cpu().float()
        self.excluded_nodes = {int(node) for node in excluded_nodes}
        self.prefixes = tuple(sorted({int(value) for value in prefixes if int(value) > 0}))
        if not self.prefixes:
            raise ValueError("at least one positive PPR prefix is required")
        self.ppr_restart_alpha = float(ppr_restart_alpha)
        self.ppr_iterations = int(ppr_iterations)

    def _ppr_order(self, query: int, pool: set[int]) -> list[int]:
        """Return a deterministic PPR order over the query-local h2 pool."""

        nodes = sorted(pool)
        pos = {node: index for index, node in enumerate(nodes)}
        query_pos = pos[query]
        scores = np.zeros(len(nodes), dtype=np.float64)
        scores[query_pos] = 1.0
        restart = scores.copy()
        alpha = self.ppr_restart_alpha
        for _ in range(self.ppr_iterations):
            nxt = alpha * restart
            for u in nodes:
                ui = pos[u]
                neighbors = [int(v) for v in self.graph.neighbors(u) if int(v) in pos]
                if not neighbors:
                    continue
                mass = (1.0 - alpha) * scores[ui] / len(neighbors)
                for v in neighbors:
                    nxt[pos[v]] += mass
            if float(np.abs(nxt - scores).sum()) < 1.0e-6:
                scores = nxt
                break
            scores = nxt
        ordered = sorted(nodes, key=lambda node: (-float(scores[pos[node]]), node))
        return [query, *[node for node in ordered if node != query]]

    def _two_core(self, nodes: set[int]) -> set[int]:
        """Peel an induced subgraph to its exact 2-core using stable node order."""

        kept = set(nodes)
        degree = {
            node: sum(1 for neighbor in self.graph.neighbors(node) if int(neighbor) in kept)
            for node in kept
        }
        pending = sorted(node for node, value in degree.items() if value < 2)
        while pending:
            node = pending.pop(0)
            if node not in kept:
                continue
            kept.remove(node)
            for neighbor_raw in self.graph.neighbors(node):
                neighbor = int(neighbor_raw)
                if neighbor not in kept:
                    continue
                degree[neighbor] -= 1
                if degree[neighbor] == 1:
                    pending.append(neighbor)
            pending.sort()
        return kept

    def _edge_similarity(self, edge: tuple[int, int]) -> float:
        left, right = edge
        return float(torch.dot(self.fused[left], self.fused[right]).item())

    def _best_concept(self, internal_edges: Sequence[tuple[int, int]], concepts: Sequence[int]) -> int:
        valid = [int(value) for value in concepts if 0 <= int(value) < self.activations.shape[1]]
        if not valid:
            raise ValueError("structural support record has no valid frozen top-r concept")
        ranked: list[tuple[float, int]] = []
        for concept_id in valid:
            support = [
                float(self.activations[u, concept_id] * self.activations[v, concept_id])
                * (1.0 + self._edge_similarity((u, v)))
                * 0.5
                for u, v in internal_edges
            ]
            ranked.append((float(np.mean(support)) if support else 0.0, concept_id))
        return min(ranked, key=lambda row: (-row[0], row[1]))[1]

    def extract(self, query: int, top_concepts: Sequence[int]) -> list[StructuralSupportRecord]:
        """Materialize prefix cores and real cut edges for one training query."""

        query = int(query)
        if query in self.excluded_nodes:
            raise ValueError(f"evaluation query {query} is not eligible for structural training")
        pool = self.graph.k_hop_neighbors((query,), 2)
        pool.difference_update(self.excluded_nodes)
        pool.add(query)
        pool_tuple = tuple(sorted(pool))
        order = self._ppr_order(query, pool)
        records: list[StructuralSupportRecord] = []
        for prefix_size in self.prefixes:
            prefix = set(order[: min(prefix_size, len(order))])
            component = self.graph.connected_component_containing(prefix, (query,))
            core = self._two_core(component)
            if query not in core:
                continue
            internal = tuple(sorted((int(u), int(v)) for u, v in self.graph.induced_edges(core)))
            if not internal:
                continue
            boundary = tuple(sorted(
                (int(u), int(v))
                for u in core
                for v_raw in self.graph.neighbors(u)
                for v in (int(v_raw),)
                if v in pool and v not in core
            ))
            if not boundary:
                continue
            records.append(StructuralSupportRecord(
                query=query,
                concept_id=self._best_concept(internal, top_concepts),
                prefix_size=prefix_size,
                pool=pool_tuple,
                core=tuple(sorted(core)),
                internal_edges=internal,
                boundary_edges=boundary,
            ))
        return records


class QueryLocalMatchedEdgeSampler:
    """Sample BE2's graph-only matched structural comparisons deterministically."""

    def __init__(
        self,
        graph: GraphCSR,
        fused_features: torch.Tensor,
        records: Sequence[StructuralSupportRecord],
        seed: int,
        max_pairs: Optional[int] = None,
    ) -> None:
        self.graph = graph
        self.fused = fused_features.detach().cpu().float()
        self.rng = np.random.default_rng(seed)
        self.rejection_reasons: dict[str, int] = {
            "unmatched_internal": 0,
            "unmatched_boundary": 0,
            "hard_nonedge_unavailable": 0,
            "random_nonedge_unavailable": 0,
        }
        all_pairs = self._matched_pairs(records)
        self.total_matched_pair_count = len(all_pairs)
        self.max_pairs = None if max_pairs is None else int(max_pairs)
        if self.max_pairs is not None and self.max_pairs <= 0:
            raise ValueError("max_pairs must be positive when set")
        if self.max_pairs is not None and len(all_pairs) > self.max_pairs:
            chosen = np.sort(self.rng.choice(len(all_pairs), size=self.max_pairs, replace=False))
            self.pairs = [all_pairs[int(index)] for index in chosen]
        else:
            self.pairs = all_pairs
        # Training may revisit a pair thousands of times.  This exact cache is
        # deliberately query-local: a key is never shared across query pools.
        self._nonedge_cache: dict[tuple[int, int], tuple[int, ...]] = {}
        if not self.pairs:
            raise ValueError("no query-local internal/boundary pairs satisfy the frozen matching contract")

    @staticmethod
    def _degree_bin(value: int) -> int:
        return int(np.floor(np.log2(max(1, int(value)))))

    def _distances(self, query: int, pool: set[int]) -> dict[int, int]:
        distance = {query: 0}
        frontier = [query]
        while frontier:
            node = frontier.pop(0)
            for neighbor_raw in self.graph.neighbors(node):
                neighbor = int(neighbor_raw)
                if neighbor in pool and neighbor not in distance:
                    distance[neighbor] = distance[node] + 1
                    frontier.append(neighbor)
        return distance

    def _edge_strata(self, record: StructuralSupportRecord) -> dict[tuple[int, int], tuple[tuple[tuple[int, int], tuple[int, int], int], float]]:
        all_edges = [*record.internal_edges, *record.boundary_edges]
        similarities = {edge: float(torch.dot(self.fused[edge[0]], self.fused[edge[1]]).item()) for edge in all_edges}
        ordered = sorted(all_edges, key=lambda edge: (similarities[edge], edge))
        ranks = {edge: index for index, edge in enumerate(ordered)}
        distances = self._distances(record.query, set(record.pool))
        total = max(1, len(ordered))
        rows = {}
        for edge in all_edges:
            left, right = edge
            degree = tuple(sorted((self._degree_bin(self.graph.degree(left)), self._degree_bin(self.graph.degree(right)))))
            hop = tuple(sorted((distances.get(left, 99), distances.get(right, 99))))
            decile = min(9, int(10 * ranks[edge] / total))
            rows[edge] = ((hop, degree, decile), similarities[edge])
        return rows

    def _matched_pairs(self, records: Sequence[StructuralSupportRecord]) -> list[MatchedStructuralPair]:
        pairs: list[MatchedStructuralPair] = []
        for record in records:
            strata = self._edge_strata(record)
            internal: dict[tuple[tuple[int, int], tuple[int, int], int], list[tuple[int, int]]] = {}
            boundary: dict[tuple[tuple[int, int], tuple[int, int], int], list[tuple[int, int]]] = {}
            for edge in record.internal_edges:
                internal.setdefault(strata[edge][0], []).append(edge)
            for edge in record.boundary_edges:
                boundary.setdefault(strata[edge][0], []).append(edge)
            for key in sorted(set(internal) | set(boundary)):
                left = sorted(internal.get(key, []))
                right = sorted(boundary.get(key, []))
                self.rejection_reasons["unmatched_internal"] += max(0, len(left) - len(right))
                self.rejection_reasons["unmatched_boundary"] += max(0, len(right) - len(left))
                for internal_edge, boundary_edge in zip(left, right):
                    pairs.append(MatchedStructuralPair(
                        query=record.query,
                        concept_id=record.concept_id,
                        prefix_size=record.prefix_size,
                        internal_edge=internal_edge,
                        boundary_edge=boundary_edge,
                        pool=record.pool,
                        core=record.core,
                        stratum=key,
                    ))
        return pairs

    def _nonedges(self, pair: MatchedStructuralPair, anchor: int) -> tuple[int, ...]:
        key = (int(pair.query), int(anchor))
        cached = self._nonedge_cache.get(key)
        if cached is not None:
            return cached
        values = tuple(
            int(node) for node in pair.pool
            if int(node) != anchor and not self.graph.has_edge(anchor, int(node))
        )
        self._nonedge_cache[key] = values
        return values

    def _hard_negative(self, pair: MatchedStructuralPair) -> tuple[int, int] | None:
        anchor = int(pair.internal_edge[0])
        candidates = self._nonedges(pair, anchor)
        if not candidates:
            self.rejection_reasons["hard_nonedge_unavailable"] += 1
            return None
        return anchor, min(
            candidates,
            key=lambda node: (-float(torch.dot(self.fused[anchor], self.fused[node]).item()), node),
        )

    def _random_negative(self, pair: MatchedStructuralPair) -> tuple[int, int] | None:
        anchor = int(pair.internal_edge[1])
        candidates = self._nonedges(pair, anchor)
        if not candidates:
            self.rejection_reasons["random_nonedge_unavailable"] += 1
            return None
        return anchor, int(candidates[int(self.rng.integers(0, len(candidates)))])

    def sample(self, batch_size: int) -> MatchedStructuralBatch:
        """Return equal-size source groups with the frozen effective 50/25/25 mix."""

        selected: list[MatchedStructuralPair] = []
        hard: list[tuple[int, int]] = []
        random: list[tuple[int, int]] = []
        attempts = 0
        while len(selected) < batch_size and attempts < max(100, batch_size * 20):
            attempts += 1
            pair = self.pairs[int(self.rng.integers(0, len(self.pairs)))]
            hard_pair = self._hard_negative(pair)
            random_pair = self._random_negative(pair)
            if hard_pair is None or random_pair is None:
                continue
            selected.append(pair)
            hard.append(hard_pair)
            random.append(random_pair)
        if len(selected) != batch_size:
            raise RuntimeError("matched structural sampler could not fill the requested batch")
        return MatchedStructuralBatch(
            internal=torch.tensor([row.internal_edge for row in selected], dtype=torch.long),
            boundary=torch.tensor([row.boundary_edge for row in selected], dtype=torch.long),
            hard=torch.tensor(hard, dtype=torch.long),
            random=torch.tensor(random, dtype=torch.long),
            concept_ids=torch.tensor([row.concept_id for row in selected], dtype=torch.long),
            negative_weights={"boundary": 0.50, "hard": 0.25, "random": 0.25},
            provenance=selected,
        )


class EdgeSampler:
    """Sample positive edges with random, hard, and boundary negative pairs.

    Fallbacks intentionally emit RuntimeWarning before switching strategy, so
    dense graphs or broken assumptions are visible during debugging.
    """

    def __init__(
        self,
        graph: GraphCSR,
        seed: int,
        max_train_edges: Optional[int] = None,
        fused_features: Optional[torch.Tensor] = None,
        hard_neg_hops: int = 2,
        boundary_neg_hops: int = 1,
        allowed_nodes: Optional[Sequence[int]] = None,
    ) -> None:
        self.graph = graph
        edges = graph.undirected_edges()
        self.allowed_nodes = None if allowed_nodes is None else {int(node) for node in allowed_nodes}
        self._allowed_array = None if self.allowed_nodes is None else np.asarray(sorted(self.allowed_nodes), dtype=np.int64)
        if self.allowed_nodes is not None:
            edges = np.asarray(
                [edge for edge in edges if int(edge[0]) in self.allowed_nodes and int(edge[1]) in self.allowed_nodes],
                dtype=np.int64,
            ).reshape(-1, 2)
        rng = np.random.default_rng(seed)
        if max_train_edges is not None and len(edges) > max_train_edges:
            idx = rng.choice(len(edges), size=max_train_edges, replace=False)
            edges = edges[idx]
        self.edges = edges
        self.rng = rng
        self.fused_features = None if fused_features is None else fused_features.cpu().float()
        self.hard_neg_hops = hard_neg_hops
        self.boundary_neg_hops = boundary_neg_hops
        self._warned_fallbacks: set[str] = set()

    def _warn_once(self, key: str, message: str) -> None:
        """Emit a fallback warning once per sampler instance and condition."""

        if key in self._warned_fallbacks:
            return
        self._warned_fallbacks.add(key)
        warnings.warn(message, RuntimeWarning, stacklevel=2)

    def _random_non_edge(self, u: int) -> int:
        """Sample a node not directly connected to ``u``.

        Random retries are fast for sparse graphs; a deterministic scan is used
        only after warning that the sampling assumption may be failing.
        """

        candidates = self._allowed_array
        v = int(candidates[int(self.rng.integers(0, len(candidates)))]) if candidates is not None else int(self.rng.integers(0, self.graph.num_nodes))
        tries = 0
        while (v == u or self.graph.has_edge(u, v)) and tries < 100:
            v = int(candidates[int(self.rng.integers(0, len(candidates)))]) if candidates is not None else int(self.rng.integers(0, self.graph.num_nodes))
            tries += 1
        if v != u and not self.graph.has_edge(u, v):
            return v
        self._warn_once(
            "random_non_edge_retry_exhausted",
            "Random negative sampling exhausted 100 retries; falling back to a deterministic scan for a non-edge. "
            "This may indicate an unexpectedly dense graph or invalid sampling assumptions.",
        )
        scan = candidates.tolist() if candidates is not None else list(range(self.graph.num_nodes))
        start = int(self.rng.integers(0, len(scan)))
        for offset in range(len(scan)):
            candidate = int(scan[(start + offset) % len(scan)])
            if candidate != u and not self.graph.has_edge(u, candidate):
                return candidate
        raise ValueError(f"Cannot sample a random non-edge for node {u}; the graph appears complete around this node.")

    def _neighborhood_jaccard(self, u: int, v: int) -> float:
        """Measure local-neighborhood overlap between two nodes."""

        u_neighbors = set(int(n) for n in self.graph.neighbors(u))
        v_neighbors = set(int(n) for n in self.graph.neighbors(v))
        if not u_neighbors and not v_neighbors:
            return 0.0
        return len(u_neighbors & v_neighbors) / max(1, len(u_neighbors | v_neighbors))

    def _hard_non_edge(self, u: int, v_pos: int) -> int:
        """Choose a feature-similar local non-edge as a hard negative."""

        if self.fused_features is None:
            self._warn_once(
                "hard_negative_missing_features",
                "Hard negative sampling requested without fused features; falling back to random non-edge sampling.",
            )
            return self._random_non_edge(u)
        candidates = list(self.graph.k_hop_neighbors([u], self.hard_neg_hops))
        direct = set(int(n) for n in self.graph.neighbors(u))
        filtered = [
            c for c in candidates
            if c != u and c != v_pos and c not in direct and not self.graph.has_edge(u, c)
            and (self.allowed_nodes is None or c in self.allowed_nodes)
        ]
        if not filtered:
            self._warn_once(
                "hard_negative_empty_candidates",
                "Hard negative sampling found no valid local non-edge candidates; falling back to random non-edge sampling. "
                "Check graph density, hard_neg_hops, and edge-list quality if this persists.",
            )
            return self._random_non_edge(u)
        u_vec = self.fused_features[u]
        cand_tensor = torch.tensor(filtered, dtype=torch.long)
        sims = self.fused_features[cand_tensor] @ u_vec
        order = torch.argsort(sims, descending=True).tolist()
        for idx in order[:32]:
            candidate = int(filtered[idx])
            if self._neighborhood_jaccard(u, candidate) < 0.2:
                return candidate
        self._warn_once(
            "hard_negative_high_overlap_candidates",
            "Hard negative sampling found only high-neighborhood-overlap candidates in the top similarity set; "
            "falling back to the best available hard candidate.",
        )
        return int(filtered[int(order[0])])

    def _boundary_non_edge(self, u: int, v_pos: int) -> int:
        """Choose a near-boundary non-edge around the positive edge ``(u, v_pos)``."""

        if self.fused_features is None:
            self._warn_once(
                "boundary_negative_missing_features",
                "Boundary negative sampling requested without fused features; falling back to hard/random negative sampling.",
            )
            return self._hard_non_edge(u, v_pos)
        core = {u, v_pos}
        frontier: set[int] = set()
        for node in core:
            frontier.update(int(n) for n in self.graph.neighbors(node))
        if self.boundary_neg_hops > 1:
            frontier.update(self.graph.k_hop_neighbors(list(core), self.boundary_neg_hops))
        direct = set(int(n) for n in self.graph.neighbors(u))
        filtered: list[int] = []
        for c in frontier:
            if c in core or c in direct or self.graph.has_edge(u, c) or (self.allowed_nodes is not None and c not in self.allowed_nodes):
                continue
            degree = max(1, self.graph.degree(c))
            internal_links = sum(1 for n in core if self.graph.has_edge(c, n))
            internal_ratio = internal_links / degree
            if internal_ratio <= 0.15:
                filtered.append(c)
        if not filtered:
            self._warn_once(
                "boundary_negative_empty_candidates",
                "Boundary negative sampling found no valid boundary non-edge candidates; falling back to hard/random sampling. "
                "Check boundary_neg_hops and graph boundary structure if this persists.",
            )
            return self._hard_non_edge(u, v_pos)
        core_vec = (self.fused_features[u] + self.fused_features[v_pos]) * 0.5
        cand_tensor = torch.tensor(filtered, dtype=torch.long)
        sims = self.fused_features[cand_tensor] @ core_vec
        return int(filtered[int(torch.argmax(sims).item())])

    def sample(
        self,
        batch_size: int,
        include_hard: bool = True,
        include_boundary: bool = True,
    ) -> EdgeBatch:
        """Sample a full edge batch for one contrastive training step.

        ``include_hard`` and ``include_boundary`` should mirror the training
        config. Random-only experiments should not spend time generating unused
        hard/boundary negatives or emit fallback warnings for them.
        """

        if len(self.edges) == 0:
            raise ValueError("Cannot sample edges from an empty graph.")
        pos_idx = self.rng.integers(0, len(self.edges), size=batch_size)
        positive = self.edges[pos_idx]
        random_negative = np.empty_like(positive)
        hard_negative = np.empty_like(positive)
        boundary_negative = np.empty_like(positive)
        for row, (u, _) in enumerate(positive):
            ui = int(u)
            vi = int(positive[row, 1])
            random_negative[row, 0] = ui
            random_negative[row, 1] = self._random_non_edge(ui)
            hard_negative[row, 0] = ui
            hard_negative[row, 1] = self._hard_non_edge(ui, vi) if include_hard else random_negative[row, 1]
            boundary_negative[row, 0] = ui
            boundary_negative[row, 1] = self._boundary_non_edge(ui, vi) if include_boundary else random_negative[row, 1]
        return EdgeBatch(
            positive=torch.from_numpy(positive.astype(np.int64)),
            random_negative=torch.from_numpy(random_negative.astype(np.int64)),
            hard_negative=torch.from_numpy(hard_negative.astype(np.int64)),
            boundary_negative=torch.from_numpy(boundary_negative.astype(np.int64)),
            random_count=len(random_negative),
            hard_count=len(hard_negative) if include_hard else 0,
            boundary_count=len(boundary_negative) if include_boundary else 0,
        )
