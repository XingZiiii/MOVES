from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence, Set
import warnings

import numpy as np


@dataclass
class GraphCSR:
    """Undirected weighted graph stored as sorted CSR adjacency arrays."""

    indptr: np.ndarray  # shape: (num_nodes + 1,)
    indices: np.ndarray  # shape: (2 * num_edges,)
    weights: np.ndarray  # shape: (2 * num_edges,)
    num_nodes: int

    @classmethod
    def from_edge_file(cls, edge_path: str | Path, num_nodes: int, strict: bool = False) -> "GraphCSR":
        """Build a GraphCSR from an edge-list file.

        Args:
            edge_path: Text file with ``u v`` or ``u v weight`` per line.
            num_nodes: Expected number of graph nodes.
            strict: If true, out-of-range ids and self-loops raise immediately.
                If false, they are reported with RuntimeWarning and skipped.

        Returns:
            An undirected CSR graph with duplicate edges merged by max weight.
        """

        neighbors: list[dict[int, float]] = [dict() for _ in range(num_nodes)]
        skipped_out_of_range: list[tuple[int, str]] = []
        skipped_self_loops: list[tuple[int, str]] = []
        with open(edge_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if len(parts) < 2:
                    raise ValueError(f"Invalid edge line {line_num}: {stripped!r}")
                try:
                    u = int(parts[0])
                    v = int(parts[1])
                    weight = float(parts[2]) if len(parts) >= 3 else 1.0
                except ValueError as exc:
                    raise ValueError(f"Invalid numeric value in edge line {line_num}: {stripped!r}") from exc
                if not (0 <= u < num_nodes and 0 <= v < num_nodes):
                    message = (
                        f"Edge line {line_num} contains node id outside [0, {num_nodes}): "
                        f"{stripped!r}"
                    )
                    if strict:
                        raise ValueError(message)
                    skipped_out_of_range.append((line_num, stripped))
                    continue
                if u == v:
                    message = f"Edge line {line_num} contains a self-loop: {stripped!r}"
                    if strict:
                        raise ValueError(message)
                    skipped_self_loops.append((line_num, stripped))
                    continue
                neighbors[u][v] = max(neighbors[u].get(v, 0.0), weight)
                neighbors[v][u] = max(neighbors[v].get(u, 0.0), weight)

        if skipped_out_of_range:
            first_line, first_value = skipped_out_of_range[0]
            warnings.warn(
                f"Skipped {len(skipped_out_of_range)} out-of-range edges while loading {edge_path}; "
                f"first occurrence at line {first_line}: {first_value!r}. Use strict=True to fail fast.",
                RuntimeWarning,
                stacklevel=2,
            )
        if skipped_self_loops:
            first_line, first_value = skipped_self_loops[0]
            warnings.warn(
                f"Skipped {len(skipped_self_loops)} self-loop edges while loading {edge_path}; "
                f"first occurrence at line {first_line}: {first_value!r}. Use strict=True to fail fast.",
                RuntimeWarning,
                stacklevel=2,
            )

        indptr = np.zeros(num_nodes + 1, dtype=np.int64)
        flat_indices: list[int] = []
        flat_weights: list[float] = []
        for node_id, nbrs in enumerate(neighbors):
            indptr[node_id] = len(flat_indices)
            for nbr, weight in sorted(nbrs.items()):
                flat_indices.append(nbr)
                flat_weights.append(weight)
        indptr[num_nodes] = len(flat_indices)
        return cls(
            indptr=indptr,
            indices=np.asarray(flat_indices, dtype=np.int64),
            weights=np.asarray(flat_weights, dtype=np.float32),
            num_nodes=num_nodes,
        )

    def neighbors(self, node_id: int) -> np.ndarray:
        """Return sorted neighbor ids for one node as a NumPy view."""

        start = int(self.indptr[node_id])
        end = int(self.indptr[node_id + 1])
        return self.indices[start:end]

    def degree(self, node_id: int) -> int:
        """Return the unweighted graph degree for one node."""

        return int(self.indptr[node_id + 1] - self.indptr[node_id])

    def has_edge(self, u: int, v: int) -> bool:
        """Check whether an undirected edge exists using sorted adjacency."""

        nbrs = self.neighbors(u)
        pos = np.searchsorted(nbrs, v)
        return bool(pos < len(nbrs) and nbrs[pos] == v)

    def undirected_edges(self) -> np.ndarray:
        """Return each undirected edge once as an ``(num_edges, 2)`` array."""

        edges: list[tuple[int, int]] = []
        for u in range(self.num_nodes):
            for v in self.neighbors(u):
                if u < int(v):
                    edges.append((u, int(v)))
        return np.asarray(edges, dtype=np.int64)

    def k_hop_neighbors(self, seeds: Sequence[int], hops: int) -> Set[int]:
        """Return nodes reachable from seed nodes within ``hops`` graph hops."""

        visited: set[int] = {int(seed) for seed in seeds}
        frontier: set[int] = set(visited)
        for _ in range(hops):
            next_frontier: set[int] = set()
            for node_id in frontier:
                next_frontier.update(int(n) for n in self.neighbors(node_id))
            next_frontier.difference_update(visited)
            visited.update(next_frontier)
            frontier = next_frontier
            if not frontier:
                break
        return visited

    def induced_edges(self, nodes: Iterable[int]) -> list[tuple[int, int]]:
        """List undirected edges whose endpoints are both inside ``nodes``."""

        node_set = {int(node) for node in nodes}
        edges: list[tuple[int, int]] = []
        for u in node_set:
            for v in self.neighbors(u):
                vi = int(v)
                if vi in node_set and u < vi:
                    edges.append((u, vi))
        return edges

    def connected_component_containing(self, nodes: Set[int], seeds: Sequence[int]) -> Set[int]:
        """Return the component inside ``nodes`` reachable from given seeds."""

        allowed = set(nodes)
        seed_set = {int(seed) for seed in seeds if int(seed) in allowed}
        if not seed_set:
            return set()
        seen = set(seed_set)
        stack = list(seed_set)
        while stack:
            u = stack.pop()
            for v_raw in self.neighbors(u):
                v = int(v_raw)
                if v in allowed and v not in seen:
                    seen.add(v)
                    stack.append(v)
        return seen
