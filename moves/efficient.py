"""Query-wide work budget and conditional expansion.

``StrictCommunitySearcher.search_efficient`` runs this policy; ``search`` keeps
the un-budgeted path. Both share candidate generation; this module adds the
shared ledger, deterministic high-degree neighbor sampling, the greedy
admission policies and the paper's conditional expansion of sources.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from contextlib import contextmanager
from types import MethodType
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch

from moves.generation import GeneratedCandidate, QueryRuntime

_WORK_UNITS = (
    "adjacency_neighbor_entries_visited", "diffusion_iterations", "diffusion_sweep_steps",
    "multi_scale_prefix_steps", "greedy_expansion_steps", "relaxed_boundary_prefix_prune_steps",
)


class WorkLedger:
    """One shared query budget; it is never reset per source or concept."""

    def __init__(self, budget: int | None) -> None:
        self.budget = budget
        self.counts: Counter[str] = Counter()
        self.source_counts: Counter[str] = Counter()
        self.source = "other"
        self.events: list[dict[str, Any]] = []

    @contextmanager
    def scoped(self, source: str) -> Iterator[None]:
        previous = self.source
        self.source = source
        try:
            yield
        finally:
            self.source = previous

    def add(self, key: str, value: int = 1) -> None:
        if value > 0:
            self.counts[key] += int(value)
            self.source_counts[f"{self.source}:{key}"] += int(value)

    @property
    def total_work(self) -> int:
        return int(sum(self.counts[key] for key in _WORK_UNITS))

    @property
    def remaining(self) -> int | None:
        return None if self.budget is None else max(0, int(self.budget) - self.total_work)

    def snapshot(self) -> int:
        return self.total_work

    def payload(self) -> dict[str, Any]:
        by_source: Counter[str] = Counter()
        by_source_work: Counter[str] = Counter()
        by_source_class: Counter[str] = Counter()
        for key, value in self.source_counts.items():
            source, unit = key.split(":", 1)
            by_source[source] += value
            if unit in _WORK_UNITS:
                by_source_work[source] += value
                by_source_class["greedy" if source.startswith("greedy_") else source] += value
        if sum(by_source_work.values()) != self.total_work:
            raise RuntimeError("source-attributed proxy work does not reconcile to query total")
        return {
            "budget": self.budget,
            "total_work": self.total_work,
            "remaining_work": self.remaining,
            "counts": dict(sorted(self.counts.items())),
            "proxy_work_units": {key: int(self.counts[key]) for key in _WORK_UNITS},
            "by_source": dict(sorted(by_source.items())),
            "by_source_work": dict(sorted(by_source_work.items())),
            "by_source_class_work": dict(sorted(by_source_class.items())),
            "events": self.events,
        }


def _mix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
    return (value ^ (value >> 31)) & ((1 << 64) - 1)


class SamplingGraph:
    """Deterministic generation-only neighbor cap over an existing CSR."""

    def __init__(self, graph: Any, cap: int | None, query_nodes: Sequence[int], ledger: WorkLedger | None = None) -> None:
        self._graph = graph
        self.cap = None if cap is None else int(cap)
        self.query_nodes = tuple(map(int, query_nodes))
        self.ledger = ledger
        self._concept = -1
        self._exact = False
        self.calls = 0
        self.visited = 0
        self.available = 0

    @contextmanager
    def concept(self, concept_id: int) -> Iterator[None]:
        previous = self._concept
        self._concept = int(concept_id)
        try:
            yield
        finally:
            self._concept = previous

    @contextmanager
    def exact(self) -> Iterator[None]:
        previous = self._exact
        self._exact = True
        try:
            yield
        finally:
            self._exact = previous

    def _sample(self, node: int, values: np.ndarray) -> np.ndarray:
        degree = len(values)
        if self.cap is None or degree <= self.cap:
            return values
        seed = _mix64(
            (int(node) << 32)
            ^ (self._concept << 12)
            ^ (self.query_nodes[0] if self.query_nodes else 0)
            ^ self.cap
        )
        start = int(seed % degree)
        stride = int((seed >> 17) % degree) or 1
        while math.gcd(stride, degree) != 1:
            stride = (stride + 1) % degree or 1
        selected = [int(values[(start + position * stride) % degree]) for position in range(self.cap)]
        forced: list[int] = []
        for query in self.query_nodes:
            position = int(np.searchsorted(values, query))
            if position < degree and int(values[position]) == query and query not in forced:
                forced.append(query)
        for query in forced:
            if query in selected:
                continue
            selected.pop()
            selected.insert(0, query)
        return np.asarray(selected[:self.cap], dtype=values.dtype)

    def neighbors(self, node: int) -> np.ndarray:
        values = self._graph.neighbors(int(node))
        returned = values if self._exact else self._sample(int(node), values)
        self.calls += 1
        self.available += len(values)
        self.visited += len(returned)
        if self.ledger is not None:
            self.ledger.add("adjacency_neighbor_entries_visited", len(returned))
        return returned

    def degree(self, node: int) -> int:
        return int(self._graph.degree(int(node)))

    def k_hop_neighbors(self, seeds: Sequence[int], hops: int) -> set[int]:
        visited, frontier = {int(node) for node in seeds}, {int(node) for node in seeds}
        for _ in range(int(hops)):
            nxt: set[int] = set()
            for node in frontier:
                nxt.update(int(value) for value in self.neighbors(node))
            nxt.difference_update(visited)
            visited.update(nxt)
            frontier = nxt
            if not frontier:
                break
        return visited

    def connected_component_containing(self, nodes: set[int], seeds: Sequence[int]) -> set[int]:
        allowed = set(map(int, nodes))
        roots = {int(node) for node in seeds if int(node) in allowed}
        if not roots:
            return set()
        seen, stack = set(roots), list(roots)
        while stack:
            for raw in self.neighbors(stack.pop()):
                node = int(raw)
                if node in allowed and node not in seen:
                    seen.add(node)
                    stack.append(node)
        return seen

    def payload(self) -> dict[str, int | None]:
        return {"neighbor_calls": self.calls, "adjacency_entries_available": self.available,
                "adjacency_entries_visited": self.visited, "neighbor_scan_cap": self.cap}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._graph, name)


@contextmanager
def _sampling(
    searcher: Any, query_nodes: Sequence[int], ledger: WorkLedger | None = None
) -> Iterator[SamplingGraph | None]:
    cap = searcher.config.neighbor_scan_cap
    if cap is None and ledger is None:
        yield None
        return
    graph = SamplingGraph(searcher.graph, cap, query_nodes, ledger)
    generator = searcher.coverage_generator
    original_graph, original_generator_graph = searcher.graph, generator.graph
    searcher.graph = graph
    generator.graph = graph
    originals = {name: getattr(generator, name) for name in (
        "candidate_nodes", "ranked_nodes_by_query", "weighted_adjacency", "ppr", "component"
    )}
    original_expand, original_evidence = searcher._expand, searcher._support_evidence

    def wrap(name: str) -> None:
        original = originals[name]

        def call(_self: Any, *args: Any, **kwargs: Any) -> Any:
            concept = kwargs.get("concept_id")
            if concept is None and name in {"candidate_nodes", "weighted_adjacency"} and len(args) > 1:
                concept = args[1]
            if concept is None and name == "ranked_nodes_by_query" and len(args) > 2:
                concept = args[2]
            with graph.concept(-1 if concept is None else int(concept)):
                return original(*args, **kwargs)

        setattr(generator, name, MethodType(call, generator))

    for name in originals:
        wrap(name)

    def expand(_self: Any, nodes: Any, concept: int) -> Any:
        with graph.concept(int(concept)):
            return original_expand(nodes, concept)

    def evidence(_self: Any, community: set[int], concepts: Any) -> Any:
        with graph.exact():
            return original_evidence(community, concepts)

    searcher._expand = MethodType(expand, searcher)
    searcher._support_evidence = MethodType(evidence, searcher)
    try:
        yield graph
    finally:
        for name, original in originals.items():
            setattr(generator, name, original)
        searcher._expand = original_expand
        searcher._support_evidence = original_evidence
        searcher.graph, generator.graph = original_graph, original_generator_graph


@contextmanager
def _source_counter(searcher: Any, ledger: WorkLedger) -> Iterator[None]:
    generator = searcher.coverage_generator
    originals = {name: getattr(generator, name) for name in (
        "multi_scale_candidates", "diffusion_candidates", "relaxed_boundary_candidates"
    )}
    original_expand = searcher._expand

    def wrap(name: str, source: str) -> None:
        original = originals[name]

        def call(_self: Any, query_nodes: Any, concepts: Any) -> Any:
            with ledger.scoped(source):
                before = ledger.snapshot()
                rows = original(query_nodes, concepts)
                if source == "multi_scale":
                    ledger.add("multi_scale_prefix_steps", len(rows))
                elif source == "diffusion":
                    ledger.add("diffusion_sweep_steps", len(rows))
                else:
                    ledger.add("relaxed_boundary_prefix_prune_steps", int(_self.runtime.counts.get("prune_iterations", 0)))
                ledger.events.append({"source": source, "source_class": source,
                                      "work": ledger.snapshot() - before, "rows": len(rows)})
                return rows

        setattr(generator, name, MethodType(call, generator))

    wrap("multi_scale_candidates", "multi_scale")
    wrap("diffusion_candidates", "diffusion")
    wrap("relaxed_boundary_candidates", "relaxed_boundary")

    def expand(_self: Any, query_nodes: Any, concept_id: int) -> Any:
        source = f"greedy_{int(concept_id)}"
        with ledger.scoped(source):
            before = ledger.snapshot()
            value = original_expand(query_nodes, concept_id)
            ledger.add("greedy_expansion_steps", int(value[3]))
            ledger.events.append({"source": source, "source_class": "greedy",
                                  "work": ledger.snapshot() - before, "frontier_steps": int(value[3])})
            return value

    searcher._expand = MethodType(expand, searcher)
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(generator, name, original)
        searcher._expand = original_expand


@contextmanager
def _counted_ppr(searcher: Any, ledger: WorkLedger) -> Iterator[None]:
    generator, original = searcher.coverage_generator, searcher.coverage_generator.ppr

    def ppr(_self: Any, query_nodes: Any, nodes: list[int], pos: dict[int, int], adjacency: Any, degree: Any) -> list[float]:
        with _self.runtime.timed("diffusion_time"):
            seeds = [pos[int(node)] for node in query_nodes if int(node) in pos]
            restart = [0.0] * len(nodes)
            if seeds:
                for index in seeds:
                    restart[index] = 1.0 / len(seeds)
            seeds, restart = _self.runtime.cached(
                "query_seed_distribution", (tuple(int(node) for node in query_nodes), tuple(nodes)), lambda: (seeds, restart)
            )
            if not seeds:
                return restart
            pi, alpha = list(restart), _self.config.diffusion_restart_alpha
            with ledger.scoped("diffusion"):
                for _ in range(_self.config.diffusion_max_iter):
                    ledger.add("diffusion_iterations")
                    nxt = [alpha * value for value in restart]
                    for ui, neighbors in enumerate(adjacency):
                        if degree[ui] <= 0:
                            continue
                        mass = (1.0 - alpha) * pi[ui] / degree[ui]
                        if mass:
                            for vi, weight in neighbors:
                                nxt[vi] += mass * weight
                    delta = sum(abs(left - right) for left, right in zip(nxt, pi))
                    pi = nxt
                    if delta < 1.0e-6:
                        break
            return pi

    generator.ppr = MethodType(ppr, generator)
    try:
        yield
    finally:
        generator.ppr = original


@contextmanager
def _vectorized_ranking(searcher: Any) -> Iterator[dict[str, float]]:
    generator, original = searcher.coverage_generator, searcher.coverage_generator.ranked_nodes_by_query
    timing = {"vectorized": bool(searcher.config.vectorized_ranking), "ranking_seconds": 0.0}
    if not searcher.config.vectorized_ranking:
        try:
            yield timing
        finally:
            generator.ranked_nodes_by_query = original
        return

    def ranked(_self: Any, candidates: set[int], query_nodes: Any, concept: int) -> list[int]:
        started = time.perf_counter()
        nodes = list(candidates)
        query_set = {int(value) for value in query_nodes}
        if not nodes:
            return []
        ni = torch.as_tensor(nodes, dtype=torch.long)
        qi = torch.as_tensor(sorted(query_set), dtype=torch.long)
        activation = _self.index.activations[ni, int(concept)].detach().cpu().numpy().astype(np.float64, copy=False)
        similarity = (_self.fused[ni] @ _self.fused[qi].T).mean(dim=1).detach().cpu().numpy().astype(np.float64, copy=False)
        internal = np.asarray([
            sum(1 for neighbor in _self.graph.neighbors(node) if int(neighbor) in candidates) for node in nodes
        ], dtype=np.float64)
        ordered = [node for _, node in sorted(zip(activation + similarity + 0.03 * internal, nodes), reverse=True)]
        for node in reversed(list(query_set)):
            if node in ordered:
                ordered.remove(node)
            ordered.insert(0, node)
        timing["ranking_seconds"] += time.perf_counter() - started
        return ordered

    generator.ranked_nodes_by_query = MethodType(ranked, generator)
    try:
        yield timing
    finally:
        generator.ranked_nodes_by_query = original


def _source_estimate_classes(estimates: Mapping[str, int]) -> tuple[dict[str, int], str]:
    if not isinstance(estimates, Mapping):
        raise ValueError("source-work estimates must be a mapping")
    resolved: dict[str, int] = {}
    greedy_values: list[int] = []
    for raw_source, raw_value in estimates.items():
        source = str(raw_source)
        if source not in {"multi_scale", "diffusion", "relaxed_boundary", "greedy"}:
            if not source.startswith("greedy_") or not source[len("greedy_"):].isdigit():
                raise ValueError(f"unknown source-work estimate key: {source}")
        if isinstance(raw_value, bool):
            raise ValueError(f"source-work estimate must be a positive integer: {source}")
        try:
            value = int(raw_value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"source-work estimate must be a positive integer: {source}") from error
        if value <= 0 or value != raw_value:
            raise ValueError(f"source-work estimate must be a positive integer: {source}")
        if source == "greedy":
            resolved["greedy"] = value
        elif source.startswith("greedy_"):
            greedy_values.append(value)
        else:
            resolved[source] = value
    if "greedy" not in resolved and greedy_values:
        ordered = sorted(greedy_values)
        middle = len(ordered) // 2
        resolved["greedy"] = (ordered[middle] if len(ordered) % 2
                              else (ordered[middle - 1] + ordered[middle]) // 2)
        rule = "integer_median_of_concept_estimates; point_estimate_not_upper_bound"
    else:
        rule = "explicit_source_class_estimate; point_estimate_not_upper_bound"
    return resolved, rule


def _required_source_classes(searcher: Any) -> list[str]:
    generator_config = searcher.coverage_generator.config
    required = [source for source, enabled in (
        ("multi_scale", generator_config.include_multi_scale),
        ("diffusion", generator_config.include_diffusion),
        ("relaxed_boundary", generator_config.include_relaxed_boundary),
    ) if enabled]
    if searcher.config.include_greedy:
        required.append("greedy")
    return required


def _preflight_source_estimates(
    searcher: Any, source_work_estimates: Mapping[str, int]
) -> tuple[dict[str, int], list[str], str]:
    class_estimates, greedy_rule = _source_estimate_classes(source_work_estimates)
    required = _required_source_classes(searcher)
    missing = [source for source in required if source not in class_estimates]
    if missing:
        raise ValueError(f"missing source-work estimates for reachable source classes: {missing}")
    return class_estimates, required, greedy_rule


def _estimate(estimates: Mapping[str, int], source: str) -> int:
    return int(estimates["greedy" if source == "greedy" or source.startswith("greedy_") else source])


def _admission_reason(estimate: int, remaining: int | None) -> str | None:
    return "estimate_gt_remaining" if remaining is not None and estimate > remaining else None


def _budget_audit(total_work: int, budget: int | None) -> dict[str, Any]:
    overshoot = None if budget is None else max(0, int(total_work) - int(budget))
    return {
        "budget_semantics": "source_admission_point_estimate_not_hard_cap",
        "total_work": int(total_work),
        "overshoot_work": overshoot,
        "overshoot_ratio_definition": "overshoot_work / budget",
        "overshoot_ratio_over_budget": None if budget in (None, 0) else overshoot / int(budget),
        "overshoot_trigger_source": None,
        "overshoot_trigger_source_unavailable_reason": (
            "by-source totals combine generation and later result materialization; event order is not retained"
        ),
    }


def estimate_source_work(
    searcher: Any, candidate_pool: int, concept_count: int
) -> dict[str, int]:
    """Point estimates for the source-admission rule.

    The ledger counts adjacency entries, diffusion iterations, prefix steps and
    expansion steps; a caller cannot know those before running a source. These
    estimates bound each source's prefix sizes from the configured budgets, in
    the same units, and are declared as point estimates by ``_budget_audit``
    (source admission is not a hard cap).
    """

    config = searcher.config
    pool = max(1, int(candidate_pool))
    concepts = max(1, int(concept_count))
    return {
        "multi_scale": int(sum(config.multi_scale_budgets) * concepts),
        "diffusion": int(min(pool, config.diffusion_max_sweep_size) * concepts),
        "relaxed_boundary": int(sum(config.relaxed_boundary_budgets)),
        "greedy": int(max(1, config.max_size) * concepts),
    }


def search_with_efficient_policy(
    searcher: Any,
    qid: str,
    query_nodes: Sequence[int],
    target: Any,
    source_work_estimates: Mapping[str, int],
) -> list[Any]:
    """Run the budgeted source order without touching the un-budgeted search."""

    if target is not None:
        raise RuntimeError("budgeted search requires target=None")
    class_estimates, required, greedy_estimate_rule = _preflight_source_estimates(
        searcher, source_work_estimates
    )
    started = time.perf_counter()
    ledger = WorkLedger(searcher.config.total_work_budget)
    policy: dict[str, Any] = {
        "selected_concepts": [], "executed_sources": [], "skipped_sources": [], "rescue_reasons": [],
        "conditional_not_triggered": [], "budget_exhausted": False,
        "source_admission_events": [],
        "greedy_executed_concepts": [], "greedy_skipped_concepts": [],
        "source_estimates_by_class": {source: class_estimates[source] for source in required},
        "greedy_estimate_rule": greedy_estimate_rule,
    }

    def allow(source: str) -> dict[str, Any]:
        source_class = "greedy" if source.startswith("greedy_") else source
        estimate = _estimate(class_estimates, source)
        remaining = ledger.remaining
        reason = _admission_reason(estimate, remaining)
        admission = {"source": source, "source_class": source_class,
                     "estimated_work": estimate,
                     "remaining_work_before_admission": remaining,
                     "admitted": reason is None, "reason": reason}
        policy["source_admission_events"].append(admission)
        if reason is not None:
            policy["budget_exhausted"] = True
            policy["skipped_sources"].append({"source": source, "source_class": source_class,
                                               "estimated_work": estimate, "remaining_work": remaining,
                                               "reason": reason})
        return admission

    def run_source(generator: Any, source: str, concepts: list[int]) -> list[Any]:
        admission = allow(source)
        if not admission["admitted"]:
            return []
        before = ledger.snapshot()
        rows = getattr(generator, f"{source}_candidates")(query_nodes, concepts)
        policy["executed_sources"].append({"source": source, "source_class": admission["source_class"],
                                             "estimated_work": admission["estimated_work"],
                                             "remaining_work_before_admission": admission["remaining_work_before_admission"],
                                             "actual_work": ledger.snapshot() - before, "rows": len(rows)})
        return rows

    with (
        _sampling(searcher, query_nodes, ledger) as sampling,
        _source_counter(searcher, ledger),
        _counted_ppr(searcher, ledger),
        _vectorized_ranking(searcher) as ranking,
    ):
        searcher.runtime = QueryRuntime(searcher.enable_exact_cache, searcher.profile_runtime)
        searcher.coverage_generator.set_runtime(searcher.runtime)
        searcher.last_runtime_trace = {}
        generator = searcher.coverage_generator
        selected = list(searcher._select_concepts(query_nodes))
        policy["selected_concepts"] = list(selected)
        rows: list[Any] = []
        with searcher.runtime.timed("coverage_generation_time"):
            if generator.config.include_multi_scale:
                rows.extend(run_source(generator, "multi_scale", selected))
            if generator.config.include_diffusion:
                rows.extend(run_source(generator, "diffusion", selected))
            preliminary = generator.dedupe(rows, limit=max(generator.config.top_r * 24, generator.config.top_r))
            covered = {int(row.concept_id) for row in preliminary}
            if len(preliminary) < int(generator.config.top_r):
                policy["rescue_reasons"].append("survivor_count_below_top_r")
            if any(int(concept) not in covered for concept in selected):
                policy["rescue_reasons"].append("selected_concept_without_survivor")
            if policy["rescue_reasons"] and generator.config.include_relaxed_boundary:
                rows.extend(run_source(generator, "relaxed_boundary", selected))
            elif generator.config.include_relaxed_boundary:
                policy["conditional_not_triggered"].append({"source": "relaxed_boundary",
                                                             "reason": "rescue_condition_not_met"})
            generated = generator.dedupe(rows, limit=max(generator.config.top_r * 24, generator.config.top_r))
            covered = {int(row.concept_id) for row in generated}
            missing = [int(concept) for concept in selected if int(concept) not in covered]
            if searcher.config.greedy_launch_policy == "missing_concept_only":
                greedy_concepts = missing
            elif searcher.config.greedy_launch_policy == "all_selected":
                greedy_concepts = list(dict.fromkeys(selected))
            else:
                raise ValueError(f"unknown greedy_launch_policy: {searcher.config.greedy_launch_policy}")
            policy.update({"pre_dedup_candidate_count": len(preliminary), "post_rescue_candidate_count": len(generated),
                           "missing_concepts": missing, "greedy_target_concepts": greedy_concepts,
                           "greedy_skipped_concepts": [int(concept) for concept in selected if int(concept) not in greedy_concepts]})
            if searcher.config.include_greedy:
                policy["conditional_not_triggered"].extend(
                    {"source": f"greedy_{int(concept)}", "source_class": "greedy",
                     "concept_id": int(concept), "reason": "concept_covered_by_prior_source"}
                    for concept in selected if int(concept) not in greedy_concepts
                )
            for row in rows:
                searcher.runtime.count(f"raw_candidates_{row.source}")
        generation_latency_ms = (time.perf_counter() - started) * 1000.0
        selected_concepts = list(dict.fromkeys(selected))
        results = []
        for candidate in generated:
            source = (f"greedy_{int(candidate.concept_id)}" if candidate.source == "greedy"
                      else str(candidate.source))
            with ledger.scoped(source):
                results.append(searcher._result_from_candidate(
                    qid, query_nodes, candidate, selected_concepts, target, generation_latency_ms
                ))
        if searcher.retain_runtime_trace:
            searcher.last_runtime_trace["raw_candidates"] = [
                {"source": row.source, "concept_id": row.concept_id, "community": sorted(row.community), "score": float(row.score)}
                for row in generated
            ]
        if searcher.config.include_greedy:
            for concept in greedy_concepts:
                source = f"greedy_{int(concept)}"
                admission = allow(source)
                if not admission["admitted"]:
                    continue
                branch_started = time.perf_counter()
                before = ledger.snapshot()
                community, score, candidate_size, steps = searcher._expand(query_nodes, int(concept))
                searcher.runtime.count("raw_candidates_greedy")
                candidate = GeneratedCandidate("greedy", int(concept), community, float(score), int(candidate_size), int(steps))
                with ledger.scoped(source):
                    results.append(searcher._result_from_candidate(
                        qid, query_nodes, candidate, selected_concepts, target,
                        (time.perf_counter() - branch_started) * 1000.0,
                    ))
                policy["greedy_executed_concepts"].append(int(concept))
                policy["executed_sources"].append({"source": source, "source_class": "greedy",
                    "concept_id": int(concept), "estimated_work": admission["estimated_work"],
                    "remaining_work_before_admission": admission["remaining_work_before_admission"],
                    "actual_work": ledger.snapshot() - before})
        results = generator.score_order(results)
        searcher.runtime.times["total_time"] = time.perf_counter() - started
        searcher.runtime.counts["selected_concept_count"] = len(selected_concepts)
        searcher.runtime.counts["final_candidate_count"] = len(results)
        searcher.last_runtime_profile = searcher.runtime.snapshot()
        searcher.last_runtime_trace.update({"strict_concepts": list(selected), "coverage_concepts": list(selected),
                                            "selected_concepts": selected_concepts})
        ledger.add("generated_candidate_count", len(rows))
        ledger.add("deduplicated_candidate_count", len(generated))
        ledger.add("selected_candidate_count", len(results))
    work_ledger = ledger.payload()
    actual_by_source = work_ledger["by_source_work"]
    for executed in policy["executed_sources"]:
        actual = int(actual_by_source.get(executed["source"], 0))
        executed["actual_work"] = actual
        executed["actual_minus_estimated_work"] = actual - int(executed["estimated_work"])
    budget = ledger.budget
    total = ledger.total_work
    work_ledger["budget_audit"] = _budget_audit(total, budget)
    searcher.last_efficient_profile = {
        "work_ledger": work_ledger, "policy": policy, "neighbor_sampling": sampling.payload() if sampling else None,
        "ranking": ranking,
    }
    return results
