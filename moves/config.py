from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

try:
    import yaml
except ImportError:  # pragma: no cover - exercised only in minimal envs
    yaml = None


@dataclass(frozen=True)
class DatasetConfig:
    """Paths and basic shape metadata for one server-side dataset."""

    name: str
    num_nodes: int
    edge_path: str
    node_mapping_path: Optional[str]
    query_path: Optional[str]
    community_path: Optional[str]
    modalities: Dict[str, str]


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters for the multimodal concept bank."""

    num_concepts: int = 32
    tau: float = 0.2
    tau_e: float = 0.5
    tau_z: float = 0.2
    lambda_edge: float = 0.1
    lambda_sparse: float = 1.0e-3
    lambda_div: float = 1.0e-2


@dataclass(frozen=True)
class TrainConfig:
    """Training schedule and sampler settings for concept learning."""

    epochs: int = 3
    batch_size: int = 1024
    edge_batch_size: int = 1024
    learning_rate: float = 1.0e-3
    seed: int = 42
    device: str = "auto"
    max_train_nodes: Optional[int] = 20000
    max_train_edges: Optional[int] = 200000
    hard_neg_hops: int = 2
    boundary_neg_hops: int = 1
    use_hard_negatives: bool = True
    use_boundary_negatives: bool = True
    edge_warmup: str = "off"
    warmup_epochs: Optional[int] = None
    edge_focus_multiplier: float = 2.0
    reconstruction_focus_weight: float = 0.5
    use_query_local_structural_support: bool = False
    pairwise_ranking_margin: float = 0.0
    pairwise_ranking_weight: float = 0.0


@dataclass(frozen=True)
class IndexConfig:
    rho: float = 0.9
    l_min: int = 2
    l_max: int = 8
    batch_size: int = 4096
    top_buffer: int = 2000


@dataclass(frozen=True)
class SearchConfig:
    """Community-search parameters used after concept indexing."""

    top_r: int = 3
    top_b: int = 1000
    b_max: int = 10000
    hops: int = 1
    max_size: int = 200
    max_steps: int = 200
    eta: float = 0.7
    omega_s: float = 1.0
    omega_c: float = 1.0
    omega_q: float = 1.0
    omega_b: float = 0.5
    min_utility: float = 0.0
    generation_mode: str = "coverage_oriented"
    include_greedy: bool = True
    include_diffusion: bool = True
    include_multi_scale: bool = True
    include_relaxed_boundary: bool = True
    query_concept_topk: int = 3
    query_concept_lambda_q: float = 1.0
    query_concept_lambda_e: float = 0.5
    diffusion_restart_alpha: float = 0.15
    diffusion_max_iter: int = 40
    diffusion_sweep_beta: float = 1.0
    diffusion_max_sweep_size: int = 260
    diffusion_top_m: int = 24
    multi_scale_budgets: tuple[int, ...] = (8, 16, 32, 64, 128)
    relaxed_boundary_budgets: tuple[int, ...] = (80, 120, 160, 220, 300)
    relaxed_prune_targets: tuple[int, ...] = (40, 80, 120, 160, 220)
    dedup_jaccard_threshold: float = 0.95
    incremental_structural_stats: bool = False
    # Budget knobs. ``None`` keeps the un-budgeted path; the demo config sets
    # them explicitly.
    total_work_budget: Optional[int] = None
    neighbor_scan_cap: Optional[int] = None
    greedy_launch_policy: str = "all_selected"
    vectorized_ranking: bool = False
    final_materialization_cap: Optional[int] = None
    # Paper defaults: the community-set path is the online output, ``M_max``
    # bounds the number of distinct communities, and the shared budget plus
    # conditional expansion are active rather than opt-in.
    efficient_policy: bool = True
    community_set_evaluation: bool = True
    max_communities: int = 3
    max_community_size: int = 1000
    output_budget: int = 5000


@dataclass(frozen=True)
class RunConfig:
    output_dir: str = "logs"
    checkpoint_dir: str = "checkpoints"
    max_queries: int = 20


@dataclass(frozen=True)
class ExperimentConfig:
    datasets: Dict[str, DatasetConfig]
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    run: RunConfig = field(default_factory=RunConfig)


def _require_yaml() -> None:
    if yaml is None:
        raise RuntimeError("PyYAML is required to read YAML configs.")


def _section(data: Mapping[str, Any], key: str) -> Dict[str, Any]:
    value = data.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"Config section {key!r} must be a mapping.")
    return dict(value)


def load_config(path: str | Path) -> ExperimentConfig:
    """Read YAML into typed config objects.

    Args:
        path: Local or server path to the experiment YAML file.

    Returns:
        ExperimentConfig with dataset, model, train, index, search, and run
        sections materialized as dataclasses.
    """

    _require_yaml()
    with open(path, "r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f) or {}

    datasets_raw = _section(raw, "datasets")
    datasets: Dict[str, DatasetConfig] = {}
    for name, values in datasets_raw.items():
        if not isinstance(values, dict):
            raise TypeError(f"Dataset config {name!r} must be a mapping.")
        datasets[name] = DatasetConfig(
            name=name,
            num_nodes=int(values["num_nodes"]),
            edge_path=str(values["edge_path"]),
            node_mapping_path=values.get("node_mapping_path"),
            query_path=values.get("query_path"),
            community_path=values.get("community_path"),
            modalities={str(k): str(v) for k, v in dict(values.get("modalities", {})).items()},
        )

    return ExperimentConfig(
        datasets=datasets,
        model=ModelConfig(**_section(raw, "model")),
        train=TrainConfig(**_section(raw, "train")),
        index=IndexConfig(**_section(raw, "index")),
        search=SearchConfig(**_section(raw, "search")),
        run=RunConfig(**_section(raw, "run")),
    )
