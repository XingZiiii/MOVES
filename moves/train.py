from __future__ import annotations

from dataclasses import dataclass, field
import copy
from typing import Dict, Optional, Sequence

import torch
from torch.optim import Adam

from moves.concepts import ConceptBank, initialize_concepts
from moves.config import ModelConfig, TrainConfig
from moves.data import DatasetBundle, FeatureStore, fused_feature_tensor
from moves.losses import edge_contrastive_loss, edge_phi, pairwise_edge_ranking_loss
from moves.sampler import (
    EdgeSampler,
    QueryLocalMatchedEdgeSampler,
    QueryLocalStructuralSupportExtractor,
    StructuralSupportRecord,
)
from moves.utils import resolve_device, set_seed


@dataclass
class TrainSummary:
    """Compact training diagnostics persisted into experiment reports."""

    final_loss: float
    final_rec_loss: float
    final_edge_loss: float
    final_random_neg_loss: float
    final_hard_neg_loss: float
    final_boundary_neg_loss: float
    final_sparse_loss: float
    final_div_loss: float
    final_pairwise_ranking_loss: float = 0.0
    random_negative_count: int = 0
    hard_negative_count: int = 0
    boundary_negative_count: int = 0
    final_rec_weight: float = 1.0
    final_edge_weight: float = 0.0
    edge_warmup: str = "off"
    warmup_epochs: int = 0
    edge_discriminability: Dict[str, float] = field(default_factory=dict)
    used_query_local_structural_support: bool = False
    warnings: list[str] = field(default_factory=list)


def _to_device_features(feature_store: FeatureStore, device: torch.device) -> tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Move feature tensors and missing-modality masks to the target device."""

    features = {name: value.to(device) for name, value in feature_store.features.items()}
    masks = {name: value.to(device) for name, value in feature_store.masks.items()}
    return features, masks


def _fused_features_cpu(feature_store: FeatureStore) -> torch.Tensor:
    """Build CPU fused features used only by negative samplers."""

    return fused_feature_tensor(feature_store)


def build_structural_sampler(
    bundle: DatasetBundle,
    bank: ConceptBank,
    train_config: TrainConfig,
    concepts_per_query: int = 3,
    excluded_nodes: Sequence[int] = (),
) -> QueryLocalMatchedEdgeSampler:
    """Build query-local matched structural pairs for boundary-edge ranking.

    The structural cores are graph-only: PPR prefixes and two-core pruning never
    look at reference communities. Concept ids come from the same top-r
    activation rule the online searcher applies, so training and search see the
    same concept for a query.
    """

    device = resolve_device(train_config.device)
    features, masks = _to_device_features(bundle.features, device)
    fused = _fused_features_cpu(bundle.features)
    total_nodes = bundle.features.num_nodes
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, total_nodes, max(1, train_config.batch_size)):
            stop = min(start + max(1, train_config.batch_size), total_nodes)
            ids = torch.arange(start, stop, device=device)
            batch = {name: value[ids] for name, value in features.items()}
            batch_masks = {name: value[ids] for name, value in masks.items()}
            chunks.append(bank(batch, batch_masks).activations.detach().cpu())
    activations = torch.cat(chunks, dim=0) if chunks else torch.zeros((total_nodes, bank.num_concepts))
    extractor = QueryLocalStructuralSupportExtractor(
        bundle.graph,
        fused,
        activations,
        excluded_nodes=excluded_nodes,
    )
    records: list[StructuralSupportRecord] = []
    k = max(1, int(concepts_per_query))
    for query in bundle.queries:
        node = int(query.query_nodes[0])
        top = torch.topk(activations[node], k=min(k, activations.shape[1])).indices.tolist()
        records.extend(extractor.extract(node, top))
    return QueryLocalMatchedEdgeSampler(bundle.graph, fused, records, seed=train_config.seed)


def _loss_weights(epoch_idx: int, train_config: TrainConfig, model_config: ModelConfig) -> tuple[float, float, int]:
    """Resolve reconstruction and edge-loss weights for the current epoch."""

    schedule = train_config.edge_warmup
    if schedule == "off":
        return 1.0, float(model_config.lambda_edge), 0
    if schedule != "reconstruction_then_edge":
        raise ValueError(f"Unknown edge_warmup mode {schedule!r}.")
    warmup_epochs = train_config.warmup_epochs
    if warmup_epochs is None:
        warmup_epochs = max(1, train_config.epochs // 2)
    warmup_epochs = max(0, min(int(warmup_epochs), max(0, train_config.epochs - 1)))
    if epoch_idx < warmup_epochs:
        return 1.0, 0.0, warmup_epochs
    return (
        float(train_config.reconstruction_focus_weight),
        float(model_config.lambda_edge * train_config.edge_focus_multiplier),
        warmup_epochs,
    )


def train_concepts(
    bundle: DatasetBundle,
    model_config: ModelConfig,
    train_config: TrainConfig,
    structural_sampler: QueryLocalMatchedEdgeSampler | None = None,
    initial_bank: ConceptBank | None = None,
    excluded_train_nodes: Sequence[int] = (),
) -> tuple[ConceptBank, TrainSummary]:
    """Train the concept bank on node reconstruction and edge contrast.

    Args:
        bundle: Loaded graph/features/queries for one dataset.
        model_config: Concept-bank and loss hyperparameters.
        train_config: Epoch, batch, sampler, and warmup settings.

    Returns:
        The trained concept bank on CPU plus a summary of final losses and
        sampler/edge-discriminability diagnostics.
    """

    set_seed(train_config.seed)
    device = resolve_device(train_config.device)
    if initial_bank is None:
        prototypes = initialize_concepts(
            bundle.features,
            num_concepts=model_config.num_concepts,
            seed=train_config.seed,
            max_train_nodes=train_config.max_train_nodes,
        )
        bank = ConceptBank(prototypes, bundle.features.modalities, tau_z=model_config.tau_z)
    else:
        if initial_bank.modality_names != bundle.features.modalities:
            raise ValueError("initial ConceptBank modalities do not match the dataset feature store")
        if initial_bank.num_concepts != model_config.num_concepts:
            raise ValueError("initial ConceptBank concept count does not match ModelConfig")
        bank = copy.deepcopy(initial_bank).cpu()
    bank = bank.to(device)
    features, masks = _to_device_features(bundle.features, device)
    fused_all = _fused_features_cpu(bundle.features).to(device)
    use_structural = bool(train_config.use_query_local_structural_support)
    if use_structural and structural_sampler is None:
        raise ValueError("query-local structural support requires a matched structural sampler")
    num_nodes = bundle.features.num_nodes
    excluded = {int(value) for value in excluded_train_nodes}
    allowed_nodes = None if not excluded else [node for node in range(num_nodes) if node not in excluded]
    sampler = EdgeSampler(
        bundle.graph,
        seed=train_config.seed,
        max_train_edges=train_config.max_train_edges,
        fused_features=_fused_features_cpu(bundle.features),
        hard_neg_hops=train_config.hard_neg_hops,
        boundary_neg_hops=train_config.boundary_neg_hops,
        allowed_nodes=allowed_nodes,
    )
    optimizer = Adam(bank.parameters(), lr=train_config.learning_rate)
    train_nodes = torch.tensor([node for node in range(num_nodes) if node not in excluded], dtype=torch.long)
    if train_config.max_train_nodes is not None and train_config.max_train_nodes < len(train_nodes):
        generator = torch.Generator(device="cpu").manual_seed(train_config.seed)
        train_nodes = train_nodes[torch.randperm(len(train_nodes), generator=generator)[: train_config.max_train_nodes]]

    last = {
        "loss": torch.tensor(0.0),
        "rec": torch.tensor(0.0),
        "edge": torch.tensor(0.0),
        "random": torch.tensor(0.0),
        "hard": torch.tensor(0.0),
        "boundary": torch.tensor(0.0),
        "ranking": torch.tensor(0.0),
        "sparse": torch.tensor(0.0),
        "div": torch.tensor(0.0),
    }
    counts = {"random": 0, "hard": 0, "boundary": 0}
    edge_stats: Dict[str, float] = {}
    final_rec_weight = 1.0
    final_edge_weight = float(model_config.lambda_edge)
    resolved_warmup_epochs = 0
    for epoch_idx in range(train_config.epochs):
        rec_weight, edge_weight, resolved_warmup_epochs = _loss_weights(epoch_idx, train_config, model_config)
        final_rec_weight = rec_weight
        final_edge_weight = edge_weight
        perm = train_nodes[torch.randperm(len(train_nodes))]
        for start in range(0, len(perm), train_config.batch_size):
            node_ids = perm[start : start + train_config.batch_size].to(device)
            batch_features = {name: x[node_ids] for name, x in features.items()}
            batch_masks = {name: x[node_ids] for name, x in masks.items()}
            activation = bank(batch_features, batch_masks)
            rec_loss = bank.reconstruction_loss(batch_features, activation.activations, batch_masks)
            sparse_loss = activation.activations.mean()
            div_loss = bank.diversity_loss()

            structural_batch = structural_sampler.sample(train_config.edge_batch_size) if use_structural else None
            if structural_batch is None:
                edge_batch = sampler.sample(
                    train_config.edge_batch_size,
                    include_hard=train_config.use_hard_negatives,
                    include_boundary=train_config.use_boundary_negatives,
                )
                positive_pairs = edge_batch.positive.to(device)
                negative_groups: dict[str, torch.Tensor] = {
                    "random": edge_batch.random_negative.to(device),
                }
                if train_config.use_hard_negatives:
                    negative_groups["hard"] = edge_batch.hard_negative.to(device)
                if train_config.use_boundary_negatives:
                    negative_groups["boundary"] = edge_batch.boundary_negative.to(device)
                negative_weights: dict[str, float] | None = None
            else:
                positive_pairs = structural_batch.internal.to(device)
                negative_groups = {
                    "random": structural_batch.random.to(device),
                    "hard": structural_batch.hard.to(device),
                    "boundary": structural_batch.boundary.to(device),
                }
                negative_weights = structural_batch.negative_weights
            # Edge pairs are sampled in global node id space. Remapping keeps
            # the activation batch small while preserving pair endpoints.
            unique_nodes = torch.unique(torch.cat([positive_pairs.flatten()] + [pairs.flatten() for pairs in negative_groups.values()]))
            remap = torch.empty(num_nodes, dtype=torch.long, device=device)
            remap[unique_nodes] = torch.arange(len(unique_nodes), device=device)
            positive_local = remap[positive_pairs]
            edge_features = {name: x[unique_nodes] for name, x in features.items()}
            edge_masks = {name: x[unique_nodes] for name, x in masks.items()}
            edge_fused = fused_all[unique_nodes]
            edge_activation = bank(edge_features, edge_masks)
            group_losses: dict[str, torch.Tensor] = {}
            pos_phi = edge_phi(bank, edge_features, edge_activation.activations, positive_local, tau=model_config.tau, fused=edge_fused)
            for group_name, global_pairs in negative_groups.items():
                negative_local = remap[global_pairs]
                group_losses[group_name] = edge_contrastive_loss(
                    bank,
                    edge_features,
                    edge_activation.activations,
                    positive_local,
                    negative_local,
                    tau=model_config.tau,
                    fused=edge_fused,
                )
                neg_phi = edge_phi(bank, edge_features, edge_activation.activations, negative_local, tau=model_config.tau, fused=edge_fused)
                edge_stats[f"{group_name}_pos_phi_mean"] = float(pos_phi.detach().mean().cpu())
                edge_stats[f"{group_name}_neg_phi_mean"] = float(neg_phi.detach().mean().cpu())
                edge_stats[f"{group_name}_phi_margin"] = float((pos_phi.detach().mean() - neg_phi.detach().mean()).cpu())
                edge_stats[f"{group_name}_pairwise_win_rate"] = float((pos_phi.detach() > neg_phi.detach()).float().mean().cpu())
            if negative_weights is None:
                edge_loss = torch.stack(list(group_losses.values())).mean()
                counts["random"] += edge_batch.random_count
                counts["hard"] += edge_batch.hard_count if train_config.use_hard_negatives else 0
                counts["boundary"] += edge_batch.boundary_count if train_config.use_boundary_negatives else 0
                ranking_loss = torch.zeros((), device=device)
            else:
                edge_loss = sum(group_losses[name] * float(negative_weights[name]) for name in sorted(group_losses))
                counts["random"] += len(structural_batch.random)
                counts["hard"] += len(structural_batch.hard)
                counts["boundary"] += len(structural_batch.boundary)
                ranking_loss = pairwise_edge_ranking_loss(
                    bank,
                    edge_features,
                    edge_activation.activations,
                    positive_local,
                    remap[structural_batch.boundary.to(device)],
                    structural_batch.concept_ids.to(device),
                    train_config.pairwise_ranking_margin,
                    fused=edge_fused,
                )

            loss = (
                rec_weight * rec_loss
                + edge_weight * edge_loss
                + train_config.pairwise_ranking_weight * ranking_loss
                + model_config.lambda_sparse * sparse_loss
                + model_config.lambda_div * div_loss
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            bank.normalize_parameters()
            last = {
                "loss": loss.detach(),
                "rec": rec_loss.detach(),
                "edge": edge_loss.detach(),
                "random": group_losses.get("random", torch.tensor(0.0, device=device)).detach(),
                "hard": group_losses.get("hard", torch.tensor(0.0, device=device)).detach(),
                "boundary": group_losses.get("boundary", torch.tensor(0.0, device=device)).detach(),
                "ranking": ranking_loss.detach(),
                "sparse": sparse_loss.detach(),
                "div": div_loss.detach(),
            }

    warnings: list[str] = []
    if abs(float(last["edge"].cpu()) - 0.69) < 0.04:
        warnings.append("edge_loss is close to 0.69; concept edge scores may not separate positives and negatives")

    return bank.cpu(), TrainSummary(
        final_loss=float(last["loss"].cpu()),
        final_rec_loss=float(last["rec"].cpu()),
        final_edge_loss=float(last["edge"].cpu()),
        final_random_neg_loss=float(last["random"].cpu()),
        final_hard_neg_loss=float(last["hard"].cpu()),
        final_boundary_neg_loss=float(last["boundary"].cpu()),
        final_sparse_loss=float(last["sparse"].cpu()),
        final_div_loss=float(last["div"].cpu()),
        final_pairwise_ranking_loss=float(last["ranking"].cpu()),
        random_negative_count=counts["random"],
        hard_negative_count=counts["hard"],
        boundary_negative_count=counts["boundary"],
        final_rec_weight=final_rec_weight,
        final_edge_weight=final_edge_weight,
        edge_warmup=train_config.edge_warmup,
        warmup_epochs=resolved_warmup_epochs,
        edge_discriminability=edge_stats,
        used_query_local_structural_support=use_structural,
        warnings=warnings,
    )
