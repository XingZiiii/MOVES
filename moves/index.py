from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

from moves.concepts import ConceptBank
from moves.config import IndexConfig
from moves.data import FeatureStore


@dataclass
class ConceptIndex:
    """Precomputed node-to-concept and concept-to-node lookup tables."""

    raw_scores: torch.Tensor  # shape: (num_nodes, num_concepts)
    activations: torch.Tensor  # shape: (num_nodes, num_concepts)
    node_signature: list[list[tuple[int, float]]]
    inverted: dict[int, list[tuple[int, float]]]
    valid_concepts: torch.Tensor  # shape: (num_concepts,)
    utility: torch.Tensor  # shape: (num_concepts,)


def build_concept_index(bank: ConceptBank, feature_store: FeatureStore, config: IndexConfig) -> ConceptIndex:
    """Materialize concept activations and inverted lists for fast search.

    Each node keeps a short concept signature covering cumulative probability
    mass up to ``rho`` while respecting ``l_min``/``l_max``. Each concept also
    stores top activated nodes for candidate generation.
    """

    bank.eval()
    raw_batches: list[torch.Tensor] = []
    activation_batches: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, feature_store.num_nodes, config.batch_size):
            end = min(start + config.batch_size, feature_store.num_nodes)
            batch_features = {name: x[start:end] for name, x in feature_store.features.items()}
            batch_masks = {name: x[start:end] for name, x in feature_store.masks.items()}
            out = bank(batch_features, batch_masks)
            raw_batches.append(out.raw_scores.cpu())
            activation_batches.append(out.activations.cpu())
    raw_scores = torch.cat(raw_batches, dim=0)
    activations = torch.cat(activation_batches, dim=0)
    probs = torch.softmax(raw_scores, dim=1)
    node_signature: list[list[tuple[int, float]]] = []
    inverted: dict[int, list[tuple[int, float]]] = {k: [] for k in range(bank.num_concepts)}
    coverage = torch.zeros(bank.num_concepts, dtype=torch.float32)

    for node_id in range(feature_store.num_nodes):
        row_probs = probs[node_id]
        row_activation = activations[node_id]
        sorted_probs, sorted_idx = torch.sort(row_probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=0)
        keep_count = int((cumulative < config.rho).sum().item()) + 1
        keep_count = max(config.l_min, min(config.l_max, keep_count, bank.num_concepts))
        signature: list[tuple[int, float]] = []
        for concept_id_raw in sorted_idx[:keep_count]:
            concept_id = int(concept_id_raw.item())
            score = float(row_activation[concept_id].item())
            signature.append((concept_id, score))
            inverted[concept_id].append((node_id, score))
            coverage[concept_id] += 1.0
        node_signature.append(signature)

    utility = coverage / max(1, feature_store.num_nodes)
    valid_concepts = coverage > 0
    for concept_id, values in inverted.items():
        values.sort(key=lambda item: item[1], reverse=True)
        if config.top_buffer > 0:
            inverted[concept_id] = values[: config.top_buffer]
    return ConceptIndex(
        raw_scores=raw_scores,
        activations=activations,
        node_signature=node_signature,
        inverted=inverted,
        valid_concepts=valid_concepts,
        utility=utility,
    )
