from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import nn
import torch.nn.functional as F

from moves.data import FeatureStore
from moves.utils import l2_normalize


@dataclass
class ActivationBatch:
    """Concept scores produced for a node batch."""

    raw_scores: torch.Tensor  # shape: (batch_size, num_concepts)
    activations: torch.Tensor  # shape: (batch_size, num_concepts)


class ConceptBank(nn.Module):
    """Learned multimodal concept prototypes and modality weights.

    Each concept owns one prototype per modality. ``alpha_logits`` learns how
    much each modality contributes to that concept, while missing-modality
    masks prevent unavailable feature rows from affecting activations.
    """

    def __init__(
        self,
        prototypes: Dict[str, torch.Tensor],
        modality_names: list[str],
        tau_z: float = 0.2,
    ) -> None:
        super().__init__()
        self.modality_names = modality_names
        self.tau_z = tau_z
        self.prototypes = nn.ParameterDict(
            {name: nn.Parameter(l2_normalize(proto.clone().float())) for name, proto in prototypes.items()}
        )
        num_concepts = next(iter(prototypes.values())).shape[0]
        self.alpha_logits = nn.Parameter(torch.zeros(num_concepts, len(modality_names), dtype=torch.float32))

    @property
    def num_concepts(self) -> int:
        return int(self.alpha_logits.shape[0])

    def alpha(self) -> torch.Tensor:
        """Return per-concept modality weights shaped ``(K, M)``."""

        return torch.softmax(self.alpha_logits, dim=1)

    def normalize_parameters(self) -> None:
        """Project prototypes back to unit length after optimizer updates."""

        with torch.no_grad():
            for name in self.modality_names:
                self.prototypes[name].copy_(l2_normalize(self.prototypes[name]))

    def forward(
        self,
        batch_features: Dict[str, torch.Tensor],
        batch_masks: Optional[Dict[str, torch.Tensor]] = None,
    ) -> ActivationBatch:
        """Compute concept activations for a batch of node features.

        Args:
            batch_features: Per-modality feature tensors indexed by modality.
            batch_masks: Optional per-modality boolean masks for missing rows.

        Returns:
            Raw cosine-mixture scores and sigmoid activations for every concept.
        """

        similarities: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        for modality in self.modality_names:
            x = batch_features[modality]  # shape: (batch_size, dim)
            proto = l2_normalize(self.prototypes[modality])  # shape: (num_concepts, dim)
            similarities.append(x @ proto.T)
            if batch_masks is None:
                masks.append(torch.ones(x.shape[0], device=x.device, dtype=torch.bool))
            else:
                masks.append(batch_masks[modality].to(x.device).bool())

        sim = torch.stack(similarities, dim=2)  # shape: (batch_size, num_concepts, num_modalities)
        mask = torch.stack(masks, dim=1).unsqueeze(1).float()  # shape: (batch_size, 1, num_modalities)
        alpha = self.alpha().unsqueeze(0) * mask
        alpha = alpha / alpha.sum(dim=2, keepdim=True).clamp_min(1.0e-8)
        raw = (sim * alpha).sum(dim=2)
        activations = torch.sigmoid(raw / self.tau_z)
        return ActivationBatch(raw_scores=raw, activations=activations)

    def reconstruction_loss(
        self,
        batch_features: Dict[str, torch.Tensor],
        activations: torch.Tensor,
        batch_masks: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Reconstruct each present modality from concept activations and prototypes.

        Paper Eq. (7) sums over the modalities a node actually has, so masked
        rows are excluded from the target instead of being regressed toward the
        zero vector.
        """

        losses: list[torch.Tensor] = []
        for modality in self.modality_names:
            recon = activations @ l2_normalize(self.prototypes[modality])
            target = batch_features[modality]
            if batch_masks is not None:
                keep = batch_masks[modality].to(target.device).bool()
                if not bool(keep.any()):
                    continue
                recon = recon[keep]
                target = target[keep]
            losses.append(F.mse_loss(recon, target))
        if not losses:
            return torch.zeros((), device=activations.device, dtype=activations.dtype)
        return torch.stack(losses).mean()

    def diversity_loss(self) -> torch.Tensor:
        """Penalize same-modality prototypes that collapse to similar vectors."""

        losses: list[torch.Tensor] = []
        for modality in self.modality_names:
            proto = l2_normalize(self.prototypes[modality])
            gram = proto @ proto.T
            eye = torch.eye(gram.shape[0], device=gram.device)
            losses.append(((gram * (1.0 - eye)) ** 2).mean())
        return torch.stack(losses).mean()


def initialize_concepts(
    feature_store: FeatureStore,
    num_concepts: int,
    seed: int,
    max_train_nodes: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Initialize unique concept prototypes with farthest-first node seeding.

    Args:
        feature_store: Node-aligned multimodal features.
        num_concepts: Number of distinct concepts/prototypes to initialize.
        seed: CPU RNG seed for reproducible candidate sampling.
        max_train_nodes: Optional cap on nodes considered for initialization.

    Returns:
        Per-modality prototype tensors shaped ``(num_concepts, dim)``.

    Raises:
        ValueError: If the candidate pool cannot provide enough unique nodes.
    """

    generator = torch.Generator(device="cpu").manual_seed(seed)
    num_nodes = feature_store.num_nodes
    if max_train_nodes is None or max_train_nodes >= num_nodes:
        candidate_nodes = torch.arange(num_nodes)
    else:
        candidate_nodes = torch.randperm(num_nodes, generator=generator)[:max_train_nodes]

    if len(candidate_nodes) < num_concepts:
        raise ValueError(
            f"Cannot initialize {num_concepts} unique concepts from only {len(candidate_nodes)} candidate nodes. "
            "Increase max_train_nodes or reduce model.num_concepts."
        )

    # Use farthest-first on the full fused representation for stable seeding.
    # Truncating embedding dimensions is a lossy heuristic and can hide bad
    # initialization behavior on high-dimensional multimodal features.
    fused_parts: list[torch.Tensor] = []
    for modality in feature_store.modalities:
        x = feature_store.features[modality][candidate_nodes]
        fused_parts.append(x)
    fused = l2_normalize(torch.cat(fused_parts, dim=1))
    first = int(torch.randint(0, fused.shape[0], (1,), generator=generator).item())
    selected = [first]
    min_dist = 1.0 - (fused @ fused[first])
    for _ in range(1, min(num_concepts, fused.shape[0])):
        next_idx = int(torch.argmax(min_dist).item())
        selected.append(next_idx)
        dist = 1.0 - (fused @ fused[next_idx])
        min_dist = torch.minimum(min_dist, dist)

    selected_nodes = candidate_nodes[torch.tensor(selected[:num_concepts], dtype=torch.long)]
    prototypes: Dict[str, torch.Tensor] = {}
    for modality in feature_store.modalities:
        prototypes[modality] = feature_store.features[modality][selected_nodes].clone()
    return prototypes
