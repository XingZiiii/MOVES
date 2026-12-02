from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

from moves.concepts import ConceptBank
from moves.utils import l2_normalize


def _fused_cosine(
    fused: torch.Tensor, u: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """Paper Eq. (5) affinity term from unit-normalized concatenated features."""

    cos = (fused[u] * fused[v]).sum(dim=1).clamp(-1.0, 1.0)
    return (1.0 + cos) * 0.5


def edge_phi(
    bank: ConceptBank,
    features: Dict[str, torch.Tensor],
    activations: torch.Tensor,
    pairs: torch.Tensor,
    tau: float,
    fused: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute a soft concept-specific edge affinity for node pairs.

    Args:
        bank: Concept bank providing modality weights.
        features: Local node features for all modalities.
        activations: Local concept activations aligned with ``features``.
        pairs: Local node-index pairs shaped ``(batch_size, 2)``.
        tau: Temperature for log-sum-exp aggregation over concepts.
        fused: Optional unit-normalized concatenated features aligned with
            ``features``. When given, the affinity term is exactly the paper's
            ``c_uv = (1 + <x_u, x_v>) / 2`` instead of the modality-averaged
            surrogate, so training and online search score edges identically.
    """

    u = pairs[:, 0]
    v = pairs[:, 1]
    if fused is not None:
        strength = activations[u] * activations[v] * _fused_cosine(fused, u, v).unsqueeze(1)
        return tau * torch.logsumexp(strength / tau, dim=1)
    alpha = bank.alpha()  # shape: (num_concepts, num_modalities)
    sim_parts: list[torch.Tensor] = []
    for modality_idx, modality in enumerate(bank.modality_names):
        x = features[modality]
        cos = (x[u] * x[v]).sum(dim=1).clamp(-1.0, 1.0)
        sim_parts.append((1.0 + cos).unsqueeze(1) * 0.5 * alpha[:, modality_idx].unsqueeze(0))
    sim_k = torch.stack(sim_parts, dim=0).sum(dim=0)
    strength = activations[u] * activations[v] * sim_k
    return tau * torch.logsumexp(strength / tau, dim=1)


def edge_contrastive_loss(
    bank: ConceptBank,
    features: Dict[str, torch.Tensor],
    activations: torch.Tensor,
    positive_pairs: torch.Tensor,
    negative_pairs: torch.Tensor,
    tau: float,
    fused: torch.Tensor | None = None,
) -> torch.Tensor:
    """Encourage positive graph edges to score above sampled non-edges."""

    pos_phi = edge_phi(bank, features, activations, positive_pairs, tau, fused=fused)
    neg_phi = edge_phi(bank, features, activations, negative_pairs, tau, fused=fused)
    return F.softplus(neg_phi - pos_phi).mean()


def edge_concept_score(
    bank: ConceptBank,
    features: Dict[str, torch.Tensor],
    activations: torch.Tensor,
    pairs: torch.Tensor,
    concept_ids: torch.Tensor,
    fused: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the paper's ``s_uvk = z_uk z_vk c_uv`` affinity for fixed concepts."""

    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("pairs must have shape (batch, 2)")
    if concept_ids.ndim != 1 or concept_ids.shape[0] != pairs.shape[0]:
        raise ValueError("concept ids must align one-to-one with edge pairs")
    if concept_ids.numel() and (int(concept_ids.min()) < 0 or int(concept_ids.max()) >= bank.num_concepts):
        raise ValueError("concept id outside the ConceptBank range")
    u, v = pairs[:, 0], pairs[:, 1]
    if fused is not None:
        similarity = _fused_cosine(fused, u, v)
    else:
        alpha = bank.alpha()[concept_ids]
        similarity = torch.zeros(len(pairs), dtype=activations.dtype, device=activations.device)
        for modality_idx, modality in enumerate(bank.modality_names):
            cos = (features[modality][u] * features[modality][v]).sum(dim=1).clamp(-1.0, 1.0)
            similarity = similarity + (1.0 + cos) * 0.5 * alpha[:, modality_idx]
    return activations[u, concept_ids] * activations[v, concept_ids] * similarity


def pairwise_edge_ranking_loss(
    bank: ConceptBank,
    features: Dict[str, torch.Tensor],
    activations: torch.Tensor,
    internal_pairs: torch.Tensor,
    boundary_pairs: torch.Tensor,
    concept_ids: torch.Tensor,
    margin: float,
    fused: torch.Tensor | None = None,
) -> torch.Tensor:
    """Penalize a real query-local cut edge outranking a matched core edge."""

    if internal_pairs.shape != boundary_pairs.shape:
        raise ValueError("internal and boundary pairs must have identical shape")
    internal = edge_concept_score(bank, features, activations, internal_pairs, concept_ids, fused=fused)
    boundary = edge_concept_score(bank, features, activations, boundary_pairs, concept_ids, fused=fused)
    return F.relu(float(margin) - internal + boundary).mean()
