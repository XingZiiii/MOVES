from __future__ import annotations

from typing import Any, Dict, List

import torch

from moves.concepts import ConceptBank
from moves.index import ConceptIndex


def _quantiles(x: torch.Tensor) -> dict[str, float]:
    """Return compact distribution stats for report diagnostics."""

    flat = x.flatten().float()
    if flat.numel() == 0:
        return {"mean": 0.0, "std": 0.0, "p05": 0.0, "p50": 0.0, "p95": 0.0}
    if flat.numel() > 5_000_000:
        # torch.quantile can fail or become very expensive on huge activation
        # matrices. A deterministic stride sample is enough for diagnostics.
        step = max(1, flat.numel() // 5_000_000)
        flat = flat[::step]
    return {
        "mean": float(flat.mean().item()),
        "std": float(flat.std(unbiased=False).item()),
        "p05": float(torch.quantile(flat, 0.05).item()),
        "p50": float(torch.quantile(flat, 0.50).item()),
        "p95": float(torch.quantile(flat, 0.95).item()),
    }


def concept_diagnostics(index: ConceptIndex, bank: ConceptBank) -> dict[str, Any]:
    """Summarize concept usage, activation spread, and collapse warnings."""

    top1 = torch.argmax(index.activations, dim=1)
    usage = torch.bincount(top1, minlength=bank.num_concepts).float()
    coverage = usage / max(1, index.activations.shape[0])
    probs = torch.softmax(index.raw_scores, dim=1)
    entropy = -(probs * torch.log(probs.clamp_min(1.0e-12))).sum(dim=1)
    alpha = bank.alpha().detach().cpu()
    alpha_entropy = -(alpha * torch.log(alpha.clamp_min(1.0e-12))).sum(dim=1)
    signature_lengths = torch.tensor([len(sig) for sig in index.node_signature], dtype=torch.float32)
    warnings: list[str] = []
    if float(coverage.max().item()) > 0.5:
        warnings.append("max top-1 concept coverage > 0.5; possible concept collapse")
    if int(index.valid_concepts.sum().item()) < max(2, bank.num_concepts // 4):
        warnings.append("valid concept count is much smaller than K")
    if float(alpha_entropy.std(unbiased=False).item()) < 1.0e-3:
        warnings.append("modality weight entropy has near-zero variance")
    return {
        "concept_usage_histogram": [int(v) for v in usage.tolist()],
        "top1_concept_coverage": [float(v) for v in coverage.tolist()],
        "max_top1_concept_coverage": float(coverage.max().item()),
        "valid_concept_count": int(index.valid_concepts.sum().item()),
        "signature_avg_length": float(signature_lengths.mean().item()) if signature_lengths.numel() else 0.0,
        "activation_entropy": _quantiles(entropy),
        "raw_score_stats": _quantiles(index.raw_scores),
        "activation_stats": _quantiles(index.activations),
        "modality_weight_entropy": _quantiles(alpha_entropy),
        "modality_weights": {
            str(k): {m: float(alpha[k, i].item()) for i, m in enumerate(bank.modality_names)}
            for k in range(bank.num_concepts)
        },
        "warnings": warnings,
    }
