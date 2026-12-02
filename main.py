from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from moves.config import ExperimentConfig, load_config
from moves.data import load_dataset
from moves.diagnostics import concept_diagnostics
from moves.eval import evaluate_queries
from moves.index import build_concept_index
from moves.search import StrictCommunitySearcher
from moves.train import build_structural_sampler, train_concepts


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """Write UTF-8 JSON reports with parent directories created."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def run_pipeline(args: argparse.Namespace) -> None:
    """Run train -> index -> search -> evaluation for one dataset."""

    config = load_config(args.config)
    if args.dataset not in config.datasets:
        raise KeyError(f"Unknown dataset {args.dataset!r}; available: {sorted(config.datasets)}")
    dataset_config = config.datasets[args.dataset]
    bundle = load_dataset(dataset_config, max_queries=max(config.run.max_queries, args.max_queries))
    if config.train.use_query_local_structural_support:
        # Boundary-edge ranking needs graph-only structural cores, which in turn
        # need concept activations, so the bank is warmed up first and then
        # trained on the paper's matched internal/cut comparisons.
        warmup_epochs = max(1, config.train.epochs // 2)
        ranking_epochs = max(1, config.train.epochs - warmup_epochs)
        bank, warmup_summary = train_concepts(
            bundle,
            config.model,
            replace(config.train, epochs=warmup_epochs, use_query_local_structural_support=False),
        )
        structural_sampler = None
        try:
            structural_sampler = build_structural_sampler(
                bundle, bank, config.train, concepts_per_query=config.search.top_r
            )
        except ValueError as error:
            print(f"[warn] boundary-edge ranking skipped: {error}", flush=True)
            structural_sampler = None
        if structural_sampler is None:
            bank, train_summary = train_concepts(
                bundle,
                config.model,
                replace(config.train, use_query_local_structural_support=False),
                initial_bank=bank,
            )
            train_summary.warnings = list(train_summary.warnings) + [
                "boundary_edge_ranking_skipped_no_query_local_structural_support"
            ]
        else:
            bank, train_summary = train_concepts(
                bundle,
                config.model,
                replace(config.train, epochs=ranking_epochs),
                structural_sampler=structural_sampler,
                initial_bank=bank,
            )
            train_summary.edge_warmup = f"structural_warmup_{warmup_epochs}_epochs"
        train_summary.warnings = list(train_summary.warnings) + list(warmup_summary.warnings)
    else:
        bank, train_summary = train_concepts(bundle, config.model, config.train)
    concept_index = build_concept_index(bank, bundle.features, config.index)
    diagnostics = concept_diagnostics(concept_index, bank)
    searcher = StrictCommunitySearcher(
        graph=bundle.graph,
        feature_store=bundle.features,
        index=concept_index,
        alpha=bank.alpha().detach(),
        modality_names=bank.modality_names,
        config=config.search,
    )
    report = evaluate_queries(bundle, searcher, max_queries=args.max_queries)
    output_dir = Path(config.run.output_dir)
    checkpoint_dir = Path(config.run.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / f"{args.dataset}_concept_bank.pt"
    torch.save(
        {
            "state_dict": bank.state_dict(),
            "modalities": bank.modality_names,
            "model_config": asdict(config.model),
            "train_config": asdict(config.train),
            "dataset": args.dataset,
        },
        checkpoint_path,
    )
    report_path = output_dir / f"{args.dataset}_report.json"
    _write_json(
        report_path,
        {
            "dataset": args.dataset,
            "train_summary": asdict(train_summary),
            "model_config": asdict(config.model),
            "train_config": asdict(config.train),
            "search_config": asdict(config.search),
            "concept_diagnostics": diagnostics,
            "report": report,
            "checkpoint_path": str(checkpoint_path),
        },
    )
    print(json.dumps({"report_path": str(report_path), "checkpoint_path": str(checkpoint_path), "summary": report}, ensure_ascii=False, indent=2))


def inspect_data(args: argparse.Namespace) -> None:
    """Print a lightweight dataset sanity summary without training."""

    config = load_config(args.config)
    dataset_config = config.datasets[args.dataset]
    bundle = load_dataset(dataset_config, max_queries=args.max_queries)
    payload = {
        "dataset": args.dataset,
        "num_nodes": bundle.graph.num_nodes,
        "num_directed_edges": int(len(bundle.graph.indices)),
        "modalities": {name: list(tensor.shape) for name, tensor in bundle.features.features.items()},
        "queries": [
            {
                "qid": query.qid,
                "query_nodes": list(query.query_nodes),
                "target_size": None if query.target_community is None else len(query.target_community),
            }
            for query in bundle.queries[: args.max_queries]
        ],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for data inspection and first-pass runs."""

    parser = argparse.ArgumentParser(description="MOVES first-pass runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect-data")
    inspect_parser.add_argument("--config", default="config.yaml")
    inspect_parser.add_argument("--dataset", required=True)
    inspect_parser.add_argument("--max-queries", type=int, default=5)
    inspect_parser.set_defaults(func=inspect_data)

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--config", default="config.yaml")
    run_parser.add_argument("--dataset", required=True)
    run_parser.add_argument("--max-queries", type=int, default=10)
    run_parser.set_defaults(func=run_pipeline)
    return parser


def main() -> None:
    """CLI entry point."""

    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
