# MOVES: Multimodal OVErlapping Community Search

## Introduction

This repository holds the source code of our paper, *Overlapping Community Search over Multimodal Graphs*, by Zixing Ding, Yuhan Zhou, Chengyang Luo and Qing Liu (Zhejiang University).

A query is a node of an attributed multimodal graph. Instead of one cluster, MOVES returns several distinct communities around it: each contains the query, is internally connected and dense, and is semantically coherent across the modalities its members carry.

The method learns semantic concepts from modality features without community labels, adds a boundary-edge ranking loss trained on query-local structural support, weights the graph once per concept, generates candidates at several extents (multi-scale, diffusion, relaxed boundary, greedy) under one shared work budget, and selects a community set by quality and overlap.

## Environment Preparation

Python 3.10 with torch, numpy, h5py and PyYAML. CPU-only is sufficient: the whole pipeline trains and searches on CPU.

```bash
pip install -r requirements.txt
```

## Dataset Description

`./data/mir` holds a demo dataset (MIRFlickr), packed by `tools/pack_demo_dataset.py`, so that a fresh clone runs without any download: 14,460 nodes, 41,477 undirected edges, 512-d text and image features, and 50 queries with 1-5 reference communities each.

- `graph.txt` — one edge per line, `u v [weight]`, node ids in `[0, num_nodes)`.
- `text.h5`, `image.h5` — group `features`, one row per node; optional `asins` record the raw ids.
- `queries.h5` — one group per query, `query_<i>`, holding `query_nodes`.
- `communities.h5` — group `community_data`, keyed by the query node tuple, holding `community_<j>` datasets for the `T` reference communities of that query. A prediction set is scored by Hungarian matching against all of them. The references are for evaluation only and are never read during training or search.
- `node_mapping.pt` — raw id to row mapping, needed when the modality files cover only part of the nodes.
- `provenance.json` — row counts and sha256 hashes of every file.

`config.yaml` wires this dataset and holds the model, training, index and search parameters.

## Running

```bash
python main.py inspect-data --config config.yaml --dataset mir
python main.py run          --config config.yaml --dataset mir --max-queries 10
```

`run` trains the concept bank, builds the index, evaluates the queries and writes:

```text
checkpoints/mir/mir_concept_bank.pt   # learned concept bank
logs/mir/mir_report.json              # metrics, per-query detail, config snapshot
```

The run is deterministic under its seed; only wall time varies.

`config.yaml` follows the paper: 100 epochs, batch size 1024, and two training halves — a label-free warmup that learns the concept bank, then a boundary-edge ranking half driven by query-local internal/cut pairs. If a graph yields no such pairs, the run prints `[warn] boundary-edge ranking skipped: ...` and keeps the warmup result instead of failing.

Search is entered through `search_efficient`, which plans every candidate generator against a shared work budget and expands conditionally. Reference communities never reach the search; results are scored afterwards, and the report keeps two views:

- `report.community_set` — the paper protocol: up to `max_communities` (3) selected communities, scored by Hungarian matching against all reference communities, with `avg_hungarian_f1`, size, conductance and internal-edge ratio;
- `report.best_by_score` — the top-ranked community per query, scored against the first reference community only.

## Citation

```bibtex
@article{ding2026moves,
  title  = {Overlapping Community Search over Multimodal Graphs},
  author = {Ding, Zixing and Zhou, Yuhan and Luo, Chengyang and Liu, Qing},
  year   = {2026}
}
```
