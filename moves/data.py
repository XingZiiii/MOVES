from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import h5py
import numpy as np
import torch

from moves.config import DatasetConfig
from moves.graph import GraphCSR
from moves.utils import l2_normalize


@dataclass
class FeatureStore:
    """Node-aligned multimodal features.

    features maps each modality to a tensor shaped ``(num_nodes, dim)``.
    masks records whether a node has a real feature row for that modality,
    which matters when HDF5 rows are aligned by raw id rather than node id.
    """

    features: Dict[str, torch.Tensor]  # {modality: (num_nodes, dim)}
    masks: Dict[str, torch.Tensor]  # {modality: (num_nodes,)}

    @property
    def modalities(self) -> list[str]:
        return list(self.features.keys())

    @property
    def num_nodes(self) -> int:
        first = next(iter(self.features.values()))
        return int(first.shape[0])


def fused_feature_tensor(feature_store: FeatureStore) -> torch.Tensor:
    """Fuse observed modality rows while preserving the all-modal path exactly."""

    parts = []
    for name in feature_store.modalities:
        values = feature_store.features[name]
        mask = feature_store.masks[name].to(device=values.device, dtype=values.dtype).unsqueeze(1)
        parts.append(values * mask)
    return l2_normalize(torch.cat(parts, dim=1))


@dataclass(frozen=True)
class QueryRecord:
    """One community-search query and its optional pseudo-label community.

    ``target_communities`` holds every reference community of the query, which
    is how the paper protocol scores a set of predictions (Hungarian matching
    against ``T`` reference communities). ``target_community`` keeps the first
    one for the single-reference view and for backward compatibility.
    """

    qid: str
    query_nodes: tuple[int, ...]
    target_community: Optional[tuple[int, ...]]
    target_communities: tuple[frozenset[int], ...] = ()


@dataclass
class DatasetBundle:
    """All runtime data needed by training, indexing, search, and evaluation."""

    graph: GraphCSR
    features: FeatureStore
    queries: list[QueryRecord]
    node_id_to_raw_id: Dict[int, str]
    raw_id_to_node_id: Dict[str, int]


def _decode_raw_id(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def load_node_mapping(path: Optional[str]) -> tuple[Dict[str, int], Dict[int, str]]:
    """Load the raw-id <-> graph-node mapping used to align the modality features."""

    if not path:
        return {}, {}
    try:
        mapping = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        mapping = torch.load(path, map_location="cpu")
    raw_to_node: Dict[str, int] = {}
    node_to_raw: Dict[int, str] = {}
    for raw_id, node_id_raw in mapping.items():
        node_id = int(node_id_raw)
        raw_str = str(raw_id)
        raw_to_node[raw_str] = node_id
        node_to_raw[node_id] = raw_str
    return raw_to_node, node_to_raw


def _mean_pool_features(array: np.ndarray) -> np.ndarray:
    if array.ndim == 3:
        return array.mean(axis=1)
    if array.ndim == 2:
        return array
    raise ValueError(f"Expected HDF5 features to have 2 or 3 dims, got {array.shape}.")


def load_h5_modality(
    path: str | Path,
    num_nodes: int,
    raw_id_to_node_id: Dict[str, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load and node-align one HDF5 feature modality.

    Args:
        path: HDF5 file containing ``features`` and optionally ``asins``.
        num_nodes: Expected graph node count.
        raw_id_to_node_id: Mapping used when HDF5 rows are keyed by raw ids.

    Returns:
        A normalized feature tensor and a boolean mask indicating which graph
        nodes received a real feature row.
    """

    with h5py.File(path, "r") as f:
        if "features" not in f:
            raise KeyError(f"{path} does not contain a 'features' dataset.")
        raw_features = _mean_pool_features(f["features"][:]).astype(np.float32)
        if "asins" in f and raw_id_to_node_id:
            asins = [_decode_raw_id(v) for v in f["asins"][:]]
            dim = int(raw_features.shape[1])
            aligned = np.zeros((num_nodes, dim), dtype=np.float32)
            mask_np = np.zeros(num_nodes, dtype=bool)
            for row_idx, raw_id in enumerate(asins):
                node_id = raw_id_to_node_id.get(raw_id)
                if node_id is None or node_id >= num_nodes:
                    continue
                aligned[node_id] = raw_features[row_idx]
                mask_np[node_id] = True
        else:
            if raw_features.shape[0] < num_nodes:
                raise ValueError(f"{path} has {raw_features.shape[0]} rows but num_nodes={num_nodes}.")
            aligned = raw_features[:num_nodes]
            mask_np = np.ones(num_nodes, dtype=bool)

    tensor = l2_normalize(torch.from_numpy(aligned).float())
    mask = torch.from_numpy(mask_np)
    return tensor, mask


def load_feature_store(config: DatasetConfig) -> FeatureStore:
    """Load every modality declared for a dataset into a shared node space."""

    raw_to_node, _ = load_node_mapping(config.node_mapping_path)
    features: Dict[str, torch.Tensor] = {}
    masks: Dict[str, torch.Tensor] = {}
    for modality, path in config.modalities.items():
        x, mask = load_h5_modality(path, config.num_nodes, raw_to_node)
        features[modality] = x
        masks[modality] = mask
    if not features:
        raise ValueError("At least one modality is required.")
    return FeatureStore(features=features, masks=masks)


def _community_key(query_nodes: Sequence[int]) -> str:
    return str(tuple(sorted(int(n) for n in query_nodes)))


def load_communities(path: Optional[str]) -> Dict[str, tuple[tuple[int, ...], ...]]:
    """Load reference communities keyed by sorted query nodes.

    One key holds one or several communities: a plain dataset is a single
    reference community, while a nested group ``community_data/<key>`` keeps
    ``community_<i>`` datasets for the multi-community protocol.
    """

    if not path or not Path(path).exists():
        return {}
    communities: Dict[str, tuple[tuple[int, ...], ...]] = {}
    with h5py.File(path, "r") as f:
        if "community_data" not in f:
            return communities
        group = f["community_data"]
        for key in group.keys():
            try:
                parsed = ast.literal_eval(key)
                normalized = _community_key(parsed if isinstance(parsed, tuple) else (parsed,))
            except (SyntaxError, ValueError):
                normalized = key
            entry = group[key]
            if isinstance(entry, h5py.Group):
                names = sorted(entry.keys(), key=lambda name: int(name.split("_")[-1]))
                communities[normalized] = tuple(tuple(int(n) for n in entry[name][:]) for name in names)
            else:
                communities[normalized] = (tuple(int(n) for n in entry[:]),)
    return communities


def load_queries(path: Optional[str], community_path: Optional[str], max_queries: Optional[int] = None) -> list[QueryRecord]:
    """Load query nodes and attach their pseudo-label community when present."""

    if not path or not Path(path).exists():
        return []
    communities = load_communities(community_path)
    records: list[QueryRecord] = []
    with h5py.File(path, "r") as f:
        query_names = sorted((name for name in f.keys() if name.startswith("query_")), key=lambda x: int(x.split("_")[-1]))
        for name in query_names:
            group = f[name]
            query_nodes = tuple(int(n) for n in group["query_nodes"][:])
            refs = communities.get(_community_key(query_nodes)) or ()
            records.append(
                QueryRecord(
                    qid=name,
                    query_nodes=query_nodes,
                    target_community=tuple(refs[0]) if refs else None,
                    target_communities=tuple(frozenset(ref) for ref in refs),
                )
            )
            if max_queries is not None and len(records) >= max_queries:
                break
    return records


def load_dataset(config: DatasetConfig, max_queries: Optional[int] = None) -> DatasetBundle:
    """Load graph, features, queries, and id mappings for one configured dataset."""

    raw_to_node, node_to_raw = load_node_mapping(config.node_mapping_path)
    graph = GraphCSR.from_edge_file(config.edge_path, config.num_nodes)
    features = load_feature_store(config)
    queries = load_queries(config.query_path, config.community_path, max_queries=max_queries)
    return DatasetBundle(
        graph=graph,
        features=features,
        queries=queries,
        node_id_to_raw_id=node_to_raw,
        raw_id_to_node_id=raw_to_node,
    )
