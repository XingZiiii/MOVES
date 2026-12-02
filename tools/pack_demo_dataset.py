"""Pack a real multimodal dataset into a self-contained, shippable demo directory.

The bundled demo must be the *real* graph (no induced-subgraph distortion),
so this tool copies the source files instead of subsampling them, and only
downcasts the feature matrices to float16.  Node ids, row order, the raw-id
mapping and the reference communities all stay exactly as in the source, so
any number measured on the packed copy is directly comparable to the source.

Usage (on the machine that holds the dataset, with a config that lists its
original absolute paths):

    python tools/pack_demo_dataset.py --config my_datasets.yaml --dataset MIR --out data/mir
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import yaml


def _strip(path: str | None, root: str | None) -> str | None:
    """Drop a host-specific prefix so provenance travels with the repository."""

    if not path or not root:
        return path
    prefix = root.rstrip("/") + "/"
    return path[len(prefix):] if path.startswith(prefix) else path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_features(source: Path, target: Path, rows: int | None = None) -> dict:
    """Copy a feature HDF5, downcasting ``features`` to float16 and keeping ids."""

    with h5py.File(source, "r") as src, h5py.File(target, "w") as dst:
        features = src["features"]
        total = features.shape[0] if rows is None else min(rows, features.shape[0])
        block = max(1, min(2048, total))
        out = dst.create_dataset(
            "features",
            shape=(total, *features.shape[1:]),
            dtype=np.float16,
            chunks=(block, *features.shape[1:]),
        )
        for start in range(0, total, block):
            stop = min(start + block, total)
            out[start:stop] = features[start:stop].astype(np.float16)
        if "asins" in src:
            dst.create_dataset("asins", data=src["asins"][:total])
        written = {"rows": total, "dim": int(np.prod(features.shape[1:])), "ids": "asins" in src}
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--source-root",
        default=None,
        help="strip this prefix from recorded source paths (keeps the record free of host-specific layout)",
    )
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    entry = config["datasets"][args.dataset]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(entry["edge_path"], out / "graph.txt")

    modalities = {}
    for name, path in entry["modalities"].items():
        source = Path(path)
        target = out / f"{name}.h5"
        modalities[name] = _write_features(source, target)
        modalities[name]["source"] = str(source)

    for key, name in (("query_path", "queries.h5"), ("community_path", "communities.h5")):
        shutil.copyfile(entry[key], out / name)

    mapping = entry.get("node_mapping_path")
    if mapping:
        shutil.copyfile(mapping, out / "node_mapping.pt")

    provenance = {
        "dataset": args.dataset,
        "source_paths": {
            "edge_path": _strip(entry["edge_path"], args.source_root),
            "node_mapping_path": _strip(mapping, args.source_root),
            "query_path": _strip(entry["query_path"], args.source_root),
            "community_path": _strip(entry["community_path"], args.source_root),
            "modalities": {
                k: _strip(v["source"], args.source_root) for k, v in modalities.items()
            },
        },
        "num_nodes": entry["num_nodes"],
        "modalities": {k: {"rows": v["rows"], "dim": v["dim"], "has_ids": v["ids"]} for k, v in modalities.items()},
        "packing": "features downcast to float16; ids, row order and node ids unchanged",
        "files": {
            path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in sorted(out.iterdir())
            if path.is_file()
        },
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "bytes": sum(v["bytes"] for v in provenance["files"].values())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
