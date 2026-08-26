from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a cached Perch embedding file")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache = np.load(args.cache, allow_pickle=False)
    required = {"filenames", "embeddings"}
    missing = required - set(cache.files)
    if missing:
        raise ValueError(f"Cache is missing keys: {sorted(missing)}")

    filenames = np.asarray(cache["filenames"]).astype(str)
    embeddings = np.asarray(cache["embeddings"])
    metadata = pd.read_csv(args.data_root / "train.csv", dtype=str)
    metadata_filenames = set(metadata["filename"].astype(str))
    cache_filenames = set(filenames.tolist())

    print(f"cache path: {args.cache}")
    print(f"cache keys: {cache.files}")
    print(f"filenames: {len(filenames)}")
    print(f"embeddings: shape={embeddings.shape}, dtype={embeddings.dtype}")
    print(f"finite embeddings: {bool(np.isfinite(embeddings).all())}")
    print(f"unique cache filenames: {len(cache_filenames)}")
    print(f"train.csv rows: {len(metadata)}")
    print(f"missing from cache: {len(metadata_filenames - cache_filenames)}")
    print(f"extra in cache: {len(cache_filenames - metadata_filenames)}")

    if len(filenames) != len(embeddings):
        raise ValueError("Number of filenames and embeddings does not match")
    if embeddings.ndim != 2 or embeddings.shape[1] != 1536:
        raise ValueError(f"Expected [N, 1536] embeddings, got {embeddings.shape}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding cache contains NaN or Inf")
    if metadata_filenames != cache_filenames:
        raise ValueError("Embedding cache filenames do not exactly match train.csv")
    print("cache validation: OK")


if __name__ == "__main__":
    main()
