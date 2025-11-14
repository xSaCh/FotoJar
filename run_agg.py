#!/usr/bin/env python3
"""
Runner for Aggregated Person Search (Approach A).

Builds a query embedding from one or more images (default: images under ./target/),
retrieves top-K nearest embeddings from DuckDB, aggregates per person with a
chosen strategy, and prints the top persons.

Examples:
  python run_agg.py --target-dir target --aggregation max --top-k-embeddings 300 --return-k-persons 5
  python run_agg.py --aggregation softmax --temperature 0.05

Assumptions:
- The DuckDB database 'faces.db' is populated using your temp.py flow.
- A 'hash' pickle exists mapping file_hash -> filename, used to derive person_id.
"""
from __future__ import annotations
import argparse
import pickle as pkl
import os
import math
from typing import List, Dict, Iterable

# DeepFace for embeddings
from deepface import DeepFace  # type: ignore

# Our search module
import agg_search

# Ensure DB is initialized (loads duckdb and vss via db.py)
import db  # noqa: F401


def centroid(embeddings: List[List[float]]) -> List[float]:
    if not embeddings:
        return []
    dim = len(embeddings[0])
    result = [0.0] * dim
    for emb in embeddings:
        for i in range(dim):
            result[i] += emb[i]
    for i in range(dim):
        result[i] /= len(embeddings)
    return result


def geometric_median(
    embeddings: List[List[float]], max_iter: int = 100, tol: float = 1e-6
) -> List[float]:
    if not embeddings:
        return []
    current = centroid(embeddings)
    dim = len(embeddings[0])
    for _ in range(max_iter):
        weighted_sum = [0.0] * dim
        total_weight = 0.0
        for emb in embeddings:
            dist = sum((a - b) ** 2 for a, b in zip(current, emb)) ** 0.5
            if dist == 0:
                return emb
            w = 1.0 / dist
            total_weight += w
            for i in range(dim):
                weighted_sum[i] += w * emb[i]
        new_current = [weighted_sum[i] / total_weight for i in range(dim)]
        diff = sum((a - b) ** 2 for a, b in zip(current, new_current)) ** 0.5
        if diff < tol:
            break
        current = new_current
    return current


def load_hash_pickle(path: str = "hash") -> Dict[str, str]:
    with open(path, "rb") as f:
        return pkl.load(f)


def build_person_mapping(
    hash_to_filename: Dict[str, str], mode: str = "prefix"
) -> Dict[str, str]:
    """
    Build file_hash -> person_id mapping.
    modes:
      - prefix: take filename (stem) part before first underscore
      - stem: use full stem (filename without extension)
    """
    mapping: Dict[str, str] = {}
    for h, fn in hash_to_filename.items():
        base = os.path.basename(fn)
        stem = os.path.splitext(base)[0]
        if mode == "prefix" and "_" in stem:
            person = stem.split("_", 1)[0]
        elif mode == "stem":
            person = stem
        else:
            # Fallback to prefix heuristic
            person = stem.split("_", 1)[0]
        mapping[h] = person
    return mapping


def gather_query_embeddings(
    paths: List[str], model_name: str, backend: str, enforce: bool = True
) -> List[List[float]]:
    # DeepFace.represent can take a list of filepaths; returns nested results
    raw = DeepFace.represent(
        paths,
        model_name=model_name,
        detector_backend=backend,
        enforce_detection=enforce,
    )
    embs: List[List[float]] = []
    for item in raw:
        for detected in item:
            embs.append(detected["embedding"])  # type: ignore[index]
    return embs


def main():
    ap = argparse.ArgumentParser(description="Aggregated person search runner")
    ap.add_argument("--target-dir", default="target", help="Directory of query images")
    ap.add_argument(
        "--model", default="Facenet512", help="DeepFace model name (e.g., Facenet512)"
    )
    ap.add_argument(
        "--backend",
        default="mtcnn",
        help="Face detector backend (e.g., mtcnn, retinaface, opencv)",
    )

    ap.add_argument(
        "--query-agg",
        default="centroid",
        choices=["centroid", "geomedian"],
        help="How to fuse multiple query embeddings",
    )

    ap.add_argument(
        "--top-k-embeddings",
        type=int,
        default=200,
        help="How many embeddings to retrieve before aggregation",
    )
    ap.add_argument(
        "--aggregation",
        default="max",
        choices=["max", "mean", "sum_sqrt_count", "count", "softmax"],
        help="Aggregation strategy across a person's embeddings",
    )

    ap.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Min similarity for an embedding to be considered (pre-aggregation)",
    )
    ap.add_argument(
        "--count-threshold",
        type=float,
        default=0.35,
        help="Threshold used when aggregation='count'",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.05,
        help="Temperature used when aggregation='softmax'",
    )
    ap.add_argument(
        "--return-k-persons", type=int, default=5, help="How many persons to return"
    )

    ap.add_argument(
        "--hash-pickle",
        default="hash",
        help="Pickle file mapping file_hash -> filename",
    )
    ap.add_argument(
        "--person-mode",
        default="prefix",
        choices=["prefix", "stem"],
        help="How to derive person_id from filename",
    )

    args = ap.parse_args()

    # Collect target images
    if not os.path.isdir(args.target_dir):
        raise SystemExit(f"Target dir '{args.target_dir}' does not exist")
    targets = [
        os.path.join(args.target_dir, x)
        for x in os.listdir(args.target_dir)
        if not x.startswith(".")
    ]
    targets = [p for p in targets if os.path.isfile(p)]
    if not targets:
        raise SystemExit("No query images found under target dir")

    # Build query embedding
    embs = gather_query_embeddings(
        targets, model_name=args.model, backend=args.backend, enforce=True
    )
    if not embs:
        raise SystemExit(
            "No faces detected in target images; try a different backend or images"
        )

    if args.query_agg == "centroid":
        q_emb = centroid(embs)
    else:
        q_emb = geometric_median(embs)

    # Build mapping from file_hash -> person_id
    hash_to_filename = load_hash_pickle(args.hash_pickle)
    filehash_to_person = build_person_mapping(hash_to_filename, mode=args.person_mode)

    # Run aggregated search
    results = agg_search.search_persons(
        q_emb,
        filehash_to_person=filehash_to_person,
        top_k_embeddings=args.top_k_embeddings,
        aggregation=args.aggregation,
        threshold=args.threshold,
        count_threshold=args.count_threshold,
        temperature=args.temperature,
        return_k_persons=args.return_k_persons,
    )

    # Pretty print
    print("person_id\tscore\tcount\tmax_sim")
    for r in results:
        print(f"{r['person_id']}\t{r['score']:.4f}\t{r['count']}\t{r['max_sim']:.4f}")


if __name__ == "__main__":
    main()
