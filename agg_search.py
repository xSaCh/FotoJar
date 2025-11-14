"""
Aggregated person search over per-image embeddings.

Approach A: Index all embeddings; aggregate by person at query time.
- Retrieves top-N nearest embeddings from DuckDB (HNSW over FLOAT[512]).
- Aggregates per person using one of several strategies:
  * max            -> max similarity over that person's embeddings
  * mean           -> arithmetic mean of similarities
  * sum_sqrt_count -> sum(sim) / sqrt(count) to reward multiple matches but saturate
  * count          -> count(sim >= count_threshold) to reward multiple confirmations
  * softmax        -> sum(exp(sim / temperature)) emphasizing top matches

Notes:
- Using DuckDB array_cosine_similarity for similarity. Works without manual L2-norm.
- If you prefer inner product, ensure embeddings are L2-normalized at insert and query.

Typical use:
  from agg_search import search_persons
  results = search_persons(q_embedding, filehash_to_person=mapper, top_k_embeddings=200,
                           agg="max", return_k_persons=5, threshold=0.35)
  for r in results: print(r["person_id"], r["score"], r["count"], r["max_sim"])
"""

from __future__ import annotations
from typing import Dict, List, Tuple, Callable, Optional, Iterable, Union
import math
import duckdb

# Reuse the existing DB connection and vss setup from db.py
try:
    import db  # noqa: F401

    _conn = db.conn  # type: ignore[attr-defined]
except Exception:
    # Fallback: connect directly (vss should already be installed in your DuckDB)
    _conn = duckdb.connect("faces.db")
    _conn.execute("LOAD vss;")


def _softmax_sum(scores: Iterable[float], temperature: float) -> float:
    # Sum of exp(s / T) with simple stability trick.
    s = list(scores)
    if not s:
        return 0.0
    m = max(s)
    exps = [math.exp((x - m) / max(1e-6, temperature)) for x in s]
    # Multiply back by exp(m/T) is not needed for relative ranking across persons
    return sum(exps)


def retrieve_top_embeddings(
    q_embedding: List[float],
    top_k_embeddings: int = 200,
    threshold: Optional[float] = None,
) -> List[Tuple[str, float]]:
    """
    Fetch top-K nearest embeddings by cosine similarity.

    Returns a list of (file_hash, similarity). If threshold is provided, items
    below threshold are filtered out after retrieval.
    """
    if top_k_embeddings <= 0:
        return []

    rows: List[Tuple[str, float]] = _conn.execute(
        """
        SELECT file_hash,
               array_cosine_similarity(embedding, CAST(? AS FLOAT[512])) AS similarity
        FROM faces
        ORDER BY similarity DESC
        LIMIT ?
        """,
        (q_embedding, top_k_embeddings),
    ).fetchall()

    results: List[Tuple[str, float]] = [(r[0], float(r[1])) for r in rows]
    if threshold is not None:
        results = [x for x in results if x[1] >= threshold]
    return results


def aggregate_by_person(
    results: List[Tuple[str, float]],
    filehash_to_person: Union[Dict[str, str], Callable[[str], str]],
    method: str = "max",
    *,
    count_threshold: float = 0.35,
    temperature: float = 0.05,
    return_k_persons: int = 5,
) -> List[Dict[str, object]]:
    """
    Aggregate (file_hash, similarity) results per person.

    filehash_to_person: dict or callable mapping file_hash -> person_id
    method: one of {"max", "mean", "sum_sqrt_count", "count", "softmax"}

    Returns sorted list of dicts: {
      person_id: str,
      score: float,
      count: int,
      max_sim: float,
      sims: List[float],
    }
    """

    # Group similarities by person
    def to_person(fh: str) -> str:
        if callable(filehash_to_person):
            return str(filehash_to_person(fh))
        return str(filehash_to_person.get(fh, fh))  # type: ignore[attr-defined]

    buckets: Dict[str, List[float]] = {}
    for fh, sim in results:
        person = to_person(fh)
        buckets.setdefault(person, []).append(sim)

    out: List[Dict[str, object]] = []

    for person, sims in buckets.items():
        sims_sorted = sorted(sims, reverse=True)
        n = len(sims_sorted)
        if method == "max":
            score = sims_sorted[0]
        elif method == "mean":
            score = sum(sims_sorted) / max(1, n)
        elif method == "sum_sqrt_count":
            score = sum(sims_sorted) / math.sqrt(max(1, n))
        elif method == "count":
            score = float(sum(1 for s in sims_sorted if s >= count_threshold))
        elif method == "softmax":
            score = _softmax_sum(sims_sorted, temperature=temperature)
        else:
            raise ValueError(
                f"Unknown aggregation method '{method}'. Choose one of: max, mean, sum_sqrt_count, count, softmax"
            )

        out.append(
            {
                "person_id": person,
                "score": float(score),
                "count": n,
                "max_sim": float(sims_sorted[0]),
                "sims": sims_sorted,
            }
        )

    out.sort(key=lambda x: (x["score"], x["max_sim"]), reverse=True)  # type: ignore[index]
    if return_k_persons is not None and return_k_persons > 0:
        return out[:return_k_persons]
    return out


def search_persons(
    q_embedding: List[float],
    *,
    filehash_to_person: Union[Dict[str, str], Callable[[str], str]],
    top_k_embeddings: int = 200,
    aggregation: str = "max",
    threshold: Optional[float] = None,
    count_threshold: float = 0.35,
    temperature: float = 0.05,
    return_k_persons: int = 5,
) -> List[Dict[str, object]]:
    """
    Full pipeline: retrieve top-K nearest embeddings, then aggregate by person.

    - threshold filters embeddings (pre-aggregation) by minimum similarity.
    - aggregation options: "max", "mean", "sum_sqrt_count", "count", "softmax".

    Returns top persons with aggregated scores.
    """
    top = retrieve_top_embeddings(
        q_embedding, top_k_embeddings=top_k_embeddings, threshold=threshold
    )
    return aggregate_by_person(
        top,
        filehash_to_person=filehash_to_person,
        method=aggregation,
        count_threshold=count_threshold,
        temperature=temperature,
        return_k_persons=return_k_persons,
    )


# Optional helper: trivial mapping from hash->person based on filename convention
# Users can load the provided 'hash' pickle (hash -> filename) and implement their own logic.


def infer_person_from_filename(filename: str) -> str:
    """
    Heuristic example: use leading token before first '_' or the stem without extension.
    Adjust to your dataset's naming convention.
    """
    base = filename.rsplit("/", 1)[-1]  # drop any path
    stem = base.rsplit(".", 1)[0]
    if "_" in stem:
        return stem.split("_", 1)[0]
    return stem
