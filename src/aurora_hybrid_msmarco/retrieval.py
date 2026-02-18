from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .models import DenseEncoder
from .utils import whitespace_tokenize


def z_normalize(values: Sequence[float]) -> List[float]:
    """Z-score normalize a list of values."""
    if not values:
        return []
    arr = np.array(values, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std())
    if std < 1e-9:
        return [0.0 for _ in values]
    return [float((v - mean) / std) for v in values]


def query_features(query_text: str, bm25_scores: Sequence[float], dense_scores: Sequence[float]) -> List[float]:
    """Extract 7-dimensional feature vector for fusion alpha prediction."""
    q_len = float(len(whitespace_tokenize(query_text)))

    def _safe_stats(scores: Sequence[float]) -> Tuple[float, float, float]:
        if not scores:
            return 0.0, 0.0, 0.0
        arr = np.array(scores, dtype=np.float64)
        return float(arr.max()), float(arr.mean()), float(arr.std())

    bm25_max, bm25_mean, bm25_std = _safe_stats(bm25_scores)
    dense_max, dense_mean, dense_std = _safe_stats(dense_scores)

    return [
        q_len,
        bm25_max,
        bm25_mean,
        bm25_std,
        dense_max,
        dense_mean,
        dense_std,
    ]


def dense_score_candidates(
    encoder: DenseEncoder,
    query_text: str,
    candidate_pids: Sequence[str],
    passage_text: Dict[str, str],
) -> Dict[str, float]:
    """Score candidate passages with the dense encoder."""
    if not candidate_pids:
        return {}

    texts = [passage_text.get(pid, "") for pid in candidate_pids]
    scores = encoder.score_query_vs_passages(query_text, texts)
    return {pid: float(score) for pid, score in zip(candidate_pids, scores)}


def build_qrels_map(qrels_rows: List[Dict[str, object]]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for row in qrels_rows:
        qid = str(row["qid"])
        pid = str(row["pid"])
        rel = int(row["relevance"])
        out.setdefault(qid, {})[pid] = rel
    return out


def combine_hybrid_scores(
    query_text: str,
    bm25_ranked: Sequence[Tuple[str, float]],
    dense_scores: Dict[str, float],
    alpha: float,
) -> List[Tuple[str, float]]:
    """Fuse BM25 and dense scores: score = alpha * z(BM25) + (1-alpha) * z(Dense)."""
    pids = [pid for pid, _ in bm25_ranked]
    bm25_values = [score for _, score in bm25_ranked]
    dense_values = [dense_scores.get(pid, 0.0) for pid in pids]

    bm25_z = z_normalize(bm25_values)
    dense_z = z_normalize(dense_values)

    combined = []
    for i, pid in enumerate(pids):
        score = alpha * bm25_z[i] + (1.0 - alpha) * dense_z[i]
        combined.append((pid, float(score)))

    combined.sort(key=lambda item: item[1], reverse=True)
    return combined
