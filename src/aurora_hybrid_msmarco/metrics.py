from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

import numpy as np


Qrels = Dict[str, Dict[str, int]]
Run = Dict[str, List[Tuple[str, float]]]


def _dcg(relevances: Sequence[int], k: int) -> float:
    out = 0.0
    for i, rel in enumerate(relevances[:k], start=1):
        out += (2**rel - 1) / math.log2(i + 1)
    return out


def mrr_at_k(run: Run, qrels: Qrels, k: int = 10) -> Tuple[float, Dict[str, float]]:
    per_query: Dict[str, float] = {}
    for qid, ranking in run.items():
        rel = qrels.get(qid, {})
        rr = 0.0
        for rank, (pid, _) in enumerate(ranking[:k], start=1):
            if rel.get(pid, 0) > 0:
                rr = 1.0 / rank
                break
        per_query[qid] = rr
    return float(np.mean(list(per_query.values()) or [0.0])), per_query


def recall_at_k(run: Run, qrels: Qrels, k: int) -> Tuple[float, Dict[str, float]]:
    per_query: Dict[str, float] = {}
    for qid, ranking in run.items():
        rel_docs = {pid for pid, value in qrels.get(qid, {}).items() if value > 0}
        if not rel_docs:
            per_query[qid] = 0.0
            continue
        found = sum(1 for pid, _ in ranking[:k] if pid in rel_docs)
        per_query[qid] = found / len(rel_docs)
    return float(np.mean(list(per_query.values()) or [0.0])), per_query


def ndcg_at_k(run: Run, qrels: Qrels, k: int = 10) -> Tuple[float, Dict[str, float]]:
    per_query: Dict[str, float] = {}
    for qid, ranking in run.items():
        rel = qrels.get(qid, {})
        gains = [rel.get(pid, 0) for pid, _ in ranking[:k]]
        dcg = _dcg(gains, k)

        ideal = sorted(rel.values(), reverse=True)
        idcg = _dcg(ideal, k)
        per_query[qid] = (dcg / idcg) if idcg > 0 else 0.0
    return float(np.mean(list(per_query.values()) or [0.0])), per_query


def map_at_k(run: Run, qrels: Qrels, k: int = 100) -> Tuple[float, Dict[str, float]]:
    per_query: Dict[str, float] = {}
    for qid, ranking in run.items():
        rel_docs = {pid for pid, value in qrels.get(qid, {}).items() if value > 0}
        if not rel_docs:
            per_query[qid] = 0.0
            continue

        hit = 0
        ap = 0.0
        for rank, (pid, _) in enumerate(ranking[:k], start=1):
            if pid in rel_docs:
                hit += 1
                ap += hit / rank
        per_query[qid] = ap / len(rel_docs)
    return float(np.mean(list(per_query.values()) or [0.0])), per_query


def paired_bootstrap_ci(
    a: Dict[str, float],
    b: Dict[str, float],
    samples: int,
    seed: int,
) -> Dict[str, float]:
    keys = sorted(set(a.keys()) & set(b.keys()))
    if not keys:
        return {"delta_mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}

    rng = random.Random(seed)
    deltas: List[float] = []
    for _ in range(samples):
        sampled = [rng.choice(keys) for _ in range(len(keys))]
        delta = np.mean([a[k] - b[k] for k in sampled])
        deltas.append(float(delta))

    deltas_np = np.array(deltas)
    return {
        "delta_mean": float(deltas_np.mean()),
        "ci95_low": float(np.percentile(deltas_np, 2.5)),
        "ci95_high": float(np.percentile(deltas_np, 97.5)),
    }
