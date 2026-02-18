from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .bm25 import BM25Index
from .metrics import map_at_k, mrr_at_k, ndcg_at_k, paired_bootstrap_ci, recall_at_k
from .models import DenseEncoder, FusionMLP
from .reporting import write_report_from_results
from .retrieval import build_qrels_map, combine_hybrid_scores, dense_score_candidates, query_features
from .utils import ensure_dir, read_json, read_jsonl, utc_now_iso, write_json


BM25_BASELINE = "BM25-only retrieval"
FIXED_ALPHA_BASELINE = "Fixed-alpha hybrid (alpha=0.5)"
TUNED_ALPHA_SYSTEM = "Tuned fixed-alpha hybrid"
ADAPTIVE_SYSTEM = "AURORA adaptive hybrid"


def _load_fusion_artifacts(fusion_path: Path, device: torch.device):
    with open(fusion_path, "rb") as f:
        payload = pickle.load(f)
    tuned_alpha = float(payload.get("tuned_alpha", 0.5))
    state_dict = payload.get("state_dict")
    if not state_dict:
        return tuned_alpha, None

    fusion = FusionMLP(input_dim=int(payload["input_dim"]), hidden_dim=int(payload["hidden_dim"])).to(device)
    fusion.load_state_dict(state_dict)
    fusion.eval()
    return tuned_alpha, fusion


def _predict_alpha(
    tuned_alpha: float,
    fusion_model: Optional[FusionMLP],
    features: List[float],
    device: torch.device,
) -> float:
    if fusion_model is None:
        return tuned_alpha
    with torch.no_grad():
        x = torch.tensor([features], dtype=torch.float32, device=device)
        alpha = float(fusion_model(x).detach().cpu().item())
    return max(0.0, min(1.0, alpha))


def _group_qrels_by_dataset(qrels_rows: List[Dict[str, object]]) -> Dict[str, Dict[str, Dict[str, int]]]:
    grouped: Dict[str, Dict[str, Dict[str, int]]] = {}
    for row in qrels_rows:
        dataset = str(row["dataset"])
        qid = str(row["qid"])
        pid = str(row["pid"])
        rel = int(row["relevance"])
        grouped.setdefault(dataset, {}).setdefault(qid, {})[pid] = rel
    return grouped


def _metrics_for_run(run: Dict[str, List[Tuple[str, float]]], qrels_map: Dict[str, Dict[str, int]]) -> Dict[str, object]:
    mrr10, mrr10_per = mrr_at_k(run, qrels_map, k=10)
    recall100, _ = recall_at_k(run, qrels_map, k=100)
    recall1000, _ = recall_at_k(run, qrels_map, k=1000)
    ndcg10, ndcg10_per = ndcg_at_k(run, qrels_map, k=10)
    map100, _ = map_at_k(run, qrels_map, k=100)

    return {
        "MRR@10": mrr10,
        "Recall@100": recall100,
        "Recall@1000": recall1000,
        "NDCG@10": ndcg10,
        "MAP@100": map100,
        "_per_query_mrr10": mrr10_per,
        "_per_query_ndcg10": ndcg10_per,
    }


def _index_size_gb(paths: List[Path]) -> float:
    total = 0
    for path in paths:
        if path.exists() and path.is_file():
            total += path.stat().st_size
    return total / (1024**3)


def _evaluate_system(
    *,
    name: str,
    eval_queries: List[Dict[str, str]],
    bm25_index: BM25Index,
    passage_text: Dict[str, str],
    final_topk: int,
    bm25_topk: int,
    rerank_topk: int,
    encoder: Optional[DenseEncoder] = None,
    fusion_path: Optional[Path] = None,
    fixed_alpha: Optional[float] = None,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Dict[str, List[Tuple[str, float]]], Dict[str, object]]:
    run: Dict[str, List[Tuple[str, float]]] = {}
    latencies_ms: List[float] = []
    tuned_alpha = 0.5
    fusion_model: Optional[FusionMLP] = None
    if encoder is not None and fixed_alpha is None and fusion_path is not None:
        tuned_alpha, fusion_model = _load_fusion_artifacts(fusion_path, device)

    for row in eval_queries:
        qid = row["qid"]
        query = row["query"]

        started = time.perf_counter()
        bm25_ranked = bm25_index.search(query, topk=bm25_topk)

        if encoder is None:
            ranking = bm25_ranked[:final_topk]
        else:
            candidates = bm25_ranked[:rerank_topk]
            candidate_pids = [pid for pid, _ in candidates]
            dense_scores = dense_score_candidates(encoder, query, candidate_pids, passage_text)

            if fixed_alpha is not None:
                alpha = fixed_alpha
            else:
                bm25_values = [score for _, score in candidates]
                dense_values = [dense_scores.get(pid, 0.0) for pid in candidate_pids]
                feat = query_features(query, bm25_values, dense_values)
                alpha = _predict_alpha(tuned_alpha, fusion_model, feat, device)

            ranking = combine_hybrid_scores(query, bm25_ranked, dense_scores, alpha)[:final_topk]

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        latencies_ms.append(elapsed_ms)
        run[qid] = ranking

    total_sec = max(sum(latencies_ms) / 1000.0, 1e-9)
    system_metrics = {
        "p50_latency_ms": float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0,
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "qps": float(len(latencies_ms) / total_sec),
    }

    return run, system_metrics


def run_evaluation(
    training_cfg: Dict[str, object],
    evaluation_cfg: Dict[str, object],
    paths_cfg: Dict[str, str],
) -> None:
    data_dir = Path(paths_cfg["data_dir"]) / "processed"
    artifacts_dir = ensure_dir(Path(paths_cfg["artifacts_dir"]))
    ckpt_dir = artifacts_dir / "checkpoints"

    passages = read_jsonl(data_dir / "passages.jsonl")
    eval_queries = read_jsonl(data_dir / "eval_queries.jsonl")
    qrels_rows = read_jsonl(data_dir / "qrels.jsonl")
    training_summary = read_json(artifacts_dir / "training_summary.json")

    bm25_index = BM25Index.load(data_dir / "bm25_index.pkl")
    passage_text = {row["pid"]: row["text"] for row in passages}
    qrels_map_all = build_qrels_map(qrels_rows)
    qrels_by_dataset = _group_qrels_by_dataset(qrels_rows)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = str(training_cfg.get("dense_model", "sentence-transformers/all-MiniLM-L6-v2"))

    print(f"Loading dense encoder: {model_name}")
    encoder = DenseEncoder(model_name=model_name, device=str(device))

    tuned_alpha = float(training_summary.get("tuned_alpha", 0.5))
    fusion_path = ckpt_dir / "fusion_main.pt"

    bm25_topk = int(evaluation_cfg["bm25_topk"])
    rerank_topk = int(evaluation_cfg["rerank_topk"])
    final_topk = int(evaluation_cfg["final_topk"])

    runs: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}
    system_payload: Dict[str, Dict[str, object]] = {}

    systems = [
        {
            "name": BM25_BASELINE,
            "encoder": None,
            "fusion": None,
            "alpha": None,
            "size_paths": [data_dir / "bm25_index.pkl"],
        },
        {
            "name": FIXED_ALPHA_BASELINE,
            "encoder": encoder,
            "fusion": None,
            "alpha": 0.5,
            "size_paths": [data_dir / "bm25_index.pkl"],
        },
        {
            "name": TUNED_ALPHA_SYSTEM,
            "encoder": encoder,
            "fusion": None,
            "alpha": tuned_alpha,
            "size_paths": [data_dir / "bm25_index.pkl"],
        },
        {
            "name": ADAPTIVE_SYSTEM,
            "encoder": encoder,
            "fusion": fusion_path if fusion_path.exists() else None,
            "alpha": None,
            "size_paths": [data_dir / "bm25_index.pkl", fusion_path],
        },
    ]

    for system in systems:
        print(f"Evaluating: {system['name']}...")
        run, system_metrics = _evaluate_system(
            name=system["name"],
            eval_queries=eval_queries,
            bm25_index=bm25_index,
            passage_text=passage_text,
            final_topk=final_topk,
            bm25_topk=bm25_topk,
            rerank_topk=rerank_topk,
            encoder=system["encoder"],
            fusion_path=system["fusion"],
            fixed_alpha=system["alpha"],
            device=device,
        )
        runs[system["name"]] = run

        dataset_metrics: Dict[str, Dict[str, float]] = {}
        for dataset_name, dataset_qrels in qrels_by_dataset.items():
            qids = {q["qid"] for q in eval_queries if q["dataset"] == dataset_name}
            run_subset = {qid: ranking for qid, ranking in run.items() if qid in qids}
            qrels_subset = {qid: rels for qid, rels in dataset_qrels.items() if qid in qids}

            metric_payload = _metrics_for_run(run_subset, qrels_subset)
            dataset_metrics[dataset_name] = {
                "MRR@10": metric_payload["MRR@10"],
                "Recall@100": metric_payload["Recall@100"],
                "Recall@1000": metric_payload["Recall@1000"],
                "NDCG@10": metric_payload["NDCG@10"],
                "MAP@100": metric_payload["MAP@100"],
            }

        overall = _metrics_for_run(run, qrels_map_all)
        print(f"  MRR@10={overall['MRR@10']:.4f}, NDCG@10={overall['NDCG@10']:.4f}")

        system_payload[system["name"]] = {
            "overall": {
                "MRR@10": overall["MRR@10"],
                "Recall@100": overall["Recall@100"],
                "Recall@1000": overall["Recall@1000"],
                "NDCG@10": overall["NDCG@10"],
                "MAP@100": overall["MAP@100"],
            },
            "datasets": dataset_metrics,
            "systems": {
                **system_metrics,
                "index_size_gb": _index_size_gb(system["size_paths"]),
            },
            "_per_query": {
                "MRR@10": overall["_per_query_mrr10"],
                "NDCG@10": overall["_per_query_ndcg10"],
            },
        }

    significance = {
        "adaptive_vs_fixed_alpha": {
            "MRR@10": paired_bootstrap_ci(
                system_payload[ADAPTIVE_SYSTEM]["_per_query"]["MRR@10"],
                system_payload[FIXED_ALPHA_BASELINE]["_per_query"]["MRR@10"],
                samples=int(evaluation_cfg["bootstrap_samples"]),
                seed=int(evaluation_cfg["bootstrap_seed"]),
            ),
            "NDCG@10": paired_bootstrap_ci(
                system_payload[ADAPTIVE_SYSTEM]["_per_query"]["NDCG@10"],
                system_payload[FIXED_ALPHA_BASELINE]["_per_query"]["NDCG@10"],
                samples=int(evaluation_cfg["bootstrap_samples"]),
                seed=int(evaluation_cfg["bootstrap_seed"]) + 1,
            ),
        }
    }

    for system_data in system_payload.values():
        system_data.pop("_per_query", None)

    results = {
        "created_at_utc": utc_now_iso(),
        "systems": system_payload,
        "significance": significance,
        "baselines": [BM25_BASELINE, FIXED_ALPHA_BASELINE],
        "experimental": [TUNED_ALPHA_SYSTEM, ADAPTIVE_SYSTEM],
    }

    results_path = artifacts_dir / "results.json"
    write_json(results_path, results)

    report_path = artifacts_dir / "report.md"
    write_report_from_results(results_path, report_path)
    print(f"Results written to {results_path}")
    print(f"Report written to {report_path}")
