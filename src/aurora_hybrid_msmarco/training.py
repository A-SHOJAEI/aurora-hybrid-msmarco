from __future__ import annotations

import pickle
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .bm25 import BM25Index
from .metrics import ndcg_at_k
from .models import DenseEncoder, FusionMLP
from .retrieval import build_qrels_map, combine_hybrid_scores, dense_score_candidates, query_features
from .utils import ensure_dir, read_json, read_jsonl, set_reproducibility, utc_now_iso, write_json


def _split_eval_queries(
    eval_queries: List[Dict[str, str]], seed: int
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    rows = sorted(eval_queries, key=lambda item: item["qid"])
    rng = random.Random(seed)
    rng.shuffle(rows)
    cut = max(1, int(0.7 * len(rows)))
    return rows[:cut], rows[cut:]


def _grid_search_alpha(
    encoder: DenseEncoder,
    bm25_index: BM25Index,
    eval_queries: List[Dict[str, str]],
    qrels_map: Dict[str, Dict[str, int]],
    passage_text: Dict[str, str],
    alpha_grid: List[float],
    rerank_topk: int,
) -> Tuple[float, Dict[float, float], List[List[float]], List[float]]:
    """Grid search for best fixed alpha and collect fusion training data."""
    alpha_scores: Dict[float, List[float]] = {alpha: [] for alpha in alpha_grid}
    features: List[List[float]] = []
    targets: List[float] = []

    for query_row in tqdm(eval_queries, desc="fusion-grid-search", leave=False):
        qid = query_row["qid"]
        query = query_row["query"]
        bm25_ranked = bm25_index.search(query, topk=rerank_topk)
        candidate_pids = [pid for pid, _ in bm25_ranked]
        dense_scores = dense_score_candidates(encoder, query, candidate_pids, passage_text)

        bm25_values = [score for _, score in bm25_ranked]
        dense_values = [dense_scores.get(pid, 0.0) for pid in candidate_pids]
        feat = query_features(query, bm25_values, dense_values)

        qrels_single = {qid: qrels_map.get(qid, {})}

        best_alpha = 0.5
        best_metric = -1.0
        for alpha in alpha_grid:
            run = {qid: combine_hybrid_scores(query, bm25_ranked, dense_scores, alpha)}
            ndcg, _ = ndcg_at_k(run, qrels_single, k=10)
            alpha_scores[alpha].append(ndcg)
            if ndcg > best_metric or (ndcg == best_metric and abs(alpha - 0.5) < abs(best_alpha - 0.5)):
                best_metric = ndcg
                best_alpha = alpha

        features.append(feat)
        targets.append(best_alpha)

    # Find globally best alpha
    tuned_alpha = 0.5
    tuned_score = -1.0
    mean_scores = {}
    for alpha, values in alpha_scores.items():
        mean_score = float(np.mean(values) if values else 0.0)
        mean_scores[alpha] = mean_score
        if mean_score > tuned_score:
            tuned_score = mean_score
            tuned_alpha = alpha

    return tuned_alpha, mean_scores, features, targets


def _train_fusion_mlp(
    features: List[List[float]],
    targets: List[float],
    hidden_dim: int,
    epochs: int,
    lr: float,
    device: torch.device,
) -> Optional[Dict[str, object]]:
    """Train the FusionMLP to predict per-query alpha."""
    if not features:
        return None

    x = torch.tensor(features, dtype=torch.float32, device=device)
    y = torch.tensor(targets, dtype=torch.float32, device=device)

    fusion = FusionMLP(input_dim=x.shape[1], hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.AdamW(fusion.parameters(), lr=lr, weight_decay=1e-4)

    losses = []
    for epoch in range(epochs):
        fusion.train()
        pred = fusion(x)
        loss = F.mse_loss(pred, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    return {
        "input_dim": int(x.shape[1]),
        "hidden_dim": hidden_dim,
        "state_dict": {k: v.cpu() for k, v in fusion.state_dict().items()},
        "train_size": int(x.shape[0]),
        "final_loss": losses[-1] if losses else 0.0,
    }


def run_training(
    training_cfg: Dict[str, object],
    fusion_cfg: Dict[str, object],
    evaluation_cfg: Dict[str, object],
    reproducibility_cfg: Dict[str, object],
    paths_cfg: Dict[str, str],
) -> None:
    seed = int(reproducibility_cfg["seed"])
    set_reproducibility(
        seed=seed,
        deterministic=False,  # sentence-transformers may not support full determinism
        cudnn_benchmark=bool(reproducibility_cfg.get("cudnn_benchmark", False)),
    )

    data_dir = Path(paths_cfg["data_dir"]) / "processed"
    artifacts_dir = ensure_dir(Path(paths_cfg["artifacts_dir"]))
    ckpt_dir = ensure_dir(artifacts_dir / "checkpoints")

    passages = read_jsonl(data_dir / "passages.jsonl")
    eval_queries = read_jsonl(data_dir / "eval_queries.jsonl")
    qrels_rows = read_jsonl(data_dir / "qrels.jsonl")
    bm25_index = BM25Index.load(data_dir / "bm25_index.pkl")

    passage_text = {row["pid"]: row["text"] for row in passages}
    qrels_map = build_qrels_map(qrels_rows)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = str(training_cfg.get("dense_model", "sentence-transformers/all-MiniLM-L6-v2"))

    print(f"Loading dense encoder: {model_name}")
    encoder = DenseEncoder(model_name=model_name, device=str(device))

    alpha_grid = [float(x) for x in fusion_cfg["alpha_grid"]]
    rerank_topk = int(evaluation_cfg["rerank_topk"])

    # Split eval queries for fusion training vs. held-out testing
    train_qs, held_out_qs = _split_eval_queries(eval_queries, seed)
    print(f"Fusion training: {len(train_qs)} queries, held-out: {len(held_out_qs)} queries")

    # Grid search for best alpha
    print("Running alpha grid search...")
    tuned_alpha, alpha_means, features, targets = _grid_search_alpha(
        encoder=encoder,
        bm25_index=bm25_index,
        eval_queries=train_qs,
        qrels_map=qrels_map,
        passage_text=passage_text,
        alpha_grid=alpha_grid,
        rerank_topk=rerank_topk,
    )

    print(f"Best fixed alpha: {tuned_alpha:.2f}")
    print("Alpha grid scores:")
    for alpha, score in sorted(alpha_means.items()):
        marker = " <-- best" if alpha == tuned_alpha else ""
        print(f"  alpha={alpha:.2f}: NDCG@10={score:.4f}{marker}")

    # Train adaptive fusion MLP
    print("Training fusion MLP...")
    fusion_payload = _train_fusion_mlp(
        features=features,
        targets=targets,
        hidden_dim=int(fusion_cfg["hidden_dim"]),
        epochs=int(fusion_cfg["epochs"]),
        lr=float(fusion_cfg["learning_rate"]),
        device=device,
    )

    # Save checkpoints
    fusion_path = ckpt_dir / "fusion_main.pt"
    fusion_data = {
        "input_dim": fusion_payload["input_dim"] if fusion_payload else 7,
        "hidden_dim": int(fusion_cfg["hidden_dim"]),
        "state_dict": fusion_payload["state_dict"] if fusion_payload else None,
        "tuned_alpha": float(tuned_alpha),
    }
    with open(fusion_path, "wb") as f:
        pickle.dump(fusion_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    summary = {
        "created_at_utc": utc_now_iso(),
        "device": str(device),
        "dense_model": model_name,
        "tuned_alpha": float(tuned_alpha),
        "alpha_grid_scores": {f"{k:.2f}": v for k, v in alpha_means.items()},
        "fusion_train_size": fusion_payload["train_size"] if fusion_payload else 0,
        "fusion_final_loss": fusion_payload["final_loss"] if fusion_payload else 0.0,
    }
    write_json(artifacts_dir / "training_summary.json", summary)
    print("Training complete.")
