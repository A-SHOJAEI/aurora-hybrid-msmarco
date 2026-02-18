from __future__ import annotations

from typing import Dict, List, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer

ModelType = Literal["sentence_transformer"]


class DenseEncoder:
    """Wraps a sentence-transformers model for passage/query encoding."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cpu"):
        self.model = SentenceTransformer(model_name, device=device)
        self.device = device

    def encode(self, texts: List[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

    def score_pairs(self, queries: List[str], passages: List[str]) -> List[float]:
        q_embs = self.encode(queries)
        p_embs = self.encode(passages)
        scores = (q_embs * p_embs).sum(axis=1)
        return scores.tolist()

    def score_query_vs_passages(
        self, query: str, passages: List[str], batch_size: int = 256
    ) -> np.ndarray:
        q_emb = self.encode([query])
        p_embs = self.encode(passages, batch_size=batch_size)
        return (q_emb @ p_embs.T).flatten()


class FusionMLP(nn.Module):
    """Predicts fusion alpha from query/retrieval features."""

    def __init__(self, input_dim: int = 7, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
