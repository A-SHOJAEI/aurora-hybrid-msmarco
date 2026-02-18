from __future__ import annotations

import math
import pickle
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .utils import whitespace_tokenize


@dataclass
class Passage:
    pid: str
    text: str


class BM25Index:
    """Okapi BM25 inverted index for sparse retrieval."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.num_docs = 0
        self.avgdl = 0.0
        self.doc_lengths: Dict[str, int] = {}
        self.postings: Dict[str, Dict[str, int]] = defaultdict(dict)

    def build(self, passages: Sequence[Passage]) -> None:
        total_len = 0
        for passage in passages:
            tokens = whitespace_tokenize(passage.text)
            counts = Counter(tokens)
            length = sum(counts.values())
            self.doc_lengths[passage.pid] = length
            total_len += length
            for term, tf in counts.items():
                self.postings[term][passage.pid] = tf

        self.num_docs = len(passages)
        self.avgdl = (total_len / self.num_docs) if self.num_docs else 0.0

    def _idf(self, df: int) -> float:
        return math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, topk: int = 1000) -> List[Tuple[str, float]]:
        terms = whitespace_tokenize(query)
        scores: Dict[str, float] = defaultdict(float)

        for term in terms:
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = self._idf(len(posting))
            for pid, tf in posting.items():
                dl = self.doc_lengths[pid]
                tf_num = tf * (self.k1 + 1.0)
                tf_den = tf + self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-9))
                scores[pid] += idf * tf_num / tf_den

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return ranked[:topk]

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as handle:
            pickle.dump(
                {
                    "k1": self.k1,
                    "b": self.b,
                    "num_docs": self.num_docs,
                    "avgdl": self.avgdl,
                    "doc_lengths": self.doc_lengths,
                    "postings": dict(self.postings),
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        obj = cls(k1=float(payload["k1"]), b=float(payload["b"]))
        obj.num_docs = int(payload["num_docs"])
        obj.avgdl = float(payload["avgdl"])
        obj.doc_lengths = dict(payload["doc_lengths"])
        obj.postings = defaultdict(dict, payload["postings"])
        return obj
