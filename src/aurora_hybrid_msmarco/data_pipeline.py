from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm

from .bm25 import BM25Index, Passage
from .utils import ensure_dir, read_jsonl, utc_now_iso, write_json, write_jsonl


def _load_msmarco_passages(max_passages: Optional[int], cache_dir: str) -> List[Dict[str, str]]:
    """Load MS MARCO passages from HuggingFace datasets."""
    from datasets import load_dataset

    ds = load_dataset(
        "microsoft/ms_marco",
        "v1.1",
        split="train",
        cache_dir=cache_dir,
        trust_remote_code=True,
    )

    # Extract unique passages from the dataset
    seen_pids: Dict[str, str] = {}
    for row in tqdm(ds, desc="extracting passages", leave=False):
        for passage_info in row.get("passages", {}).get("passage_text", []):
            # Use hash of text as pid for deduplication
            text = str(passage_info).strip()
            if not text:
                continue
            pid = str(len(seen_pids))
            if text not in seen_pids.values():
                seen_pids[pid] = text
                if max_passages and len(seen_pids) >= max_passages:
                    break
        if max_passages and len(seen_pids) >= max_passages:
            break

    return [{"pid": pid, "text": text} for pid, text in seen_pids.items()]


def _load_msmarco_dev_queries(cache_dir: str, max_queries: Optional[int] = None) -> tuple:
    """Load MS MARCO dev queries and qrels from HuggingFace datasets."""
    from datasets import load_dataset

    ds = load_dataset(
        "microsoft/ms_marco",
        "v1.1",
        split="validation",
        cache_dir=cache_dir,
        trust_remote_code=True,
    )

    eval_queries: List[Dict[str, str]] = []
    qrels_rows: List[Dict[str, object]] = []
    passages_extra: List[Dict[str, str]] = []
    seen_pids: set = set()

    for i, row in enumerate(tqdm(ds, desc="loading dev queries", leave=False)):
        if max_queries and i >= max_queries:
            break

        qid = str(row.get("query_id", i))
        query = str(row.get("query", "")).strip()
        if not query:
            continue

        eval_queries.append({"qid": qid, "query": query, "dataset": "msmarco_dev"})

        passage_texts = row.get("passages", {}).get("passage_text", [])
        is_selected = row.get("passages", {}).get("is_selected", [])

        for j, (text, selected) in enumerate(zip(passage_texts, is_selected)):
            text = str(text).strip()
            if not text:
                continue
            pid = f"{qid}_p{j}"
            if pid not in seen_pids:
                seen_pids.add(pid)
                passages_extra.append({"pid": pid, "text": text})

            if selected == 1:
                qrels_rows.append({
                    "qid": qid,
                    "pid": pid,
                    "relevance": 1,
                    "dataset": "msmarco_dev",
                })

    return eval_queries, qrels_rows, passages_extra


def _build_train_data(cache_dir: str, max_triples: int, seed: int) -> tuple:
    """Build training triples from MS MARCO train split."""
    from datasets import load_dataset

    ds = load_dataset(
        "microsoft/ms_marco",
        "v1.1",
        split="train",
        cache_dir=cache_dir,
        trust_remote_code=True,
    )

    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    train_rows: List[Dict[str, str]] = []
    passage_map: Dict[str, str] = {}

    for idx in tqdm(indices[:max_triples * 3], desc="building train data", leave=False):
        row = ds[idx]
        query = str(row.get("query", "")).strip()
        if not query:
            continue

        passage_texts = row.get("passages", {}).get("passage_text", [])
        is_selected = row.get("passages", {}).get("is_selected", [])

        qid = str(row.get("query_id", idx))
        positive_pid = None

        for j, (text, selected) in enumerate(zip(passage_texts, is_selected)):
            text = str(text).strip()
            if not text:
                continue
            pid = f"tr_{qid}_p{j}"
            passage_map[pid] = text
            if selected == 1 and positive_pid is None:
                positive_pid = pid

        if positive_pid is not None:
            train_rows.append({
                "qid": qid,
                "query": query,
                "positive_pid": positive_pid,
            })

        if len(train_rows) >= max_triples:
            break

    return train_rows, passage_map


def _mine_hard_negatives(
    processed_dir: Path,
    bm25_index: BM25Index,
    topk: int,
    negatives_per_query: int,
) -> Dict[str, List[str]]:
    train_rows = read_jsonl(processed_dir / "train.jsonl")
    hard_negs: Dict[str, List[str]] = {}
    for row in tqdm(train_rows, desc="mine-hard-negatives", leave=False):
        qid = row["qid"]
        query = row["query"]
        positive_pid = row["positive_pid"]

        ranked = bm25_index.search(query, topk=topk)
        negatives = [pid for pid, _ in ranked if pid != positive_pid][:negatives_per_query]
        hard_negs[qid] = negatives

    return hard_negs


def run_data_pipeline(
    config: Dict[str, object],
    reproducibility: Dict[str, object],
    paths: Dict[str, str],
) -> None:
    data_dir = ensure_dir(paths["data_dir"])
    processed_dir = ensure_dir(data_dir / "processed")
    cache_dir = str(config.get("cache_dir", str(data_dir / "hf_cache")))
    seed = int(reproducibility["seed"])

    max_passages = config.get("max_passages")
    max_passages = int(max_passages) if max_passages else None
    max_queries = config.get("max_eval_queries")
    max_queries = int(max_queries) if max_queries else None
    max_triples = int(config.get("max_train_triples", 5000))

    print(f"Loading MS MARCO dev queries (max={max_queries})...")
    eval_queries, qrels_rows, dev_passages = _load_msmarco_dev_queries(
        cache_dir=cache_dir,
        max_queries=max_queries,
    )

    print(f"Building training data (max_triples={max_triples})...")
    train_rows, train_passage_map = _build_train_data(
        cache_dir=cache_dir,
        max_triples=max_triples,
        seed=seed,
    )

    # Combine all passages
    all_passages: List[Dict[str, str]] = []
    seen = set()
    for p in dev_passages:
        if p["pid"] not in seen:
            all_passages.append(p)
            seen.add(p["pid"])
    for pid, text in train_passage_map.items():
        if pid not in seen:
            all_passages.append({"pid": pid, "text": text})
            seen.add(pid)

    if max_passages and len(all_passages) > max_passages:
        all_passages = all_passages[:max_passages]

    print(f"Dataset: {len(all_passages)} passages, {len(train_rows)} train, {len(eval_queries)} eval queries, {len(qrels_rows)} qrels")

    write_jsonl(processed_dir / "passages.jsonl", all_passages)
    write_jsonl(processed_dir / "train.jsonl", train_rows)
    write_jsonl(processed_dir / "eval_queries.jsonl", eval_queries)
    write_jsonl(processed_dir / "qrels.jsonl", qrels_rows)

    # Build BM25 index
    print("Building BM25 index...")
    passages_obj = [Passage(pid=row["pid"], text=row["text"]) for row in all_passages]
    bm25_cfg = dict(config.get("bm25", {}))
    bm25_index = BM25Index(k1=float(bm25_cfg.get("k1", 1.2)), b=float(bm25_cfg.get("b", 0.75)))
    bm25_index.build(passages_obj)
    bm25_index.save(processed_dir / "bm25_index.pkl")

    # Mine hard negatives
    print("Mining hard negatives...")
    hard_negs = _mine_hard_negatives(
        processed_dir,
        bm25_index=bm25_index,
        topk=int(config.get("mine_hard_negatives_topk", 50)),
        negatives_per_query=int(config.get("hard_negatives_per_query", 5)),
    )
    write_json(processed_dir / "hard_negatives.json", hard_negs)

    metadata = {
        "created_at_utc": utc_now_iso(),
        "source": "microsoft/ms_marco v1.1 via HuggingFace datasets",
        "num_passages": len(all_passages),
        "num_train": len(train_rows),
        "num_eval_queries": len(eval_queries),
        "num_qrels": len(qrels_rows),
    }
    write_json(processed_dir / "dataset_metadata.json", metadata)
    print("Data pipeline complete.")
