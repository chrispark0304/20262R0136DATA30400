"""Shared utilities: data loading, text building, dev split, Recall@10, submission writing."""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
STUDENT_ID = "2025320061"
TOP_K = 10


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_json(name):
    with (DATA_DIR / name).open(encoding="utf-8") as f:
        return json.load(f)


def load_all():
    return load_json("catalog.json"), load_json("train_gold.json"), load_json("test_queries.json")


def item_text(item):
    return " ".join(item[k] for k in ("title", "store", "features", "description") if item.get(k))


def query_text(query):
    return " ".join(r["text"] for r in query["reviews"])


def split_dev(train, dev_size=2000, seed=SEED):
    """Hold out part of train_gold as a local dev set (fixed seed -> same split every run)."""
    idx = list(range(len(train)))
    random.Random(seed).shuffle(idx)
    dev = [train[i] for i in idx[:dev_size]]
    rest = [train[i] for i in idx[dev_size:]]
    return rest, dev


def recall_at_k(preds, queries, k=TOP_K):
    """preds: list of ranked item_id lists, aligned with queries (which carry gold item_id)."""
    return sum(q["item_id"] in p[:k] for p, q in zip(preds, queries, strict=True)) / len(queries)


def write_submission(test_queries, preds, catalog_ids, path=None):
    path = Path(path or OUT_DIR / f"{STUDENT_ID}_final.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    catalog_ids = set(catalog_ids)
    assert len(preds) == len(test_queries)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fieldnames)
        for q, p in zip(test_queries, preds):
            p = list(p[:TOP_K])
            # same checks as the provided dummy baseline
            assert len(set(p)) == TOP_K and all(i in catalog_ids for i in p), q["query_id"]
            w.writerow([q["query_id"]] + p)
    print(f"Saved {len(preds):,} predictions to {path}")
    return path
