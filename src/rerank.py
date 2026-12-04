"""Second stage: rerank first-stage candidates (outputs/candidates/{split}.npz) with a cross-encoder, on dev.

Query forms:
    concat     : (5 reviews joined, item) -> 1 score; the tokenizer cuts the longer side so the pair fits max_length
    per-review : (review, item) for each of the 5 reviews -> 5 scores, combined by mean / max / logsumexp
                 (no review is cut away, at 5x the cost)

Usage (after `python3 src/candidates.py`):
    python3 src/rerank.py                          # zero-shot, fused (BM25 + dense) top-100
    python3 src/rerank.py --smoke                  # 20 dev queries, gold + 19 random candidates (no candidates file)
"""
import argparse
import random

import numpy as np
import torch
from sentence_transformers import CrossEncoder

from data import OUT_DIR, SEED, TOP_K, item_text, load_all, query_text, recall_at_k, set_seed, split_dev

RERANKERS = {"minilm6": "cross-encoder/ms-marco-MiniLM-L6-v2", "minilm12": "cross-encoder/ms-marco-MiniLM-L12-v2"}
REVIEWS_PER_QUERY = 5


def load_candidates(split, queries, first_stage, depth):
    candidates = np.load(OUT_DIR / "candidates" / f"{split}.npz")
    assert candidates["query_ids"].tolist() == [q["query_id"] for q in queries], split
    return candidates[f"{first_stage}_idx"][:, :depth]


def predict(model, pairs, batch_size):
    # raw logits, so per-review scores are combined before any squashing
    return model.predict(pairs, batch_size=batch_size, activation_fn=torch.nn.Identity(), show_progress_bar=True)


def rerank_scores(model, queries, candidate_rows, item_texts, batch_size):
    """-> {method: (queries, depth) scores}"""
    queries_count, depth = candidate_rows.shape
    concat_pairs = [(query_text(q), item_texts[j]) for q, row in zip(queries, candidate_rows) for j in row]
    review_pairs = [(r["text"], item_texts[j]) for q, row in zip(queries, candidate_rows) for j in row
                    for r in q["reviews"]]
    per_review = torch.from_numpy(predict(model, review_pairs, batch_size)).view(queries_count, depth,
                                                                                 REVIEWS_PER_QUERY)
    return {
        "concat": torch.from_numpy(predict(model, concat_pairs, batch_size)).view(queries_count, depth),
        "per-review mean": per_review.mean(dim=-1),
        "per-review max": per_review.max(dim=-1).values,
        "per-review logsumexp": per_review.logsumexp(dim=-1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reranker", choices=RERANKERS, default="minilm6")
    parser.add_argument("--first-stage", choices=["fused", "dense", "bm25"], default="fused")
    parser.add_argument("--depth", type=int, default=100, help="candidates reranked per query")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    set_seed()
    catalog, train, _ = load_all()
    _, dev = split_dev(train)
    item_ids = [item["item_id"] for item in catalog]
    item_texts = [item_text(item) for item in catalog]
    if args.smoke:
        dev, args.depth = dev[:20], 20
        item_index = {item_id: j for j, item_id in enumerate(item_ids)}
        rng = random.Random(SEED)
        candidate_rows = np.array([rng.sample(range(len(catalog)), args.depth - 1) + [item_index[q["item_id"]]]
                                   for q in dev])
    else:
        candidate_rows = load_candidates("dev", dev, args.first_stage, args.depth)

    first_stage = [[item_ids[j] for j in row] for row in candidate_rows]
    print(f"first stage ({args.first_stage}) R@{TOP_K} {recall_at_k(first_stage, dev):.4f}  "
          f"R@{args.depth} (ceiling) {recall_at_k(first_stage, dev, k=args.depth):.4f}", flush=True)

    model = CrossEncoder(RERANKERS[args.reranker], max_length=args.max_len)
    for method, scores in rerank_scores(model, dev, candidate_rows, item_texts, args.batch_size).items():
        order = torch.argsort(scores, dim=1, descending=True).numpy()
        reranked = [[item_ids[row[j]] for j in ranks] for row, ranks in zip(candidate_rows, order)]
        print(f"[{args.reranker} zero-shot, {method}] R@{TOP_K} {recall_at_k(reranked, dev):.4f}", flush=True)


if __name__ == "__main__":
    main()
