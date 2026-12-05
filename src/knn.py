"""METHODS #9: kNN over train queries. A test query that reads like a train query is likely about that query's item.

Score = first-stage fused score (as in candidates.py) + gamma * max(0, knn - tau) on each train query's item,
knn = per-query z-score of the similarity between the test query and every train query (memory):
    dense : e5 fine-tuned vectors (concat queries), bm25 : BM25 over the train query texts, both : 0.1 bm25 + 0.9 dense

Dev simulation (dev gold items never have train reviews): half of dev ("seen") keeps 3 reviews as the query and puts
the other 2 into the memory under its gold item; the other half ("unseen") keeps all 5 reviews and has no memory entry.
Overall = 0.4 * seen + 0.6 * unseen (about 40% of test gold items are train items, METHODS 5).
Test: memory = all 20k train_gold queries; writes outputs/knn_top10.csv and outputs/candidates/test_knn.npz.

Usage (after `python3 src/dense.py --model e5 --train`):
    python3 src/knn.py
    python3 src/knn.py --smoke      # base e5, tiny subsets (Mac)
"""
import argparse
import random

import bm25s
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from candidates import POOL, bm25_full_scores, zscore
from data import OUT_DIR, ROOT, SEED, TOP_K, item_text, load_all, query_text, set_seed, split_dev, write_submission
from dense import MODELS, encode_items, encode_queries

SIMILARITIES = ("dense", "bm25", "both")
GAMMAS = (0.25, 0.5, 1.0, 2.0)
TAUS = (1.0, 2.0, 3.0)
SEEN_SHARE = 0.4


def bm25_index(texts):
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize(texts, stopwords="en", show_progress=False), show_progress=False)
    return retriever


def fused_scores(queries, query_embeddings, catalog_bm25, item_embeddings, alpha):
    """(queries, catalog) first-stage score, same formula as candidates.py."""
    bm25 = bm25_full_scores(catalog_bm25, queries).to(item_embeddings.device)
    return alpha * zscore(bm25) + (1 - alpha) * zscore((query_embeddings @ item_embeddings.T).float())


def knn_scores(queries, query_embeddings, memory_bm25, memory_embeddings, alpha):
    """{similarity: (queries, memory) z-scored similarity to every train query}"""
    dense = zscore((query_embeddings @ memory_embeddings.T).float())
    bm25 = zscore(bm25_full_scores(memory_bm25, queries).to(dense.device))
    return {"dense": dense, "bm25": bm25, "both": alpha * bm25 + (1 - alpha) * dense}


def add_bonus(fused, knn, memory_items, gamma, tau):
    """Bonus only where a train query is unusually similar; memory items are distinct, so each item gets <= 1 bonus."""
    return fused.index_add(1, memory_items, gamma * (knn - tau).clamp_min(0))


def build_memory(model, memory, item_index, query_prefix, args):
    """memory: list of (query-like dict with reviews, item_id) -> (embeddings, BM25 index, catalog indices)"""
    texts = [query for query, _ in memory]
    items = torch.tensor([item_index[item_id] for _, item_id in memory])
    embeddings = encode_queries(model, texts, query_prefix, args)
    return embeddings, bm25_index([query_text(query) for query in texts]), items.to(embeddings.device)


def simulate_dev(dev, train):
    """-> (queries, seen flags, extra memory entries) with the seen half's reviews split 3 (query) / 2 (memory)."""
    rng = random.Random(SEED)
    order = list(range(len(dev)))
    rng.shuffle(order)
    seen = set(order[:len(dev) // 2])
    queries, extra = [], []
    for i, q in enumerate(dev):
        if i not in seen:
            queries.append(q)
            continue
        held = set(rng.sample(range(len(q["reviews"])), 2))
        queries.append({"reviews": [r for k, r in enumerate(q["reviews"]) if k not in held]})
        extra.append(({"reviews": [r for k, r in enumerate(q["reviews"]) if k in held]}, q["item_id"]))
    flags = torch.tensor([i in seen for i in range(len(dev))])
    assert all(len(q["reviews"]) == (3 if s else 5) for q, s in zip(queries, flags.tolist()))
    return queries, flags, [(q, q["item_id"]) for q in train] + extra


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="e5")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--alpha", type=float, default=0.1, help="BM25 weight (first stage and kNN 'both')")
    parser.add_argument("--smoke", action="store_true")
    parser.set_defaults(split_reviews=False)  # concat queries, read by dense.encode_queries
    args = parser.parse_args()

    set_seed()
    model_name, query_prefix, doc_prefix = MODELS[args.model]
    catalog, train_gold, test = load_all()
    train, dev = split_dev(train_gold)
    if args.smoke:
        train, dev, test = train[:200], dev[:40], test[:8]
        train_gold = train + dev
        needed = {q["item_id"] for q in train_gold}
        catalog = [item for item in catalog if item["item_id"] in needed] + catalog[:300]
    item_ids = [item["item_id"] for item in catalog]
    item_index = {item_id: j for j, item_id in enumerate(item_ids)}
    model = SentenceTransformer(model_name if args.smoke else str(ROOT / "checkpoints" / f"dense_{args.model}_ft"))
    catalog_bm25 = bm25_index([item_text(item) for item in catalog])
    item_embeddings = encode_items(model, catalog, doc_prefix, args)

    # dev simulation
    queries, seen, memory = simulate_dev(dev, train)
    memory_embeddings, memory_bm25, memory_items = build_memory(model, memory, item_index, query_prefix, args)
    query_embeddings = encode_queries(model, queries, query_prefix, args)
    fused = fused_scores(queries, query_embeddings, catalog_bm25, item_embeddings, args.alpha)
    knn = knn_scores(queries, query_embeddings, memory_bm25, memory_embeddings, args.alpha)
    gold = torch.tensor([item_index[q["item_id"]] for q in dev], device=fused.device)
    seen = seen.to(fused.device)

    def report(label, scores):
        hit = (torch.topk(scores, TOP_K, dim=1).indices == gold[:, None]).any(dim=1).float()
        seen_r10, unseen_r10 = hit[seen].mean().item(), hit[~seen].mean().item()
        overall = SEEN_SHARE * seen_r10 + (1 - SEEN_SHARE) * unseen_r10
        print(f"{label:<34} seen {seen_r10:.4f}  unseen {unseen_r10:.4f}  overall {overall:.4f}", flush=True)
        return overall

    print(f"dev simulation: {seen.sum().item()} seen (3-review query, 2 reviews in memory), "
          f"{(~seen).sum().item()} unseen; memory {len(memory):,} entries", flush=True)
    for similarity, scores in knn.items():  # can the memory entry of the gold item be found at all?
        found = memory_items[torch.topk(scores[seen], 10, dim=1).indices] == gold[seen][:, None]
        print(f"neighbors ({similarity}): gold item's train query at rank 1 {found[:, 0].float().mean():.4f}, "
              f"top-10 {found.any(dim=1).float().mean():.4f}", flush=True)
    best = (report("no kNN (first stage)", fused), None, 0.0, 0.0)
    for similarity in SIMILARITIES:
        for gamma in GAMMAS:
            for tau in TAUS:
                overall = report(f"kNN {similarity} gamma {gamma} tau {tau}",
                                 add_bonus(fused, knn[similarity], memory_items, gamma, tau))
                best = max(best, (overall, similarity, gamma, tau), key=lambda b: b[0])
    print(f"best on dev simulation: {best[1]}, gamma {best[2]}, tau {best[3]}, overall R@{TOP_K} {best[0]:.4f}",
          flush=True)
    if best[1] is None:
        return

    # test: memory = every train_gold query
    _, similarity, gamma, tau = best
    memory_embeddings, memory_bm25, memory_items = build_memory(
        model, [(q, q["item_id"]) for q in train_gold], item_index, query_prefix, args)
    query_embeddings = encode_queries(model, test, query_prefix, args)
    top_idx, top_scores = [], []
    for start in range(0, len(test), 1024):  # chunked so the (queries x catalog) matrix fits in memory
        chunk, chunk_embeddings = test[start:start + 1024], query_embeddings[start:start + 1024]
        scores = add_bonus(fused_scores(chunk, chunk_embeddings, catalog_bm25, item_embeddings, args.alpha),
                           knn_scores(chunk, chunk_embeddings, memory_bm25, memory_embeddings, args.alpha)[similarity],
                           memory_items, gamma, tau)
        top = torch.topk(scores, k=min(POOL, scores.shape[1]), dim=1)
        top_idx.append(top.indices.int().cpu())
        top_scores.append(top.values.cpu())
    top_idx, top_scores = torch.cat(top_idx).numpy(), torch.cat(top_scores).numpy()
    (OUT_DIR / "candidates").mkdir(parents=True, exist_ok=True)
    np.savez(OUT_DIR / "candidates" / "test_knn.npz", query_ids=np.array([q["query_id"] for q in test]),
             fused_knn_idx=top_idx, fused_knn_scores=top_scores)
    write_submission(test, [[item_ids[j] for j in row[:TOP_K]] for row in top_idx], item_ids,
                     OUT_DIR / "knn_top10.csv")


if __name__ == "__main__":
    main()
