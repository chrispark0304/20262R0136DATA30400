"""METHODS #9: kNN over train queries. A test query that reads like a train query is likely about that query's item.

knn = per-query z-score of the similarity between the query and every train query (memory):
    dense : e5 fine-tuned vectors (concat queries), both : 0.1 * BM25 over the train query texts + 0.9 * dense
Insertion: top-10 = the first (10 - m) first-stage items + the items of the m nearest train queries, applied only when
the nearest neighbour stands out (z of 1st - z of 2nd > margin). Recall@10 ignores order inside the top-10, so this
gives up at most m first-stage slots. (Adding a score bonus instead pulled many train items into every top-10.)

Dev simulation (dev gold items never have train reviews): half of dev ("seen") keeps 3 reviews as the query and puts
the other 2 into the memory under its gold item; the other half ("unseen") keeps all 5 reviews and has no memory entry.
Overall = 0.4 * seen + 0.6 * unseen (about 40% of test gold items are train items, METHODS 5).
Also reports the reranker's ceiling R@100 when the k nearest train queries' items join the first-stage top-100
("replace": same size, they take the last k slots; "add": up to 100 + k).
Test (each only if its best setting beats the first stage on dev), memory = all 20k train_gold queries:
    insertion -> outputs/knn_top10.csv
    best "replace" pool -> outputs/candidates/test_knn.npz (same format as candidates.py, fused first-stage scores)
                           for `python3 src/rerank.py ... --test --test-candidates test_knn`

Usage (after `python3 src/dense.py --model e5 --train`):
    python3 src/knn.py
    python3 src/knn.py --smoke      # base e5, tiny subsets (Mac); writes *_smoke files only
"""
import argparse
import random

import bm25s
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from candidates import bm25_full_scores, zscore
from data import OUT_DIR, ROOT, SEED, TOP_K, item_text, load_all, query_text, set_seed, split_dev, write_submission
from dense import MODELS, encode_items, encode_queries

SIMILARITIES = ("dense", "both")
INSERTS = (1, 2, 3)
MARGINS = (0.0, 0.5, 1.0)
SEEN_SHARE = 0.4
POOL_SIZE = 100  # candidates the reranker reads
POOL_NEIGHBORS = (5, 10, 20)
DEPTH = max(INSERTS + POOL_NEIGHBORS)  # nearest train queries kept per query


def bm25_index(texts):
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize(texts, stopwords="en", show_progress=False), show_progress=False)
    return retriever


def fused_scores(queries, query_embeddings, catalog_bm25, item_embeddings, alpha):
    """(queries, catalog) first-stage scores, same as candidates.py."""
    bm25 = bm25_full_scores(catalog_bm25, queries).to(item_embeddings.device)
    return alpha * zscore(bm25) + (1 - alpha) * zscore((query_embeddings @ item_embeddings.T).float())


def neighbor_pool(first_top, neighbor_items, k):
    """-> (queries, 100): first-stage top (100 - k) + k neighbour items, refilled from the first stage if duplicate."""
    return torch.tensor([list(dict.fromkeys(first[:POOL_SIZE - k] + near[:k] + first))[:POOL_SIZE]
                         for first, near in zip(first_top.tolist(), neighbor_items[:, :k].tolist())])


def nearest(queries, query_embeddings, memory, alpha):
    """{similarity: ((queries, max m) items of the nearest train queries, (queries,) z of 1st, z gap 1st - 2nd)}"""
    memory_embeddings, memory_bm25, memory_items = memory
    dense = zscore((query_embeddings @ memory_embeddings.T).float())
    bm25 = zscore(bm25_full_scores(memory_bm25, queries).to(dense.device))
    result = {}
    for similarity, scores in (("dense", dense), ("both", alpha * bm25 + (1 - alpha) * dense)):
        top = torch.topk(scores, DEPTH + 1, dim=1)
        result[similarity] = (memory_items[top.indices[:, :DEPTH]], top.values[:, 0],
                              top.values[:, 0] - top.values[:, 1])
    return result


def insert_neighbors(first_top, neighbor_items, gap, m, margin):
    """-> (queries, 10): first (10 - m) first-stage items + m neighbour items where gap > margin, filled up in order."""
    rows = []
    for top, neighbors, stands_out in zip(first_top.tolist(), neighbor_items[:, :m].tolist(), (gap > margin).tolist()):
        picks = top[:TOP_K - m] + neighbors if stands_out else []
        rows.append(list(dict.fromkeys(picks + top))[:TOP_K])  # dict keeps order and drops duplicates
    return torch.tensor(rows)


def build_memory(model, memory, item_index, query_prefix, args):
    """memory: list of (query-like dict with reviews, item_id) -> (embeddings, BM25 index, catalog indices)"""
    texts = [query for query, _ in memory]
    embeddings = encode_queries(model, texts, query_prefix, args)
    items = torch.tensor([item_index[item_id] for _, item_id in memory], device=embeddings.device)
    return embeddings, bm25_index([query_text(query) for query in texts]), items


def simulate_dev(dev, train):
    """-> (queries, seen flags, memory) with the seen half's reviews split 3 (query) / 2 (memory)."""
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
    memory = build_memory(model, memory, item_index, query_prefix, args)
    query_embeddings = encode_queries(model, queries, query_prefix, args)
    first_top = torch.topk(fused_scores(queries, query_embeddings, catalog_bm25, item_embeddings, args.alpha),
                           POOL_SIZE, dim=1).indices.cpu()
    neighbors = nearest(queries, query_embeddings, memory, args.alpha)
    gold = torch.tensor([item_index[q["item_id"]] for q in dev])

    def report(label, ranked):  # ranked: rows of catalog indices (top-10 or a candidate pool)
        rows = ranked.tolist() if torch.is_tensor(ranked) else ranked
        hit = torch.tensor([g in row for g, row in zip(gold.tolist(), rows)]).float()
        seen_r10, unseen_r10 = hit[seen].mean().item(), hit[~seen].mean().item()
        overall = SEEN_SHARE * seen_r10 + (1 - SEEN_SHARE) * unseen_r10
        print(f"{label:<34} seen {seen_r10:.4f}  unseen {unseen_r10:.4f}  overall {overall:.4f}", flush=True)
        return overall

    print(f"dev simulation: {seen.sum().item()} seen (3-review query, 2 reviews in memory), "
          f"{(~seen).sum().item()} unseen; memory {len(memory[2]):,} entries", flush=True)
    for similarity, (items, top_z, gap) in neighbors.items():
        items, top_z, gap = items.cpu(), top_z.cpu(), gap.cpu()
        print(f"neighbors ({similarity}): gold at rank 1 {(items[seen, 0] == gold[seen]).float().mean():.4f}  "
              f"1st z seen {top_z[seen].mean():.2f} / unseen {top_z[~seen].mean():.2f}  "
              f"gap 1st-2nd seen {gap[seen].mean():.2f} / unseen {gap[~seen].mean():.2f}", flush=True)
    best = (report("no kNN (first stage)", first_top[:, :TOP_K]), None, 0, 0.0)
    for similarity in SIMILARITIES:
        items, _, gap = (tensor.cpu() for tensor in neighbors[similarity])
        for m in INSERTS:
            for margin in MARGINS:
                overall = report(f"insert {similarity} m {m} margin {margin}",
                                 insert_neighbors(first_top, items, gap, m, margin))
                best = max(best, (overall, similarity, m, margin), key=lambda b: b[0])
    print(f"best on dev simulation: {best[1]}, m {best[2]}, margin {best[3]}, overall R@{TOP_K} {best[0]:.4f}",
          flush=True)

    # candidate pool for the reranker: does adding the nearest train queries' items raise its ceiling?
    best_pool = (report(f"pool: first stage top-{POOL_SIZE}", first_top), None, 0)
    for similarity in SIMILARITIES:
        items = neighbors[similarity][0].cpu()
        for k in POOL_NEIGHBORS:
            overall = report(f"pool: replace {similarity} top-{k}", neighbor_pool(first_top, items, k))
            best_pool = max(best_pool, (overall, similarity, k), key=lambda b: b[0])
            # k more candidates; no fair baseline here (first-stage top-(100 + k) not measured)
            report(f"pool: add {similarity} top-{k}", [list(dict.fromkeys(first + near))[:POOL_SIZE + k]
                                                       for first, near in zip(first_top.tolist(), items[:, :k].tolist())])
    print(f"best pool (same size) on dev simulation: {best_pool[1]}, top-{best_pool[2]}, "
          f"overall R@{POOL_SIZE} {best_pool[0]:.4f}", flush=True)
    if best[1] is None and best_pool[1] is None:
        return

    # test: memory = every train_gold query
    memory = build_memory(model, [(q, q["item_id"]) for q in train_gold], item_index, query_prefix, args)
    query_embeddings = encode_queries(model, test, query_prefix, args)
    ranked, pool_idx, pool_scores = [], [], []
    suffix = "_smoke" if args.smoke else ""  # a smoke run must never overwrite the real test outputs
    for start in range(0, len(test), 1024):  # chunked so the (queries x catalog) matrix fits in memory
        chunk, chunk_embeddings = test[start:start + 1024], query_embeddings[start:start + 1024]
        neighbors = nearest(chunk, chunk_embeddings, memory, args.alpha)
        fused = fused_scores(chunk, chunk_embeddings, catalog_bm25, item_embeddings, args.alpha).cpu()
        first = torch.topk(fused, POOL_SIZE, dim=1).indices
        if best[1] is not None:
            items, _, gap = (tensor.cpu() for tensor in neighbors[best[1]])
            ranked += insert_neighbors(first, items, gap, best[2], best[3]).tolist()
        if best_pool[1] is not None:
            pool = neighbor_pool(first, neighbors[best_pool[1]][0].cpu(), best_pool[2])
            pool_idx.append(pool)
            pool_scores.append(fused.gather(1, pool))  # first-stage score of every pool item, neighbours included
    if ranked:
        write_submission(test, [[item_ids[j] for j in row] for row in ranked], item_ids, OUT_DIR / f"knn_top10{suffix}.csv")
    if pool_idx:
        path = OUT_DIR / "candidates" / f"test_knn{suffix}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, query_ids=np.array([q["query_id"] for q in test]),
                 fused_idx=torch.cat(pool_idx).int().numpy(), fused_scores=torch.cat(pool_scores).numpy())
        print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
