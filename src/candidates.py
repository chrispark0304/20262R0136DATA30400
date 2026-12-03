"""First-stage candidates: BM25 (sparse) and a fine-tuned dense model, alone and combined.

Dev comparison (2,000 held-out train queries):
    bm25 / dense alone
    serial   : BM25 keeps its top-N, the dense model re-orders only those N (N = 100, 1000)
    union    : gold inside BM25 top-100 or dense top-100 (ceiling for a parallel 200-item pool)
    parallel : both score the whole catalog, then fused by RRF or by a weighted sum of per-query z-scores
               (alpha = BM25 weight; alpha 0 / 1 must reproduce dense / BM25 alone)
Then saves BM25 and dense top-1000 (catalog indices + scores) per split to outputs/candidates/{split}.npz
for later reranking (train candidates = hard negatives).

Usage (after `python3 src/dense.py --model e5 --train`):
    python3 src/candidates.py --model e5
"""
import argparse

import bm25s
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from data import OUT_DIR, ROOT, item_text, load_all, query_text, set_seed, split_dev
from dense import MODELS, encode_items, encode_queries

POOL = 1000  # candidates kept per method
RRF_K = 60  # standard constant from Cormack et al. (2009)


def bm25_tokens(queries, as_ids=True):
    return bm25s.tokenize([query_text(q) for q in queries], stopwords="en", return_ids=as_ids, show_progress=False)


def recall(ranked, gold, k):
    """ranked: (queries, >=k) catalog indices; gold: (queries,) catalog index of the true item."""
    return (ranked[:, :k] == gold[:, None]).any(dim=1).float().mean().item()


def report(label, scores, gold):
    ranked = torch.topk(scores, k=100, dim=1).indices
    print(f"{label:<34} R@10 {recall(ranked, gold, 10):.4f}  R@100 {recall(ranked, gold, 100):.4f}", flush=True)


def rrf(*score_matrices):
    fused = torch.zeros_like(score_matrices[0])
    rank_weights = 1.0 / (RRF_K + torch.arange(1, POOL + 1, device=fused.device, dtype=fused.dtype))
    for scores in score_matrices:
        top = torch.topk(scores, k=POOL, dim=1).indices
        fused.scatter_add_(1, top, rank_weights.expand(len(scores), -1).contiguous())
    return fused


def zscore(scores):
    return (scores - scores.mean(dim=1, keepdim=True)) / scores.std(dim=1, keepdim=True).clamp_min(1e-6)


def compare_on_dev(bm25_dev, dense_dev, gold):
    report("bm25", bm25_dev, gold)
    report("dense", dense_dev, gold)
    for n in (100, POOL):
        keep = torch.topk(bm25_dev, k=n, dim=1).indices
        serial = torch.full_like(dense_dev, float("-inf")).scatter(1, keep, dense_dev.gather(1, keep))
        report(f"serial: bm25 top-{n} -> dense", serial, gold)
    in_bm25 = (torch.topk(bm25_dev, k=100, dim=1).indices == gold[:, None]).any(dim=1)
    in_dense = (torch.topk(dense_dev, k=100, dim=1).indices == gold[:, None]).any(dim=1)
    print(f"{'union bm25 top-100 + dense top-100':<34} recall {(in_bm25 | in_dense).float().mean().item():.4f}  "
          f"(bm25 only {(in_bm25 & ~in_dense).float().mean().item():.4f}, "
          f"dense only {(in_dense & ~in_bm25).float().mean().item():.4f})", flush=True)
    report("parallel: RRF", rrf(bm25_dev, dense_dev), gold)
    bm25_z, dense_z = zscore(bm25_dev), zscore(dense_dev)
    for alpha in np.round(np.arange(0, 1.01, 0.1), 1):
        report(f"parallel: z-score alpha={alpha}", alpha * bm25_z + (1 - alpha) * dense_z, gold)


def dense_top(query_embeddings, item_embeddings):
    indices, scores = [], []
    for start in range(0, len(query_embeddings), 1024):  # chunked so the score matrix fits in memory
        top = torch.topk(query_embeddings[start:start + 1024] @ item_embeddings.T, k=POOL, dim=1)
        indices.append(top.indices.cpu())
        scores.append(top.values.float().cpu())
    return torch.cat(indices).numpy().astype(np.int32), torch.cat(scores).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="e5")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=512)
    parser.set_defaults(split_reviews=False)  # concat queries, read by dense.encode_queries
    args = parser.parse_args()

    set_seed()
    _, query_prefix, doc_prefix = MODELS[args.model]
    catalog, train, test = load_all()
    train, dev = split_dev(train)
    item_index = {item["item_id"]: j for j, item in enumerate(catalog)}
    device = "cuda" if torch.cuda.is_available() else "cpu"

    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize([item_text(item) for item in catalog], stopwords="en", show_progress=False),
                    show_progress=False)
    model = SentenceTransformer(str(ROOT / "checkpoints" / f"dense_{args.model}_ft"))
    item_embeddings = encode_items(model, catalog, doc_prefix, args)

    # dev: full (queries x catalog) score matrices so every combination can be compared
    bm25_dev = torch.from_numpy(np.stack([retriever.get_scores(t) for t in bm25_tokens(dev, as_ids=False)])).float()
    dense_dev = (encode_queries(model, dev, query_prefix, args) @ item_embeddings.T).float()
    gold = torch.tensor([item_index[q["item_id"]] for q in dev], device=device)
    compare_on_dev(bm25_dev.to(device), dense_dev.to(device), gold)

    out_dir = OUT_DIR / "candidates"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, queries in (("train", train), ("dev", dev), ("test", test)):
        bm25_idx, bm25_scores = retriever.retrieve(bm25_tokens(queries), k=POOL, n_threads=-1, show_progress=False)
        dense_idx, dense_scores = dense_top(encode_queries(model, queries, query_prefix, args), item_embeddings)
        np.savez(out_dir / f"{split}.npz", query_ids=np.array([q["query_id"] for q in queries]),
                 bm25_idx=bm25_idx.astype(np.int32), bm25_scores=bm25_scores.astype(np.float32),
                 dense_idx=dense_idx, dense_scores=dense_scores)
        print(f"saved {split}: {len(queries):,} queries -> {out_dir / f'{split}.npz'}", flush=True)


if __name__ == "__main__":
    main()
