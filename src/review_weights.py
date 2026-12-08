"""Dev: how should the 5 per-review cross-encoder scores be combined? The stage-2 mean gives every review the same say;
queries with a 1-2 star review gain half as much from stage 2 (+2.6-3.1 vs +6.3 points), and deep golds that rise have
one standout review (METHODS 7, rank shift). Scores dev once per review with a saved stage-2 checkpoint (~14 min on an
L4, cached outside the repo), then compares combiners at several cross-encoder weights, and reports which review (by
length rank and by star rating) most favours the top wrong item over the gold. Numbers only, no review text.

Usage (needs outputs/candidates/dev.npz):
    python3 src/review_weights.py --model checkpoints/rerank_minilm6_per-review_lambda
    python3 src/review_weights.py --model <any cross-encoder> --queries 40 --cache /tmp/x.npy   # quick check
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from sentence_transformers.cross_encoder import CrossEncoder

from data import item_text, load_all, recall_at_k, split_dev
from rerank import load_candidates, predict, ranked_ids, zscore

WEIGHTS = (0.3, 0.4, 0.5, 0.6, 0.7)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="checkpoints/rerank_minilm6_per-review_lambda")
    parser.add_argument("--cache", default="../review_scores_dev.npy", help="raw (query, candidate, review) scores")
    parser.add_argument("--queries", type=int, help="only the first N dev queries (quick check)")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    catalog, train_gold, _ = load_all()
    _, dev = split_dev(train_gold)
    item_ids = [item["item_id"] for item in catalog]
    rows, first = load_candidates("dev", dev, "fused", 100)
    if args.queries:
        dev, rows, first = dev[:args.queries], rows[:args.queries], first[:args.queries]
    if Path(args.cache).exists():
        raw = torch.from_numpy(np.load(args.cache))
        assert raw.shape[:2] == rows.shape, "cache of another dev subset; delete it or pass --cache"
    else:
        model = CrossEncoder(args.model, num_labels=1, max_length=512)
        texts = [item_text(item) for item in catalog]
        pairs = [(r["text"], texts[j]) for q, row in zip(dev, rows) for j in row for r in q["reviews"]]
        raw = torch.from_numpy(predict(model, pairs, args.batch_size)).view(len(dev), rows.shape[1], -1)
        np.save(args.cache, raw.numpy())
    raw = raw.double()
    length = torch.tensor([[len(r["text"].split()) for r in q["reviews"]] for q in dev], dtype=torch.float64)
    rating = torch.tensor([[r["rating"] for r in q["reviews"]] for q in dev], dtype=torch.float64)
    low = (rating <= 2).double()

    def weighted(weights, scores=raw):  # (queries, reviews) weights -> weighted mean over reviews
        weights = weights.clamp_min(1e-9)  # a query whose reviews are all down-weighted to 0 falls back to the mean
        return (scores * (weights / weights.sum(1, keepdim=True))[:, None, :]).sum(-1)

    def pooled(t, weights=None):  # t * log(weighted mean of exp(x / t)): small t -> max, large t -> mean
        log_w = torch.zeros_like(rating) if weights is None else weights.clamp_min(1e-9).log()
        log_w = log_w - log_w.logsumexp(1, keepdim=True)
        return t * (raw / t + log_w[:, None, :]).logsumexp(-1)

    shortest = torch.nn.functional.one_hot(length.argmin(1), raw.shape[-1]).double()
    combiners = {
        "mean (current)": raw.mean(-1),
        "weight log(1+words)": weighted(torch.log1p(length)),
        "weight sqrt(words)": weighted(length.sqrt()),
        "drop shortest": weighted(1 - shortest),
        "trimmed (drop max, min)": raw.sort(-1).values[..., 1:-1].mean(-1),
        "z per review, then mean": weighted(torch.ones_like(rating),
                                            (raw - raw.mean(1, keepdim=True)) / raw.std(1, keepdim=True).clamp_min(1e-6)),
        "rating: 1-2 stars x0.5": weighted(1 - 0.5 * low),
        "rating: drop 1-2 stars": weighted(1 - low),
        "rating: weight = stars": weighted(rating),
    }
    for t in (1, 2, 4):
        combiners[f"softmax pool t={t}"] = pooled(t)
        combiners[f"softmax pool t={t}, 1-2 stars x0.5"] = pooled(t, 1 - 0.5 * low)

    print(f"dev queries {len(dev)}; review words median {length.median():.0f}; 1-2 star reviews {low.mean():.1%}, "
          f"queries with one {(low.sum(1) > 0).double().mean():.1%}")
    print(f"{'combiner':<36} R@10 at w " + " / ".join(map(str, WEIGHTS)))
    best = {}
    for name, scores in combiners.items():
        r10 = [recall_at_k(ranked_ids((1 - w) * zscore(first.double()) + w * zscore(scores), rows, item_ids), dev)
               for w in WEIGHTS]
        best[name] = max(r10)
        print(f"{name:<36} " + " ".join(f"{r:.4f}" for r in r10), flush=True)
    print(f"best: {max(best, key=best.get)} {max(best.values()):.4f} (mean {best['mean (current)']:.4f})")

    # which review favours the top wrong item over the gold the most, by length rank and by stars
    gold = np.array([item_ids.index(q["item_id"]) for q in dev])
    in_pool = torch.from_numpy((rows == gold[:, None]).any(1))
    gold_col = torch.from_numpy((rows == gold[:, None]).argmax(1))
    order = torch.argsort(0.5 * zscore(first.double()) + 0.5 * zscore(combiners["mean (current)"]), 1, descending=True)
    top_wrong_col = torch.where(order[:, 0] == gold_col, order[:, 1], order[:, 0])
    at = lambda col: raw[torch.arange(len(dev)), col]  # (queries, reviews)
    blamed = (at(top_wrong_col) - at(gold_col)).argmax(1, keepdim=True)  # review preferring the wrong item most
    hit = torch.tensor([g in r[:10] for g, r in zip(gold, np.take_along_axis(rows, order.numpy(), 1))])
    length_rank = length.argsort(1).argsort(1)
    for label, mask in (("gold in top-10", hit & in_pool), ("gold missed (in pool)", ~hit & in_pool)):
        by_length = torch.bincount(length_rank[mask].gather(1, blamed[mask]).squeeze(1).long(), minlength=5).double()
        blamed_low = low[mask].gather(1, blamed[mask]).squeeze(1)
        print(f"{label:<22} n {int(mask.sum()):4d} | most-blamed review by length rank (shortest..longest): "
              + " ".join(f"{s:.0%}" for s in by_length / mask.sum()) + " (no effect = 20% each) | "
              f"is 1-2 stars {blamed_low.mean():.1%} vs {low[mask].mean():.1%} of their reviews")


if __name__ == "__main__":
    main()
