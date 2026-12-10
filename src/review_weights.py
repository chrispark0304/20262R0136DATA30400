"""Dev: how should the 5 per-review cross-encoder scores be combined? The stage-2 mean gives every review the same say;
queries with a 1-2 star review gain half as much from stage 2 (+2.6-3.1 vs +6.3 points), and deep golds that rise have
one standout review (METHODS 7, rank shift). Scores dev once per review with a saved stage-2 checkpoint (~14 min on an
L4), then compares combiners at several cross-encoder weights, and reports which review (by length rank and by star
rating) most favours the top wrong item over the gold. Numbers only, no review text.
The raw (query, candidate, review) logits are saved as outputs/scores/<run>_reviews_<split>.npz (resumable parts) for
learned_fusion.py; --test also scores the test top-100 (~2h15m on an L4).

Usage (needs outputs/candidates/{dev,test}.npz):
    python3 src/review_weights.py --model checkpoints/rerank_minilm6_per-review_lambda [--test]
    python3 src/review_weights.py --model <any cross-encoder> --queries 40   # quick check, nothing saved
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from sentence_transformers.cross_encoder import CrossEncoder

from data import item_text, load_all, recall_at_k, split_dev
from rerank import SCORES_DIR, load_candidates, predict, ranked_ids, resumable_scores, save_scores, zscore

WEIGHTS = (0.3, 0.4, 0.5, 0.6, 0.7)


def review_pairs(queries, rows, texts):
    return [(r["text"], texts[j]) for q, row in zip(queries, rows) for j in row for r in q["reviews"]]


def review_scores(model, run, split, queries, rows, texts, batch_size):
    """-> (queries, depth, reviews) raw logits, resumable; saved as outputs/scores/<run>_reviews_<split>.npz"""
    path = SCORES_DIR / f"{run}_reviews_{split}.npz"
    if path.exists() and np.array_equal((saved := np.load(path))["candidate_rows"], rows):
        return torch.from_numpy(saved["raw"])
    scores = resumable_scores(f"{run}_reviews", split, queries, rows, lambda part_queries, part_rows, _need: {"raw": torch.from_numpy(
        predict(model(), review_pairs(part_queries, part_rows, texts), batch_size)).view(*part_rows.shape, -1)})
    save_scores(path, rows, scores)
    return scores["raw"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="checkpoints/rerank_minilm6_per-review_lambda")
    parser.add_argument("--test", action="store_true", help="also score the test top-100 per review (for learned_fusion.py)")
    parser.add_argument("--queries", type=int, help="only the first N dev queries (quick check)")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    catalog, train_gold, test = load_all()
    _, dev = split_dev(train_gold)
    item_ids = [item["item_id"] for item in catalog]
    texts = [item_text(item) for item in catalog]
    run = Path(args.model).name.removeprefix("rerank_")
    loaded = {}
    model = lambda: loaded.setdefault("m", CrossEncoder(args.model, num_labels=1, max_length=512))  # only if scoring
    rows, first = load_candidates("dev", dev, "fused", 100)
    if args.queries:
        dev, rows, first = dev[:args.queries], rows[:args.queries], first[:args.queries]
        raw = torch.from_numpy(predict(model(), review_pairs(dev, rows, texts), args.batch_size)).view(*rows.shape, -1)
    else:
        raw = review_scores(model, run, "dev", dev, rows, texts, args.batch_size)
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

    if args.test and not args.queries:  # after the dev report: this part takes ~2h15m
        test_rows, _ = load_candidates("test", test, "fused", 100)
        review_scores(model, run, "test", test, test_rows, texts, args.batch_size)


if __name__ == "__main__":
    main()
