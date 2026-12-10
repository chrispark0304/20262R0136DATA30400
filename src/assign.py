"""METHODS #12: one query per item. train_gold gives each of its 20,000 queries a different item; if test was built the
same way, two test queries never share a gold item, so an item that is a confident pick for one query is less likely
for another. Soft enforcement over all queries of a split (Sinkhorn): P = softmax(fusion / T) over each query's
top-100, then alternately scale each item's total over all queries down to <= 1 and renormalize each query to 1;
rank by P. Dev has 2,000 queries against test's 19,858, so far fewer collisions: it understates the effect.

Usage: python3 src/assign.py [--run fusion_logistic] [--temperature T] [--test]    # CPU, seconds
"""
import argparse
from collections import Counter

import numpy as np
import torch

from data import OUT_DIR, TOP_K, load_all, split_dev, write_submission
from rerank import SCORES_DIR, ranked_ids
from review_match import SEEN_SHARE, simulate_dev

TEMPERATURES = (0.25, 0.5, 1.0, 2.0, 4.0)
ITERATIONS = 50


def assign(rows, scores, temperature):
    """rows/scores (Q, D) -> P (Q, D): rows sum to 1, each item's total over queries <= 1 (approximately)"""
    p = np.exp((scores - scores.max(1, keepdims=True)) / temperature)
    p /= p.sum(1, keepdims=True)
    for _ in range(ITERATIONS):
        load = np.bincount(rows.ravel(), p.ravel(), minlength=rows.max() + 1)
        p /= np.maximum(load, 1)[rows]
        p /= p.sum(1, keepdims=True)
    return p


def top1_collisions(rows, scores):
    top1 = Counter(np.take_along_axis(rows, scores.argmax(1)[:, None], 1).ravel())
    return sum(n for n in top1.values() if n > 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="fusion_logistic", help="outputs/scores/RUN_{dev,test}.npz (key 'fusion')")
    parser.add_argument("--temperature", type=float, default=0.5, help="for --test (picked on Kaggle, see METHODS 12)")
    parser.add_argument("--pool", action="store_true", help="src/pool.py's candidates (METHODS 17)")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    pool = "_pool" if args.pool else ""

    catalog, train_gold, test = load_all()
    train, dev = split_dev(train_gold)
    item_ids = [item["item_id"] for item in catalog]
    item_index = {item_id: j for j, item_id in enumerate(item_ids)}
    seen = simulate_dev(dev, train, item_index)[1].numpy()
    gold = np.array([item_index[q["item_id"]] for q in dev])[:, None]
    saved = np.load(SCORES_DIR / f"{args.run}_dev{pool}.npz")
    rows, scores = saved["candidate_rows"], saved["fusion"]

    def recall(s):
        hit = (np.take_along_axis(rows, np.argsort(-s, 1)[:, :TOP_K], 1) == gold).any(1)
        return SEEN_SHARE * hit[seen].mean() + (1 - SEEN_SHARE) * hit[~seen].mean(), hit[seen].mean(), hit[~seen].mean()

    print(f"dev {len(dev)} queries, {args.run}; R@{TOP_K} overall / seen / unseen, queries sharing a top-1 item")
    print(f"  as is          {'%.4f / %.4f / %.4f' % recall(scores)}  {top1_collisions(rows, scores)}")
    for t in TEMPERATURES:
        p = assign(rows, scores, t)
        print(f"  assign T={t:<5} {'%.4f / %.4f / %.4f' % recall(p)}  {top1_collisions(rows, p)}", flush=True)

    if args.test:
        saved = np.load(SCORES_DIR / f"{args.run}_test{pool}.npz")
        rows, scores = saved["candidate_rows"], saved["fusion"]
        p = assign(rows, scores, args.temperature)
        changed = (scores.argmax(1) != p.argmax(1)).mean()
        print(f"test {len(test)} queries: queries sharing a top-1 item {top1_collisions(rows, scores)} -> "
              f"{top1_collisions(rows, p)}, top-1 changed for {changed:.1%}")
        write_submission(test, ranked_ids(torch.from_numpy(p), rows, item_ids), item_ids,
                         OUT_DIR / f"assign_{args.run}_T{args.temperature:g}{pool}.csv")


if __name__ == "__main__":
    main()
