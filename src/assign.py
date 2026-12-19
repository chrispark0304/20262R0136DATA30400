"""METHODS #12: one query per item. train_gold gives each of its 20,000 queries a different item; if test was built the
same way, two test queries never share a gold item, so an item that is a confident pick for one query is less likely
for another. Soft enforcement over all queries of a split (Sinkhorn): P = softmax(fusion / T) over each query's
top-100, then alternately scale each item's total over all queries down to <= 1 and renormalize each query to 1;
rank by P. Dev has 2,000 queries against test's 19,858, so far fewer collisions: it understates the effect.
METHODS 27 options: --temperature auto (the T that maximizes the gold's softmax likelihood on dev), --none S (each
query keeps S of its mass on "the gold is not here", which no item capacity limits, so unsure queries push others
less), --iterations N, --cap-train / --cap-other (an item's capacity, train items vs the rest; Kaggle only). --halves
measures the others on crossfit.py's two 9,000-query out-of-fold halves, where collisions are close to test's (dev has too few).

Usage: python3 src/assign.py [--run fusion_logistic] [--temperature T|auto] [--test]    # CPU, seconds
       python3 src/assign.py --halves                                                    # CPU, minutes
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


def assign(rows, scores, temperature, iterations=ITERATIONS, none=0.0, capacity=None, fill=None):
    """rows/scores (Q, D) -> P (Q, D): each query's mass sums to 1 (with `none` of it on "not here"), each item's total
    over queries <= its capacity (1 unless given: an array over items), approximately; items in `fill` (bool over items)
    are also pushed up to their capacity, at most x3 per iteration"""
    p = np.exp((scores - scores.max(1, keepdims=True)) / temperature)
    p *= (1 - none) / p.sum(1, keepdims=True)
    slack = np.full((len(p), 1), none)
    cap = np.ones(rows.max() + 1) if capacity is None else capacity
    for _ in range(iterations):
        load = np.bincount(rows.ravel(), p.ravel(), minlength=len(cap))
        factor = cap / np.maximum(load, 1e-12)
        p *= (np.minimum(1, factor) if fill is None else np.where(fill, np.minimum(factor, 3.0), np.minimum(1, factor)))[rows]
        total = p.sum(1, keepdims=True) + slack
        p, slack = p / total, slack / total
    return p


def fit_temperature(scores, gold):
    """the T maximizing the mean log softmax(scores / T) of the gold, over queries whose gold is a candidate"""
    has = gold.any(1)
    def nll(t):
        z = scores[has] / t
        z = z - z.max(1, keepdims=True)
        return -(z[gold[has]] - np.log(np.exp(z).sum(1))).mean()
    return min(np.exp(np.linspace(np.log(0.05), np.log(10), 60)), key=nll)


def capacities(rows, has_train, cap_train, cap_other):
    """item capacity: cap_train for items with train reviews (memory), cap_other for the rest"""
    cap = np.full(rows.max() + 1, cap_other)
    cap[np.unique(rows[has_train])] = cap_train
    return cap


def weighted_recall(scores, seen, gold):
    """R@10, seen weighted SEEN_SHARE; gold: (Q, D) bool over the candidate rows"""
    hit = np.take_along_axis(gold, np.argsort(-scores, 1)[:, :TOP_K], 1).any(1)
    return SEEN_SHARE * hit[seen].mean() + (1 - SEEN_SHARE) * hit[~seen].mean()


def halves():
    """grid over the options on crossfit.py's out-of-fold halves (each tuned T fit on the other half)"""
    data = [np.load(SCORES_DIR / f"crossfit_oof{k}.npz") for k in (0, 1)]
    temps = [fit_temperature(d["fusion"], d["gold"]) for d in data]
    print(f"halves: {[len(d['gold']) for d in data]} queries; likelihood-fit T per half {[round(float(t), 3) for t in temps]}")
    base = [weighted_recall(d["fusion"], d["seen"], d["gold"]) for d in data]
    print(f"  no assignment: R@{TOP_K} {np.mean(base):.4f} ({base[0]:.4f} / {base[1]:.4f})")
    results = []
    # first grid (METHODS 27): none > 0 hurt, 300 iterations ~ 50, lower T better down to x0.5
    for scale in (0.15, 0.25, 0.35, 0.5, 0.7):
        for none in (0.0,):
            for iterations in (ITERATIONS,):
                # capacities not tuned here: in the halves gold is ~33% of memory items and ~12% of the rest, on test
                # ~45% and ~36%, so the halves would favor cutting both; try --cap-* on Kaggle only
                for cap_train, cap_other in ((1, 1),):
                    r = []
                    for k, d in enumerate(data):
                        t = temps[1 - k] * scale
                        cap = capacities(d["candidate_rows"], d["has_train"], cap_train, cap_other)
                        p = assign(d["candidate_rows"], d["fusion"], t, iterations, none, cap)
                        r.append(weighted_recall(p, d["seen"], d["gold"]))
                    results.append((np.mean(r), scale, none, iterations, cap_train, cap_other, r))
                    print(f"  T x{scale:<4} none {none:<5} iterations {iterations:<4} cap train/other {cap_train}/{cap_other}:"
                          f" R@{TOP_K} {np.mean(r):.4f} ({r[0]:.4f} / {r[1]:.4f})", flush=True)
    best = max(results, key=lambda r: r[0])
    print(f"best: T x{best[1]} (of the likelihood-fit T), none {best[2]}, iterations {best[3]}, cap train/other "
          f"{best[4]}/{best[5]}: R@{TOP_K} {best[0]:.4f} vs {np.mean(base):.4f} without assignment")


def top1_collisions(rows, scores):
    top1 = Counter(np.take_along_axis(rows, scores.argmax(1)[:, None], 1).ravel())
    return sum(n for n in top1.values() if n > 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="fusion_logistic", help="outputs/scores/RUN_{dev,test}.npz (key 'fusion')")
    parser.add_argument("--temperature", default="0.5", help="for --test: a number (picked on Kaggle, METHODS 12) or "
                        "auto (fit on dev, METHODS 27)")
    parser.add_argument("--none", type=float, default=0.0, help="mass each query keeps on 'not here' (METHODS 27)")
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--cap-train", type=float, default=1.0, help="capacity of items with train reviews")
    parser.add_argument("--cap-other", type=float, default=1.0, help="capacity of the other items")
    parser.add_argument("--pool", action="store_true", help="src/pool.py's candidates (METHODS 17)")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--halves", action="store_true", help="tune the options on crossfit.py's halves, then stop")
    args = parser.parse_args()
    if args.halves:
        return halves()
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
        temperature = (fit_temperature(scores, rows == gold) if args.temperature == "auto" else float(args.temperature))
        print(f"test temperature {temperature:.3g}" + (" (likelihood fit on dev)" if args.temperature == "auto" else ""))
        saved = np.load(SCORES_DIR / f"{args.run}_test{pool}.npz")
        rows, scores = saved["candidate_rows"], saved["fusion"]
        train_items = np.array([item_index[q["item_id"]] for q in train_gold])
        cap = capacities(rows, np.isin(rows, train_items), args.cap_train, args.cap_other)
        p = assign(rows, scores, temperature, args.iterations, args.none, cap)
        changed = (scores.argmax(1) != p.argmax(1)).mean()
        options = "".join(f"_{name}{value:g}" for name, value, default in (
            ("none", args.none, 0.0), ("it", args.iterations, ITERATIONS), ("ct", args.cap_train, 1.0),
            ("co", args.cap_other, 1.0)) if value != default)
        print(f"test {len(test)} queries: queries sharing a top-1 item {top1_collisions(rows, scores)} -> "
              f"{top1_collisions(rows, p)}, top-1 changed for {changed:.1%}")
        write_submission(test, ranked_ids(torch.from_numpy(p), rows, item_ids), item_ids,
                         OUT_DIR / f"assign_{args.run}_T{args.temperature}{options}{pool}.csv")


if __name__ == "__main__":
    main()
