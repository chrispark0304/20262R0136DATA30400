"""METHODS 30: two text-model-free features for learned_fusion.py --extra (CPU, minutes).

era_gap  : -|predicted review year of the item - median year of the query's reviews|. The year is predicted from the
           item's catalog text (stack of TF-IDF ridge, date of the 20 most similar train items, store mean), so items
           without train reviews get date evidence too. Fit on train items only; those get 5-fold out-of-fold values.
mem_bm25 : BM25 of the query against item text + the item's train reviews (memory).
mem_only : BM25 of the query against the train reviews alone (NaN for items without any).
Dev uses review_match.simulate_dev (dev items held out of every fit; seen queries keep 3 reviews, memory 2);
test uses all of train_gold as memory. Writes outputs/scores/{era_gap,mem_bm25,mem_only}_{dev,dev_pool,test_pool}.npz.

Usage: python3 src/era_memory.py
"""
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from data import OUT_DIR, SEED, item_text, load_all, split_dev
from knn import bm25_index
from learned_fusion import candidate_bm25
from rerank import SCORES_DIR
from review_match import simulate_dev

year = lambda reviews: np.median([r["timestamp"] for r in reviews]) / 86400e3 / 365.25 + 1970


def era_bases(V, store, fit, y, target, chunk=2000):
    """(len(target), 3) base predictions for target items from fit items: ridge, kNN-20 date, store mean"""
    ridge = Ridge(alpha=3.0).fit(V[fit], y).predict(V[target])
    knn = np.empty(len(target))
    for s in range(0, len(target), chunk):
        S = (V[target[s:s + chunk]] @ V[fit].T).toarray()
        k = np.argsort(-S, 1)[:, :20]
        w = np.take_along_axis(S, k, 1) ** 2 + 1e-9
        knn[s:s + chunk] = (y[k] * w).sum(1) / w.sum(1)
    by_store = defaultdict(list)
    for j, v in zip(fit, y):
        by_store[store[j]].append(v)
    mu = y.mean()
    shrunk = [(sum(by_store[store[j]]) + 3 * mu) / (len(by_store[store[j]]) + 3) if store[j] else mu for j in target]
    return np.stack([ridge, knn, np.array(shrunk)], 1)


def predict_era(V, store, fit, y):
    """predicted year of every catalog item; fit items get out-of-fold values; the stack is fit on those"""
    n = V.shape[0]
    base = np.empty((n, 3))
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(fit):
        base[fit[b]] = era_bases(V, store, fit[a], y[a], fit[b])
    rest = np.setdiff1d(np.arange(n), fit)
    base[rest] = era_bases(V, store, fit, y, rest)
    stack = Ridge(alpha=1.0).fit(base[fit], y)
    return stack.predict(base)


def write(split, rows, scores):
    for name, score in scores.items():
        np.savez(SCORES_DIR / f"{name}_{split}.npz", candidate_rows=rows, score=score)


def main():
    catalog, train_gold, test = load_all()
    train, dev = split_dev(train_gold)
    item_index = {item["item_id"]: j for j, item in enumerate(catalog)}
    V = TfidfVectorizer(min_df=3, max_features=200000, ngram_range=(1, 2), sublinear_tf=True).fit_transform(
        [f'{c["title"]} {c["store"]} {c["features"]} {c["description"]}' for c in catalog]).tocsr()
    store = [(c["store"] or "").strip().lower() for c in catalog]

    dev_queries, _, dev_memory = simulate_dev(dev, train, item_index)
    test_memory = {item_index[q["item_id"]]: q["reviews"] for q in train_gold}
    for label, queries, memory, fit_queries, splits in (("dev", dev_queries, dev_memory, train, ("dev", "dev_pool")),
                                                         ("test", test, test_memory, train_gold, ("test_pool",))):
        fit = np.array([item_index[q["item_id"]] for q in fit_queries])
        era = predict_era(V, store, fit, np.array([year(q["reviews"]) for q in fit_queries]))
        query_year = np.array([year(q["reviews"]) for q in queries])
        mem_text = [" ".join(r["text"] for r in memory.get(j, [])) for j in range(len(catalog))]
        with_memory = bm25_index([item_text(c) + " " + m for c, m in zip(catalog, mem_text)])
        memory_only = bm25_index([m or "_" for m in mem_text])
        for split in splits:
            cand = np.load(OUT_DIR / "candidates" / f"{split}.npz")["fused_idx"]
            rows = cand if split.endswith("_pool") else cand[:, :100]
            has = np.isin(rows, list(memory))
            write(split, rows, {"era_gap": -np.abs(era[rows] - query_year[:, None]),
                                "mem_bm25": candidate_bm25(with_memory, queries, rows).astype(float),
                                "mem_only": np.where(has, candidate_bm25(memory_only, queries, rows), np.nan)})
            print(f"{split}: {rows.shape}, {has.mean():.1%} of candidates have train reviews", flush=True)


if __name__ == "__main__":
    main()
