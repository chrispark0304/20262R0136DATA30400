"""METHODS #8: learned fusion. Replaces review_match.py's hand-set final score
(z(stage 2) + gamma_date * max(0, date - tau) + gamma * max(0, text - tau)) with a model over (query, candidate)
features, so it can learn interactions (lean on the date only when stage 2 is unsure; rank, not gap). Trained on the
dev simulation (review_match.simulate_dev) with 5-fold query-level CV; train queries cannot be used, since the stage-2
and r2r models were trained on them (in-sample scores). Candidates: the fused top-100 in stage-2 order.
Models: logistic regression (baseline) and a shallow LightGBM LambdaRank.
Features (z = within the query's 100 candidates):
    stage 1: fused z, fused rank, bm25 z, dense z (NaN outside that list's top-1000)
    stage 2: per-review mean z, per-review max z, stage-2 rank
    per review (--per-review; needs outputs/scores/<stage2>_reviews_<split>.npz from review_weights.py): std over
        the 5 reviews, min z, 1-2 star x0.5 weighted mean z, the query's share of 1-2 star reviews
    date: date_scores, 1 / its rank among the candidates with train reviews, has train reviews
    context (METHODS 21): date minus the query's best date, has train reviews x the query's best date, the item's
        store named in the reviews, date likelihood ratio (train-review date density vs all review dates, 90-day bandwidth)
    text: r2r mean / max, stage-2 top-50 only (as scored on test)
    stage 3 (--stage3 RUN [--stage3-depth D]): that rerank.py run's per-review mean / max z over its candidates
        (the fusion's top-D, NaN below), so a weak stage-3 model gets a small weight instead of replacing the ranking
    expansion (--expansion FILE, METHODS 14): BM25 z over LLM-written item phrases alone, and over item text + phrases
    extra (--extra NAME, repeatable, METHODS 15): z of outputs/scores/NAME_<split>.npz's score (bm25_variants.py;
        crossfit = METHODS 24's first-level fusion)
Writes the scores as outputs/scores/fusion_<model><suffix>_{dev,test}.npz (fused order; dev = 5-fold out-of-fold), the
input ranking of a third stage (rerank.py --rerank-on fusion_logistic --rerank-on-method fusion --rerank-on-w 1.0).
Test: fit on the whole dev simulation, writes outputs/fusion_<model><suffix>.csv.

Usage: python3 src/learned_fusion.py [--per-review] [--stage3 RUN [--stage3-depth D]] [--expansion expansions/v1.json]
       [--extra bm25_stem] [--context] [--test]    # CPU, minutes
"""
import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import torch
from lightgbm import LGBMRanker
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from candidates import bm25_full_scores
from data import OUT_DIR, SEED, TOP_K, item_text, load_all, split_dev, write_submission
from knn import bm25_index
from rerank import SCORES_DIR, load_candidates, lookup, ranked_ids
from review_match import SEEN_SHARE, date_scores, simulate_dev

STAGE2, METHOD, W = "minilm6_per-review_lambda", "per-review mean", 0.5
DATE_BW, BACKGROUND_BW = 90, 60  # days: the likelihood ratio's item and background bandwidths
GENERIC_STORES = {"", "generic", "unknown", "na", "n a", "none", "amazon basics", "amazonbasics"}
R2R, TEXT_DEPTH, DEPTH = "r2r_minilm6_lambda", 50, 100
warnings.filterwarnings("ignore", "Mean of empty slice")
warnings.filterwarnings("ignore", "Degrees of freedom")


def z(x):
    return (x - np.nanmean(x, 1, keepdims=True)) / np.nanstd(x, 1, keepdims=True).clip(1e-6)


def expansion_indexes(catalog, path):
    """METHODS 14: BM25 indexes over each item's LLM phrases (items without any get an empty text)"""
    phrases = json.loads(Path(path).read_text())
    exp = [re.sub(r"\b(names|uses|with|problems):", " ", phrases.get(item["item_id"], "")) for item in catalog]  # v3 slot labels
    print(f"expansion {path}: {sum(map(bool, exp)):,} / {len(catalog):,} items have phrases")
    return {"exp bm25 z": bm25_index(exp),
            "item+exp bm25 z": bm25_index([item_text(item) + " " + e for item, e in zip(catalog, exp)])}


def candidate_bm25(retriever, queries, rows, chunk=1024):
    """BM25 of each query's candidate rows; chunked, since (queries, catalog) scores for test are ~4 GB"""
    return np.concatenate([np.take_along_axis(bm25_full_scores(retriever, queries[i:i + chunk]).numpy(),
                                              rows[i:i + chunk], 1) for i in range(0, len(queries), chunk)])


days = lambda reviews: np.array([r["timestamp"] for r in reviews]) / 86400e3
words = lambda text: re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def context_inputs(catalog, train_gold, test):
    """store names, and the density of all review dates (dates only, no text) smoothed over BACKGROUND_BW days"""
    stamps = np.concatenate([days(q["reviews"]) for q in train_gold + test])
    start = stamps.min() - 400
    counts = np.bincount((stamps - start).astype(int), minlength=int(stamps.max() - start) + 400).astype(float)
    kernel = np.exp(-0.5 * (np.arange(-4 * BACKGROUND_BW, 4 * BACKGROUND_BW + 1) / BACKGROUND_BW) ** 2)
    density = np.convolve(counts, kernel / kernel.sum(), "same") / counts.sum()
    return [words(item["store"]) for item in catalog], (start, density.clip(1e-9))


def context_features(queries, seen_queries, rows, memory, date, context):
    stores, (start, background) = context
    best = np.nanmax(np.where(np.isnan(date), -np.inf, date), 1, keepdims=True)  # the query's best date match
    named, ratio = np.zeros(rows.shape), np.full(rows.shape, np.nan)
    item_days = {j: days(reviews) for j, reviews in memory.items()}
    for i, (q, seen_q) in enumerate(zip(queries, seen_queries)):
        text = f" {words(' '.join(r['text'] for r in q['reviews']))} "
        query_days = days(seen_q["reviews"])
        base = background[np.clip((query_days - start).astype(int), 0, len(background) - 1)]
        for k, j in enumerate(rows[i]):
            named[i, k] = len(stores[j]) >= 3 and stores[j] not in GENERIC_STORES and f" {stores[j]} " in text
            if j in item_days:
                t = item_days[j]
                dens = np.exp(-0.5 * ((query_days[:, None] - t[None]) / DATE_BW) ** 2).sum(1) / (len(t) * DATE_BW * np.sqrt(2 * np.pi))
                ratio[i, k] = np.mean(np.log(dens + 1e-6 * base) - np.log(base))
    return {"date - query best": date - best, "has train x query best": np.where(np.isnan(date), 0.0, best),
            "store named": named, "date ratio": ratio}


def features(split, queries, seen_queries, memory, r2r, per_review, stage3=None, stage3_depth=None, expansion=None, extra=(),
             context=None):
    """queries: full (stage 1/2, ratings); seen_queries: what date and text see (the dev simulation keeps 3 reviews
    for seen queries). -> rows (Q, D) in stage-2 order, feature names, X (Q, D, F), pos (each row's fused rank - 1).
    A "<split>_pool" candidates file (src/pool.py) is used whole."""
    cand = np.load(OUT_DIR / "candidates" / f"{split}.npz")
    depth = cand["fused_idx"].shape[1] if split.endswith("_pool") else DEPTH
    rows, _ = load_candidates(split, queries, "fused", depth, (STAGE2, METHOD, W))
    fused_rows = cand["fused_idx"][:, :depth]
    pos = lookup(fused_rows, np.broadcast_to(np.arange(depth), fused_rows.shape), rows).astype(int)
    assert np.array_equal(np.take_along_axis(fused_rows, pos, 1), rows)
    reorder = lambda x: np.take_along_axis(x, pos.reshape(pos.shape + (1,) * (x.ndim - 2)), 1)
    stage2 = np.load(SCORES_DIR / f"{STAGE2}_{split}.npz")
    f = {"fused z": z(reorder(cand["fused_scores"][:, :depth].astype(np.float64))), "fused rank": pos.astype(float),
         "bm25 z": z(lookup(cand["bm25_idx"], cand["bm25_scores"].astype(np.float64), rows)),
         "dense z": z(lookup(cand["dense_idx"], cand["dense_scores"].astype(np.float64), rows)),
         "ce mean z": z(reorder(stage2["per-review mean"].astype(np.float64))),
         "ce max z": z(reorder(stage2["per-review max"].astype(np.float64))),
         "stage-2 rank": np.broadcast_to(np.arange(depth, dtype=float), rows.shape)}
    if per_review:
        saved = np.load(SCORES_DIR / f"{STAGE2}_reviews_{split}.npz")
        assert np.array_equal(saved["candidate_rows"], fused_rows)
        raw = reorder(saved["raw"].astype(np.float64))
        low = np.array([[r["rating"] <= 2 for r in q["reviews"]] for q in queries])
        weights = np.where(low, 0.5, 1.0) / np.where(low, 0.5, 1.0).sum(1, keepdims=True)
        f |= {"ce std": raw.std(-1), "ce min z": z(raw.min(-1)),
              "ce 1-2 star x0.5 z": z((raw * weights[:, None, :]).sum(-1)),
              "1-2 star share": np.broadcast_to(low.mean(1, keepdims=True), rows.shape)}
    date = date_scores(seen_queries, rows, memory).numpy()
    rank = np.argsort(np.argsort(-np.nan_to_num(date, nan=-np.inf), 1), 1) + 1.0
    f |= {"date": date, "date 1/rank": np.where(np.isnan(date), np.nan, 1 / rank),
          "has train reviews": (~np.isnan(date)).astype(float)}
    if context:
        f |= context_features(queries, seen_queries, rows, memory, date, context)
    for a in ("mean", "max") if r2r is not None else ():  # None: no r2r features (crossfit.py)
        width = r2r["candidate_rows"].shape[1]
        assert np.array_equal(r2r["candidate_rows"], rows[:, :width]) and width >= TEXT_DEPTH
        f[f"r2r {a}"] = np.full(rows.shape, np.nan)
        f[f"r2r {a}"][:, :TEXT_DEPTH] = r2r[a][:, :TEXT_DEPTH]
    for n, run in enumerate(stage3 or []):  # the first run keeps the feature names of the 14-feature fusion
        saved = np.load(SCORES_DIR / f"{run}_{split}.npz")
        rows3 = saved["candidate_rows"][:, :stage3_depth]  # the fusion's top-D, best first
        for method in [m for m in ("per-review mean", "per-review max", "concat") if m in saved.files]:
            name = f"stage 3 {method.split()[-1]} z" if n == 0 else f"{run} {method.split()[-1]} z"
            f[name] = lookup(rows3, z(saved[method][:, :stage3_depth].astype(np.float64)), rows)
    for name, retriever in (expansion or {}).items():  # full queries, like stage 1
        f[name] = z(candidate_bm25(retriever, queries, rows).astype(np.float64))
    for name in extra:
        saved = np.load(SCORES_DIR / f"{name}_{split}.npz")
        f[f"{name} z"] = lookup(saved["candidate_rows"], z(saved["score"].astype(np.float64)), rows)
    return rows, list(f), np.stack([np.broadcast_to(v, rows.shape) for v in f.values()], -1), pos


def save_fusion(path, rows, pos, scores):
    """stage-2-order rows / scores -> fused order, as rerank.load_candidates expects"""
    fused_rows, fused_scores = np.empty_like(rows), np.empty_like(scores)
    np.put_along_axis(fused_rows, pos, rows, 1)
    np.put_along_axis(fused_scores, pos, scores, 1)
    np.savez(path, candidate_rows=fused_rows, fusion=fused_scores)


def fit_logistic(X, y):
    fill = np.nanmin(X.reshape(-1, X.shape[-1]), 0)  # missing = worst value seen
    prep = lambda X: np.where(np.isnan(X), fill, X).reshape(-1, X.shape[-1])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(prep(X), y.reshape(-1))
    return lambda X: model.decision_function(prep(X)).reshape(X.shape[:2]), model[-1].coef_[0]


def fit_lgbm(X, y):
    model = LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=15,
                       min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                       importance_type="gain", random_state=SEED, verbose=-1,
                       n_jobs=1)  # one thread: with torch loaded, LightGBM's OpenMP segfaults on macOS; also deterministic
    model.fit(X.reshape(-1, X.shape[-1]), y.reshape(-1).astype(int), group=[X.shape[1]] * len(X))
    gain = model.feature_importances_
    return lambda X: model.predict(X.reshape(-1, X.shape[-1])).reshape(X.shape[:2]), gain / gain.sum()


MODELS = {"logistic": fit_logistic, "lgbm": fit_lgbm}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-review", action="store_true", help="add per-review features (review_weights.py scores)")
    parser.add_argument("--stage3", action="append", metavar="RUN",
                        help="add a rerank.py run's scores (outputs/scores/RUN_{dev,test}.npz); repeat for more runs")
    parser.add_argument("--stage3-depth", type=int, help="use its scores for the fusion's top-D only (default: all)")
    parser.add_argument("--expansion", metavar="FILE", help="add BM25 over LLM item phrases (expand_items.py output)")
    parser.add_argument("--extra", action="append", default=[], metavar="NAME", help="add bm25_variants.py scores")
    parser.add_argument("--pool", action="store_true", help="src/pool.py's candidates (METHODS 17)")
    parser.add_argument("--context", action="store_true", help="add the 4 context features (METHODS 21)")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    pool = "_pool" if args.pool else ""

    catalog, train_gold, test = load_all()
    expansion = expansion_indexes(catalog, args.expansion) if args.expansion else None
    train, dev = split_dev(train_gold)
    item_ids = [item["item_id"] for item in catalog]
    item_index = {item_id: j for j, item_id in enumerate(item_ids)}
    per_review = args.per_review
    stage3 = (args.stage3, args.stage3_depth)
    context = context_inputs(catalog, train_gold, test) if args.context else None
    suffix = ("+context" if context else "") + ("+reviews" if per_review else "") + "".join(f"+{run}" for run in args.stage3 or []) + (
        f"@{args.stage3_depth}" if args.stage3 and args.stage3_depth else "") + (
        f"+exp-{Path(args.expansion).stem}" if args.expansion else "") + "".join(f"+{name}" for name in args.extra)

    queries, seen, memory = simulate_dev(dev, train, item_index)
    seen = seen.numpy()
    rows, names, X, pos = features("dev" + pool, dev, queries, memory, np.load(SCORES_DIR / f"{R2R}_dev_sim{pool}.npz"), per_review,
                                   *stage3, expansion, args.extra, context)
    y = rows == np.array([item_index[q["item_id"]] for q in dev])[:, None]

    def recall(scores):
        hit = np.take_along_axis(y, np.argsort(-scores, 1)[:, :TOP_K], 1).any(1)
        return SEEN_SHARE * hit[seen].mean() + (1 - SEEN_SHARE) * hit[~seen].mean(), hit[seen].mean(), hit[~seen].mean()

    print(f"dev simulation {len(dev)} queries x {X.shape[1]} candidates, {len(names)} features; R@{TOP_K} overall / seen / unseen")
    print(f"  stage 2 alone              {'%.4f / %.4f / %.4f' % recall(-X[..., names.index('stage-2 rank')])}")
    folds = list(KFold(5, shuffle=True, random_state=SEED).split(X))
    dev_scores = {}
    for name, fit in MODELS.items():
        out_of_fold = dev_scores[name] = np.zeros(y.shape)
        for fit_idx, eval_idx in folds:
            out_of_fold[eval_idx] = fit(X[fit_idx], y[fit_idx])[0](X[eval_idx])
        print(f"  {name:<26} {'%.4f / %.4f / %.4f' % recall(out_of_fold)}  (5-fold)", flush=True)
        save_fusion(SCORES_DIR / f"fusion_{name}{suffix}_dev{pool}.npz", rows, pos, out_of_fold)
        weights = fit(X, y)[1]
        label = "coefficient (standardized)" if name == "logistic" else "gain share"
        print(f"    {label}: " + ", ".join(f"{n} {w:+.2f}" if name == "logistic" else f"{n} {w:.1%}"
                                       for n, w in sorted(zip(names, weights), key=lambda t: -abs(t[1]))))
    ensemble = sum(z(v) for v in dev_scores.values())  # METHODS 30: model families err differently; z-sum per query
    print(f"  {'ens (z logistic + z lgbm)':<26} {'%.4f / %.4f / %.4f' % recall(ensemble)}  (5-fold)", flush=True)
    save_fusion(SCORES_DIR / f"fusion_ens{suffix}_dev{pool}.npz", rows, pos, ensemble)

    if args.test:
        memory = {item_index[q["item_id"]]: q["reviews"] for q in train_gold}
        test_rows, _, X_test, test_pos = features("test" + pool, test, test, memory, np.load(SCORES_DIR / f"{R2R}_test{pool}.npz"),
                                                  per_review, *stage3, expansion, args.extra, context)
        test_scores = {name: fit(X, y)[0](X_test) for name, fit in MODELS.items()}
        test_scores["ens"] = sum(z(v) for v in test_scores.values())
        for name, scores in test_scores.items():
            save_fusion(SCORES_DIR / f"fusion_{name}{suffix}_test{pool}.npz", test_rows, test_pos, scores)
            write_submission(test, ranked_ids(torch.from_numpy(scores), test_rows, item_ids), item_ids,
                             OUT_DIR / f"fusion_{name}{suffix}{pool}.csv")


if __name__ == "__main__":
    main()
