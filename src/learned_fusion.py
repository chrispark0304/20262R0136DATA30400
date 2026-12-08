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
    text: r2r mean / max, stage-2 top-50 only (as scored on test)
Test: fit on the whole dev simulation, writes outputs/fusion_<model>[+reviews].csv.

Usage: python3 src/learned_fusion.py [--per-review] [--test]    # CPU, minutes
"""
import argparse
import warnings

import numpy as np
import torch
from lightgbm import LGBMRanker
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import OUT_DIR, SEED, TOP_K, load_all, split_dev, write_submission
from rerank import SCORES_DIR, load_candidates, ranked_ids
from review_match import SEEN_SHARE, date_scores, simulate_dev

STAGE2, METHOD, W = "minilm6_per-review_lambda", "per-review mean", 0.5
R2R, TEXT_DEPTH, DEPTH = "r2r_minilm6_lambda", 50, 100
warnings.filterwarnings("ignore", "Mean of empty slice")
warnings.filterwarnings("ignore", "Degrees of freedom")


def z(x):
    return (x - np.nanmean(x, 1, keepdims=True)) / np.nanstd(x, 1, keepdims=True).clip(1e-6)


def lookup(idx, scores, rows):
    """score of each candidate in another ranked list: idx/scores (Q, L), rows (Q, D) -> (Q, D), NaN if absent"""
    order = np.argsort(idx, 1)
    sorted_idx = np.take_along_axis(idx, order, 1)
    pos = np.stack([np.searchsorted(a, r) for a, r in zip(sorted_idx, rows)]).clip(max=idx.shape[1] - 1)
    found = np.take_along_axis(sorted_idx, pos, 1) == rows
    return np.where(found, np.take_along_axis(np.take_along_axis(scores, order, 1), pos, 1), np.nan)


def features(split, queries, seen_queries, memory, r2r, per_review):
    """queries: full (stage 1/2, ratings); seen_queries: what date and text see (the dev simulation keeps 3 reviews
    for seen queries). -> rows (Q, D) in stage-2 order, feature names, X (Q, D, F)"""
    rows, _ = load_candidates(split, queries, "fused", DEPTH, (STAGE2, METHOD, W))
    cand = np.load(OUT_DIR / "candidates" / f"{split}.npz")
    fused_rows = cand["fused_idx"][:, :DEPTH]
    pos = lookup(fused_rows, np.broadcast_to(np.arange(DEPTH), fused_rows.shape), rows).astype(int)
    assert np.array_equal(np.take_along_axis(fused_rows, pos, 1), rows)
    reorder = lambda x: np.take_along_axis(x, pos.reshape(pos.shape + (1,) * (x.ndim - 2)), 1)
    stage2 = np.load(SCORES_DIR / f"{STAGE2}_{split}.npz")
    f = {"fused z": z(reorder(cand["fused_scores"][:, :DEPTH].astype(np.float64))), "fused rank": pos.astype(float),
         "bm25 z": z(lookup(cand["bm25_idx"], cand["bm25_scores"].astype(np.float64), rows)),
         "dense z": z(lookup(cand["dense_idx"], cand["dense_scores"].astype(np.float64), rows)),
         "ce mean z": z(reorder(stage2["per-review mean"].astype(np.float64))),
         "ce max z": z(reorder(stage2["per-review max"].astype(np.float64))),
         "stage-2 rank": np.broadcast_to(np.arange(DEPTH, dtype=float), rows.shape)}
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
    width = r2r["candidate_rows"].shape[1]
    assert np.array_equal(r2r["candidate_rows"], rows[:, :width]) and width >= TEXT_DEPTH
    for a in ("mean", "max"):
        f[f"r2r {a}"] = np.full(rows.shape, np.nan)
        f[f"r2r {a}"][:, :TEXT_DEPTH] = r2r[a][:, :TEXT_DEPTH]
    return rows, list(f), np.stack([np.broadcast_to(v, rows.shape) for v in f.values()], -1)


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
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    catalog, train_gold, test = load_all()
    train, dev = split_dev(train_gold)
    item_ids = [item["item_id"] for item in catalog]
    item_index = {item_id: j for j, item_id in enumerate(item_ids)}
    per_review = args.per_review

    queries, seen, memory = simulate_dev(dev, train, item_index)
    seen = seen.numpy()
    rows, names, X = features("dev", dev, queries, memory, np.load(SCORES_DIR / f"{R2R}_dev_sim.npz"), per_review)
    y = rows == np.array([item_index[q["item_id"]] for q in dev])[:, None]

    def recall(scores):
        hit = np.take_along_axis(y, np.argsort(-scores, 1)[:, :TOP_K], 1).any(1)
        return SEEN_SHARE * hit[seen].mean() + (1 - SEEN_SHARE) * hit[~seen].mean(), hit[seen].mean(), hit[~seen].mean()

    print(f"dev simulation {len(dev)} queries x {DEPTH} candidates, {len(names)} features; R@{TOP_K} overall / seen / unseen")
    print(f"  stage 2 alone              {'%.4f / %.4f / %.4f' % recall(-X[..., names.index('stage-2 rank')])}")
    folds = list(KFold(5, shuffle=True, random_state=SEED).split(X))
    for name, fit in MODELS.items():
        out_of_fold = np.zeros(y.shape)
        for fit_idx, eval_idx in folds:
            out_of_fold[eval_idx] = fit(X[fit_idx], y[fit_idx])[0](X[eval_idx])
        print(f"  {name:<26} {'%.4f / %.4f / %.4f' % recall(out_of_fold)}  (5-fold)", flush=True)
        weights = fit(X, y)[1]
        label = "coefficient (standardized)" if name == "logistic" else "gain share"
        print(f"    {label}: " + ", ".join(f"{n} {w:+.2f}" if name == "logistic" else f"{n} {w:.1%}"
                                       for n, w in sorted(zip(names, weights), key=lambda t: -abs(t[1]))))

    if args.test:
        memory = {item_index[q["item_id"]]: q["reviews"] for q in train_gold}
        test_rows, _, X_test = features("test", test, test, memory, np.load(SCORES_DIR / f"{R2R}_test.npz"), per_review)
        for name, fit in MODELS.items():
            scores = torch.from_numpy(fit(X, y)[0](X_test))
            write_submission(test, ranked_ids(scores, test_rows, item_ids), item_ids, OUT_DIR / f"fusion_{name}{'+reviews' if per_review else ''}.csv")


if __name__ == "__main__":
    main()
