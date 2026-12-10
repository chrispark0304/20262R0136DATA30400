"""METHODS 17: candidate pool with data features. Stage 1 keeps the fused top-100 by text alone, and the train-review
features (date, has train reviews) only re-rank inside it. Here a logistic regression over fused / BM25 / dense z,
fused rank, date and has-train re-orders each query's fused top-1000 (dev: 5-fold out of fold on the dev simulation;
test: fit on all of dev), and the pool = its top-BASE plus the items a soft one-query-per-item assignment (assign.py,
T=1) lifts into the top-BASE, filled up to WIDTH from the next ranks. Dev R@100 0.934 -> R@200 0.979 (see METHODS 17).
Writes outputs/candidates/{dev,test}_pool.npz with the keys of candidates.py (fused_idx = the pool in pool order,
fused_scores = their stage-1 fused scores); the later steps take it with --dev-candidates dev_pool /
--test-candidates test_pool (rerank.py) or --pool (review_match.py, learned_fusion.py, assign.py) and score only pairs
missing from their plain runs.

Usage: python3 src/pool.py    # CPU, a few minutes
"""
import numpy as np
from sklearn.model_selection import KFold

from assign import assign
from data import OUT_DIR, SEED, load_all, split_dev
from learned_fusion import fit_logistic, z
from rerank import lookup
from review_match import SEEN_SHARE, date_scores, simulate_dev

BASE, WIDTH, TEMPERATURE = 200, 215, 1.0


def pool_features(cand, queries, memory):
    rows = cand["fused_idx"].astype(np.int64)
    date = date_scores(queries, rows, memory).numpy()
    return rows, np.stack([z(cand["fused_scores"].astype(np.float64)),
                           z(lookup(cand["bm25_idx"], cand["bm25_scores"].astype(np.float64), rows)),
                           z(lookup(cand["dense_idx"], cand["dense_scores"].astype(np.float64), rows)),
                           date, (~np.isnan(date)).astype(float),
                           np.broadcast_to(np.log1p(np.arange(rows.shape[1])), rows.shape)], -1)


def pick(rows, scores):
    """-> (Q, WIDTH) positions into rows: top-BASE by score, then the assignment's new top-BASE items, then next ranks"""
    order = np.argsort(-scores, 1)
    lifted = np.argsort(-assign(rows, scores, TEMPERATURE), 1)[:, :BASE]
    out = []
    for q in range(len(rows)):
        picked = order[q, :BASE].tolist()
        taken = set(picked)
        for c in lifted[q].tolist() + order[q, BASE:].tolist():
            if len(picked) == WIDTH:
                break
            if c not in taken:
                taken.add(c)
                picked.append(c)
        out.append(picked)
    return np.array(out)


def save(split, cand, rows, positions):
    keep = {k: cand[k] for k in ("query_ids", "bm25_idx", "bm25_scores", "dense_idx", "dense_scores")}
    np.savez(OUT_DIR / "candidates" / f"{split}_pool.npz", **keep,
             fused_idx=np.take_along_axis(cand["fused_idx"], positions, 1),
             fused_scores=np.take_along_axis(cand["fused_scores"], positions, 1))


def main():
    catalog, train_gold, test = load_all()
    train, dev = split_dev(train_gold)
    item_index = {item["item_id"]: j for j, item in enumerate(catalog)}
    queries, seen, memory = simulate_dev(dev, train, item_index)
    seen = seen.numpy()
    cand = dict(np.load(OUT_DIR / "candidates" / "dev.npz"))
    rows, X = pool_features(cand, queries, memory)
    y = rows == np.array([item_index[q["item_id"]] for q in dev])[:, None]
    out_of_fold = np.zeros(y.shape)
    for fit_idx, eval_idx in KFold(5, shuffle=True, random_state=SEED).split(X):
        out_of_fold[eval_idx] = fit_logistic(X[fit_idx], y[fit_idx])[0](X[eval_idx])
    positions = pick(rows, out_of_fold)
    assert (np.sort(positions, 1)[:, 1:] != np.sort(positions, 1)[:, :-1]).all(), "an item twice in a pool"

    def recall(pos, k):
        hit = np.take_along_axis(y, pos[:, :k], 1).any(1)
        return SEEN_SHARE * hit[seen].mean() + (1 - SEEN_SHARE) * hit[~seen].mean()
    plain = np.broadcast_to(np.arange(rows.shape[1]), rows.shape)
    print("dev simulation, recall of the pool (0.4 seen + 0.6 unseen)")
    print(f"  stage 1 (text) R@100 {recall(plain, 100):.4f}  R@{WIDTH} {recall(plain, WIDTH):.4f}")
    print(f"  pool           R@100 {recall(positions, 100):.4f}  R@{WIDTH} {recall(positions, WIDTH):.4f}")
    save("dev", cand, rows, positions)

    model = fit_logistic(X, y)[0]
    cand = dict(np.load(OUT_DIR / "candidates" / "test.npz"))
    rows, X = pool_features(cand, test, {item_index[q["item_id"]]: q["reviews"] for q in train_gold})
    positions = pick(rows, model(X))
    kept = np.mean([len(set(a) & set(b)) for a, b in zip(np.take_along_axis(rows, positions, 1), rows[:, :100])])
    print(f"test: {WIDTH} candidates per query, {kept:.1f} of the plain top-100 kept")
    save("test", cand, rows, positions)


if __name__ == "__main__":
    main()
