"""METHODS #10: category tree. Train queries carry a 4-level category path (500 leaves, data/category_taxonomy.txt);
catalog items and test queries do not, so both sides get a predicted leaf distribution:
    query : 5 reviews -> leaf probabilities (TF-IDF + logistic regression by SGD, trained on train queries)
    item  : item text -> leaf probabilities (trained on the train-gold items; those items get 5-fold out-of-fold
            predictions, so every catalog item's probabilities are held-out predictions)
Tree match of (query, item) at level l = sum over the level-l nodes of P_query(node) * P_item(node), node probability =
sum of its leaves (same parent, different leaf -> partial credit). Level 4 = leaves, "sum" = all four levels added.
Reports classifier accuracy on dev, then dev R@10 of  base + gamma * z(match)  over the top-100 candidates, where
base = z(fused first stage), or the stage-2 mix (1 - w) z(first) + w z(cross-encoder) with --scores.
--test: refit on all train_gold, apply the best dev (level, gamma) to test, write outputs/category_<base>.csv.

Usage (needs outputs/candidates/{dev,test}.npz from src/candidates.py):
    python3 src/category.py                                          # on the fused first stage
    python3 src/category.py --scores minilm6_per-review_lambda --test  # on stage 2 (outputs/scores/<name>_{dev,test}.npz)
"""
import argparse

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import StratifiedKFold

from data import (DATA_DIR, OUT_DIR, SEED, item_text, load_all, query_text, recall_at_k, set_seed, split_dev,
                  write_submission)

LEVELS = (1, 2, 3, 4)
GAMMAS = (0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5)
DEPTH = 100


def zscore(scores):
    return (scores - scores.mean(1, keepdims=True)) / scores.std(1, keepdims=True).clip(1e-6)


def leaf_probs(train_texts, train_labels, predict_texts, leaves):
    """-> (len(predict_texts), len(leaves)) probabilities, columns in `leaves` order."""
    vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2), max_features=300_000)
    model = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=15, tol=None, random_state=SEED, n_jobs=-1)
    model.fit(vectorizer.fit_transform(train_texts), train_labels)
    assert list(model.classes_) == leaves, "every leaf must appear in the training labels"
    return model.predict_proba(vectorizer.transform(predict_texts)).astype(np.float32)


def item_leaf_probs(catalog, labeled, leaves):
    """labeled: {catalog index: leaf}. Labeled items: 5-fold out-of-fold; the rest: model fit on all labeled."""
    texts = [item_text(item) for item in catalog]
    known = np.array(sorted(labeled))
    labels = np.array([labeled[j] for j in known])
    rest = np.setdiff1d(np.arange(len(catalog)), known)
    probs = np.zeros((len(catalog), len(leaves)), dtype=np.float32)
    probs[rest] = leaf_probs([texts[j] for j in known], labels, [texts[j] for j in rest], leaves)
    for fit, held in StratifiedKFold(5, shuffle=True, random_state=SEED).split(known, labels):
        probs[known[held]] = leaf_probs([texts[j] for j in known[fit]], labels[fit],
                                        [texts[j] for j in known[held]], leaves)
    return probs


def ancestors(leaves, level):
    """(leaves, nodes at level) 0/1 matrix: leaf -> its ancestor at that level."""
    nodes = sorted({" > ".join(leaf.split(" > ")[:level]) for leaf in leaves})
    column = {node: c for c, node in enumerate(nodes)}
    matrix = np.zeros((len(leaves), len(nodes)), dtype=np.float32)
    for r, leaf in enumerate(leaves):
        matrix[r, column[" > ".join(leaf.split(" > ")[:level])]] = 1
    return matrix


def tree_match(query_probs, item_probs, rows, leaves):
    """-> {level: (queries, depth) match}, plus "sum" of the four levels."""
    match = {}
    for level in LEVELS:
        to_level = ancestors(leaves, level)
        q, i = query_probs @ to_level, item_probs @ to_level
        match[level] = np.concatenate([np.einsum("qn,qkn->qk", q[s:s + 500], i[rows[s:s + 500]])
                                       for s in range(0, len(rows), 500)])
    match["sum"] = sum(match[level] for level in LEVELS)
    return match


def accuracy(name, probs, gold_leaves, leaves):
    gold = np.array([leaves.index(leaf) for leaf in gold_leaves])
    top = np.argsort(-probs, 1)[:, :10]
    line = [f"leaf top-1 {(top[:, 0] == gold).mean():.3f}", f"top-5 {(top[:, :5] == gold[:, None]).any(1).mean():.3f}",
            f"top-10 {(top == gold[:, None]).any(1).mean():.3f}"]
    for level in (3, 2, 1):
        to_level = ancestors(leaves, level)
        line.append(f"level-{level} top-1 {((probs @ to_level).argmax(1) == (to_level[gold]).argmax(1)).mean():.3f}")
    print(f"{name} classifier on dev: " + ", ".join(line), flush=True)


def base_scores(split, queries, args):
    candidates = np.load(OUT_DIR / "candidates" / f"{split}.npz")
    assert candidates["query_ids"].tolist() == [q["query_id"] for q in queries], split
    rows, first = candidates["fused_idx"][:, :DEPTH], candidates["fused_scores"][:, :DEPTH].astype(np.float64)
    if not args.scores:
        return rows, zscore(first)
    saved = np.load(OUT_DIR / "scores" / f"{args.scores}_{split}.npz")
    assert np.array_equal(saved["candidate_rows"], rows), "scores of other candidates"
    return rows, (1 - args.w) * zscore(first) + args.w * zscore(saved[args.method].astype(np.float64))


def ranked(scores, rows, item_ids):
    return [[item_ids[j] for j in row[order]] for row, order in zip(rows, np.argsort(-scores, 1))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", help="stage-2 run name (outputs/scores/<name>_{dev,test}.npz); default: fused")
    parser.add_argument("--method", default="per-review mean")
    parser.add_argument("--w", type=float, default=0.5, help="cross-encoder weight in the stage-2 mix")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    set_seed()
    catalog, train_gold, test = load_all()
    train, dev = split_dev(train_gold)
    item_ids = [item["item_id"] for item in catalog]
    index = {item_id: j for j, item_id in enumerate(item_ids)}
    leaves = sorted(line.strip() for line in (DATA_DIR / "category_taxonomy.txt").open() if line.strip())

    # dev: everything fit without the dev queries and their gold items
    query_probs = leaf_probs([query_text(q) for q in train], [q["category_path"] for q in train],
                             [query_text(q) for q in dev], leaves)
    item_probs = item_leaf_probs(catalog, {index[q["item_id"]]: q["category_path"] for q in train}, leaves)
    dev_leaves = [q["category_path"] for q in dev]
    accuracy("query", query_probs, dev_leaves, leaves)
    accuracy("item ", item_probs[[index[q["item_id"]] for q in dev]], dev_leaves, leaves)

    base_name = args.scores or "fused"
    rows, base = base_scores("dev", dev, args)
    match = tree_match(query_probs, item_probs, rows, leaves)
    best = (recall_at_k(ranked(base, rows, item_ids), dev), None, 0)
    print(f"[{base_name}] dev R@10 without category {best[0]:.4f}", flush=True)
    for level, level_match in match.items():
        line = []
        for gamma in GAMMAS[1:]:
            r10 = recall_at_k(ranked(base + gamma * zscore(level_match), rows, item_ids), dev)
            line.append(f"{gamma}:{r10:.4f}")
            best = max(best, (r10, level, gamma), key=lambda b: b[0])
        print(f"  level {level}: R@10 by gamma  " + " ".join(line), flush=True)
    print(f"best on dev: level {best[1]}, gamma {best[2]}, R@10 {best[0]:.4f}", flush=True)

    if args.test and best[1] is not None:
        query_probs = leaf_probs([query_text(q) for q in train_gold], [q["category_path"] for q in train_gold],
                                 [query_text(q) for q in test], leaves)
        item_probs = item_leaf_probs(catalog, {index[q["item_id"]]: q["category_path"] for q in train_gold}, leaves)
        rows, base = base_scores("test", test, args)
        scores = base + best[2] * zscore(tree_match(query_probs, item_probs, rows, leaves)[best[1]])
        write_submission(test, ranked(scores, rows, item_ids), item_ids, OUT_DIR / f"category_{base_name}.csv")


if __name__ == "__main__":
    main()
