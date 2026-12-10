"""METHODS #15: two lexical variants as learned-fusion features, no LLM (src/learned_fusion.py --extra NAME).
    bm25_stem: BM25 with Snowball-stemmed tokens on both sides ("heating"/"heated" -> "heat"; stage 1 has no stemming)
    bm25_rm3:  pseudo-relevance feedback (RM3-style). The query's stage-2 top-10 items give P(t|R) = mean of tf/length;
               its 20 strongest terms that are not already in the query become a second, weighted query, scored by
               BM25 against each candidate. The plain-query part is left to the existing "bm25 z" feature.
Scores only each query's fused top-100 (the fusion's candidates); writes outputs/scores/<name>_{dev,test}.npz with
candidate_rows (stage-2 order) and score. Dev uses the full 5-review queries, as stage 1 does. CPU, minutes.

Usage: python3 src/bm25_variants.py
"""
from functools import lru_cache

import numpy as np
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import CountVectorizer

from data import item_text, load_all, query_text, split_dev
from learned_fusion import DEPTH, METHOD, STAGE2, W
from rerank import SCORES_DIR, load_candidates

K1, B = 1.5, 0.75  # as stage 1 (bm25s defaults)
FEEDBACK_DOCS, FEEDBACK_TERMS = 10, 20


def bm25_weights(counts):
    """(items, vocab) counts -> BM25 term weights, Lucene idf as bm25s"""
    w = counts.tocsr().astype(np.float64)
    lengths = np.asarray(w.sum(1)).ravel()
    df = np.bincount(w.indices, minlength=w.shape[1])
    idf = np.log(1 + (w.shape[0] - df + 0.5) / (df + 0.5))
    norm = np.repeat(K1 * (1 - B + B * lengths / lengths.mean()), np.diff(w.indptr))
    w.data = idf[w.indices] * w.data * (K1 + 1) / (w.data + norm)
    return w


def main():
    catalog, train_gold, test = load_all()
    _, dev = split_dev(train_gold)
    items = [item_text(item) for item in catalog]
    splits = {"dev": dev, "test": test}
    rows = {split: np.asarray(load_candidates(split, queries, "fused", DEPTH, (STAGE2, METHOD, W))[0])
            for split, queries in splits.items()}

    stem = lru_cache(None)(SnowballStemmer("english").stem)
    plain = CountVectorizer(stop_words="english")
    analyze = plain.build_analyzer()
    stemmed = CountVectorizer(analyzer=lambda text: [stem(t) for t in analyze(text)])
    for name, vectorizer in (("bm25_stem", stemmed), ("bm25_rm3", plain)):
        counts = vectorizer.fit_transform(items)
        weights = bm25_weights(counts)
        p_t = counts.multiply(1 / np.maximum(counts.sum(1), 1)).tocsr()  # P(t|d), for rm3
        print(f"{name}: vocabulary {counts.shape[1]:,}", flush=True)
        for split, queries in splits.items():
            q = vectorizer.transform([query_text(x) for x in queries])
            if name == "bm25_stem":
                s = np.stack([(weights[r] @ (qi > 0).T).toarray().ravel() for r, qi in zip(rows[split], q)])
            else:
                s = np.empty(rows[split].shape)
                for i, (r, qi) in enumerate(zip(rows[split], q)):
                    relevance = np.asarray(p_t[r[:FEEDBACK_DOCS]].mean(0)).ravel()
                    relevance[qi.indices] = 0  # new terms only
                    top = np.argpartition(-relevance, FEEDBACK_TERMS)[:FEEDBACK_TERMS]
                    expansion = np.zeros(counts.shape[1])
                    expansion[top] = relevance[top] / max(relevance[top].sum(), 1e-12)
                    s[i] = weights[r] @ expansion
            np.savez(SCORES_DIR / f"{name}_{split}.npz", candidate_rows=rows[split], score=s.astype(np.float32))
            print(f"  {split}: {s.shape} -> {SCORES_DIR / f'{name}_{split}.npz'}", flush=True)


if __name__ == "__main__":
    main()
