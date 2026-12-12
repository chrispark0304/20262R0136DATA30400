"""METHODS 24: cross-fitting, so the fusion can learn from the 18,000 train queries instead of only the 2,000 dev ones.
The stage-1 dense model and the stage-2 cross-encoder were trained on the train queries, so their train scores are
in-sample. Here the train split is halved: e5 and MiniLM are fine-tuned on one half with the production settings
(dense.py --model e5 --train; rerank.py --train --loss lambda --query-form per-review), and they retrieve and score the
other half, which they have not seen (split crossfit0 / crossfit1). The production models, and every dev / test score,
stay as they are.
Then (CPU) a first-level LightGBM fusion is fit on the 18,000 cross-fitted queries (the 16 features without r2r, each
half simulated seen / unseen like dev, its memory = the train items outside that half) and scores the plain top-100
of dev and test: outputs/scores/crossfit_{dev,test,dev_pool,test_pool}.npz. The usual fusion takes that score as one
more feature (learned_fusion.py --extra crossfit), fit on dev as before, so r2r and stage 3 stay in it.
Each step skips work whose output exists (rerun after a dropped runtime). The fusion step also writes each half's
out-of-fold first-level scores (fit on the other half), 9,000-query sets for tuning the assignment (assign.py --halves).

Usage: python3 src/crossfit.py --smoke     # GPU, minutes: 64 + 50 queries of fold 0, then deletes them
       python3 src/crossfit.py             # GPU, hours: both folds, then the fusion step
       python3 src/crossfit.py --fusion    # CPU only: the fusion step
       python3 src/crossfit.py --gpu-only  # both folds, no fusion step (e.g. on another GPU machine; then copy
                                           # outputs/candidates/crossfit{0,1}.npz, outputs/scores/*_crossfit{0,1}.npz)
"""
import argparse
import random
import shutil
from argparse import Namespace

import bm25s
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from candidates import split_candidates
from data import OUT_DIR, ROOT, SEED, TOP_K, item_text, load_all, set_seed, split_dev
from dense import MODELS, encode_items, encode_queries
from dense import fine_tune as fine_tune_dense
from learned_fusion import DEPTH, METHOD, STAGE2, W, context_inputs, features, fit_lgbm
from rerank import RERANKERS, SCORES_DIR, fine_tune, load_candidates, rerank_scores, resumable_scores, save_scores
from review_match import SEEN_SHARE, simulate_dev

ALPHA = 0.1  # candidates.py's BM25 weight
DENSE = Namespace(max_len=512, epochs=1, batch_size=32, lr=2e-5, split_reviews=False)  # dense.py defaults
RERANK = Namespace(query_form="per-review", loss="lambda", negatives=15, train_batch=16, epochs=1, lr=2e-5)  # rerank.py


def halves(train):
    order = list(range(len(train)))
    random.Random(SEED).shuffle(order)
    return [train[i] for i in order[0::2]], [train[i] for i in order[1::2]]


def gpu_fold(fold, fit, held, catalog, train, retriever, tag=""):
    """models trained on fit -> candidates and stage-2 scores of held, as split crossfit<fold>"""
    split = f"crossfit{fold}{tag}"
    item_index = {item["item_id"]: j for j, item in enumerate(catalog)}
    _, query_prefix, doc_prefix = MODELS["e5"]
    dense_dir = ROOT / "checkpoints" / f"dense_e5_ft_{split}"
    if not dense_dir.exists():
        set_seed()
        model = SentenceTransformer(MODELS["e5"][0])
        fine_tune_dense(model, fit, {item["item_id"]: item for item in catalog}, query_prefix, doc_prefix, DENSE, dense_dir)
        model.save(str(dense_dir))
    candidates_path = OUT_DIR / "candidates" / f"{split}.npz"
    if not candidates_path.exists():
        model = SentenceTransformer(str(dense_dir))
        found = split_candidates(retriever, held, encode_queries(model, held, query_prefix, DENSE),
                                 encode_items(model, catalog, doc_prefix, DENSE), ALPHA)
        np.savez(candidates_path, query_ids=np.array([q["query_id"] for q in held]), **found)
    found = np.load(candidates_path)
    gold = np.array([item_index[q["item_id"]] for q in held])
    print(f"{split}: fused R@10 {np.mean((found['fused_idx'][:, :10] == gold[:, None]).any(1)):.4f}  "
          f"R@100 {np.mean((found['fused_idx'][:, :DEPTH] == gold[:, None]).any(1)):.4f}  (dev: ~0.63 / ~0.93)", flush=True)

    rerank_dir = ROOT / "checkpoints" / f"rerank_{STAGE2}_{split}"
    item_texts = [item_text(item) for item in catalog]
    if not rerank_dir.exists():
        set_seed()
        model = CrossEncoder(RERANKERS["minilm6"], num_labels=1, max_length=512)
        rows = load_candidates("train", train, "fused", DEPTH)[0]  # negatives as in production (rerank.py --train)
        at = {q["query_id"]: i for i, q in enumerate(train)}
        fine_tune(model, fit, rows[[at[q["query_id"]] for q in fit]], item_index, item_texts, RERANK, rerank_dir)
    scores_path = SCORES_DIR / f"{STAGE2}_{split}.npz"  # the name features() reads for any split
    if not scores_path.exists():
        model = CrossEncoder(str(rerank_dir), num_labels=1, max_length=512)
        rows = found["fused_idx"][:, :DEPTH]
        scores = resumable_scores(f"{STAGE2}_{split}", split, held, rows, lambda part_queries, part_rows, need: rerank_scores(
            model, part_queries, part_rows, item_texts, RERANK.query_form, 128, need))
        save_scores(scores_path, rows, scores)
    rows, mixed = load_candidates(split, held, "fused", DEPTH, (STAGE2, METHOD, W))
    print(f"{split}: stage 2 (w {W}) R@10 {np.mean((rows[:, :10] == gold[:, None]).any(1)):.4f}  (dev: ~0.70)", flush=True)
    return split


def fusion(catalog, train_gold, test, train, dev, folds):
    item_index = {item["item_id"]: j for j, item in enumerate(catalog)}
    context = context_inputs(catalog, train_gold, test)
    Xs, ys, halves = [], [], []
    for fold, held in enumerate(folds):
        held_ids = {q["query_id"] for q in held}
        queries, seen, memory = simulate_dev(held, [q for q in train_gold if q["query_id"] not in held_ids], item_index)
        rows, names, X, _ = features(f"crossfit{fold}", held, queries, memory, None, False, context=context)
        Xs.append(X)
        ys.append(rows == np.array([item_index[q["item_id"]] for q in held])[:, None])
        halves.append((rows, seen.numpy()))
    # out-of-fold scores of each half (fit on the other half), test-sized sets for tuning the assignment (assign.py --halves)
    for fold, (rows, seen) in enumerate(halves):
        other = 1 - fold
        np.savez(SCORES_DIR / f"crossfit_oof{fold}.npz", candidate_rows=rows, fusion=fit_lgbm(Xs[other], ys[other])[0](Xs[fold]),
                 gold=ys[fold], seen=seen, has_train=Xs[fold][..., names.index("has train reviews")] > 0)
    print("saved outputs/scores/crossfit_oof{0,1}.npz: assign.py --halves", flush=True)
    X, y = np.concatenate(Xs), np.concatenate(ys)
    print(f"first-level fusion: {len(X):,} cross-fitted queries x {X.shape[1]}, {len(names)} features (no r2r)", flush=True)
    model = fit_lgbm(X, y)[0]

    queries, seen, memory = simulate_dev(dev, train, item_index)
    seen = seen.numpy()
    rows, _, X_dev, _ = features("dev", dev, queries, memory, None, False, context=context)
    y_dev = rows == np.array([item_index[q["item_id"]] for q in dev])[:, None]
    hit = np.take_along_axis(y_dev, np.argsort(-model(X_dev), 1)[:, :TOP_K], 1).any(1)
    print(f"  dev R@{TOP_K} of the first level alone {SEEN_SHARE * hit[seen].mean() + (1 - SEEN_SHARE) * hit[~seen].mean():.4f}"
          f" (seen {hit[seen].mean():.4f} / unseen {hit[~seen].mean():.4f}); compare: learned_fusion.py --context, lgbm,"
          f" fit on dev itself", flush=True)
    full_memory = {item_index[q["item_id"]]: q["reviews"] for q in train_gold}
    test_rows, _, X_test, _ = features("test", test, test, full_memory, None, False, context=context)
    for split, split_rows, split_X in (("dev", rows, X_dev), ("test", test_rows, X_test)):
        for name in (split, f"{split}_pool"):  # plain top-100 scores; learned_fusion looks them up in the pool rows
            np.savez(SCORES_DIR / f"crossfit_{name}.npz", candidate_rows=split_rows, score=model(split_X))
    print("saved outputs/scores/crossfit_{dev,test}[_pool].npz: learned_fusion.py --extra crossfit", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="fold 0 on 64 + 50 queries, outputs deleted after")
    parser.add_argument("--fusion", action="store_true", help="only the CPU fusion step (both folds scored)")
    parser.add_argument("--gpu-only", action="store_true", help="both folds, without the fusion step")
    args = parser.parse_args()
    catalog, train_gold, test = load_all()
    train, dev = split_dev(train_gold)
    folds = halves(train)
    if not args.fusion:
        retriever = bm25s.BM25()
        retriever.index(bm25s.tokenize([item_text(item) for item in catalog], stopwords="en", show_progress=False),
                        show_progress=False)
        if args.smoke:
            split = gpu_fold(0, folds[1][:64], folds[0][:50], catalog, train, retriever, "_smoke")
            for path in [ROOT / "checkpoints" / f"dense_e5_ft_{split}", ROOT / "checkpoints" / f"rerank_{STAGE2}_{split}",
                         OUT_DIR / "candidates" / f"{split}.npz", SCORES_DIR / f"{STAGE2}_{split}.npz",
                         *(SCORES_DIR / "parts").glob(f"{STAGE2}_{split}__*")]:
                shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
            print("smoke ok (its outputs deleted)")
            return
        for fold, held in enumerate(folds):
            gpu_fold(fold, folds[1 - fold], held, catalog, train, retriever)
        if args.gpu_only:
            return
    fusion(catalog, train_gold, test, train, dev, folds)


if __name__ == "__main__":
    main()
