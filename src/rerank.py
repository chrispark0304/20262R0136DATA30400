"""Second stage: rerank first-stage candidates (outputs/candidates/{split}.npz) with a cross-encoder.

Query forms (--query-form, used for training and evaluation):
    concat     : (5 reviews joined, item) -> 1 score; the tokenizer cuts the longer side so the pair fits max_length
    per-review : (review, item) for each of the 5 reviews -> 5 scores, combined by mean / max / logsumexp
                 (no review is cut away, at 5x the cost)

Fine-tuning (--train): each train query gets its gold item + N random hard negatives from its first-stage
top-depth, trained with a pointwise (bce), pairwise (ranknet) or listwise (lambda) learning-to-rank loss.
Dev reports the cross-encoder alone and mixed with the first-stage score: (1-w)*z(first) + w*z(cross-encoder).

Usage (after `python3 src/candidates.py`):
    python3 src/rerank.py                                        # zero-shot, concat
    python3 src/rerank.py --train --loss lambda                  # fine-tune, saves checkpoints/rerank_<name>
    python3 src/rerank.py --reranker checkpoints/rerank_<name> --test   # reuse a checkpoint, write test CSV
    python3 src/rerank.py --smoke --train                        # tiny run on random candidates (no candidates file)
    python3 src/rerank.py --ensemble <name> <name> ... [--test]  # mix saved scores (outputs/scores/), no model
    python3 src/rerank.py --reranker checkpoints/rerank_<name> --test --test-candidates test_knn   # src/knn.py pool
Third stage (--rerank-on <run>): dev/test candidates = the top-depth of that run's stage-2 ranking (its saved scores mixed
with the first stage as on dev), and the new model's scores mix with that stage-2 score. Train negatives still come
from the first-stage top-depth (train has no stage-2 scores), the hardest part of the pool:
    python3 src/rerank.py --reranker electra --train --loss lambda --query-form per-review --depth 30 \
        --rerank-on minilm6_per-review_lambda --test
On the learned fusion (src/learned_fusion.py saves outputs/scores/fusion_logistic_{dev,test}.npz), see stage3_bge.sh:
    python3 src/rerank.py --reranker bge --train --loss lambda --query-form per-review --depth 50 --negatives 7 \
        --rerank-on fusion_logistic --rerank-on-method fusion --rerank-on-w 1.0 --test
Every model run saves its dev (and test) scores to outputs/scores/<name>_<split>.npz.
Scoring runs in parts of 1,000 queries saved to outputs/scores/parts/ as they finish; if the runtime drops,
rerun with the saved checkpoint (--reranker checkpoints/rerank_<name>, same other flags) and finished parts are reused.
Training saves every SAVE_STEPS steps: rerunning the same --train command resumes there, or only scores if it finished.
"""
import argparse
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss, LambdaLoss, RankNetLoss
from transformers.trainer_utils import get_last_checkpoint

from data import (OUT_DIR, ROOT, SEED, TOP_K, item_text, load_all, query_text, recall_at_k, set_seed, split_dev,
                  write_submission)

RERANKERS = {
    "minilm6": "cross-encoder/ms-marco-MiniLM-L6-v2",
    "minilm12": "cross-encoder/ms-marco-MiniLM-L12-v2",
    "electra": "cross-encoder/ms-marco-electra-base",
    "modernbert": "answerdotai/ModernBERT-base",  # MLM only (2T tokens English web, code, papers); 8,192 tokens; METHODS 20
    "modernbert-large": "answerdotai/ModernBERT-large",  # same data and objective, 395M; METHODS 28
    "modernbert-dapt": str(ROOT / "checkpoints" / "dapt_modernbert-base"),  # ModernBERT-base + MLM on our texts; METHODS 29
    "modernbert-dapt2": str(ROOT / "checkpoints" / "dapt_modernbert-base_ep2"),  # + one more MLM epoch; METHODS 31
    "bge": "BAAI/bge-reranker-base",  # XLM-R base; MIT; trained on MS MARCO, NQ, HotpotQA, NLI + zh/multilingual, no Amazon
    "e5": str(ROOT / "checkpoints" / "dense_e5_ft"),  # our fine-tuned bi-encoder + a new scoring head
}
LOSSES = {"bce": BinaryCrossEntropyLoss, "ranknet": RankNetLoss, "lambda": LambdaLoss}
WEIGHTS = [w / 10 for w in range(11)]
SCORES_DIR = OUT_DIR / "scores"
PART = 1000  # queries per saved scoring part: a dropped runtime loses at most one part
SAVE_STEPS = 400  # training checkpoint (model + optimizer) every this many steps: a dropped runtime resumes there


def load_candidates(split, queries, first_stage, depth, stage2=None):
    """stage2 = (run name, method, w): rows / scores of that stage-2 ranking instead (not for train)."""
    candidates = np.load(OUT_DIR / "candidates" / f"{split}.npz")
    assert candidates["query_ids"].tolist() == [q["query_id"] for q in queries], split
    rows, scores = candidates[f"{first_stage}_idx"], torch.from_numpy(candidates[f"{first_stage}_scores"])
    if stage2 is None or split == "train":
        return rows[:, :depth], scores[:, :depth]
    run, method, w = stage2
    saved = np.load(SCORES_DIR / f"{run}_{split}.npz")
    width = saved["candidate_rows"].shape[1]
    assert np.array_equal(saved["candidate_rows"], rows[:, :width]), "stage-2 scores of other candidates"
    mixed = (1 - w) * zscore(scores[:, :width]) + w * zscore(torch.from_numpy(saved[method]))
    top = torch.topk(mixed, depth, dim=1)
    return np.take_along_axis(rows[:, :width], top.indices.numpy(), axis=1), top.values


def random_candidates(queries, item_index, depth):
    """Smoke test only: gold (if known) + random items, first-stage scores all zero."""
    rng = random.Random(SEED)
    golds = [[item_index[q["item_id"]]] if "item_id" in q else [] for q in queries]
    rows = np.array([rng.sample(range(len(item_index)), depth - len(gold)) + gold for gold in golds])
    return rows, torch.zeros(rows.shape)


def query_texts(query, query_form):
    return [query_text(query)] if query_form == "concat" else [r["text"] for r in query["reviews"]]


def predict(model, pairs, batch_size):
    # raw logits, so per-review scores are combined before any squashing.
    # fp16 matmuls on GPU (~2x faster; weights stay fp32, so training is unaffected); predict returns fp32 numpy
    with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
        return model.predict(pairs, batch_size=batch_size, activation_fn=torch.nn.Identity(), show_progress_bar=True)


def rerank_scores(model, queries, candidate_rows, item_texts, query_form, batch_size, need):
    """-> {method: (queries, depth) scores}, NaN where need (bool, same shape) is False"""
    q_idx, c_idx = np.nonzero(need)
    texts = [query_texts(q, query_form) for q in queries]
    pairs = [(text, item_texts[candidate_rows[i, c]]) for i, c in zip(q_idx, c_idx) for text in texts[i]]
    scores = torch.from_numpy(predict(model, pairs, batch_size)).view(len(q_idx), -1) if pairs else torch.zeros(0, 1)
    methods = {"concat": scores[:, 0]} if query_form == "concat" else {
        "per-review mean": scores.mean(dim=-1), "per-review max": scores.max(dim=-1).values,
        "per-review logsumexp": scores.logsumexp(dim=-1)}
    out = {method: torch.full(candidate_rows.shape, float("nan")) for method in methods}
    for method, values in methods.items():
        out[method][q_idx, c_idx] = values.float()
    return out


def zscore(scores):
    return (scores - scores.mean(dim=1, keepdim=True)) / scores.std(dim=1, keepdim=True).clamp_min(1e-6)


def save_scores(path, candidate_rows, scores):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")  # written whole, then renamed: a dropped runtime leaves no broken file
    np.savez(temporary, candidate_rows=candidate_rows,
             **{method: method_scores.numpy() for method, method_scores in scores.items()})
    temporary.replace(path)


def lookup(idx, scores, rows):
    """score of each candidate in another ranked list: idx/scores (Q, L), rows (Q, D) -> (Q, D), NaN if absent"""
    order = np.argsort(idx, 1)
    sorted_idx = np.take_along_axis(idx, order, 1)
    pos = np.stack([np.searchsorted(a, r) for a, r in zip(sorted_idx, rows)]).clip(max=idx.shape[1] - 1)
    found = np.take_along_axis(sorted_idx, pos, 1) == rows
    return np.where(found, np.take_along_axis(np.take_along_axis(scores, order, 1), pos, 1), np.nan)


def saved_pool_scores(name, split, candidate_rows, reuse=None):
    """METHODS 17: a "<split>_pool" run reuses this model's scores of the same (query, item) pairs from its "<split>"
    run, or from the run named by --reuse (same model, e.g. its top-50 run for a top-80 run)
    -> {method: (Q, D) scores, NaN where not saved}, or None"""
    path = SCORES_DIR / (f"{reuse}_{split}.npz" if reuse else f"{name}_{split.removesuffix('_pool')}.npz")
    if not (reuse or split.endswith("_pool")) or not path.exists():
        return None
    saved = np.load(path)
    print(f"{name} {split}: reusing the scores in {path.name}", flush=True)
    return {m: lookup(saved["candidate_rows"], saved[m], candidate_rows) for m in saved.files if m != "candidate_rows"}


def resumable_scores(name, split, queries, candidate_rows, score_part, reuse=None):
    """score_part(queries, rows, need) -> {method: scores} for the pairs where need is True, run on PART queries at a
    time; each finished part is saved to outputs/scores/parts/ and reused by a rerun of the same model (a --train run
    deletes that model's old parts). Pairs scored in a saved plain-pool run are taken from it (saved_pool_scores)."""
    known = saved_pool_scores(name, split, candidate_rows, reuse)
    parts = []
    for start in range(0, len(queries), PART):
        path, rows = SCORES_DIR / "parts" / f"{name}__{split}__{start}.npz", candidate_rows[start:start + PART]
        if path.exists() and np.array_equal((saved := np.load(path))["candidate_rows"], rows):
            parts.append({method: torch.from_numpy(saved[method]) for method in saved.files if method != "candidate_rows"})
            print(f"{name} {split}: part {start // PART + 1} loaded", flush=True)
            continue
        if known is None:
            parts.append(score_part(queries[start:start + PART], rows, np.ones(rows.shape, bool)))
        else:
            old = {m: torch.from_numpy(s[start:start + PART]).float() for m, s in known.items()}
            need = next(iter(old.values())).isnan()  # NaN = not saved (or, for r2r, an item without memory)
            print(f"{name} {split}: part {start // PART + 1}: scoring {need.float().mean():.1%} of the pairs", flush=True)
            new = score_part(queries[start:start + PART], rows, need.numpy())
            parts.append({m: torch.where(need, v, old[m]) for m, v in new.items()})
        save_scores(path, rows, parts[-1])
        print(f"{name} {split}: part {start // PART + 1}/{-(-len(queries) // PART)} saved", flush=True)
    return {method: torch.cat([part[method] for part in parts]) for method in parts[0]}


def load_ensemble(names, split, candidate_rows):
    """Equal-weight mean of each run's z-scored scores (loss scales differ; equal weights leave nothing to overfit)."""
    runs = [np.load(SCORES_DIR / f"{name}_{split}.npz") for name in names]
    assert all(np.array_equal(run["candidate_rows"], candidate_rows) for run in runs), "scores of other candidates"
    methods = [m for m in runs[0].files if m != "candidate_rows" and all(m in run.files for run in runs)]
    return {m: sum(zscore(torch.from_numpy(run[m])) for run in runs) / len(runs) for m in methods}


def ranked_ids(scores, candidate_rows, item_ids):
    order = torch.argsort(scores, dim=1, descending=True).numpy()
    return [[item_ids[row[j]] for j in ranks] for row, ranks in zip(candidate_rows, order)]


def fine_tune(model, train, candidate_rows, item_index, item_texts, args, output_dir):
    # rows hold text indices, turned into text per batch: the texts repeated for every pair ran out of RAM at 2 epochs
    pool, spans = [], []  # query texts, stored once
    for q in train:
        texts = query_texts(q, args.query_form)
        spans.append(range(len(pool), len(pool) + len(texts)))
        pool += texts
    rng = random.Random(SEED)
    rows = {"query": [], "docs": [], "labels": []}
    for _ in range(args.epochs):  # fresh negatives each epoch, then one pass over all of them
        for q, row, span in zip(train, candidate_rows, spans):
            gold = item_index[q["item_id"]]
            listed = [gold] + rng.sample([j for j in row if j != gold], args.negatives)
            rng.shuffle(listed)  # gold position carries no signal
            labels = [float(j == gold) for j in listed]
            for t in span:
                rows["query"].append(t)
                rows["docs"].append(listed)
                rows["labels"].append(labels)
    batch_size = args.train_batch
    if args.loss == "bce":  # pointwise: the same (query, item) pairs, one label each, same pairs per step
        rows = {"query": [text for text, docs in zip(rows["query"], rows["docs"]) for _ in docs],
                "doc": [doc for docs in rows["docs"] for doc in docs],
                "label": [label for labels in rows["labels"] for label in labels]}
        batch_size *= args.negatives + 1
    training_args = CrossEncoderTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=1,  # the epochs are already in the rows
        per_device_train_batch_size=batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,  # 256 pairs of up to 512 tokens per step with gradients
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=1,
        logging_steps=50,
        report_to="none",
        seed=SEED,
    )
    def to_text(batch):  # column order = loss input order: query, item(s), label(s)
        texts = {"query": [pool[t] for t in batch["query"]]}
        if "doc" in batch:
            texts["doc"] = [item_texts[j] for j in batch["doc"]]
        else:
            texts["docs"] = [[item_texts[j] for j in docs] for docs in batch["docs"]]
        return texts | {column: batch[column] for column in ("label", "labels") if column in batch}

    dataset = Dataset.from_dict(rows)
    dataset.set_transform(to_text)
    last = get_last_checkpoint(str(output_dir)) if output_dir.is_dir() else None  # same rows (seeded): safe to resume
    if last:
        print(f"resuming from {last}", flush=True)
    CrossEncoderTrainer(model=model, args=training_args, train_dataset=dataset,
                        loss=LOSSES[args.loss](model)).train(resume_from_checkpoint=last)
    model.save_pretrained(str(output_dir))
    for step_checkpoint in output_dir.glob("checkpoint-*"):  # ~2 GB each with the optimizer; the model is saved
        shutil.rmtree(step_checkpoint)
    print(f"saved {output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reranker", default="minilm6", help=f"{list(RERANKERS)} or a checkpoint path")
    parser.add_argument("--first-stage", choices=["fused", "dense", "bm25"], default="fused")
    parser.add_argument("--query-form", choices=["concat", "per-review"], default="concat")
    parser.add_argument("--depth", type=int, default=100, help="candidates reranked per query")
    parser.add_argument("--batch-size", type=int, default=128, help="pairs per prediction batch")
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--loss", choices=LOSSES, default="bce")
    parser.add_argument("--negatives", type=int, default=15, help="hard negatives per train query")
    parser.add_argument("--train-batch", type=int, default=16, help="queries per training step")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--test", action="store_true", help="rerank test with the best dev setting, write a CSV")
    parser.add_argument("--dev-candidates", default="dev", help="dev_pool: src/pool.py's candidates (METHODS 17)")
    parser.add_argument("--test-candidates", default="test",
                        help="outputs/candidates/<name>.npz used for test, e.g. test_knn (written by src/knn.py)")
    parser.add_argument("--ensemble", nargs="+", metavar="NAME",
                        help="average saved scores of these runs (outputs/scores/NAME_{dev,test}.npz), no model")
    parser.add_argument("--rerank-on", metavar="RUN", help="third stage: rerank the top-depth of this saved stage-2 run")
    parser.add_argument("--rerank-on-method", default="per-review mean", help="that run's best dev combiner")
    parser.add_argument("--rerank-on-w", type=float, default=0.5, help="that run's best dev cross-encoder weight")
    parser.add_argument("--review-order", choices=["given", "reverse"], default="given",
                        help="reverse: join the 5 reviews last-first (concat form; a second view for an ensemble, METHODS 28)")
    parser.add_argument("--reuse", metavar="RUN", help="take already scored pairs from outputs/scores/RUN_<split>.npz")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    set_seed()
    catalog, train_gold, test = load_all()
    train, dev = split_dev(train_gold)
    item_ids = [item["item_id"] for item in catalog]
    item_index = {item_id: j for j, item_id in enumerate(item_ids)}
    item_texts = [item_text(item) for item in catalog]
    if args.smoke:
        train, dev, test, args.depth = train[:32], dev[:20], test[:8], 20
        candidates = lambda split, queries: random_candidates(queries, item_index, args.depth)
    else:
        stage2 = (args.rerank_on, args.rerank_on_method, args.rerank_on_w) if args.rerank_on else None
        candidates = lambda split, queries: load_candidates(split, queries, args.first_stage, args.depth, stage2)

    if args.review_order == "reverse":  # same queries, reviews in the other order (query ids unchanged)
        train, dev, test = ([{**q, "reviews": q["reviews"][::-1]} for q in split] for split in (train, dev, test))
    # a stage-3 run never overwrites a stage-2 run's checkpoint, scores or CSV
    stage_tag = f"_top{args.depth}-of-{args.rerank_on}" if args.rerank_on else ""
    if args.ensemble:
        name = "ensemble_" + "+".join(args.ensemble) + stage_tag
        score = lambda split, queries, rows: load_ensemble(args.ensemble, split, rows)
    else:
        model = CrossEncoder(RERANKERS.get(args.reranker, args.reranker), num_labels=1, max_length=args.max_len)
        name = Path(RERANKERS.get(args.reranker, args.reranker)).name.removeprefix("rerank_")
        name += "" if stage_tag in name else stage_tag  # a saved stage-3 checkpoint already carries the tag
        name += "_rev" if args.review_order == "reverse" and not name.endswith("_rev") else ""  # scores of another view
        if args.train:
            name = (f"{args.reranker}_{args.query_form}_{args.loss}" + (f"_ep{args.epochs}" if args.epochs > 1 else "")
                    + stage_tag + ("_rev" if args.review_order == "reverse" else "")
                    + ("_smoke" if args.smoke else ""))  # epochs in the name: never overwrite the 1-epoch run
            output_dir = ROOT / "checkpoints" / f"rerank_{name}"
            if (output_dir / "config.json").exists() and not any(output_dir.glob("checkpoint-*")):
                # finished before a dropped runtime: score with it (delete the folder to train again)
                print(f"{output_dir} is already trained: scoring only", flush=True)
                model = CrossEncoder(str(output_dir), num_labels=1, max_length=args.max_len)
            else:
                for stale in (SCORES_DIR / "parts").glob(f"{name}__*"):  # parts scored by the model this run replaces
                    stale.unlink()
                fine_tune(model, train, candidates("train", train)[0], item_index, item_texts, args, output_dir)


        def score(split, queries, rows):
            scores = resumable_scores(name, split, queries, rows, lambda part_queries, part_rows, need: rerank_scores(
                model, part_queries, part_rows, item_texts, args.query_form, args.batch_size, need), args.reuse)
            save_scores(SCORES_DIR / f"{name}_{split}.npz", rows, scores)
            return scores

    dev_rows, dev_first = candidates(args.dev_candidates, dev)
    first_stage = [[item_ids[j] for j in row] for row in dev_rows]
    print(f"input ranking ({args.rerank_on or args.first_stage}) R@{TOP_K} {recall_at_k(first_stage, dev):.4f}  "
          f"R@{args.depth} (ceiling) {recall_at_k(first_stage, dev, k=args.depth):.4f}", flush=True)
    best = (-1.0, None, None)
    for method, scores in score(args.dev_candidates, dev, dev_rows).items():
        line = []
        for w in WEIGHTS:  # w 0 = first stage alone, w 1 = cross-encoder alone
            r10 = recall_at_k(ranked_ids((1 - w) * zscore(dev_first) + w * zscore(scores), dev_rows, item_ids), dev)
            line.append(f"{w:.1f}:{r10:.4f}")
            best = max(best, (r10, method, w), key=lambda b: b[0])
        print(f"[{name}, {method}] R@{TOP_K} by cross-encoder weight  " + " ".join(line), flush=True)
    print(f"best on dev: {best[1]}, weight {best[2]:.1f}, R@{TOP_K} {best[0]:.4f}", flush=True)

    if args.test:
        split = args.test_candidates  # scores / CSV names carry it, so a test_knn run never overwrites the test run
        test_rows, test_first = candidates(split, test)
        scores = score(split, test, test_rows)[best[1]]
        mixed = (1 - best[2]) * zscore(test_first) + best[2] * zscore(scores)
        write_submission(test, ranked_ids(mixed, test_rows, item_ids), item_ids,
                         OUT_DIR / f"rerank_{name}{split.removeprefix('test')}.csv")


if __name__ == "__main__":
    main()
