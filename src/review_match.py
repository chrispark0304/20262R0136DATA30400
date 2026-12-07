"""METHODS #11: review-to-review cross-encoder. About 45% of correct test hits are train_gold items (METHODS 5), and each
of those already has 5 other reviews in train_gold. A cross-encoder trained to tell whether two reviews are about the
same product scores the query's reviews against a candidate's train reviews (its memory); strong matches get a bonus on
top of the stage-2 ranking.

Training (--train): every review of every train-split item is an anchor once; positive = another review of the same
item, negatives = one review each of N other train items from the query's fused top-100 (random train items if too
few). Lists of 1 + N, loss bce (pointwise) / ranknet (pairwise) / lambda (listwise), as in rerank.py.
Feature s(query, item) over the (query review, memory review) logits: mean / max / mean over query reviews of the max
over memory reviews. Items without memory get no feature.
Final = z(stage-2 mixed score) + gamma * max(0, s - tau), the bonus only inside the stage-2 top-d.
Dev simulation (dev gold items have no train reviews), as in knn.py: half of dev ("seen") keeps 3 reviews as the query
and gives the other 2 to its gold item's memory; the other half ("unseen") keeps 5 and its gold has no memory. Train
items' memory is cut to 2 random reviews as well, so the gold is not outnumbered. Overall = 0.4 seen + 0.6 unseen.
The stage-2 base score still uses all 5 dev reviews (as on test); the feature never compares a review with itself.
Test (--test): memory = all 5 reviews of every train_gold item, best dev (aggregate, d, gamma, tau), writes
outputs/r2r_<name>.csv. Needs the stage-2 run's saved scores (outputs/scores/<run>_{dev,test}.npz).

Usage:
    python3 src/review_match.py --train --loss lambda --test        # saves checkpoints/r2r_minilm6_lambda
    python3 src/review_match.py --model checkpoints/r2r_minilm6_lambda --test   # reuse (scoring parts resume too)
    python3 src/review_match.py --train --smoke                     # tiny run on random candidates
"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments

from data import OUT_DIR, ROOT, SEED, TOP_K, load_all, set_seed, split_dev, write_submission
from rerank import (LOSSES, RERANKERS, SCORES_DIR, load_candidates, predict, random_candidates, ranked_ids,
                    resumable_scores, save_scores, zscore)

SEEN_SHARE = 0.4  # as knn.py
DEPTHS = (30, 50, 100)
GAMMAS = (0.25, 0.5, 1.0, 2.0, 4.0)
TAU_QUANTILES = (0.5, 0.75, 0.9, 0.95)  # of s over all dev candidates with memory
AGGREGATES = ("mean", "max", "mean of max")


def fine_tune(model, train, candidate_rows, item_index, args, output_dir):
    rng = random.Random(SEED)
    reviews = {item_index[q["item_id"]]: [r["text"] for r in q["reviews"]] for q in train}
    train_items = list(reviews)
    rows = {"query": [], "docs": [], "labels": []}
    for q, row in zip(train, candidate_rows):
        gold = item_index[q["item_id"]]
        others = [int(j) for j in row if j != gold and j in reviews]
        for k, anchor in enumerate(reviews[gold]):
            picked = rng.sample(others, min(args.negatives, len(others)))
            while len(picked) < args.negatives:
                j = rng.choice(train_items)
                if j != gold and j not in picked:
                    picked.append(j)
            positive = rng.choice([text for t, text in enumerate(reviews[gold]) if t != k])
            listed = [(positive, 1.0)] + [(rng.choice(reviews[j]), 0.0) for j in picked]
            rng.shuffle(listed)  # gold position carries no signal
            rows["query"].append(anchor)
            rows["docs"].append([text for text, _ in listed])
            rows["labels"].append([label for _, label in listed])
    batch_size = args.train_batch
    if args.loss == "bce":  # pointwise: the same pairs, one label each
        rows = {"query": [a for a, docs in zip(rows["query"], rows["docs"]) for _ in docs],
                "doc": [d for docs in rows["docs"] for d in docs],
                "label": [label for labels in rows["labels"] for label in labels]}
        batch_size *= args.negatives + 1
    print(f"training lists: {len(rows['query']):,}", flush=True)
    training_args = CrossEncoderTrainingArguments(
        output_dir=str(output_dir), num_train_epochs=args.epochs, per_device_train_batch_size=batch_size,
        learning_rate=args.lr, warmup_ratio=0.1, fp16=torch.cuda.is_available(), save_strategy="no",
        logging_steps=50, report_to="none", seed=SEED)
    CrossEncoderTrainer(model=model, args=training_args, train_dataset=Dataset.from_dict(rows),
                        loss=LOSSES[args.loss](model)).train()
    model.save_pretrained(str(output_dir))
    print(f"saved {output_dir}", flush=True)


def match_scores(model, queries, rows, memory, batch_size):
    """-> {aggregate: (queries, depth) scores}, NaN where the candidate has no memory."""
    pairs, blocks = [], []
    for qi, (q, row) in enumerate(zip(queries, rows)):
        for c, j in enumerate(row.tolist()):
            if j in memory:
                pairs += [(r["text"], m) for m in memory[j] for r in q["reviews"]]
                blocks.append((qi, c, len(memory[j]), len(q["reviews"])))
    logits = torch.from_numpy(predict(model, pairs, batch_size)) if pairs else torch.zeros(0)
    out = {a: torch.full(rows.shape, float("nan")) for a in AGGREGATES}
    start = 0
    for qi, c, n_memory, n_query in blocks:
        block = logits[start:start + n_memory * n_query].view(n_memory, n_query).double()
        start += n_memory * n_query
        out["mean"][qi, c], out["max"][qi, c] = block.mean(), block.max()
        out["mean of max"][qi, c] = block.max(dim=0).values.mean()
    return out


def with_bonus(base, s, d, gamma, tau):
    bonus = gamma * (s - tau).clamp_min(0).nan_to_num(0.0)
    bonus[:, d:] = 0
    return base + bonus


def simulate_dev(dev, train, item_index):
    """-> (queries, seen flags, memory {catalog index: review texts}), knn.py's split plus 2-review train memory."""
    rng = random.Random(SEED)
    order = list(range(len(dev)))
    rng.shuffle(order)
    seen = set(order[:len(dev) // 2])
    memory = {item_index[q["item_id"]]: rng.sample([r["text"] for r in q["reviews"]], 2) for q in train}
    queries = []
    for i, q in enumerate(dev):
        if i not in seen:
            queries.append(q)
            continue
        held = set(rng.sample(range(len(q["reviews"])), 2))
        queries.append({"reviews": [r for k, r in enumerate(q["reviews"]) if k not in held]})
        memory[item_index[q["item_id"]]] = [r["text"] for k, r in enumerate(q["reviews"]) if k in held]
    return queries, torch.tensor([i in seen for i in range(len(dev))]), memory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="minilm6", help=f"start point {list(RERANKERS)} or a checkpoint path")
    parser.add_argument("--stage2", default="minilm6_per-review_lambda", help="saved stage-2 run to add the bonus to")
    parser.add_argument("--stage2-method", default="per-review mean")
    parser.add_argument("--stage2-w", type=float, default=0.5)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--loss", choices=LOSSES, default="lambda")
    parser.add_argument("--negatives", type=int, default=3, help="other items' reviews per anchor")
    parser.add_argument("--train-batch", type=int, default=16, help="lists per training step")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=256, help="pairs per prediction batch")
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    set_seed()
    catalog, train_gold, test = load_all()
    train, dev = split_dev(train_gold)
    item_ids = [item["item_id"] for item in catalog]
    item_index = {item_id: j for j, item_id in enumerate(item_ids)}
    width = 100
    if args.smoke:
        train, dev, test, width = train[:64], dev[:40], test[:8], 20
        train_gold = train + dev
        candidates = lambda split, queries: random_candidates(queries, item_index, width)
    else:
        stage2 = (args.stage2, args.stage2_method, args.stage2_w)
        candidates = lambda split, queries: load_candidates(split, queries, "fused", width,
                                                            None if split == "train" else stage2)
    depths = sorted({min(d, width) for d in DEPTHS})

    model = CrossEncoder(RERANKERS.get(args.model, args.model), num_labels=1, max_length=args.max_len)
    name = Path(RERANKERS.get(args.model, args.model)).name.removeprefix("r2r_")
    if args.train:
        name = f"{args.model}_{args.loss}" + (f"_ep{args.epochs}" if args.epochs > 1 else "") + (
            "_smoke" if args.smoke else "")
        for stale in (SCORES_DIR / "parts").glob(f"r2r_{name}__*"):  # parts scored by the model this run replaces
            stale.unlink()
        fine_tune(model, train, candidates("train", train)[0], item_index, args, ROOT / "checkpoints" / f"r2r_{name}")

    def score(split, queries, rows, memory):
        scores = resumable_scores(f"r2r_{name}", split, queries, rows, lambda part_queries, part_rows: match_scores(
            model, part_queries, part_rows, memory, args.batch_size))
        save_scores(SCORES_DIR / f"r2r_{name}_{split}.npz", rows, scores)
        return scores

    # dev simulation
    rows, stage2_scores = candidates("dev", dev)
    base = zscore(stage2_scores.double())
    queries, seen, memory = simulate_dev(dev, train, item_index)
    s_all = {a: s.double() for a, s in score("dev_sim", queries, rows, memory).items()}
    gold = torch.tensor([item_index[q["item_id"]] for q in dev])
    is_gold = torch.from_numpy(rows) == gold[:, None]

    def recall(scores):
        top = torch.topk(scores, TOP_K, dim=1).indices
        hit = is_gold.gather(1, top).any(1).double()
        r_seen, r_unseen = hit[seen].mean().item(), hit[~seen].mean().item()
        return SEEN_SHARE * r_seen + (1 - SEEN_SHARE) * r_unseen, r_seen, r_unseen

    print(f"dev simulation: {int(seen.sum())} seen (3-review query, 2 memory reviews), {int((~seen).sum())} unseen; "
          f"candidates with memory {(~s_all['mean'].isnan()).double().mean():.1%}", flush=True)
    in_pool = seen & is_gold.any(1)
    for a, s in s_all.items():  # seen queries, gold in the pool: is the gold the best-matching memory candidate?
        gold_s = s[in_pool][is_gold[in_pool]]
        others = s[in_pool].masked_fill(is_gold[in_pool], float("nan"))
        top1 = (gold_s > others.nan_to_num(float("-inf")).max(1).values).double().mean()
        print(f"  [{a}] gold s top-1 among memory candidates {top1:.3f}  mean s gold {gold_s.mean():.2f} / "
              f"others {others.nanmean():.2f}", flush=True)
    overall, r_seen, r_unseen = recall(base)
    print(f"stage 2 alone: overall {overall:.4f}  seen {r_seen:.4f}  unseen {r_unseen:.4f}", flush=True)
    best = (overall, None, width, 0.0, 0.0)
    for a, s in s_all.items():
        taus = torch.quantile(s[~s.isnan()], torch.tensor(TAU_QUANTILES, dtype=s.dtype)).tolist()
        for d in depths:
            line = max(((*recall(with_bonus(base, s, d, gamma, tau)), gamma, tau) for gamma in GAMMAS for tau in taus),
                       key=lambda r: r[0])
            print(f"  [{a}] top-{d}: best gamma {line[3]} tau {line[4]:.2f}: overall {line[0]:.4f}  seen {line[1]:.4f}  "
                  f"unseen {line[2]:.4f}", flush=True)
            best = max(best, (line[0], a, d, line[3], line[4]), key=lambda b: b[0])
    print(f"best on dev simulation: {best[1]}, top-{best[2]}, gamma {best[3]}, tau {best[4]:.2f}, "
          f"overall R@{TOP_K} {best[0]:.4f}", flush=True)

    if args.test and best[1] is not None:
        rows, stage2_scores = candidates("test", test)
        memory = {item_index[q["item_id"]]: [r["text"] for r in q["reviews"]] for q in train_gold}
        s = torch.full(rows.shape, float("nan"), dtype=torch.float64)
        s[:, :best[2]] = score("test", test, rows[:, :best[2]], memory)[best[1]].double()  # only the top-d is needed
        final = with_bonus(zscore(stage2_scores.double()), s, best[2], best[3], best[4])
        write_submission(test, ranked_ids(final, rows, item_ids), item_ids, OUT_DIR / f"r2r_{name}.csv")


if __name__ == "__main__":
    main()
