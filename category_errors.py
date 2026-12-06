# Dev: which kinds of products does the pipeline get wrong? Recall by the query's category (level 1 and 2), stage 1 vs
# stage 2, and whether the item that beat gold is from the same category. Numbers and category names only.
# Run from the repo root.
import argparse
import sys

import numpy as np

sys.path.insert(0, "src")
from data import load_all, split_dev

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="minilm6_per-review_lambda", help="outputs/scores/<run>_dev.npz")
parser.add_argument("--method", default="per-review mean")
parser.add_argument("--w", type=float, default=0.5, help="cross-encoder weight in the stage-2 mix")
parser.add_argument("--min", type=int, default=30, help="smaller categories are pooled into one row")
args = parser.parse_args()

z = lambda x: (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True).clip(1e-6)
catalog, train_gold, _ = load_all()
_, dev = split_dev(train_gold)
index = {item["item_id"]: j for j, item in enumerate(catalog)}
category = {index[q["item_id"]]: q["category_path"] for q in train_gold}  # known only for train_gold items
gold = np.array([index[q["item_id"]] for q in dev])
cand = np.load("outputs/candidates/dev.npz")
assert cand["query_ids"].tolist() == [q["query_id"] for q in dev]
rows, first = cand["fused_idx"][:, :100], cand["fused_scores"][:, :100].astype(np.float64)
saved = np.load(f"outputs/scores/{args.run}_dev.npz")
assert np.array_equal(saved["candidate_rows"], rows)
ranked = np.take_along_axis(rows, np.argsort(-((1 - args.w) * z(first) + args.w * z(saved[args.method])), 1), 1)
position = lambda hit: np.where(hit.any(1), hit.argmax(1) + 1, 0)  # 1-based, 0 = not in the top-100
pos1, pos2 = position(rows == gold[:, None]), position(ranked == gold[:, None])
hit1, hit2, in_pool = (pos1 >= 1) & (pos1 <= 10), (pos2 >= 1) & (pos2 <= 10), pos2 >= 1
top_wrong = np.array([next(j for j in r if j != g) for r, g in zip(ranked, gold)])
overall = hit2.mean()
print(f"{args.run}, {args.method}, w {args.w}: stage-1 R@10 {hit1.mean():.4f}, stage-2 R@10 {overall:.4f}, "
      f"misses {(~hit2).sum()}")

def level_of(path, level):
    return " > ".join(path.split(" > ")[:level])

for level in (1, 2):
    node = np.array([level_of(q["category_path"], level) for q in dev])
    names, counts = np.unique(node, return_counts=True)
    small = set(names[counts < args.min])
    node = np.where(np.isin(node, list(small)), f"(other, n<{args.min}: {len(small)} categories)", node)
    print(f"\nlevel {level}  (z: stage-2 R@10 vs overall in standard errors; |z| >= 2 = real difference)")
    print(f"{'category':<58} {'n':>5} {'R@10 s1':>8} {'s2':>6} {'gain':>6} {'R@100':>6} {'misses':>7} "
          f"{'share':>6} {'z':>5} | top wrong of misses: same leaf / same level-{level} (known)")
    order = sorted(set(node), key=lambda c: -(~hit2[node == c]).sum())
    for c in order:
        mask = node == c
        n, r1, r2 = mask.sum(), hit1[mask].mean(), hit2[mask].mean()
        missed = np.flatnonzero(mask & ~hit2)
        known = [i for i in missed if top_wrong[i] in category]
        same_leaf = np.mean([category[top_wrong[i]] == dev[i]["category_path"] for i in known]) if known else np.nan
        same_node = np.mean([level_of(category[top_wrong[i]], level) == level_of(dev[i]["category_path"], level)
                             for i in known]) if known else np.nan
        print(f"{c[:58]:<58} {n:5d} {r1:8.3f} {r2:6.3f} {r2 - r1:+6.3f} {in_pool[mask].mean():6.3f} {len(missed):7d} "
              f"{len(missed) / (~hit2).sum():6.1%} {(r2 - overall) / np.sqrt(overall * (1 - overall) / n):5.1f} | "
              f"{same_leaf:.0%} / {same_node:.0%} ({len(known)})")