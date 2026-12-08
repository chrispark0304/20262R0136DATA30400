"""Dev analysis: where does each gold item sit after stage 1 (fused top-100) and after stage 2, and which golds does
stage 2 fail to lift into the top-10? CPU only, no model: reads the saved dev candidates and stage-2 scores.
Writes numbers, ids and category names only (no review text):
    outputs/analysis/rank_shift_<run>.csv  one row per dev query: ranks, fate, category, gold/review features
    outputs/analysis/rank_shift_<run>.png  transition matrix + lift rate by category / review length / item length
Fates: kept (top-10 -> top-10), dropped (top-10 -> out), lifted (11-100 -> top-10), stuck (11-100 -> out),
out of pool (not in the fused top-100; stage 2 cannot reach it).
Prints, for golds that started low (stage-1 rank --start..100), how those that rose (stage-2 rank <= --target) differ
from those that stayed, feature by feature (medians, AUC, Mann-Whitney p).

Needs outputs/candidates/dev.npz and outputs/scores/<run>_dev.npz (copy both from Drive to run it on a laptop):
    python3 src/rank_shift.py --run minilm6_per-review_lambda [--start 31 --target 10]
"""
import argparse
import csv

import matplotlib
import numpy as np
from scipy.stats import mannwhitneyu

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from data import OUT_DIR, item_text, load_all, split_dev  # noqa: E402

DEPTH = 100
BUCKETS = [(1, 10), (11, 20), (21, 30), (31, 50), (51, 100), (101, None)]  # None: not in the top-100
LABELS = ["1-10", "11-20", "21-30", "31-50", "51-100", "out"]
BLUES = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # palette.md blue
TEXT, MUTED, BAR = "#191919", "#666666", "#257de0"


def zscore(x):
    return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True).clip(1e-6)


def bucket(rank):
    return next(b for b, (low, high) in enumerate(BUCKETS) if high is None or rank <= high)


def fate(rank1, rank2):
    if rank1 > DEPTH:
        return "out of pool"
    if rank1 <= 10:
        return "kept" if rank2 <= 10 else "dropped"
    return "lifted" if rank2 <= 10 else "stuck"


def lift_rate_bars(ax, groups, title):
    """groups: [(label, lifted, n)], bars = lifted / n among golds that started at 11-100."""
    ax.barh(range(len(groups)), [lifted / n for _, lifted, n in groups], color=BAR, height=0.6)
    ax.set_yticks(range(len(groups)), [f"{label}  (n={n})" for label, _, n in groups], fontsize=8, color=TEXT)
    ax.invert_yaxis()
    for i, (_, lifted, n) in enumerate(groups):
        ax.text(lifted / n + 0.01, i, f"{lifted / n:.0%}", va="center", fontsize=8, color=TEXT)
    ax.set_xlim(0, 1)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)


def quartile_groups(values, lifted, name):
    edges = np.quantile(values, [0, 0.25, 0.5, 0.75, 1])
    group = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, 3)
    return [(f"{name} {edges[g]:.0f}-{edges[g + 1]:.0f}", int(lifted[group == g].sum()), int((group == g).sum()))
            for g in range(4) if (group == g).any()]


def gold_features(dev, catalog, gold, candidates, saved, first, rows, rank1):
    """{name: (queries,) float array} describing each query's gold item and reviews (NaN = not defined)."""
    words = lambda text: len(text.split()) if text else 0
    in_pool = rank1 <= DEPTH
    column = np.where(in_pool, rank1 - 1, 0)
    at_gold = lambda scores: np.where(in_pool, np.take_along_axis(scores, column[:, None], 1)[:, 0], np.nan)
    first_z = zscore(first)
    features = {
        "stage1_rank": np.where(in_pool, rank1, np.nan),
        "stage1_z": at_gold(first_z),
        "stage1_z_below_10th": first_z[:, 9] - at_gold(first_z),  # how far the gold had to climb
    }
    for name in ("dense", "bm25"):  # gold's rank in each first-stage list (top-1000; 1001 = not in it)
        if f"{name}_idx" in candidates.files:
            hit = candidates[f"{name}_idx"] == gold[:, None]
            features[f"{name}_rank"] = np.where(hit.any(1), hit.argmax(1) + 1, 1001).astype(float)
    if "per-review max" in saved.files:  # one review matches much better than the rest
        features["ce_max_minus_mean"] = at_gold(saved["per-review max"] - saved["per-review mean"])
    reviews = [[r for r in q["reviews"]] for q in dev]
    review_words = [[words(r["text"]) for r in rs] for rs in reviews]
    features |= {
        "review_words_mean": np.array([np.mean(w) for w in review_words]),
        "review_words_min": np.array([min(w) for w in review_words]),
        "review_words_max": np.array([max(w) for w in review_words]),
        "reviews_le_10_words": np.array([sum(n <= 10 for n in w) for w in review_words], dtype=float),
        "rating_mean": np.array([np.mean([r["rating"] for r in rs]) for rs in reviews]),
        "rating_min": np.array([min(r["rating"] for r in rs) for rs in reviews], dtype=float),
        "helpful_votes": np.array([sum(r["helpful_vote"] for r in rs) for rs in reviews], dtype=float),
        "verified_share": np.array([np.mean([bool(r["verified_purchase"]) for r in rs]) for rs in reviews]),
        "review_days_span": np.array([(max(r["timestamp"] for r in rs) - min(r["timestamp"] for r in rs)) / 86400e3
                                      for rs in reviews]),
    }
    for field in ("title", "store", "features", "description"):
        features[f"item_{field}_words"] = np.array([words(catalog[j].get(field)) for j in gold], dtype=float)
    return features


def compare(features, rank1, rank2, start, target):
    """Golds that started at stage-1 rank start-100: rose (stage-2 rank <= target) vs stayed. AUC = P(a rising gold's
    value > a staying gold's value); 0.5 = no difference. p from the Mann-Whitney U test."""
    group = (rank1 >= start) & (rank1 <= DEPTH)
    rose, stayed = group & (rank2 <= target), group & (rank2 > target)
    print(f"\ngolds at stage-1 rank {start}-{DEPTH}: {group.sum()}, rose to stage-2 rank <= {target}: {rose.sum()}, "
          f"stayed below: {stayed.sum()}")
    if min(rose.sum(), stayed.sum()) < 5:
        print("too few in one group to compare; try a lower --start or a higher --target")
        return
    table = []
    for name, values in features.items():
        a, b = values[rose], values[stayed]
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        u, p = mannwhitneyu(a, b)
        table.append((name, np.median(a), np.median(b), u / (len(a) * len(b)), p))
    print(f"{'feature':<24} {'median rose':>12} {'median stayed':>14} {'AUC':>6} {'p':>8}")
    for name, median_rose, median_stayed, auc, p in sorted(table, key=lambda t: -abs(t[3] - 0.5)):
        print(f"{name:<24} {median_rose:12.3g} {median_stayed:14.3g} {auc:6.2f} {p:8.3g}" + ("  *" if p < 0.01 else ""))
    print(f"(* p < 0.01; {len(table)} features tested, so expect ~{len(table) * 0.01:.1f} false * by chance)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="minilm6_per-review_lambda", help="outputs/scores/<run>_dev.npz")
    parser.add_argument("--method", default="per-review mean")
    parser.add_argument("--w", type=float, default=0.5, help="cross-encoder weight in the stage-2 mix")
    parser.add_argument("--start", type=int, default=31, help="compare golds from this stage-1 rank down to 100")
    parser.add_argument("--target", type=int, default=10, help="'rose' = stage-2 rank at most this")
    args = parser.parse_args()

    catalog, train_gold, _ = load_all()
    _, dev = split_dev(train_gold)
    index = {item["item_id"]: j for j, item in enumerate(catalog)}
    gold = np.array([index[q["item_id"]] for q in dev])
    candidates = np.load(OUT_DIR / "candidates" / "dev.npz")
    assert candidates["query_ids"].tolist() == [q["query_id"] for q in dev]
    rows, first = candidates["fused_idx"][:, :DEPTH], candidates["fused_scores"][:, :DEPTH].astype(np.float64)
    saved = np.load(OUT_DIR / "scores" / f"{args.run}_dev.npz")
    assert np.array_equal(saved["candidate_rows"], rows), "scores of other candidates"
    mixed = (1 - args.w) * zscore(first) + args.w * zscore(saved[args.method].astype(np.float64))
    ranked = np.take_along_axis(rows, np.argsort(-mixed, 1), 1)
    rank_of = lambda r: np.where((r == gold[:, None]).any(1), (r == gold[:, None]).argmax(1) + 1, DEPTH + 1)
    rank1, rank2 = rank_of(rows), rank_of(ranked)
    assert np.array_equal(rank1 > DEPTH, rank2 > DEPTH)  # stage 2 only reorders the pool

    review_words = np.array([np.mean([len(r["text"].split()) for r in q["reviews"]]) for q in dev])
    item_words = np.array([len(item_text(catalog[j]).split()) for j in gold])
    level1 = np.array([q["category_path"].split(" > ")[0] for q in dev])
    fates = np.array([fate(a, b) for a, b in zip(rank1, rank2)])
    features = gold_features(dev, catalog, gold, candidates, saved, first, rows, rank1)

    path = OUT_DIR / "analysis" / f"rank_shift_{args.run}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{path}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "item_id", "rank_stage1", "rank_stage2", "fate", "level1", "category_path"]
                        + list(features))
        for i, q in enumerate(dev):
            writer.writerow([q["query_id"], q["item_id"], rank1[i] if rank1[i] <= DEPTH else "",
                             rank2[i] if rank2[i] <= DEPTH else "", fates[i], level1[i], q["category_path"]]
                            + [f"{values[i]:.4g}" for values in features.values()])
    compare(features, rank1, rank2, args.start, args.target)

    names, counts = np.unique(fates, return_counts=True)
    print(f"{args.run}, {args.method}, w {args.w}: R@10 stage 1 {(rank1 <= 10).mean():.4f} -> stage 2 "
          f"{(rank2 <= 10).mean():.4f}, R@100 {(rank1 <= DEPTH).mean():.4f}")
    print("fates: " + ", ".join(f"{n} {c} ({c / len(dev):.1%})" for n, c in zip(names, counts)))

    matrix = np.zeros((len(BUCKETS), len(BUCKETS)), dtype=int)
    for a, b in zip(rank1, rank2):
        matrix[bucket(a), bucket(b)] += 1
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0, 0]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", BLUES)
    ax.imshow(matrix, cmap=cmap, norm=matplotlib.colors.PowerNorm(0.4, vmin=0, vmax=matrix.max()))
    for i in range(len(BUCKETS)):
        for j in range(len(BUCKETS)):
            if matrix[i, j]:
                dark = matrix[i, j] ** 0.4 > 0.55 * matrix.max() ** 0.4
                ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=9, color="#ffffff" if dark else TEXT)
    ax.set_xticks(range(len(LABELS)), LABELS, fontsize=8, color=TEXT)
    ax.set_yticks(range(len(LABELS)), LABELS, fontsize=8, color=TEXT)
    ax.set_xlabel("gold rank after stage 2", fontsize=9, color=MUTED)
    ax.set_ylabel("gold rank after stage 1", fontsize=9, color=MUTED)
    ax.set_title(f"Dev queries by gold rank (n={len(dev)})", fontsize=10, color=TEXT, loc="left")

    started = (rank1 > 10) & (rank1 <= DEPTH)  # golds stage 2 had to lift
    lifted = rank2[started] <= 10
    by_start = [(LABELS[b], int(lifted[[bucket(a) == b for a in rank1[started]]].sum()),
                 int(sum(bucket(a) == b for a in rank1[started]))) for b in range(1, 5)]
    lift_rate_bars(axes[0, 1], by_start, f"Lifted into the top-10, by stage-1 rank ({started.sum()} golds at 11-100)")
    cats, cat_counts = np.unique(level1[started], return_counts=True)
    by_cat = sorted([(c, int(lifted[level1[started] == c].sum()), int(n)) for c, n in zip(cats, cat_counts) if n >= 15],
                    key=lambda g: g[1] / g[2])
    lift_rate_bars(axes[1, 0], by_cat, "Lift rate by level-1 category (n >= 15)")
    lift_rate_bars(axes[1, 1], quartile_groups(review_words[started], lifted, "review words")
                   + quartile_groups(item_words[started], lifted, "item words"),
                   "Lift rate by mean review length and item text length (quartiles)")
    fig.suptitle(f"{args.run}: stage 1 -> stage 2 on dev", fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{path}.png", dpi=130)
    print(f"wrote {path}.csv and {path}.png")


if __name__ == "__main__":
    main()
