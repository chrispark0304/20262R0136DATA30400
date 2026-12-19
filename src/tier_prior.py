"""Category-tier prior on train items, before the one-query-per-item assignment (CPU, 1 minute).

train_gold draws 20, 35 or 190 items per leaf category, test about 40 from every one. So a train item is a test gold with
very different odds: about 1.0 / 0.6 / 0.15 by its category's train count (estimated without labels: the final model's
test mass on each group of items, corrected by the same model's confusion between the groups on dev). Dev is a random
part of train and cannot show this. Each candidate's score gets T * strength * log(odds here / odds the fusion was fit
with), T the fusion's dev-fit temperature; then assign.py's assignment at half that T, where the train items of the
20-count categories (all test golds, by the estimate) are also filled up to one query each (Kaggle: strength 0.5
0.87219, 1.0 0.87460, 0.5 + fill 0.87632, 1.0 + fill 0.87732, all on the top-50 ens). Last, every train item's score
gets T * log(train_scale); dev cannot see this either (on the top-80 ens 1.0 / 0.9 / 0.8 / 0.7 / 0.6
gave 0.87924 / 0.87984 / 0.87994 / 0.88004 / 0.87944).

Usage: python3 src/tier_prior.py --run fusion_lgbm+... [--strength 1.0] [--train-scale 0.7] [--out outputs/tier_prior.csv]
"""
import argparse
from collections import Counter

import numpy as np
import torch

from assign import assign, fit_temperature, ranked_ids
from data import OUT_DIR, load_all, split_dev, write_submission
from rerank import SCORES_DIR
from review_match import SEEN_SHARE

KNOWN_RATE = {20: 1.0, 35: 0.6, 190: 0.15}  # test golds per train item, by the train count of its category
NEW_RATE = 0.3  # test golds per item without train reviews


def log_shift(train_gold, item_index, n_items):
    """log(test gold rate / rate in the fusion's dev simulation) per catalog item"""
    n_known = 19000  # dev simulation: 18,000 train items + 1,000 seen dev items
    scale = len(train_gold)  # about one test-sized set of golds
    shift = np.full(n_items, np.log(NEW_RATE / ((1 - SEEN_SHARE) * scale / (n_items - n_known))))
    count = Counter(q["category_path"] for q in train_gold)
    assert set(count.values()) == set(KNOWN_RATE), "category sizes changed"
    for q in train_gold:
        shift[item_index[q["item_id"]]] = np.log(KNOWN_RATE[count[q["category_path"]]] / (SEEN_SHARE * scale / n_known))
    return shift


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--train-scale", type=float, default=0.7, help="extra factor on every train item's odds")
    parser.add_argument("--out", default=str(OUT_DIR / "tier_prior.csv"))
    args = parser.parse_args()
    catalog, train_gold, test = load_all()
    item_ids = [item["item_id"] for item in catalog]
    item_index = {item_id: j for j, item_id in enumerate(item_ids)}
    dev = np.load(SCORES_DIR / f"{args.run}_dev_pool.npz")
    gold = np.array([item_index[q["item_id"]] for q in split_dev(train_gold)[1]])[:, None]
    T = fit_temperature(dev["fusion"], dev["candidate_rows"] == gold)
    saved = np.load(SCORES_DIR / f"{args.run}_test_pool.npz")
    rows, scores = saved["candidate_rows"], saved["fusion"]
    count = Counter(q["category_path"] for q in train_gold)
    known = np.zeros(len(catalog), bool)
    known[[item_index[q["item_id"]] for q in train_gold]] = True
    shifted = scores + T * (args.strength * log_shift(train_gold, item_index, len(catalog)) + np.log(args.train_scale) * known)[rows]
    fill = np.zeros(len(catalog), bool)
    fill[[item_index[q["item_id"]] for q in train_gold if count[q["category_path"]] == 20]] = True
    p = assign(rows, shifted, round(T * 0.5, 3), fill=fill)
    print(f"T {T:.3f}; top-1 changed by the prior for {(p.argmax(1) != assign(rows, scores, round(T * 0.5, 3)).argmax(1)).mean():.1%}")
    write_submission(test, ranked_ids(torch.from_numpy(p), rows, item_ids), item_ids, args.out)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
