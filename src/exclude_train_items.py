"""Hypothesis check: test gold items never appear in train_gold, so train items can be dropped from test predictions.

Dev simulation drops only the 18k non-dev train items (dev gold items are train items themselves).
Test drops all 20k train_gold items from the dense top-1000, keeps the first 10.

Usage (after `python3 src/candidates.py --model e5`):
    python3 src/exclude_train_items.py
"""
import numpy as np

from data import OUT_DIR, TOP_K, load_all, recall_at_k, split_dev, write_submission


def drop_items(ranked_indices, banned, item_ids, k=TOP_K):
    return [[item_ids[j] for j in row if j not in banned][:k] for row in ranked_indices]


def load_candidates(split, queries):
    candidates = np.load(OUT_DIR / "candidates" / f"{split}.npz")
    assert candidates["query_ids"].tolist() == [q["query_id"] for q in queries], split
    return candidates["dense_idx"]


def main():
    catalog, train_gold, test = load_all()
    train, dev = split_dev(train_gold)
    item_ids = [item["item_id"] for item in catalog]
    item_index = {item_id: j for j, item_id in enumerate(item_ids)}

    dev_ranked = load_candidates("dev", dev)
    dev_banned = {item_index[q["item_id"]] for q in train}
    print(f"dev R@10 as is: {recall_at_k(drop_items(dev_ranked, set(), item_ids), dev):.4f}  "
          f"without the {len(dev_banned):,} other train items: "
          f"{recall_at_k(drop_items(dev_ranked, dev_banned, item_ids), dev):.4f}")

    test_ranked = load_candidates("test", test)
    banned = {item_index[q["item_id"]] for q in train_gold}
    train_slots = np.isin(test_ranked[:, :TOP_K], list(banned)).mean()
    print(f"test: {train_slots:.1%} of the original top-10 slots are train items")
    write_submission(test, drop_items(test_ranked, banned, item_ids), item_ids,
                     OUT_DIR / "dense_e5_ft_no_train_items.csv")


if __name__ == "__main__":
    main()
