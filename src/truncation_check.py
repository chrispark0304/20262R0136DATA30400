"""Does cutting concat queries at --max-len tokens hurt? Dev Recall of a fine-tuned dense checkpoint, by query length.

Usage (after `python3 src/dense.py --model e5 --train`):
    python3 src/truncation_check.py --model e5
"""
import argparse

from sentence_transformers import SentenceTransformer

from data import ROOT, load_all, query_text, recall_at_k, set_seed, split_dev
from dense import CANDIDATES, MODELS, dense_search, encode_items

LENGTH_BINS = [(0, 256), (257, 512), (513, 768), (769, 1024), (1025, 10 ** 9)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="e5")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=512)
    parser.set_defaults(split_reviews=False)  # read by dense.encode_queries
    args = parser.parse_args()

    set_seed()
    _, query_prefix, doc_prefix = MODELS[args.model]
    catalog, train, _ = load_all()
    _, dev = split_dev(train)
    model = SentenceTransformer(str(ROOT / "checkpoints" / f"dense_{args.model}_ft"))
    item_ids = [item["item_id"] for item in catalog]

    item_embeddings = encode_items(model, catalog, doc_prefix, args)
    predictions = dense_search(model, item_ids, item_embeddings, dev, query_prefix, args)
    # token count with special tokens, before truncation
    lengths = [len(model.tokenizer(query_prefix + query_text(q))["input_ids"]) for q in dev]

    print(f"all: {len(dev)} queries  R@10 {recall_at_k(predictions, dev):.4f}")
    for low, high in LENGTH_BINS:
        group = [(p, q) for p, q, n in zip(predictions, dev, lengths) if low <= n <= high]
        if not group:
            continue
        group_predictions, group_queries = zip(*group)
        status = "fits" if high <= args.max_len else "truncated"
        print(f"tokens {low}-{high} ({status}): {len(group)} queries  "
              f"R@10 {recall_at_k(group_predictions, group_queries):.4f}  "
              f"R@{CANDIDATES} {recall_at_k(group_predictions, group_queries, k=CANDIDATES):.4f}")


if __name__ == "__main__":
    main()
