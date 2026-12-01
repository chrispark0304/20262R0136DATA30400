"""BM25 baseline: query = 5 concatenated reviews, document = product metadata text."""
import bm25s

from data import (OUT_DIR, TOP_K, item_text, load_all, query_text, recall_at_k, set_seed,
                  split_dev, write_submission)


def bm25_search(retriever, item_ids, queries, k=TOP_K):
    query_tokens = bm25s.tokenize([query_text(q) for q in queries], stopwords="en", show_progress=False)
    ranked_indices, _ = retriever.retrieve(query_tokens, k=k, n_threads=-1, show_progress=False)
    return [[item_ids[j] for j in row] for row in ranked_indices]


def main():
    set_seed()
    catalog, train, test = load_all()
    item_ids = [item["item_id"] for item in catalog]

    retriever = bm25s.BM25()  # default k1=1.5, b=0.75
    item_tokens = bm25s.tokenize([item_text(item) for item in catalog], stopwords="en", show_progress=False)
    retriever.index(item_tokens, show_progress=False)

    _, dev = split_dev(train)
    dev_predictions = bm25_search(retriever, item_ids, dev)
    print(f"dev Recall@{TOP_K}: {recall_at_k(dev_predictions, dev):.4f}")

    test_predictions = bm25_search(retriever, item_ids, test)
    write_submission(test, test_predictions, item_ids, OUT_DIR / "bm25.csv")


if __name__ == "__main__":
    main()
