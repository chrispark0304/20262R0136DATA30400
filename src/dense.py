"""Dense retrieval (bi-encoder): zero-shot evaluation and fine-tuning with a list-wise (in-batch negative) loss.

Usage:
    python3 src/dense.py --model e5             # zero-shot only
    python3 src/dense.py --model e5 --train     # zero-shot, fine-tune on train split, evaluate again
"""
import argparse

import torch
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, losses)
from sentence_transformers.training_args import BatchSamplers

from data import (OUT_DIR, ROOT, SEED, TOP_K, item_text, load_all, query_text, recall_at_k,
                  set_seed, split_dev, write_submission)

# name -> (Hugging Face model, query prefix, document prefix). All checked: no Amazon data in training.
MODELS = {
    "e5": ("intfloat/e5-base-v2", "query: ", "passage: "),
    "contriever": ("facebook/contriever-msmarco", "", ""),
    "minilm": ("sentence-transformers/msmarco-MiniLM-L6-cos-v5", "", ""),
    "bert": ("bert-base-uncased", "", ""),
}
CANDIDATES = 100


def encode(model, texts, batch_size):
    return model.encode(texts, batch_size=batch_size, convert_to_tensor=True, normalize_embeddings=True,
                        show_progress_bar=True)


def dense_search(model, item_ids, item_embeddings, queries, query_prefix, batch_size, k=CANDIDATES):
    query_embeddings = encode(model, [query_prefix + query_text(q) for q in queries], batch_size)
    ranked_indices = []
    for start in range(0, len(query_embeddings), 1024):  # chunked so the score matrix fits in memory
        scores = query_embeddings[start:start + 1024] @ item_embeddings.T
        ranked_indices += torch.topk(scores, k=k, dim=1).indices.tolist()
    return [[item_ids[j] for j in row] for row in ranked_indices]


def evaluate(model, catalog, item_ids, dev, query_prefix, doc_prefix, batch_size, label):
    item_embeddings = encode(model, [doc_prefix + item_text(item) for item in catalog], batch_size)
    dev_predictions = dense_search(model, item_ids, item_embeddings, dev, query_prefix, batch_size)
    print(f"[{label}] dev Recall@{TOP_K}: {recall_at_k(dev_predictions, dev):.4f}  "
          f"Recall@{CANDIDATES}: {recall_at_k(dev_predictions, dev, k=CANDIDATES):.4f}", flush=True)
    return item_embeddings


def fine_tune(model, train, item_by_id, query_prefix, doc_prefix, args, output_dir):
    train_pairs = Dataset.from_dict({
        "anchor": [query_prefix + query_text(q) for q in train],
        "positive": [doc_prefix + item_text(item_by_id[q["item_id"]]) for q in train],
    })
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        fp16=torch.cuda.is_available(),
        batch_sampler=BatchSamplers.NO_DUPLICATES,  # duplicate positives in a batch would be false negatives
        save_strategy="no",
        logging_steps=50,
        report_to="none",
        seed=SEED,
    )
    # list-wise softmax over (1 positive + other queries' positives in the batch as negatives)
    loss = losses.MultipleNegativesRankingLoss(model)
    SentenceTransformerTrainer(model=model, args=training_args, train_dataset=train_pairs, loss=loss).train()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--train", action="store_true", help="fine-tune after zero-shot evaluation")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--smoke", action="store_true", help="tiny subset to check the code runs (CPU/Mac)")
    args = parser.parse_args()

    set_seed()
    model_name, query_prefix, doc_prefix = MODELS[args.model]
    catalog, train, test = load_all()
    train, dev = split_dev(train)
    if args.smoke:
        train, dev = train[:64], dev[:32]
        needed = {q["item_id"] for q in train + dev}
        catalog = [item for item in catalog if item["item_id"] in needed] + catalog[:500]
    item_ids = [item["item_id"] for item in catalog]
    item_by_id = {item["item_id"]: item for item in catalog}

    model = SentenceTransformer(model_name)
    model.max_seq_length = args.max_len
    item_embeddings = evaluate(model, catalog, item_ids, dev, query_prefix, doc_prefix, args.batch_size,
                               f"{args.model} zero-shot")

    suffix = ""
    if args.train:
        suffix = "_ft"
        output_dir = ROOT / "checkpoints" / f"dense_{args.model}{suffix}"
        fine_tune(model, train, item_by_id, query_prefix, doc_prefix, args, output_dir)
        model.save(str(output_dir))
        item_embeddings = evaluate(model, catalog, item_ids, dev, query_prefix, doc_prefix, args.batch_size,
                                   f"{args.model}{suffix}")

    if not args.smoke:
        test_predictions = dense_search(model, item_ids, item_embeddings, test, query_prefix, args.batch_size)
        write_submission(test, test_predictions, item_ids, OUT_DIR / f"dense_{args.model}{suffix}.csv")


if __name__ == "__main__":
    main()
