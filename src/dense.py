"""Dense retrieval (bi-encoder): zero-shot evaluation and fine-tuning with a list-wise (in-batch negative) loss.

Query modes:
    concat (default)   : the 5 reviews are joined into one text (long queries get truncated at --max-len)
    --split-reviews    : each review is encoded on its own, the query vector is the mean of the 5 review vectors
    --split-reviews --aggregator attention
                       : a Transformer encoder layer lets the 5 review vectors attend to each other before the mean

Usage:
    python3 src/dense.py --model e5 --train
    python3 src/dense.py --model e5 --train --split-reviews
    python3 src/dense.py --model e5 --train --split-reviews --aggregator attention
"""
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, losses)
from sentence_transformers.training_args import BatchSamplers
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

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
REVIEWS_PER_QUERY = 5
SCALE = 20.0  # same similarity scale as sentence-transformers' MultipleNegativesRankingLoss


class ReviewAttention(nn.Module):
    """Self-attention over the 5 review vectors of one query, then mean.

    No position embeddings: review order carries no meaning, so the output does not depend on it.
    Pre-norm residual layer whose output projections start at zero, so at initialization it is the identity
    and the query vector equals the plain mean (inputs have norm 1, so random outputs would swamp them).
    """

    def __init__(self, dim, heads=8):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=4 * dim, dropout=0.1,
                                                batch_first=True, norm_first=True)
        for projection in (self.layer.self_attn.out_proj, self.layer.linear2):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
        # unit-norm inputs have entries ~1/sqrt(dim); rescale to the ~1 scale the layer's updates live on
        # (the caller re-normalizes the output, so this factor does not change the final vector's scale)
        self.input_scale = dim ** 0.5

    def forward(self, review_embeddings):  # (queries, 5, dim) -> (queries, dim)
        return self.layer(review_embeddings * self.input_scale).mean(dim=1)


def aggregate(review_embeddings, aggregator):
    """(queries * 5, dim) normalized review vectors -> (queries, dim) normalized query vectors."""
    grouped = review_embeddings.view(-1, REVIEWS_PER_QUERY, review_embeddings.shape[-1])
    pooled = grouped.mean(dim=1) if aggregator is None else aggregator(grouped)
    return F.normalize(pooled, dim=-1)


def encode(model, texts, batch_size, max_len):
    model.max_seq_length = max_len
    return model.encode(texts, batch_size=batch_size, convert_to_tensor=True, normalize_embeddings=True,
                        show_progress_bar=True)


def encode_queries(model, queries, query_prefix, args, aggregator=None):
    if not args.split_reviews:
        return encode(model, [query_prefix + query_text(q) for q in queries], args.batch_size, args.max_len)
    review_texts = [query_prefix + r["text"] for q in queries for r in q["reviews"]]
    review_embeddings = encode(model, review_texts, args.batch_size, args.review_max_len)
    with torch.no_grad():
        return aggregate(review_embeddings.float(), aggregator)


def encode_items(model, catalog, doc_prefix, args):
    return encode(model, [doc_prefix + item_text(item) for item in catalog], args.batch_size, args.max_len)


def dense_search(model, item_ids, item_embeddings, queries, query_prefix, args, aggregator=None, k=CANDIDATES):
    query_embeddings = encode_queries(model, queries, query_prefix, args, aggregator)
    ranked_indices = []
    for start in range(0, len(query_embeddings), 1024):  # chunked so the score matrix fits in memory
        scores = query_embeddings[start:start + 1024] @ item_embeddings.T
        ranked_indices += torch.topk(scores, k=k, dim=1).indices.tolist()
    return [[item_ids[j] for j in row] for row in ranked_indices]


def evaluate(model, catalog, item_ids, dev, query_prefix, doc_prefix, args, label, aggregator=None):
    item_embeddings = encode_items(model, catalog, doc_prefix, args)
    dev_predictions = dense_search(model, item_ids, item_embeddings, dev, query_prefix, args, aggregator)
    print(f"[{label}] dev Recall@{TOP_K}: {recall_at_k(dev_predictions, dev):.4f}  "
          f"Recall@{CANDIDATES}: {recall_at_k(dev_predictions, dev, k=CANDIDATES):.4f}", flush=True)
    return item_embeddings


def fine_tune(model, train, item_by_id, query_prefix, doc_prefix, args, output_dir):
    """Concat mode: one text per query, trained with sentence-transformers' trainer."""
    model.max_seq_length = args.max_len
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


def embed_with_grad(model, texts, max_len):
    model.max_seq_length = max_len
    features = {key: value.to(model.device) if torch.is_tensor(value) else value
                for key, value in model.tokenize(texts).items()}
    return F.normalize(model(features)["sentence_embedding"].float(), dim=-1)


def fine_tune_split(model, train, item_by_id, query_prefix, doc_prefix, args, aggregator=None):
    """Split mode: query vector = aggregate of 5 review vectors, same loss/optimizer settings as fine_tune()."""
    # train_gold items are all distinct, so a batch never holds the same positive twice
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=list,
                        generator=torch.Generator().manual_seed(SEED))
    total_steps = len(loader) * args.epochs
    parameter_groups = [{"params": model.parameters(), "lr": args.lr}]
    if aggregator is not None:
        # new randomly initialized layer: larger learning rate than the pretrained encoder
        parameter_groups.append({"params": aggregator.parameters(), "lr": args.aggregator_lr})
        aggregator.train()
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=0.0)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    use_cuda = torch.cuda.is_available()
    model.train()
    # 160 reviews + 32 items per step with gradients do not fit in 24GB without it
    model[0].auto_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    step = 0
    for _ in range(args.epochs):
        for batch in loader:
            review_texts = [query_prefix + r["text"] for q in batch for r in q["reviews"]]
            positive_texts = [doc_prefix + item_text(item_by_id[q["item_id"]]) for q in batch]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                review_embeddings = embed_with_grad(model, review_texts, args.review_max_len)
                item_embeddings = embed_with_grad(model, positive_texts, args.max_len)
            query_embeddings = aggregate(review_embeddings, aggregator)
            scores = SCALE * query_embeddings @ item_embeddings.T
            loss = F.cross_entropy(scores, torch.arange(len(batch), device=scores.device))
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            if step % 50 == 0 or step == total_steps:
                print(f"step {step}/{total_steps} loss {loss.item():.4f}", flush=True)
    model.eval()
    if aggregator is not None:
        aggregator.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--train", action="store_true", help="fine-tune after zero-shot evaluation")
    parser.add_argument("--split-reviews", action="store_true", help="encode each review separately and average")
    parser.add_argument("--aggregator", choices=["mean", "attention"], default="mean",
                        help="how to combine the 5 review vectors (split mode)")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--aggregator-lr", type=float, default=1e-4)
    parser.add_argument("--max-len", type=int, default=512, help="max tokens for items (and concat queries)")
    parser.add_argument("--review-max-len", type=int, default=256, help="max tokens per review (split mode)")
    parser.add_argument("--smoke", action="store_true", help="tiny subset to check the code runs (CPU/Mac)")
    args = parser.parse_args()
    use_attention = args.aggregator == "attention"
    assert not use_attention or (args.split_reviews and args.train), "attention needs --split-reviews and --train"

    set_seed()
    model_name, query_prefix, doc_prefix = MODELS[args.model]
    catalog, train, test = load_all()
    assert all(len(q["reviews"]) == REVIEWS_PER_QUERY for q in train + test)
    train, dev = split_dev(train)
    if args.smoke:
        train, dev = train[:64], dev[:32]
        needed = {q["item_id"] for q in train + dev}
        catalog = [item for item in catalog if item["item_id"] in needed] + catalog[:500]
    item_ids = [item["item_id"] for item in catalog]
    item_by_id = {item["item_id"]: item for item in catalog}

    name = args.model + ("_split" if args.split_reviews else "") + ("_attn" if use_attention else "")
    model = SentenceTransformer(model_name)
    aggregator = ReviewAttention(model.get_sentence_embedding_dimension()).to(model.device) if use_attention else None
    if not use_attention:  # an untrained attention layer has no meaningful zero-shot score
        item_embeddings = evaluate(model, catalog, item_ids, dev, query_prefix, doc_prefix, args, f"{name} zero-shot")

    if args.train:
        name += "_ft"
        checkpoint_dir = ROOT / "checkpoints" / f"dense_{name}"
        if args.split_reviews:
            fine_tune_split(model, train, item_by_id, query_prefix, doc_prefix, args, aggregator)
        else:
            fine_tune(model, train, item_by_id, query_prefix, doc_prefix, args, checkpoint_dir)
        model.save(str(checkpoint_dir))
        if aggregator is not None:
            torch.save(aggregator.state_dict(), checkpoint_dir / "aggregator.pt")
        item_embeddings = evaluate(model, catalog, item_ids, dev, query_prefix, doc_prefix, args, name, aggregator)

    if not args.smoke:
        test_predictions = dense_search(model, item_ids, item_embeddings, test, query_prefix, args, aggregator)
        write_submission(test, test_predictions, item_ids, OUT_DIR / f"dense_{name}.csv")


if __name__ == "__main__":
    main()
