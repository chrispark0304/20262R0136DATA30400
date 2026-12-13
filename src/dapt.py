"""METHODS 29: domain-adaptive MLM pretraining of ModernBERT-base on the provided texts (Gururangan et al. 2020,
"Don't Stop Pretraining"), before the stage-3 fine-tune of METHODS 20. No labels are used.

Texts, one sequence each, in the forms the cross-encoder reads them:
  - every query's 5 reviews joined (data.query_text): all of train_gold (dev included) and all of test_queries.
    Dev's reviews go in as test's do, so dev stays a faithful stand-in for test. The PDF allows it: "You may use all
    provided data during training, including the reviews in test_queries.json."
  - every catalog item (data.item_text), empty ones skipped.
Reviews and items are never put in one sequence, so nothing links a query to its item.
Setting: 30% masking (ModernBERT's own), 1,024 tokens, 1 epoch, lr 1e-4 (warmup 6%, linear decay), batch 8 x 4
accumulation = 32; vocabulary logits only at the masked tokens (sparse_prediction).
1% of the sequences are held out; their MLM loss before and after training is the check that it adapted.
Checkpoints every 500 steps: a dropped run resumes. Output: checkpoints/dapt_modernbert-base (rerank.py's
"modernbert-dapt"), then the METHODS 20 recipe with --reranker modernbert-dapt.

Usage: python3 src/dapt.py --smoke     # GPU, ~2 min: the 64 longest sequences (peak memory), 4 steps, then deletes its output
       python3 src/dapt.py             # GPU, ~1 h on an L4 (estimate)
       python3 src/dapt.py --init checkpoints/dapt_modernbert-base --suffix _ep2 --lr 5e-5   # METHODS 31: one more
           epoch from the first DAPT checkpoint -> checkpoints/dapt_modernbert-base_ep2 (same held-out set: the
           "before" loss is the first DAPT's, so the assert checks that the extra epoch still helps)
"""
import argparse
import math
import os
import shutil

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch: less fragmentation
import torch
from datasets import Dataset
from transformers import (AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer,
                          TrainingArguments)

from data import ROOT, SEED, item_text, load_all, query_text, set_seed

BASE = "answerdotai/ModernBERT-base"
OUTPUT = ROOT / "checkpoints" / "dapt_modernbert-base"
MAX_LEN, MASKING, LR, BATCH, ACCUMULATION, HELD_OUT = 1024, 0.3, 1e-4, 8, 4, 0.01  # batch 16 x 1,024 ran out of memory on the L4


def texts():
    catalog, train_gold, test = load_all()
    reviews = [query_text(q) for q in train_gold + test]
    items = [t for t in map(item_text, catalog) if t.strip()]
    print(f"MLM texts: {len(reviews):,} review sets (train_gold {len(train_gold):,} + test {len(test):,}), "
          f"{len(items):,} items", flush=True)
    return reviews + items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--init", default=BASE, help="start checkpoint (METHODS 31: the first DAPT output)")
    parser.add_argument("--suffix", default="", help="appended to the output name, e.g. _ep2")
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    parser.add_argument("--batch", type=int, default=BATCH, help="per step; batch x accumulation stays 32")
    args = parser.parse_args()
    set_seed()
    output = OUTPUT.with_name(OUTPUT.name + args.suffix + ("_smoke" if args.smoke else ""))
    if (output / "config.json").exists():
        return print(f"{output} exists: delete it to retrain")
    work = output.with_name(output.name + "_work")  # trainer checkpoints, for resuming

    tokenizer = AutoTokenizer.from_pretrained(args.init)
    data = texts()
    if args.smoke:
        data = sorted(data, key=len)[-64:]  # the longest: the first batch of group_by_length is the longest, so test its memory
    tokenize = lambda batch: tokenizer(batch["text"], truncation=True, max_length=args.max_len)  # the collator finds the special tokens
    dataset = Dataset.from_dict({"text": data}).map(tokenize, batched=True, remove_columns=["text"])
    split = dataset.train_test_split(test_size=max(HELD_OUT, 8 / len(dataset)), seed=SEED)
    lengths = [len(x) for x in dataset["input_ids"]]
    print(f"{sum(lengths):,} tokens, {sum(n == args.max_len for n in lengths):,} sequences cut at {args.max_len}; "
          f"{len(split['train']):,} train / {len(split['test']):,} held out", flush=True)

    model = AutoModelForMaskedLM.from_pretrained(args.init, sparse_prediction=True)  # vocabulary logits only at masked tokens
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(work), num_train_epochs=1, max_steps=4 if args.smoke else -1, learning_rate=args.lr,
            warmup_ratio=0.06, lr_scheduler_type="linear", weight_decay=0.01, per_device_train_batch_size=args.batch,
            per_device_eval_batch_size=args.batch, gradient_accumulation_steps=BATCH * ACCUMULATION // args.batch, group_by_length=True,
            bf16=bf16, fp16=torch.cuda.is_available() and not bf16, logging_steps=1 if args.smoke else 100,
            save_strategy="steps", save_steps=500, save_total_limit=1, eval_strategy="no", report_to="none",
            seed=SEED, dataloader_num_workers=2),
        train_dataset=split["train"], eval_dataset=split["test"],
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm_probability=MASKING),
    )
    resume = any(work.glob("checkpoint-*"))
    before = None if resume else trainer.evaluate()["eval_loss"]  # a resumed run has no base model to measure
    trainer.train(resume_from_checkpoint=resume or None)
    after = trainer.evaluate()["eval_loss"]
    trainer.save_model(str(output))
    tokenizer.save_pretrained(str(output))
    shutil.rmtree(work, ignore_errors=True)
    print(f"saved {output}", flush=True)
    if before is None:
        print(f"held-out MLM loss after {after:.4f} (perplexity {math.exp(after):.2f}; resumed, no before)")
    else:
        print(f"held-out MLM loss {before:.4f} -> {after:.4f} (perplexity {math.exp(before):.2f} -> {math.exp(after):.2f})")
        assert args.smoke or after < before, f"MLM loss did not fall: do not fine-tune from {output}"
    if args.smoke:
        shutil.rmtree(output)
        print("smoke ok")


if __name__ == "__main__":
    main()
