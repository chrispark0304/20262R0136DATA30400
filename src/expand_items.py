"""METHODS #14: LLM document expansion (doc2query-style, item side only). GPT-4o mini reads catalog text only
(title, features, description; TA-approved, 2026-12-09) and writes, per item, short phrases a shopper might use in a
review. No review text, nor anything derived from reviews, is ever sent. Items go 100 per call (~500 calls for the
catalog); every request / response is logged to outputs/llm_log/<variant>/; a global call cap counts all logged calls.
The output is committed (expansions/<variant>.json), so run.sh never calls the API.

Needs OPENAI_API_KEY in the environment or in .env (gitignored; never printed).
Usage: python3 src/expand_items.py [--variant v1] [--limit 3]    # resumable: done items are skipped
"""
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

from data import OUT_DIR, ROOT, SEED, load_all

MODEL = "gpt-4o-mini"
BATCH = 100
FIELD_CHARS = 300  # per field: features / description are truncated
MAX_TOTAL_CALLS = 1000  # over all variants: the policy cap
PROMPTS = {
    "v1": ("You write search keywords for an online home and kitchen product catalog.",
           "For each product below, list 15-25 short words or phrases a shopper might use in a review to refer to it: "
           "everyday names for the product type, what it is used for and by whom, and attributes that tell it apart "
           "from similar products. Do not copy the title. Return JSON only: "
           '{{"<item_id>": "phrase; phrase; ..."}} with one key per product.\n\n{items}'),
    # v2: v1's phrases were mostly the item's own words plus generic praise; ask for the words reviewers use instead
    "v2": ("You know how shoppers describe home and kitchen products in their own words.",
           "For each product below, write 15-20 short words or phrases a buyer would use in a review of it that do NOT "
           "appear in its text: casual and alternative names for the item, what they used it for and where, who they "
           "bought it for, items it is used with, and how it is set up or cleaned. No generic praise (durable, easy to "
           "use, high quality, versatile, great, perfect, stylish). Return JSON only: "
           '{{"<item_id>": "phrase; phrase; ..."}} with one key per product.\n\n{items}'),
    # v3: v2 still filled ~70% of items with praise (stylish, perfect, versatile); slots that leave no room for it
    "v3": ("You know the words shoppers use in reviews of home and kitchen products.",
           "For each product below, fill four slots with short phrases of 1-3 words, nouns or verbs only, no "
           "adjectives, and no word that appears in the product's text:\n"
           "names: 3-5 other names people call this item (casual names, synonyms, broader or narrower types)\n"
           "uses: 3-5 things people do with it, or rooms and occasions they use it in\n"
           "with: 2-4 other objects it is used with, holds, or fits\n"
           "problems: 2-4 problems reviewers of this kind of item often report\n"
           "Never write praise or marketing words (stylish, durable, perfect, versatile, great, ideal, practical, "
           "easy, design, quality, gift, essential). Return JSON only: "
           '{{"<item_id>": "names: ...; ... | uses: ...; ... | with: ...; ... | problems: ...; ..."}} with one key per '
           "product.\n\n{items}"),
}


def api_key():
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    env = ROOT / ".env"
    for line in env.read_text().splitlines() if env.exists() else []:
        if line.startswith("OPENAI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit("OPENAI_API_KEY not set (environment or .env)")


def product_line(item):
    parts = [item.get("title") or ""] + [(item.get(k) or "")[:FIELD_CHARS] for k in ("features", "description")]
    return f"{item['item_id']}: " + " | ".join(" ".join(p.split()) for p in parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="v1", choices=list(PROMPTS))
    parser.add_argument("--limit", type=int, help="at most this many calls in this run (pilot: 3)")
    parser.add_argument("--workers", type=int, default=4)  # ~24k tokens per call: stay under tokens-per-minute limits
    args = parser.parse_args()

    catalog = load_all()[0]
    out_path = ROOT / "expansions" / f"{args.variant}.json"
    log_dir = OUT_DIR / "llm_log" / args.variant
    out_path.parent.mkdir(exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    done = json.loads(out_path.read_text()) if out_path.exists() else {}
    todo = [item for item in catalog if item["item_id"] not in done]
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    used = sum(1 for _ in (OUT_DIR / "llm_log").glob("*/*.json"))
    budget = min(MAX_TOTAL_CALLS - used, args.limit or len(batches))
    print(f"{len(done)} items done, {len(todo)} to go in {len(batches)} calls; {used} calls logged so far, "
          f"this run makes at most {budget}")
    if budget <= 0:
        return

    # no silent retries: every request is one logged call; the first error stops the run (rerun resumes)
    client, lock, stop = OpenAI(api_key=api_key(), max_retries=0, timeout=300), threading.Lock(), threading.Event()
    system, template = PROMPTS[args.variant]

    def call(batch):
        if stop.is_set():
            return 0
        with lock:  # reserve the call number (the cap counts logged calls)
            n = sum(1 for _ in (OUT_DIR / "llm_log").glob("*/*.json"))
            if n >= MAX_TOTAL_CALLS:
                return 0
            log_path = log_dir / f"{n:04d}_{int(time.time() * 1000)}.json"
            log_path.write_text("{}")
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": template.format(items="\n".join(map(product_line, batch)))}]
        try:
            response = client.chat.completions.create(model=MODEL, messages=messages, temperature=0, seed=SEED,
                                                      response_format={"type": "json_object"})
        except Exception as error:  # counts toward the cap; stop before more calls fail the same way
            log_path.write_text(json.dumps({"model": MODEL, "messages": messages, "error": repr(error)}, indent=1))
            stop.set()
            print(f"call failed, stopping: {type(error).__name__}", flush=True)
            return 0
        text, finish = response.choices[0].message.content, response.choices[0].finish_reason
        log_path.write_text(json.dumps({"model": MODEL, "messages": messages, "response": text, "finish_reason": finish,
                                        "usage": response.usage.model_dump()}, ensure_ascii=False, indent=1))
        try:
            got = json.loads(text)
        except (TypeError, json.JSONDecodeError):  # e.g. cut at the output limit (finish_reason "length")
            return 0
        wanted = {item["item_id"] for item in batch}
        got = {k: v if isinstance(v, str) else "; ".join(map(str, v)) for k, v in got.items() if k in wanted}
        with lock:
            done.update(got)
            out_path.write_text(json.dumps(done, ensure_ascii=False, indent=0, sort_keys=True))
        return len(got)

    with ThreadPoolExecutor(args.workers) as pool:
        filled = sum(pool.map(call, batches[:budget]))
    print(f"filled {filled} items; {len(done)} / {len(catalog)} done -> {out_path}")
    logs = [json.loads(path.read_text()) for path in log_dir.glob("*.json")]
    usage = [log["usage"] for log in logs if "usage" in log]
    print(f"{args.variant}: {len(logs)} calls logged ({len(logs) - len(usage)} failed, "
          f"{sum(log.get('finish_reason') == 'length' for log in logs)} cut at the output limit); tokens in "
          f"{sum(u['prompt_tokens'] for u in usage):,} / out {sum(u['completion_tokens'] for u in usage):,}")


if __name__ == "__main__":
    main()
