"""METHODS 19: evidence for "is this query's gold a train item?" (seen) from the whole train memory, not only the
candidates. A seen test query is the twin of one train query (same item, the other 5 reviews), so its reviews should
find that item's reviews again: each query review retrieves its K nearest train reviews (e5-base-v2 zero-shot, review
to review), and each train item gets one vote per query review that retrieved it. Twins concentrate the votes on one
item; queries without a twin scatter them. The TOP voted items are then scored review x review with the r2r
cross-encoder (checkpoints/r2r_minilm6_lambda), all pairs kept.

Three settings, written to outputs/seen/<setting>.npz:
    dev_sim  : the dev simulation of review_match.py (seen: 3 query reviews, 2 memory reviews), labels known
    dev_null : dev queries (5 reviews) against the 5-review memory of the train split: no query has a twin, the
               same sizes as test, so it is the "unseen" distribution of test
    test     : test queries against the 5-review memory of all train_gold
Keys: items (Q, TOP) catalog indices by votes, votes (Q, TOP), sim_sum / sim_max (Q, TOP) e5 cosine,
r2r (Q, TOP, query reviews, memory reviews) logits (NaN padded), and seen (dev_sim only).

Usage: python3 src/seen_detect.py    # GPU ~25 min (L4); e5 embeddings are cached in outputs/seen/
"""
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.cross_encoder import CrossEncoder

from data import OUT_DIR, ROOT, load_all, split_dev
from rerank import predict
from review_match import simulate_dev

K, TOP, MAX_REVIEWS = 10, 5, 5
SEEN_DIR = OUT_DIR / "seen"


def embed(model, texts, name):
    path = SEEN_DIR / f"e5_{name}.npy"
    if path.exists():
        return torch.from_numpy(np.load(path))
    vectors = model.encode(["query: " + t for t in texts], batch_size=256, convert_to_tensor=True,
                           normalize_embeddings=True, show_progress_bar=True).half().cpu()
    np.save(path, vectors.numpy())
    return vectors


def votes(query_vectors, query_owner, memory_vectors, memory_item, n_queries):
    """-> items, votes, sim_sum, sim_max (n_queries, TOP): each query review votes once per item in its top-K"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    memory_vectors = memory_vectors.to(device)
    sims, idx = [], []
    for start in range(0, len(query_vectors), 4096):
        s = query_vectors[start:start + 4096].to(device) @ memory_vectors.T
        top = s.float().topk(K, dim=1)
        sims.append(top.values.cpu())
        idx.append(top.indices.cpu())
    sims, items = torch.cat(sims).numpy(), memory_item[torch.cat(idx).numpy()]
    out = {k: np.full((n_queries, TOP), v) for k, v in (("items", -1), ("votes", 0.0), ("sim_sum", 0.0), ("sim_max", 0.0))}
    per_query = {}
    for r, q in enumerate(query_owner):
        best = {}
        for j, s in zip(items[r], sims[r]):
            best[j] = max(best.get(j, -1.0), s)  # one vote per review per item
        for j, s in best.items():
            v = per_query.setdefault(q, {}).setdefault(j, [0, 0.0, 0.0])
            v[0], v[1], v[2] = v[0] + 1, v[1] + s, max(v[2], s)
    for q, cand in per_query.items():
        ranked = sorted(cand.items(), key=lambda t: (-t[1][0], -t[1][1]))[:TOP]
        for t, (j, (n, total, peak)) in enumerate(ranked):
            out["items"][q, t], out["votes"][q, t], out["sim_sum"][q, t], out["sim_max"][q, t] = j, n, total, peak
    return out


def r2r_scores(model, queries, items, memory):
    pairs, slots = [], []
    for i, q in enumerate(queries):
        for t, j in enumerate(items[i]):
            if j >= 0:
                for a, r in enumerate(q["reviews"]):
                    for b, m in enumerate(memory[j]):
                        pairs.append((r["text"], m["text"]))
                        slots.append((i, t, a, b))
    logits = predict(model, pairs, 256)
    out = np.full(items.shape + (MAX_REVIEWS, MAX_REVIEWS), np.nan, dtype=np.float32)
    i, t, a, b = np.array(slots).T
    out[i, t, a, b] = logits
    return out


def main():
    SEEN_DIR.mkdir(parents=True, exist_ok=True)
    catalog, train_gold, test = load_all()
    train, dev = split_dev(train_gold)
    item_index = {item["item_id"]: j for j, item in enumerate(catalog)}
    e5 = SentenceTransformer("intfloat/e5-base-v2")
    e5.max_seq_length = 256
    gold_reviews = [(item_index[q["item_id"]], r) for q in train_gold for r in q["reviews"]]
    gold_vectors = embed(e5, [r["text"] for _, r in gold_reviews], "train_gold")
    vector_of = {id(r): v for (_, r), v in zip(gold_reviews, gold_vectors)}  # dev reviews are train_gold reviews too
    test_vectors = embed(e5, [r["text"] for q in test for r in q["reviews"]], "test")
    cross = CrossEncoder(str(ROOT / "checkpoints" / "r2r_minilm6_lambda"), num_labels=1, max_length=512)

    sim_queries, seen, sim_memory = simulate_dev(dev, train, item_index)
    train_memory = {item_index[q["item_id"]]: q["reviews"] for q in train}
    all_memory = {item_index[q["item_id"]]: q["reviews"] for q in train_gold}
    settings = {"dev_sim": (sim_queries, sim_memory, None), "dev_null": (dev, train_memory, None),
                "test": (test, all_memory, test_vectors)}
    for name, (queries, memory, q_vectors) in settings.items():
        owner = np.array([i for i, q in enumerate(queries) for _ in q["reviews"]])
        if q_vectors is None:
            q_vectors = torch.stack([vector_of[id(r)] for q in queries for r in q["reviews"]])
        mem = [(j, r) for j, revs in memory.items() for r in revs]
        out = votes(q_vectors, owner, torch.stack([vector_of[id(r)] for _, r in mem]), np.array([j for j, _ in mem]),
                    len(queries))
        print(f"{name}: {len(queries)} queries, memory {len(memory)} items; top item votes "
              + " ".join(f"{v}:{np.mean(out['votes'][:, 0] == v):.3f}" for v in range(1, MAX_REVIEWS + 1)), flush=True)
        out["r2r"] = r2r_scores(cross, queries, out["items"], memory)
        if name == "dev_sim":
            out["seen"] = seen.numpy()
            gold = np.array([item_index[q["item_id"]] for q in dev])
            top1 = out["items"][:, 0] == gold
            print(f"  dev_sim seen queries: gold is the top-voted item {top1[out['seen']].mean():.3f}, "
                  f"in the top-{TOP} {(out['items'] == gold[:, None]).any(1)[out['seen']].mean():.3f}", flush=True)
        np.savez(SEEN_DIR / f"{name}.npz", **out)
        print(f"saved {SEEN_DIR / name}.npz", flush=True)


if __name__ == "__main__":
    main()
