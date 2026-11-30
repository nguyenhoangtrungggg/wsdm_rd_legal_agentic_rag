"""Rank the frozen BM25 candidates with one local embedding checkpoint."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from retrieve import CONFIG, ROOT, read_jsonl, readonly, write_jsonl


def article_segments(prefix, body, tokenizers, maximum):
    text = prefix + body
    if all(len(tok(text, verbose=False)["input_ids"]) <= maximum for tok in tokenizers):
        return [text]
    middle = len(body) // 2
    boundaries = [body.rfind("\n", middle // 2, middle), body.find("\n", middle, middle + middle // 2)]
    choices = [pos for pos in boundaries if pos > 0]
    split = min(choices, key=lambda pos: abs(pos - middle)) if choices else body.rfind(" ", 0, middle)
    split = split if split > 0 else middle
    if split < 1:
        raise ValueError("Article prefix exceeds embedding budget")
    return (article_segments(prefix, body[:split], tokenizers, maximum)
            + article_segments(prefix, body[split:].lstrip(), tokenizers, maximum))


@torch.inference_mode()
def embed(model, tokenizer, texts, *, qwen, maximum, batch_size):
    encoded = tokenizer(texts, verbose=False)["input_ids"]
    if max(map(len, encoded)) > maximum:
        raise ValueError("Input exceeds configured token budget")
    order = sorted(range(len(texts)), key=lambda i: len(encoded[i]))
    vectors = [None] * len(order)
    offset = 0
    while offset < len(order):
        size = min(batch_size, len(order) - offset)
        while size > 1 and size * len(encoded[order[offset + size - 1]]) > 4096:
            size //= 2
        batch = order[offset:offset + size]
        features = tokenizer.pad({"input_ids": [encoded[i] for i in batch]}, return_tensors="pt").to(model.device)
        try:
            hidden = model(**features, use_cache=False).last_hidden_state if qwen else model(**features).last_hidden_state
            pooled = hidden[:, -1] if qwen else hidden[:, 0]
            result = torch.nn.functional.normalize(pooled.float(), dim=1).cpu().numpy()
            del hidden, pooled, features
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            del features
            torch.cuda.empty_cache()
            batch_size = size // 2
            continue
        for i, vector in zip(batch, result):
            vectors[i] = vector
        offset += size
        if offset == len(order) or offset % 256 < size:
            print(f"Encoded {offset}/{len(order)}", flush=True)
    return np.stack(vectors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--pools", type=Path, default=ROOT / "results/bm25.jsonl")
    parser.add_argument("--model", choices=[r["id"] for r in CONFIG["retrieval"]["models"]], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--top-k", type=int, default=CONFIG["retrieval"]["top_k"])
    args = parser.parse_args()
    cfg = CONFIG["retrieval"]
    if not 1 <= args.top_k <= cfg["bm25_k"]:
        parser.error("--top-k must be within the candidate pool size")
    questions = {row["id"]: row["question"] for row in read_jsonl(ROOT / CONFIG["inputs"])}
    pools = [r for r in read_jsonl(args.pools) if not args.only or r["id"] in args.only]
    if not pools or (args.only and {r["id"] for r in pools} != set(args.only)):
        raise ValueError("Missing requested candidate pools")
    qwen = args.model.startswith("Qwen/")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    tokenizer.padding_side = "left" if qwen else "right"
    tokenizers = [AutoTokenizer.from_pretrained(p, local_files_only=True) for p in set(args.checkpoints)]
    maximum = cfg["max_sequence_tokens"]
    article_ids = sorted({r["article_id"] for p in pools for r in p["candidates"]})
    segments, spans = [], {}
    with readonly(args.index) as index:
        for aid in article_ids:
            code, title, body = index.execute("SELECT code,title,body FROM articles WHERE id=?", (aid,)).fetchone()
            parts = article_segments(f"{code or ''}\n{title or ''}\n", body, tokenizers, maximum)
            spans[aid] = slice(len(segments), len(segments) + len(parts))
            segments.extend(parts)
    print(f"{args.model} {args.checkpoint.name} | {len(article_ids)} articles, {len(segments)} segments", flush=True)
    model = AutoModel.from_pretrained(args.checkpoint, local_files_only=True,
                                      dtype=torch.float16, attn_implementation="sdpa").to(args.device).eval()
    vectors = embed(model, tokenizer, segments, qwen=qwen, maximum=maximum, batch_size=args.batch_size)
    query_text = [questions[p["id"]] for p in pools]
    if qwen:
        query_text = [f"Instruct: {cfg['qwen_query_instruction']}\nQuery: {text}" for text in query_text]
    query_vectors = embed(model, tokenizer, query_text, qwen=qwen, maximum=maximum, batch_size=args.batch_size)
    rows = []
    for pool, vector in zip(pools, query_vectors):
        scores = vectors @ vector
        hits = []
        for rank, candidate in enumerate(pool["candidates"], 1):
            aid = candidate["article_id"]
            local = scores[spans[aid]]
            best = int(local.argmax())
            hits.append({"article_id": aid, "score": float(local[best]), "bm25_rank": rank, "segment": best + 1})
        hits.sort(key=lambda hit: (-hit["score"], hit["bm25_rank"]))
        rows.append({"id": pool["id"], "model": args.model, "revision": args.checkpoint.name,
                     f"top{args.top_k}": hits[:args.top_k]})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out, rows)
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
