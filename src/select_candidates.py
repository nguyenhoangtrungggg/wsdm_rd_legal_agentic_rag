"""Select BM25 pools that contain every required article for offline reranking."""
from retrieve import CONFIG, ROOT, read_jsonl, write_jsonl


def main():
    results = ROOT / "results"
    gold = {r["id"]: set(r["gold_article_ids"]) for r in read_jsonl(ROOT / CONFIG["qrels_draft"])}
    pools = read_jsonl(results / "bm25.jsonl")
    if {p["id"] for p in pools} != gold.keys() or len(pools) != len(gold):
        raise ValueError("BM25 pools do not match pilot qrels")
    eligible, report = [], []
    for pool in pools:
        qid = pool["id"]
        present = {hit["article_id"] for hit in pool["candidates"]}
        missing = sorted(gold[qid] - present)
        report.append(dict(id=qid, run_embedding=not missing,
                           found=len(gold[qid])-len(missing), required=len(gold[qid]),
                           missing_article_ids=missing))
        if not missing:
            eligible.append(pool)
    write_jsonl(results / "bm25-eligible.jsonl", eligible)
    write_jsonl(results / "eligibility.jsonl", report)
    print(f"Embedding eligible: {len(eligible)}/{len(pools)}", flush=True)


if __name__ == "__main__":
    main()
