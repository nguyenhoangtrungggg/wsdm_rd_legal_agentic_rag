"""Measure ranked candidate coverage at shared retrieval cutoffs."""
import argparse
import csv
from pathlib import Path
from statistics import mean
import sys

from retrieve import CONFIG, ROOT, kg_repo, read_jsonl, write_jsonl

CUTS = (1, 3, 5, 10, 50, 100, 200, 500)
RESULTS = ROOT / "results"


def dense_rankings(questions):
    sys.path.insert(0, str(kg_repo() / "sigir"))
    from services.legal_kg_search.engine import Engine
    from services.legal_kg_search.models import SearchRequest

    engine = Engine(corpus=CONFIG["corpus"]["sqlite"])
    for row in questions:
        request = SearchRequest(query=row["question"], mode="embedding", corpus_scope="supported",
                                candidate_k=500)
        hits = engine.embedding(request)
        yield {"id": row["id"], "hits": [{"article_id": h["id"], "source_unit_ids": engine.raw_ids(h["id"])}
                                        for h in hits]}
        print(row["id"], len(hits), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-rank", action="store_true")
    args = parser.parse_args()
    questions = read_jsonl(ROOT / CONFIG["inputs"])
    dense_path = RESULTS / "api-dense-rank500.jsonl"
    if args.api_rank:
        write_jsonl(dense_path, list(dense_rankings(questions)))
        return
    gold = {r["id"]: set(r["gold_article_ids"]) for r in read_jsonl(ROOT / CONFIG["qrels_draft"])}
    eligible = {r["id"] for r in read_jsonl(RESULTS / "eligibility.jsonl") if r["run_embedding"]}
    bm25 = {r["id"]: r["candidates"] for r in read_jsonl(RESULTS / "bm25.jsonl")}
    dense = {r["id"]: r["hits"] for r in read_jsonl(dense_path)}
    aiteam = {r["id"]: r["top200"] for r in read_jsonl(RESULTS / "aiteamvn-rank200.jsonl")}
    assert set(dense) == set(bm25) == set(gold) and set(aiteam) == eligible
    assert all(len(hits) == 500 for hits in dense.values())
    for qid, hits in aiteam.items():
        assert len({h["article_id"] for h in hits}) == 200
        assert {h["article_id"] for h in hits} <= {h["article_id"] for h in bm25[qid]}
    methods = [("BM25", bm25, 500), ("AITeamVN", aiteam, 200), ("API Dense", dense, 500)]
    for slug, label in (("qwen-06b", "Qwen 0.6B"), ("qwen-4b", "Qwen 4B")):
        path = RESULTS / f"{slug}-rank200.jsonl"
        if path.exists():
            rankings = {r["id"]: r["top200"] for r in read_jsonl(path)}
            saved = {r["id"]: r["top5"] for r in read_jsonl(RESULTS / f"top5-{slug}.jsonl")}
            assert set(rankings) == set(saved) == eligible
            for qid, hits in rankings.items():
                assert len({h["article_id"] for h in hits}) == 200
                assert {h["article_id"] for h in hits} <= {h["article_id"] for h in bm25[qid]}
                if [h["article_id"] for h in hits[:5]] != [h["article_id"] for h in saved[qid]]:
                    print(f"Top 5 changed on rerun: {label} {qid}")
            methods.append((label, rankings, 200))
        else:
            rows = read_jsonl(RESULTS / f"top5-{slug}.jsonl")
            rankings = {r["id"]: r["top5"] for r in rows}
            assert len(rows) == len(eligible) and set(rankings) == eligible
            methods.append((label, rankings, 5))
    output = []
    for method, rankings, depth in methods:
        for cohort, ids in (("20 câu", set(gold)), ("13 câu", eligible)):
            for k in CUTS:
                if k > depth:
                    continue
                recalls, rr, complete = [], [], []
                for qid in sorted(ids):
                    found, first = set(), 0
                    for pos, hit in enumerate(rankings.get(qid, [])[:k], 1):
                        relevant = ({hit["article_id"]} | set(hit.get("source_unit_ids", []))) & gold[qid]
                        found.update(relevant)
                        if relevant and not first:
                            first = pos
                    recalls.append(len(found) / len(gold[qid]))
                    rr.append(1 / first if first else 0)
                    complete.append(found == gold[qid])
                output.append(dict(method=method,cohort=cohort,k=k,n=len(ids),recall=mean(recalls),
                                   mrr=mean(rr),complete_count=sum(complete)))
    with (RESULTS / "retrieval-cutoffs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
