"""Compare the existing SIGIR Legal KG Search route with frozen pilot BM25."""
import argparse
import csv
import os
from statistics import mean
import sys
from pathlib import Path

from retrieve import CONFIG, ROOT, kg_repo, read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    sys.path.insert(0, str(kg_repo() / "sigir"))
    os.environ.setdefault("KG_SEARCH_CORPUS", CONFIG["corpus"]["sqlite"])
    os.environ.setdefault("KG_SEARCH_GRAPH", os.getenv("WSDM_GRAPH", str(ROOT / "external/graph.sqlite")))
    os.environ.setdefault("KG_SEARCH_DEVICE", "cpu")
    from services.legal_kg_search.app import health, search
    from services.legal_kg_search.models import SearchRequest

    questions = [row for row in read_jsonl(ROOT / CONFIG["inputs"]) if not args.only or row["id"] in args.only]
    gold = {row["id"]: set(row["gold_article_ids"]) for row in read_jsonl(ROOT / CONFIG["qrels_draft"])}
    pools = {row["id"]: row["candidates"] for row in read_jsonl(ROOT / "results/bm25.jsonl")}
    variants = {
        "api-dense": {"enabled": False},
        "api-dense-kg": {"enabled": True, "relations": ["AMENDS", "REPLACES", "REPEALS"],
                         "direction": "both", "depth": 1, "seed_k": 5, "max_nodes": 20},
    }
    results = ROOT / "results"
    raw, metrics = [], []
    print(health(), flush=True)
    for question in questions:
        qid = question["id"]
        rankings = {"pilot-bm25": pools[qid]}
        for name, graph in variants.items():
            payload = {"query": question["question"], "target": "article", "mode": "embedding",
                       "corpus_scope": "supported", "limit": 100, "candidate_k": 100, "graph": graph}
            data = search(SearchRequest(**payload))
            hits = [{"article_id": hit["id"], "source_unit_ids": hit["source_unit_ids"],
                     "origin": hit["origin"], "score": hit["score"]} for hit in data["items"]]
            rankings[name] = hits
            raw.append({"id": qid, "method": name, "request": payload, "graph": data["graph"],
                        "took_ms": data["took_ms"], "hits": hits})
        for name, hits in rankings.items():
            for k in (5, 100, 500) if name == "pilot-bm25" else (5, 100):
                found = set()
                first = 0
                for rank, hit in enumerate(hits[:k], 1):
                    relevant = ({hit["article_id"]} | set(hit.get("source_unit_ids", []))) & gold[qid]
                    found.update(relevant)
                    if relevant and not first:
                        first = rank
                metrics.append({"id": qid, "method": name, "k": k,
                                "recall": len(found) / len(gold[qid]),
                                "complete": int(found == gold[qid]), "rr": 1 / first if first else 0,
                                "found": sorted(found), "missing": sorted(gold[qid] - found)})
        print(qid, *(r["graph"]["added"] for r in raw[-2:]), flush=True)
    suffix = "-smoke" if args.only else ""
    write_jsonl(results / f"kg-api-hits{suffix}.jsonl", raw)
    write_jsonl(results / f"kg-api-metrics{suffix}.jsonl", metrics)
    with (results / f"kg-api-summary{suffix}.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["method", "k", "queries", "recall", "complete_count", "mrr"])
        for name, k in dict.fromkeys((r["method"], r["k"]) for r in metrics):
            rows = [r for r in metrics if (r["method"], r["k"]) == (name, k)]
            result = [name, k, len(rows), mean(r["recall"] for r in rows),
                      sum(r["complete"] for r in rows), mean(r["rr"] for r in rows)]
            writer.writerow(result)
            print(*result)


if __name__ == "__main__":
    main()
