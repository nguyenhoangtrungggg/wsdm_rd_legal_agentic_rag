"""Score ranked article IDs against the pilot article qrels."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from retrieve import CONFIG, ROOT, read_jsonl


def score(ids, gold):
    matches = [rank for rank, aid in enumerate(ids, 1) if aid in gold]
    return len(matches) / len(gold), 1 / matches[0] if matches else 0, int(len(matches) == len(gold))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    gold = {r["id"]: set(r["gold_article_ids"]) for r in read_jsonl(ROOT / CONFIG["qrels_draft"])}
    pools = {r["id"]: [a["article_id"] for a in r["candidates"]]
             for r in read_jsonl(args.results / "bm25.jsonl")}
    if pools.keys() != gold.keys() or any(len(set(ids)) != len(ids) for ids in pools.values()):
        raise ValueError("BM25 pools do not match pilot qrels")
    eligible = {qid for qid, ids in pools.items() if gold[qid] <= set(ids)}
    methods = {"BM25@500": pools, "BM25": {qid: ids[:5] for qid, ids in pools.items()}}
    for path in sorted(args.results.glob("top5-*.jsonl")):
        rows = read_jsonl(path)
        model, = {r["model"] for r in rows}
        ranked = {r["id"]: [a["article_id"] for a in r["top5"]] for r in rows}
        if ranked.keys() != eligible or len(rows) != len(eligible):
            raise ValueError(f"Incomplete ranking: {path}")
        for qid, ids in ranked.items():
            if len(set(ids)) != min(5, len(pools[qid])) or not set(ids) <= set(pools[qid]):
                raise ValueError(f"Invalid top 5: {model} {qid}")
        methods[model] = {qid: ranked.get(qid, []) for qid in gold}
    detail, summary = [], []
    for model, ranked in methods.items():
        rows = []
        for qid, ids in ranked.items():
            group = qid.split("-")[0]
            recall, mrr, complete = score(ids, gold[qid])
            row = dict(model=model, id=qid, topic=group, eligible=qid in eligible, recall=recall, mrr=mrr, complete=complete)
            rows.append(row)
            detail.append(row)
        for group in ["ALL", "ELIGIBLE", *sorted({r["topic"] for r in rows})]:
            subset = [r for r in rows if group == "ALL" or (group == "ELIGIBLE" and r["eligible"]) or r["topic"] == group]
            if not subset:
                continue
            summary.append(dict(model=model, topic=group, n=len(subset),
                                recall=mean(r["recall"] for r in subset),
                                mrr=mean(r["mrr"] for r in subset),
                                complete=mean(r["complete"] for r in subset),
                                complete_count=sum(r["complete"] for r in subset)))
    for filename, rows in (("metrics-by-question.csv", detail), ("metrics-summary.csv", summary)):
        with (args.results / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    for row in summary:
        if row["topic"] == "ALL":
            print(row)


if __name__ == "__main__":
    main()
