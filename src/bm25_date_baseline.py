"""Run a document-date BM25 post-filter and prepare its zero-shot QA jobs."""
import argparse
import csv
from pathlib import Path
import json
from functools import lru_cache
from statistics import mean

from legal_baselines import LEGACY, locator
from qa import SYSTEM, shorten
from retrieve import CONFIG, ROOT, read_jsonl, readonly, write_jsonl

RESULTS = ROOT / "results"
NAME = "bm25-date-filter"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    args = parser.parse_args()
    questions = {r["id"]: r["question"] for r in read_jsonl(ROOT / CONFIG["inputs"])}
    facts = json.loads((ROOT / "data/qa-facts.json").read_text())
    rankings, jobs = [], []
    with readonly(CONFIG["corpus"]["sqlite"]) as corpus, readonly(args.index) as index:
        @lru_cache(maxsize=8192)
        def dates_for(did):
            if did in LEGACY:
                return LEGACY[did][1:]
            row = corpus.execute("SELECT metadata FROM documents WHERE id=?", (did,)).fetchone()
            meta = json.loads(row[0] or "{}")
            return tuple(meta.get(k) for k in ("issued_date", "effective_date", "expiration_date"))

        for row in read_jsonl(RESULTS / "bm25.jsonl"):
            qid = row["id"]
            question = questions[qid]
            dates = locator(question)[0]
            hits, articles = [], []
            for hit in row["candidates"]:
                aid = hit["article_id"]
                issued, effective, end = dates_for(aid.split(":", 1)[0])
                if dates and not any((not issued or issued <= d) and (not effective or effective <= d)
                                     and (not end or d < end) for d in dates):
                    continue
                hits.append(aid)
                code, title, body = index.execute("SELECT code,title,body FROM articles WHERE id=?", (aid,)).fetchone()
                excerpt, clipped = shorten(body, 6000)
                articles.append(dict(article_id=aid, code=code, title=title, text=excerpt, truncated=clipped,
                                     document_dates=dict(issued_date=issued,effective_date=effective,expiration_date=end)))
                if len(hits)==5:
                    break
            rankings.append(dict(id=qid,method=NAME,dates=dates,hits=hits))
            jobs.append(dict(id=qid,retriever=NAME,system=SYSTEM,input=dict(
                question=question,fact=facts[qid],retrieved_articles=articles)))
    gold = {r["id"]:set(r["gold_article_ids"]) for r in read_jsonl(ROOT / CONFIG["qrels_draft"])}
    assert len(rankings)==20 and all(len(r["hits"])==5 for r in rankings)
    scores = []
    for r in rankings:
        target = gold[r["id"]]
        positions = [k for k,aid in enumerate(r["hits"],1) if aid in target]
        scores.append(dict(id=r["id"],recall=len(positions)/len(target),rr=1/positions[0] if positions else 0,
                           missing=sorted(target-set(r["hits"]))))
    write_jsonl(RESULTS / f"{NAME}-top5.jsonl", rankings)
    write_jsonl(RESULTS / f"{NAME}-metrics.jsonl", scores)
    write_jsonl(RESULTS / "qa" / f"jobs-{NAME}.jsonl", jobs)
    with (RESULTS / f"{NAME}-summary.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["method","n","recall_at_5","mrr_at_5"])
        writer.writerow([NAME,len(scores),mean(r["recall"] for r in scores),mean(r["rr"] for r in scores)])
    print(mean(r["recall"] for r in scores),mean(r["rr"] for r in scores))


if __name__=="__main__":
    main()
