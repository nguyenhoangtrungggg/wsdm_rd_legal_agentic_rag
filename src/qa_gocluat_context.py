"""Prepare a paired QA run with extractive legal notes from the same ranked articles."""
from collections import Counter
from math import log
from pathlib import Path
import re

from legal_baselines import locator, words
from retrieve import ROOT, read_jsonl, readonly, write_jsonl

RESULTS = ROOT / "results/qa"
BASE = RESULTS / "jobs-legalsearch-r1-local.jsonl"
OUT = RESULTS / "jobs-legalsearch-gocluat-extractive.jsonl"


def passages(body):
    # Keep a paragraph and its continuation together where possible.
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    return [(i, "\n".join(lines[i:i+3])[:1800]) for i in range(len(lines))]


def notes(article_id, candidates, query, sections, frequencies, total):
    scored = []
    for pos, text in candidates:
        tokens = set(words(text))
        exact = any(re.search(rf"\bdieu\s+{re.escape(s)}\b", " ".join(words(text))) for s in sections)
        rarity = sum(log((total+1)/(frequencies[w]+1)) for w in tokens & query)
        scored.append((rarity + 10 * exact,pos,text))
    selected = []
    for score,pos,text in sorted(scored,key=lambda x:(-x[0],x[1])):
        if score and all(abs(pos-n["paragraph_number"]+1) >= 3 for n in selected):
            selected.append(dict(article_id=article_id,paragraph_number=pos+1,quote=text))
        if len(selected)==2:
            break
    return selected


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index",required=True,type=Path)
    args=parser.parse_args()
    jobs=read_jsonl(BASE)
    with readonly(args.index) as db:
        for job in jobs:
            data=job["input"]
            query=set(words(data["question"]+" "+data["fact"]))
            _,sections,_,_=locator(data["question"])
            pieces={}
            for article in data["retrieved_articles"]:
                aid=article["article_id"]
                body,=db.execute("SELECT body FROM articles WHERE id=?",(aid,)).fetchone()
                pieces[aid]=passages(body)
            frequencies=Counter(w for group in pieces.values() for _,p in group for w in set(words(p)))
            total=sum(map(len,pieces.values()))
            selected=[note for aid,ps in pieces.items() for note in notes(aid,ps,query,sections,frequencies,total)]
            data["source_notes"]=selected
            job["retriever"]="legalsearch-gocluat-extractive"
            job["system"]+=" Có thể dùng source_notes để đọc phần trọng yếu của các Điều trong top 5. Các đoạn này được trích từ toàn văn của chính các Điều đó. Khi trích căn cứ, vẫn dùng article_id."
            assert all(n["article_id"] in pieces for n in selected)
    assert len(jobs)==20
    write_jsonl(OUT,jobs)
    print(OUT)


if __name__=="__main__":
    main()
