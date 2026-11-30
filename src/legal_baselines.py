"""Run two Vietnamese legal retrieval adaptations on the frozen pilot corpus."""
import argparse
import csv
from datetime import date
from functools import lru_cache
import json
import os
from pathlib import Path
import re
from statistics import mean
import unicodedata

from qa import SYSTEM, shorten
from retrieve import CONFIG, ROOT, read_jsonl, readonly, write_jsonl

RESULTS = ROOT / "results"
GRAPH = Path(os.getenv("WSDM_GRAPH", ROOT / "external/graph.sqlite"))
METHODS = ("authorityfirst-local", "legalsearch-r1-local")
LEGACY = {"82203": ("23/2008/QH12", "2008-11-13", "2009-07-01", "2025-01-01")}


def fold(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.lower().replace("đ","d"))
                   if unicodedata.category(c) != "Mn")


def words(text):
    return re.findall(r"[^\W_]+", fold(text))


def locator(question):
    dates = []
    for d, m, y in re.findall(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", question):
        dates.append(date(int(y), int(m), int(d)).isoformat())
    sections = set(re.findall(r"\bdieu\s+(\d+[a-z]?)\b", fold(question)))
    references = set(re.findall(r"\b\d{1,4}/\d{4}/[\w-]+", fold(question)))
    short = set(re.findall(r"\bnghi dinh\s+(\d+)\b", fold(question)))
    return sorted(set(dates)), sections, references, short


def doc_id(aid):
    return aid.split(":", 1)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--compare-authority-rerank", action="store_true")
    args = parser.parse_args()
    methods = (
        ("authorityfirst-rrf", "authorityfirst-dense")
        if args.compare_authority_rerank
        else METHODS
    )
    output_prefix = "authority-rerank" if args.compare_authority_rerank else "legal-baselines"
    questions = read_jsonl(ROOT / CONFIG["inputs"])
    facts = json.loads((ROOT / "data/qa-facts.json").read_text())
    sparse = {r["id"]: [a["article_id"] for a in r["candidates"]]
              for r in read_jsonl(RESULTS / "bm25.jsonl")}
    dense = {r["id"]: [a["article_id"] for a in r["hits"]]
             for r in read_jsonl(RESULTS / "api-dense-rank500.jsonl")}
    rankings, jobs = [], []
    with readonly(args.index) as index, readonly(CONFIG["corpus"]["sqlite"]) as source, readonly(GRAPH) as graph:
        docs = {}
        for did, code, title, raw in source.execute("select id,code,title,metadata from documents"):
            meta = json.loads(raw or "{}")
            docs[did] = (code or "", meta.get("issued_date"), meta.get("effective_date"),
                         meta.get("expiration_date"), title or "")
        for did, fields in LEGACY.items():
            docs[did] = (*fields, "Luật Giao thông đường bộ")

        @lru_cache(maxsize=8192)
        def article(aid):
            code, title, body = index.execute("select code,title,body from articles where id=?", (aid,)).fetchone()
            number = re.match(r"^dieu\s+(\d+[a-z]?)\b", fold(title))
            return code, title, body, number[1] if number else None

        @lru_cache(maxsize=64)
        def related(parent):
            node = "doc:" + parent
            return {doc.removeprefix("doc:") for (doc,) in graph.execute("""
                  SELECT DISTINCT source_doc FROM edges WHERE target=? AND target_doc=? AND relation='AMENDS'
            """, (node,node))} | {doc.removeprefix("doc:") for (doc,) in graph.execute("""
                  SELECT DISTINCT target_doc FROM edges WHERE source=? AND source_doc=? AND relation='AMENDS'
            """, (node,node))}

        for item in questions:
            qid, question = item["id"], item["question"]
            dates, sections, references, short = locator(question)
            qwords = words(question)
            qterms = set(qwords)

            def exact_doc(did):
                code = fold(docs[did][0])
                return code in references or (code.endswith("/nd-cp") and code.split("/")[0] in short)

            def active(did, when):
                _, issued, effective, ending, _ = docs[did]
                return (not issued or issued <= when) and (not effective or effective <= when) and (not ending or when < ending)

            def compatible(did):
                return not dates or any(active(did, when) for when in dates)

            sm = {aid:i for i,aid in enumerate(sparse[qid],1)}
            dm = {aid:i for i,aid in enumerate(dense[qid],1)}
            exact = sorted(did for did in docs if exact_doc(did))
            votes = {}
            for ranked in (sparse[qid], dense[qid]):
                for rank, aid in enumerate(ranked[:50], 1):
                    did = doc_id(aid)
                    if did in docs and compatible(did):
                        votes[did] = max(votes.get(did,0),1/(12+rank))
            authorities = set(exact) | set(sorted(votes,key=lambda x:(-votes[x],x))[:8])
            scope = authorities | (set.union(*(related(d) for d in authorities)) if authorities else set())
            scope = {d for d in scope if d in docs and compatible(d)}
            roots = {d for d in authorities if d in docs and compatible(d)}
            if exact:
                focused = {d for d in exact if compatible(d)}
                scope = scope | {d for root in focused for d in related(root)
                                 if d in docs and compatible(d)}
            else:
                focused = set()
            # A question about the continuation of a pre-change licence can need a post-change provision.
            transition = any(term in fold(question) for term in ("tiep tuc", "cap lai", "chuyen tiep"))
            date_question = any(term in fold(question) for term in ("ap dung tu khi nao", "hieu luc tu", "khoan da nop"))
            local = set()
            for did in scope:
                local.update(a for (a,) in index.execute("select id from articles where id glob ?",(did+":*",)))
            general = {aid for aid in sm.keys() | dm.keys() if doc_id(aid) in docs and compatible(doc_id(aid))}
            local &= {aid for aid in local if compatible(doc_id(aid))}
            candidates = general | local

            def features(aid):
                code, title, body, section = article(aid)
                did = doc_id(aid)
                folded = fold(body)
                cite = section in sections
                amending = any(re.search(rf"\bdieu\s+{re.escape(sec)}\b",folded) for sec in sections)
                number_match = bool(set(re.findall(r"\b\d+\b",body)) & (qterms-{"01","02","2024","2025","2026","30","31"}))
                topic = len(set(words(title)) & qterms)
                overlap = len(set(words(body)) & qterms)
                temporal = (transition and "chuyen tiep" in fold(title)) or (date_question and "hieu luc" in fold(title))
                trust = int(did in focused) + int(did in roots)
                return cite, amending, number_match, topic, overlap, temporal, trust

            f = {} if args.compare_authority_rerank else {aid:features(aid) for aid in candidates}

            def authority(aid):
                cite, amend, unit, title, overlap, temporal, trust = f[aid]
                return (8*cite + 4*amend + 6*temporal + 2.5*trust + .45*title + .12*overlap
                        + .4*unit + 20/(30+sm.get(aid,5000)) + 10/(30+dm.get(aid,5000)))

            def hybrid(aid):
                cite, amend, _, title, overlap, temporal, trust = f[aid]
                return (3*(cite or amend or exact_doc(doc_id(aid)))/(60+sm.get(aid,500))
                        + 2/(60+dm.get(aid,5000)) + 1/(60+sm.get(aid,5000))
                        + .026*temporal + .006*trust + .001*title + .0002*overlap)

            def dense_rank(aid):
                return 1 / (60 + dm[aid]) if aid in dm else 0

            def reciprocal_rank_fusion(aid):
                sparse_score = 1 / (60 + sm[aid]) if aid in sm else 0
                return sparse_score + dense_rank(aid)

            scoring = (
                (methods[0], local or general, reciprocal_rank_fusion),
                (methods[1], local or general, dense_rank),
            ) if args.compare_authority_rerank else (
                (METHODS[0], local or general, authority), (METHODS[1], candidates, hybrid)
            )
            for name, candidates_for_method, rank in scoring:
                hits = sorted(candidates_for_method,key=lambda aid:(-rank(aid),aid))[:5]
                assert len(hits)==5 and len(set(hits))==5, (qid,name)
                rankings.append(dict(id=qid, method=name, hits=hits,
                                     reading_dates=dates, authority_ids=sorted(roots)))
                prompt_articles = []
                for aid in hits:
                    code, title, body, _ = article(aid)
                    _, issued, effective, expires, _ = docs[doc_id(aid)]
                    body, truncated = shorten(body,6000)
                    prompt_articles.append(dict(article_id=aid, code=code, title=title, text=body,
                                                document_dates=dict(issued_date=issued,effective_date=effective,
                                                                    expiration_date=expires),truncated=truncated))
                jobs.append(dict(id=qid, retriever=name, system=SYSTEM,
                                 input=dict(question=question,fact=facts[qid],retrieved_articles=prompt_articles)))
            print(qid, flush=True)
    write_jsonl(RESULTS / f"{output_prefix}-top5.jsonl", rankings)
    qa = RESULTS / "qa"
    qa.mkdir(exist_ok=True)
    for name in methods:
        write_jsonl(qa / f"jobs-{name}.jsonl", [j for j in jobs if j["retriever"]==name])

    gold = {r["id"]:set(r["gold_article_ids"]) for r in read_jsonl(ROOT / CONFIG["qrels_draft"])}
    by_case = []
    for r in rankings:
        expected = gold[r["id"]]
        matches = [k for k,aid in enumerate(r["hits"],1) if aid in expected]
        by_case.append(dict(id=r["id"],method=r["method"],recall=len(matches)/len(expected),
                            rr=1/matches[0] if matches else 0,complete=len(matches)==len(expected),
                            missing=sorted(expected-set(r["hits"]))))
    write_jsonl(RESULTS / f"{output_prefix}-metrics.jsonl",by_case)
    with (RESULTS / f"{output_prefix}-summary.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["method","questions","recall_at_5","mrr_at_5","complete"])
        for name in methods:
            rows=[r for r in by_case if r["method"]==name]
            writer.writerow([name,len(rows),mean(r["recall"] for r in rows),mean(r["rr"] for r in rows),
                             sum(r["complete"] for r in rows)])


if __name__ == "__main__":
    main()
