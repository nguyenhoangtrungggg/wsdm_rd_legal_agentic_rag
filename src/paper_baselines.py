"""Evaluate RAG-ToC, FourCorners and FiscalQA Pro adaptations on UET_KG."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import mean
from urllib.error import URLError

from legal_baselines import GRAPH, LEGACY, doc_id, fold, locator, words
from qa import SYSTEM, openrouter, shorten
from retrieve import CONFIG, ROOT, read_jsonl, readonly, write_jsonl

RESULTS = ROOT / "results"
QARES = RESULTS / "qa"
METHODS = ("rag-toc-local", "fourcorners-local", "fiscalqa-pro-local")
TOC_SYSTEM = (
    "Chọn tối đa 5 Điều từ danh sách mục lục để trả lời câu hỏi. Ưu tiên đúng văn bản, "
    "đúng mốc, Điều gốc và Điều sửa đổi khi cần so sánh. Khi câu hỏi hỏi ngày áp dụng "
    "hoặc quy định chuyển tiếp, xem các Điều hiệu lực hoặc chuyển tiếp. "
    'Chỉ trả JSON dạng {"article_ids":["id", "..."]}. Chỉ dùng ID có trong mục lục.'
)


def rrf(orderings):
    scores = defaultdict(float)
    for rows in orderings:
        for rank, aid in enumerate(rows, 1):
            scores[aid] += 1 / (60 + rank)
    return sorted(scores, key=lambda aid: (-scores[aid], aid))


def top_unique(primary, fallback):
    return list(dict.fromkeys([*primary, *fallback]))[:5]


def rank_toc(row):
    allowed = {a["id"] for a in row["outline"]}
    for attempt in range(2):
        try:
            reply = openrouter(CONFIG["qa"]["model"],TOC_SYSTEM,
                               json.dumps({k:row[k] for k in ("question","fact","outline")},ensure_ascii=False),90)
            ids = reply["article_ids"]
            if not isinstance(ids,list) or not ids or not all(isinstance(a,str) and a in allowed for a in ids):
                raise ValueError("Invalid outline selections")
            hits = top_unique(ids,row["fallback"])
            return {"id":row["id"],"method":METHODS[0],"hits":hits,"fallback_count":5-len(set(ids[:5]))}
        except (ValueError,KeyError,RuntimeError,URLError,TimeoutError) as exc:
            if attempt:
                print("ToC fallback",row["id"],type(exc).__name__,flush=True)
    return {"id":row["id"],"method":METHODS[0],"hits":row["fallback"][:5],"fallback_count":5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    args = parser.parse_args()
    questions = read_jsonl(ROOT/CONFIG["inputs"])
    facts = json.loads((ROOT/"data/qa-facts.json").read_text())
    bm25 = {r["id"]:[x["article_id"] for x in r["candidates"]] for r in read_jsonl(RESULTS/"bm25.jsonl")}
    dense = {r["id"]:[x["article_id"] for x in r["hits"]] for r in read_jsonl(RESULTS/"api-dense-rank500.jsonl")}
    rankings, outlines = [], []
    with readonly(args.index) as index, readonly(CONFIG["corpus"]["sqlite"]) as corpus, readonly(GRAPH) as graph:
        docs = {did:(code or "", title or "", *(m.get(k) for k in ("issued_date","effective_date","expiration_date")))
                for did,code,title,metadata in corpus.execute("SELECT id,code,title,metadata FROM documents")
                for m in [json.loads(metadata or "{}")]}
        for did,(code,issued,effective,ending) in LEGACY.items():
            docs[did] = code,"Luật Giao thông đường bộ",issued,effective,ending

        @lru_cache(maxsize=16384)
        def article(aid):
            return index.execute("SELECT code,title,body FROM articles WHERE id=?", (aid,)).fetchone()

        @lru_cache(maxsize=1024)
        def related(aid):
            result = []
            for endpoint, neighbor, doc in (("source","target","source_doc"),("target","source","target_doc")):
                rows = graph.execute(f"""
                    SELECT DISTINCT {neighbor}, relation FROM edges
                    WHERE {doc}=? AND {endpoint}=? AND relation IN ('AMENDS','REPLACES','REPEALS')
                    AND lower(described)='false'
                """,("doc:"+doc_id(aid),aid))
                result.extend((other,rel) for other,rel in rows if other and not other.startswith("doc:"))
            return result

        for q in questions:
            qid, question = q["id"],q["question"]
            dates, sections, references, shorts = locator(question)
            date_labels = ", ".join(dates)
            query_terms = set(words(question))

            def valid(did):
                if did not in docs:
                    return False
                _,_,issued,effective,end = docs[did]
                return not dates or any((not issued or issued <= d) and (not effective or effective <= d)
                                        and (not end or d < end) for d in dates)

            def valid_rank(ids):
                return [aid for aid in ids if valid(doc_id(aid)) and article(aid)]

            sparse, semantic = valid_rank(bm25[qid]),valid_rank(dense[qid])
            fused = rrf([sparse,semantic])
            rankings.append({"id":qid,"method":METHODS[2],"hits":fused[:5]})

            neighbors = []
            for aid in fused[:15]:
                for neighbor,relation in related(aid):
                    if valid(doc_id(neighbor)) and article(neighbor):
                        neighbors.append(neighbor)
            graph_augmented = rrf([fused,list(dict.fromkeys(neighbors))])
            rankings.append({"id":qid,"method":METHODS[1],"hits":graph_augmented[:5],"edge_candidates":len(set(neighbors))})

            # Form the outline by document. Fetch headings without exposing article bodies.
            doc_votes = {did:1/(20+i) for i,did in enumerate(
                list(dict.fromkeys(doc_id(a) for a in fused[:60])),1)}
            for did,(code,title,*_) in docs.items():
                norm = fold(code)
                if valid(did) and (norm in references or (norm.endswith("/nd-cp") and norm.split("/")[0] in shorts)):
                    doc_votes[did] = doc_votes.get(did,0)+1
            selected = sorted(doc_votes,key=lambda d:(-doc_votes[d],d))[:8]
            options = []
            fused_rank = {aid:i for i,aid in enumerate(fused,1)}
            for did in selected:
                entries = corpus.execute("""
                    SELECT a.id,a.title,p.title
                    FROM units a LEFT JOIN units p ON p.id=a.parent
                    WHERE a.doc_id=? AND a.kind='article' ORDER BY a.position
                """,(did,)).fetchall()
                if did in LEGACY:
                    entries=index.execute("SELECT id,title,NULL FROM articles WHERE id GLOB ?",(did+":*",)).fetchall()
                def rank_heading(item):
                    aid,title,_ = item
                    match=re.match(r"^dieu\s+(\d+[a-z]?)\b",fold(title or ""))
                    return (int(bool(match and match[1] in sections)), len(query_terms & set(words(title or ""))),
                            -fused_rank.get(aid,5000))
                for aid,title,chapter in sorted(entries,key=rank_heading,reverse=True)[:12]:
                    if article(aid):
                        options.append(dict(id=aid,title=title,chapter=chapter,code=docs[did][0],
                                            issued=docs[did][2],effective=docs[did][3]))
            outlines.append(dict(id=qid,question=question,fact=facts[qid],outline=options,
                                 fallback=fused[:5],dates=date_labels))
        write_jsonl(RESULTS/"paper-baselines-toc-outlines.jsonl", outlines)
        with ThreadPoolExecutor(max_workers=5) as pool:
            for row in pool.map(rank_toc,outlines):
                print(row["id"],"ToC fallback",row["fallback_count"],flush=True)
                rankings.append(row)

        per_method = defaultdict(list)
        by_id = {r["id"]:r["question"] for r in questions}
        for row in rankings:
            name,qid = row["method"],row["id"]
            assert len(set(row["hits"])) == 5,(name,qid)
            context = []
            for aid in row["hits"]:
                code,title,body=article(aid)
                _,_,issued,effective,ending=docs[doc_id(aid)]
                body,clipped=shorten(body,6000)
                context.append(dict(article_id=aid,code=code,title=title,text=body,truncated=clipped,
                                    document_dates=dict(issued_date=issued,effective_date=effective,expiration_date=ending)))
            per_method[name].append(dict(id=qid,retriever=name,system=SYSTEM,
                                         input=dict(question=by_id[qid],fact=facts[qid],retrieved_articles=context)))

    write_jsonl(RESULTS/"paper-baselines-top5.jsonl",rankings)
    for name in METHODS:
        assert len(per_method[name])==20
        write_jsonl(QARES/f"jobs-{name}.jsonl",per_method[name])
    gold={r["id"]:set(r["gold_article_ids"]) for r in read_jsonl(ROOT/CONFIG["qrels_draft"])}
    scores=[]
    for row in rankings:
        required=gold[row["id"]]
        matches=[k for k,aid in enumerate(row["hits"],1) if aid in required]
        scores.append(dict(id=row["id"],method=row["method"],recall=len(matches)/len(required),
                           rr=1/matches[0] if matches else 0,missing=sorted(required-set(row["hits"]))))
    write_jsonl(RESULTS/"paper-baselines-metrics.jsonl",scores)
    with (RESULTS/"paper-baselines-summary.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["method","n","recall_at_5","mrr_at_5","complete"])
        for name in METHODS:
            rows=[r for r in scores if r["method"]==name]
            w.writerow([name,len(rows),mean(x["recall"] for x in rows),mean(x["rr"] for x in rows),
                        sum(not x["missing"] for x in rows)])


if __name__=="__main__":
    main()
