"""Build the article-only BM25 index and freeze a shared candidate pool."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "experiment.json").read_text())
CONFIG["corpus"]["sqlite"] = os.getenv("WSDM_CORPUS", CONFIG["corpus"]["sqlite"])
if legacy_path := os.getenv("WSDM_LEGACY_JSON"):
    CONFIG["corpus"]["legacy_sources"][0]["path"] = legacy_path


def kg_repo():
    location = os.getenv("WSDM_KG_REPO")
    if not location:
        raise SystemExit("Set WSDM_KG_REPO to the UET KG checkout for this command.")
    return Path(location).expanduser().resolve()


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".tmp")
    with staging.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    staging.replace(path)


def readonly(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


def legacy_articles():
    sys.path.insert(0, str(kg_repo()))
    from sigir.search.parser import parse

    for source in CONFIG["corpus"]["legacy_sources"]:
        path = Path(source["path"])
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        doc = {"source_path": str(path), "source_sha256": digest,
               "content_status": "present", "document_id": str(source["law_id"])}
        _, _, units, _ = parse(doc)
        for number, article_id in source["articles"].items():
            matches = [row for row in units if row["kind"] == "article" and row["number"] == number]
            if len(matches) != 1:
                raise ValueError(f"Expected one legacy article {article_id}, got {len(matches)}")
            row = matches[0]
            yield article_id, source["code"], row["title"], row["text"]


def build(index):
    index.parent.mkdir(parents=True, exist_ok=True)
    staging = index.with_suffix(".building.sqlite")
    if index.exists() or staging.exists():
        raise FileExistsError(index if index.exists() else staging)
    with readonly(CONFIG["corpus"]["sqlite"]) as source, sqlite3.connect(staging) as target:
        target.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            CREATE TABLE articles (id TEXT UNIQUE NOT NULL, code TEXT, title TEXT, body TEXT);
            CREATE VIRTUAL TABLE lexical USING fts5(title, body, content='articles',
                content_rowid='rowid', tokenize='unicode61 remove_diacritics 2');
        """)
        articles = source.execute("""
            SELECT u.id, d.code, u.title, u.text
            FROM units u JOIN documents d ON d.id=u.doc_id
            WHERE u.kind='article' AND length(trim(u.text))>0
        """)
        target.executemany("INSERT INTO articles VALUES (?,?,?,?)", articles)
        target.executemany("INSERT INTO articles VALUES (?,?,?,?)", legacy_articles())
        count = target.execute("SELECT count(*) FROM articles").fetchone()[0]
        print(f"Indexing {count:,} articles", flush=True)
        target.execute("INSERT INTO lexical(lexical) VALUES('rebuild')")
        target.execute("INSERT INTO lexical(lexical) VALUES('optimize')")
    staging.replace(index)
    print(index, flush=True)


def query_index(index, output):
    questions = read_jsonl(ROOT / CONFIG["inputs"])
    gold = read_jsonl(ROOT / CONFIG["qrels_draft"])
    limit = CONFIG["retrieval"]["bm25_k"]
    with readonly(index) as db:
        missing = sorted({aid for row in gold for aid in row["gold_article_ids"]
                          if not db.execute("SELECT 1 FROM articles WHERE id=?", (aid,)).fetchone()})
        if missing:
            raise ValueError(f"Gold articles missing: {missing}")
        pools = []
        for row in questions:
            terms = dict.fromkeys(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", row["question"]).lower()))
            match = " OR ".join(f'"{term}"' for term in terms)
            hits = db.execute("""
                SELECT a.id, bm25(lexical) score FROM lexical
                JOIN articles a ON a.rowid=lexical.rowid
                WHERE lexical MATCH ? ORDER BY score, a.id LIMIT ?
            """, (match, limit)).fetchall()
            pools.append({"id": row["id"], "candidates": [{"article_id": aid, "score": -score} for aid, score in hits]})
            print(row["id"], len(hits), flush=True)
    write_jsonl(output, pools)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("build", "query"))
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results/bm25.jsonl")
    args = parser.parse_args()
    if args.step == "build":
        build(args.index)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        query_index(args.index, args.out)
