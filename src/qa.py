"""Prepare blind zero-shot QA jobs, generate through OpenRouter or AGY, and export grading."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from retrieve import CONFIG, ROOT, read_jsonl, readonly, write_jsonl

RESULTS = ROOT / "results"
SYSTEM = (
    "Trả lời bằng tiếng Việt dựa vào câu hỏi, fact và các Điều luật được cung cấp. "
    "Xem xét mốc thời gian, sửa đổi và điều khoản chuyển tiếp nếu phù hợp. "
    "Nếu căn cứ chưa đủ, nêu rõ phần chưa đủ và phần có thể kết luận. "
    "Chỉ dùng dữ liệu đã cung cấp, không gọi công cụ. "
    "Dùng metadata cấp văn bản để kiểm tra ngày ban hành và hiệu lực khi áp dụng. "
    "Mỗi phần tử citations phải chép đúng giá trị trường article_id của Điều đã dùng. "
    "Trả JSON theo schema với answer là văn bản giải thích và citations là danh sách article_id."
)
SCHEMA = {
    "type": "object", "properties": {
        "answer": {"type": "string"}, "citations": {"type": "array", "items": {"type": "string"}}
    }, "required": ["answer", "citations"], "additionalProperties": False
}


def shorten(body, limit):
    if len(body) <= limit:
        return body, False
    half = limit // 2
    return body[:half] + "\n[Đã lược phần giữa]\n" + body[-half:], True


def prepare(args):
    questions = read_jsonl(ROOT / CONFIG["inputs"])
    facts = json.loads((ROOT / "data/qa-facts.json").read_text())
    eligible = (
        {r["id"] for r in read_jsonl(RESULTS / "eligibility.jsonl") if r["run_embedding"]}
        if args.cohort == "eligible" else set()
    )
    methods = {}
    for method in args.retriever:
        if method not in {"bm25", "api-dense", "api-dense-kg", "aiteamvn", "qwen-06b", "qwen-4b"}:
            raise ValueError(f"Retriever không hợp lệ: {method}.")
        if method == "bm25":
            rows = read_jsonl(RESULTS / "bm25.jsonl")
            methods[method] = {r["id"]: r["candidates"][:5] for r in rows}
        elif method in {"api-dense", "api-dense-kg"}:
            rows = read_jsonl(RESULTS / "kg-api-hits.jsonl")
            methods[method] = {r["id"]: r["hits"][:5] for r in rows if r["method"] == method}
        else:
            path = RESULTS / f"top5-{method}.jsonl"
            if not path.is_file():
                raise ValueError(f"Chưa có kết quả cho retriever {method}.")
            methods[method] = {r["id"]: r["top5"] for r in read_jsonl(path)}
    selected = [r for r in questions if args.cohort == "all" or r["id"] in eligible]
    jobs = []
    with readonly(args.index) as db, readonly(CONFIG["corpus"]["sqlite"]) as source:
        for name in args.retriever:
            if name not in methods:
                raise ValueError(f"Chưa có kết quả cho retriever {name}.")
            for row in selected:
                qid = row["id"]
                hits = methods[name].get(qid)
                if hits is None or len(hits) != 5:
                    raise ValueError(f"Thiếu top 5 cho {name}/{qid}.")
                articles = []
                for hit in hits:
                    aid = hit["article_id"]
                    unit_ids = hit.get("source_unit_ids") or [aid]
                    fragments = [db.execute("SELECT code,title,body FROM articles WHERE id=?", (x,)).fetchone()
                                 for x in unit_ids]
                    if any(f is None for f in fragments):
                        raise ValueError(f"Không tìm thấy nội dung cho {aid}.")
                    code, title, _ = fragments[0]
                    doc_id = unit_ids[0].split(":", 1)[0]
                    document = source.execute("SELECT issued_date,metadata FROM documents WHERE id=?", (doc_id,)).fetchone()
                    dates = {}
                    if document:
                        metadata = json.loads(document[1] or "{}")
                        dates = {"issued_date": document[0], "effective_date": metadata.get("effective_date"),
                                 "expiration_date": metadata.get("expiration_date")}
                    body, clipped = shorten("\n\n".join(dict.fromkeys(f[2] for f in fragments)), args.article_chars)
                    articles.append({"article_id": aid, "source_unit_ids": unit_ids, "code": code,
                                     "title": title, "document_dates": dates, "text": body, "truncated": clipped})
                payload = {"question": row["question"], "fact": facts[qid], "retrieved_articles": articles}
                jobs.append({"id": qid, "retriever": name, "system": SYSTEM, "input": payload})
    if len({(r["retriever"], r["id"]) for r in jobs}) != len(jobs):
        raise ValueError("Trùng job QA.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out, jobs)
    print(f"{len(jobs)} QA jobs → {args.out}")


def openrouter(model, system, prompt, timeout):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("Thiếu biến OPENROUTER_API_KEY.")
    endpoint = os.environ.get("QA_OPENROUTER_URL", "https://openrouter.ai/api/v1/chat/completions")
    payload = {"model": model, "temperature": CONFIG["qa"]["temperature"], "max_tokens": 1200,
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
               "response_format": {"type": "json_object"}}
    req = Request(endpoint, data=json.dumps(payload).encode(),
                  headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            data = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"OpenRouter HTTP {error.code}") from error
    return json.loads(data["choices"][0]["message"]["content"])


def agy(model, system, prompt, timeout):
    with tempfile.TemporaryDirectory(prefix="wsdm-qa-") as directory:
        schema = Path(directory) / "schema.json"
        schema.write_text(json.dumps(SCHEMA), encoding="utf-8")
        result = subprocess.run(
            ["agy", "-p", system + "\n\n" + prompt,
             "--model", model, "--output-format", "json", "--json-schema", str(schema),
             "--sandbox", "--disable-slash-commands", "--print-timeout", f"{timeout}s"],
            cwd=directory, capture_output=True, text=True, timeout=timeout + 15,
        )
        if result.returncode:
            raise RuntimeError(f"AGY exit code {result.returncode}")
    data = json.loads(result.stdout)
    if data.get("status") != "SUCCESS":
        raise RuntimeError(f"AGY status {data.get('status')}")
    return data["structured_output"]


def generate(args):
    model_key = "model" if args.mode == "openrouter" else "agy_model"
    model = args.model or CONFIG["qa"][model_key]
    jobs = read_jsonl(args.jobs)
    selected = [j for j in jobs if not args.only or j["id"] in args.only]
    if not selected:
        raise ValueError("Không có job khớp.")
    digest = hashlib.sha256(args.jobs.read_bytes()).hexdigest()
    out = args.out or RESULTS / "qa" / f"predictions-{args.mode}.jsonl"
    existing = read_jsonl(out) if out.exists() else []
    if any((r["mode"], r["model"], r["jobs_sha256"]) != (args.mode, model, digest) for r in existing):
        raise ValueError("Tệp đã chứa kết quả từ cấu hình khác. Chọn --out mới.")
    done = {(r["retriever"], r["id"]) for r in existing}
    backend = {"openrouter": openrouter, "agy": agy}[args.mode]
    out.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with out.open("a", encoding="utf-8") as stream:
        for job in selected:
            if (job["retriever"], job["id"]) in done:
                continue
            data = job["input"]
            try:
                prediction = backend(model, job["system"], json.dumps(data, ensure_ascii=False), args.timeout)
                answer, citations = prediction["answer"], prediction["citations"]
                if isinstance(answer, str) and answer.lstrip().startswith("{"):
                    try:
                        nested = json.loads(answer)
                    except ValueError:
                        nested = None
                    if isinstance(nested, dict) and nested.get("citations") == citations:
                        answer = nested.get("answer")
                if not isinstance(answer, str) or not answer.strip() or not isinstance(citations, list) or not all(isinstance(x, str) for x in citations):
                    raise ValueError("Kết quả không theo schema.")
            except (ValueError, KeyError, IndexError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                print(f"{job['retriever']}/{job['id']}: {exc}", flush=True)
                failures += 1
                if isinstance(exc, RuntimeError) and str(exc) in {"OpenRouter HTTP 401", "OpenRouter HTTP 403"}:
                    break
                continue
            ids = [a["article_id"] for a in data["retrieved_articles"]]
            row = {k: job[k] for k in ("id", "retriever")} | {
                "mode": args.mode, "model": model, "jobs_sha256": digest, "article_ids": ids,
                "answer": answer, "citations": citations, "invalid_citations": sorted(set(citations) - set(ids))
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{job['retriever']}/{job['id']}", flush=True)
    return int(bool(failures))


def export_review(args):
    gold = {r["id"]: r["gold_answer"] for r in read_jsonl(ROOT / CONFIG["gold"])}
    questions = {r["id"]: r["question"] for r in read_jsonl(ROOT / CONFIG["inputs"])}
    rows = [r for p in args.predictions for r in read_jsonl(p)]
    if not rows:
        raise ValueError("Chưa có dự đoán để chấm.")
    fields = ["id", "retriever", "mode", "model", "question", "answer", "gold_answer",
              "article_ids", "citations", "invalid_citations", "correct_answer", "correct_time", "correct_evidence"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row | {"question": questions[row["id"]], "gold_answer": gold[row["id"]]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--index", required=True, type=Path)
    prep.add_argument("--retriever", nargs="+", default=["bm25", "qwen-06b", "aiteamvn"])
    prep.add_argument("--cohort", choices=("eligible", "all"), default="eligible")
    prep.add_argument("--article-chars", type=int, default=6000)
    prep.add_argument("--out", type=Path, default=RESULTS / "qa/jobs.jsonl")
    gen = commands.add_parser("generate")
    gen.add_argument("--mode", choices=("openrouter", "agy"), required=True)
    gen.add_argument("--model")
    gen.add_argument("--jobs", type=Path, default=RESULTS / "qa/jobs.jsonl")
    gen.add_argument("--only", nargs="+")
    gen.add_argument("--timeout", type=int, default=180)
    gen.add_argument("--out", type=Path)
    review = commands.add_parser("review")
    review.add_argument("--predictions", type=Path, nargs="+", required=True)
    review.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare" and args.article_chars < 500:
        parser.error("--article-chars phải từ 500 trở lên.")
    return {"prepare": prepare, "generate": generate, "review": export_review}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
