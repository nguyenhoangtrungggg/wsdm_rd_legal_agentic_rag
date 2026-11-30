"""Add same-document applicability provisions and checked arithmetic to QA context."""
import argparse
from pathlib import Path
import re

from legal_baselines import fold
from retrieve import ROOT, read_jsonl, readonly, write_jsonl

RESULTS = ROOT / "results/qa"


def add_companion(data, index):
    text = fold(data["question"])
    cues = {
        "hieu luc": ("ap dung tu khi nao", "hieu luc tu khi nao", "ngay hieu luc"),
        "chuyen tiep": ("da khai va nop", "da nop theo", "xu ly khoan da nop", "tiep tuc su dung"),
    }
    requested = [heading for heading, signals in cues.items() if any(signal in text for signal in signals)]
    if not requested:
        return []
    retrieved_ids = {article["article_id"] for article in data["retrieved_articles"]}
    # Select the first amending instrument by the frozen retrieval order.
    document = next((a for a in data["retrieved_articles"] if "sua doi" in fold(a["title"] or "")), None)
    if document is None:
        return []
    did = document["article_id"].split(":", 1)[0]
    additions = []
    for heading in requested:
        for aid, code, title, body in index.execute(
            "SELECT id,code,title,body FROM articles WHERE id GLOB ? ORDER BY id", (did + ":*",)
        ):
            if aid in retrieved_ids or heading not in fold(title or ""):
                continue
            additions.append(dict(article_id=aid,code=code,title=title,text=body[:3500],
                                  document_dates=document["document_dates"],truncated=len(body)>3500))
            retrieved_ids.add(aid)
            break
    return additions


def add_arithmetic(data):
    question = fold(data["question"])
    total = re.search(r"thanh lap duoc\s+(\d+)\s+thang", question)
    pause = re.search(r"tam ngung\s+(?:kinh doanh\s+)?(\d+)\s+thang", question)
    if not total or not pause:
        return None
    start, stopped = int(total[1]), int(pause[1])
    result = start - stopped
    if result < 0:
        return None
    return {"months_since_formation":start,"months_paused":stopped,
            "months_if_paused_time_excluded":result,
            "comparison_to_two_years":f"{result} {'<' if result < 24 else '=' if result == 24 else '>'} 24",
            "scope":"Phép tính giả định loại thời gian tạm ngừng. Điều luật quyết định có áp dụng phép tính hay không."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index",type=Path,required=True)
    args=parser.parse_args()
    rows=read_jsonl(RESULTS/"jobs-legalsearch-gocluat-extractive.jsonl")
    with readonly(args.index) as index:
        for row in rows:
            row["retriever"]="legalsearch-gocluat-v2"
            data=row["input"]
            companions=add_companion(data,index)
            arithmetic=add_arithmetic(data)
            if companions:
                # Keep cited IDs in the evidence list recognized by the existing QA runner.
                data["retrieved_articles"].extend(companions)
                row["system"]+=" Hai Điều bổ sung cuối danh sách có thể cung cấp ngày hiệu lực và quy định chuyển tiếp của cùng văn bản."
            if arithmetic:
                data["verified_arithmetic"]=arithmetic
                row["system"]+=" Nếu quy định yêu cầu loại thời gian tạm ngừng, dùng kết quả và dấu so sánh trong verified_arithmetic. Bằng ngưỡng đạt điều kiện nếu quy định nói từ ngưỡng trở lên."
            if companions or arithmetic:
                print(row["id"],[a["article_id"] for a in companions],arithmetic)
    write_jsonl(RESULTS/"jobs-legalsearch-gocluat-v2.jsonl", rows)


if __name__=="__main__":
    main()
