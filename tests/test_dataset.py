"""Offline checks for the published benchmark and replay files."""

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with (ROOT / path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


class ArtifactTest(unittest.TestCase):
    def test_dataset_alignment(self):
        questions = {row["id"]: row["question"] for row in rows("data/questions.jsonl")}
        gold = {row["id"]: row["question"] for row in rows("data/gold.jsonl")}
        facts = json.loads((ROOT / "data/qa-facts.json").read_text(encoding="utf-8"))
        qrels = {row["id"]: row["gold_article_ids"] for row in rows("data/qrels-draft.jsonl")}
        self.assertEqual(len(questions), 20)
        self.assertEqual(questions, gold)
        self.assertEqual(questions.keys(), facts.keys())
        self.assertEqual(questions.keys(), qrels.keys())
        self.assertTrue(all(qrels.values()))

if __name__ == "__main__":
    unittest.main()
