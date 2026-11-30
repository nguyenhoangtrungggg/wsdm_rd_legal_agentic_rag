# Pilot dataset

The release contains the 20 cases selected from the internal set of 75 questions. It describes the evaluated pilot cohort. Vietnamese question wording, facts, gold answers and item IDs match the run.

| File | Fields |
|---|---|
| `questions.jsonl` | `id`, question and scenario metadata |
| `qa-facts.json` | Fact text keyed by question ID |
| `gold.jsonl` | Gold answer, dates, legal citations, official source URLs and passage IDs |
| `qrels-draft.jsonl` | Mapping from annotated passage IDs to article IDs in the source corpus |

Join the files by `id`. Article IDs are opaque keys scoped to the frozen corpus and index. The original gold annotations link to legal evidence via the supplied URLs. The retrieval scorer uses the saved article-level mapping. The cases cover legal-effect dates, before/after comparisons and questions about the documents available at an observation date.

QA accuracy measures whether the answer covers the gold conclusion and essential points. Citation validity and evidence completeness are separate properties.

The pilot is small and questions within a topic can be related. Treat the reported numbers as pilot results. The release includes a snapshot of the experiment cohort.
