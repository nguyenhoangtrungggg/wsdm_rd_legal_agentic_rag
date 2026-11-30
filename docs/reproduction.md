# Running the experiment

Run commands from the repository root with Python 3.11 or later and SQLite with FTS5 support.

## External inputs

The pilot used the UET KG search corpus (`search_data_v4_2`), its `it4` graph and two legacy articles from document 82203. Obtain the matching snapshots and checkout separately. The source URLs in `data/gold.jsonl` identify the annotated legal evidence. The corpus and graph are required to regenerate rankings against the original article IDs.

```bash
export WSDM_CORPUS="$PWD/external/corpus.sqlite"
export WSDM_GRAPH="$PWD/external/graph.sqlite"
export WSDM_LEGACY_JSON="$PWD/external/82203.json"
export WSDM_KG_REPO="$PWD/external/uet-kg"

python src/retrieve.py build --index external/articles.sqlite
python src/retrieve.py query --index external/articles.sqlite
python src/select_candidates.py
```

The corpus SQLite must provide the `documents` and `units` tables. The graph SQLite must provide `edges`. The checkout supplies the legacy parser and the KG search service. The KG service additionally needs its runtime and dense index configured. To generate the dense candidate rankings and QA retrieval candidates locally, run:

```bash
python src/evaluate_cutoffs.py --api-rank
python src/evaluate_kg_api.py
```

## Main pipeline

Our QA pipeline starts from the local LegalSearch-R1 ranked articles, appends key excerpts from those articles, and can add companion articles or a precomputed comparison where needed. Each script produces QA jobs for the next one.

```bash
python src/legal_baselines.py --index external/articles.sqlite
python src/qa_gocluat_context.py --index external/articles.sqlite
python src/qa_gocluat_v2.py --index external/articles.sqlite
```

The three corresponding job stems are `legalsearch-r1-local`, `legalsearch-gocluat-extractive` and `legalsearch-gocluat-v2`. In a paired comparison of the last two variants, only TH01-05, DN04-02 and DN04-03 have changed prompt inputs apart from the method label.

## Baselines

```bash
python src/bm25_date_baseline.py --index external/articles.sqlite
python src/legal_baselines.py --index external/articles.sqlite
python src/legal_baselines.py --index external/articles.sqlite --compare-authority-rerank
python src/paper_baselines.py --index external/articles.sqlite
```

These commands prepare jobs for date-filtered BM25, local AuthorityFirst-RAG and LegalSearch-R1, the two AuthorityFirst reranking variants, and the local RAG-ToC, FourCorners and FiscalQA Pro adaptations. RAG-ToC uses OpenRouter for section selection.

For traditional top-5 zero-shot QA, choose the retriever when preparing jobs. The API Dense options read the output of `evaluate_kg_api.py`. The embedding options require the corresponding top-5 inference file described below.

```bash
python src/qa.py prepare --index external/articles.sqlite \
    --retriever bm25 --cohort all --out results/qa/jobs-bm25.jsonl
```

The `eligible` cohort keeps the cases that passed the pilot's BM25 candidate check. Use `all` for retrievers with valid top-5 results for every case.

### Local embedding rerankers

Install a CUDA-compatible PyTorch 2.6.0 build and the dependencies in `requirements-embeddings.txt`. Supply the downloaded snapshot for the model being evaluated and all three tokenizers for shared article segmentation.

| Model | Snapshot revision | Top-5 output filename |
|---|---|---|
| `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | `top5-qwen-06b.jsonl` |
| `Qwen/Qwen3-Embedding-4B` | `5cf2132abc99cad020ac570b19d031efec650f2b` | `top5-qwen-4b.jsonl` |
| `AITeamVN/Vietnamese_Embedding` | `dea33aa1ab339f38d66ae0a40e6c40e0a9249568` | `top5-aiteamvn.jsonl` |

```bash
python src/infer.py --index external/articles.sqlite --pools results/bm25-eligible.jsonl \
    --model Qwen/Qwen3-Embedding-0.6B --checkpoint external/qwen-06b \
    --checkpoints external/qwen-06b external/qwen-4b external/vi-embedding \
    --out results/top5-qwen-06b.jsonl
python src/score.py
```

## Generate and review answers

Set `OPENROUTER_API_KEY` in the shell for Qwen. Install and authenticate AGY for Gemini. Default model IDs are in `experiment.json`. Substitute the job file for the desired method.

```bash
python src/qa.py generate --mode openrouter \
    --jobs results/qa/jobs-legalsearch-gocluat-v2.jsonl --out runs/qwen.jsonl
python src/qa.py generate --mode agy \
    --jobs results/qa/jobs-legalsearch-gocluat-v2.jsonl --out runs/gemini.jsonl
python src/qa.py review --predictions runs/qwen.jsonl runs/gemini.jsonl --out runs/review.csv
```

Review each answer against the gold conclusion and essential points. Report accuracy over the 20 benchmark questions. An unrun case contributes zero to this cohort-level score. Citation validity and evidence completeness can be reviewed independently.
