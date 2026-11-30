# Vietnamese Legal-Change QA

Code and QA benchmark for the Vietnamese legal-change pilot. The dataset has 20 questions across five topics. Each case includes a question, facts, a reference answer and legal evidence labels.

| Path | Contents |
|---|---|
| [`data/`](data/) | QA benchmark and annotation schema |
| `src/retrieve.py`, `src/infer.py`, `src/qa.py` | Article retrieval, embedding reranking and zero-shot QA |
| `src/qa_gocluat_context.py`, `src/qa_gocluat_v2.py` | Our legal-excerpt and companion-evidence QA pipeline |
| `src/*baselines.py`, `src/bm25_date_baseline.py` | Legal retrieval baselines and AuthorityFirst reranking variants |
| [`docs/reproduction.md`](docs/reproduction.md) | Inputs, dependencies and commands for running each method |
| [`docs/methods.md`](docs/methods.md) | Baseline paper references |

The repository ships QA annotations and code. The legal corpus, knowledge graph and model files are external inputs. Outputs generated locally go under `results/` or `runs/`.

Run the QA dataset check with Python 3.11 or later.

```bash
python -m unittest discover -s tests -v
```

The final paper citation and code and dataset licensing are pending author confirmation.
