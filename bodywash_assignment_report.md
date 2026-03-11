# Bodywash NLP Case Study

## 1) Problem framing
Goal: map each bodywash review/item text to the most appropriate **Level 1 Factor(s)**.

The train file contains short, noisy ecommerce-style text and 16 controlled factor labels.  
The provided test file is unlabeled (`Level 1 Factors` empty), so true test accuracy cannot be computed directly on that file.

## 2) Data snapshot
- Train rows: 7,744
- Test rows: 127
- Unique Level 1 Factors: 16

Label ontology:
Accessibility, Brand Accountability, Brand For Me, Brand Value, Cleansing, Companion Approval, Convenience, Efficacy, Feel / Finish, Fragrance, Packaging, Price, Product Safety, Product Texture, Skin Care, Skin Texture Improvement

## 3) Final approach used
I implemented a practical, modular retrieval-first pipeline (no BERT):

1. **Preprocess** text normalization and token cleanup.
2. **Build retrieval corpus** from:
   - labeled train examples
   - factor descriptions inferred from train data
   - alias/synonym profiles inferred from train vocabulary
3. **First-stage retrieval**:
   - lexical BM25-equivalent retrieval
   - dense semantic retrieval (TF-IDF + LSA)
4. **Fuse candidates** using Reciprocal Rank Fusion (RRF).
5. **Rerank top candidates** with a stronger similarity scorer.
6. **Constrained final classification**:
   - choose labels only from retrieved candidates
   - support multi-label output with confidence thresholds
   - return confidence and evidence in audit output

## 4) Tools and implementation choices
- Python, pandas, numpy, scikit-learn
- Custom BM25-equivalent lexical retriever (`retrieval/lexical.py`)
- Dense semantic retriever via TF-IDF + TruncatedSVD (`retrieval/dense.py`)
- Fusion and rerank modules (`retrieval/fuse.py`, `retrieval/rerank.py`)
- Prediction and evaluation CLIs (`retrieval/predict.py`, `retrieval/evaluate.py`)
- Separate Gemini-based script for retrieval-augmented LLM classification (`bodywash_llm_classifier.py`)
  - default generation model: `gemini-2.5-flash`
  - default embedding model: `gemini-embedding-001`
  - fallback model handling for endpoint/model availability issues

Reasoning behind these choices:
- Short product/review text benefits from retrieval context.
- Hybrid lexical + dense retrieval improves robustness over either alone.
- Constrained label selection reduces ontology drift.
- Lightweight stack is reproducible and assignment-friendly without heavy infra.

## 5) Evaluation and ablation results
Validation run on held-out split (`n_samples=700`):

| mode | retrieval_recall_at_k | retrieval_mrr | exact_match | micro_f1 | macro_f1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lexical_only | 0.938165 | 0.682444 | 0.234286 | 0.547272 | 0.269446 |
| hybrid_rerank | 0.925343 | 0.747761 | 0.254286 | 0.546672 | 0.255663 |
| hybrid_fused | 0.919212 | 0.744966 | 0.250000 | 0.533277 | 0.224584 |
| dense_only | 0.895831 | 0.768565 | 0.235714 | 0.518836 | 0.206401 |

Interpretation:
- `hybrid_rerank` gives the best **exact_match**, which is important for final label correctness.
- `lexical_only` gives the highest recall and slightly higher micro/macro F1 in this split.
- Dense-only underperforms on F1 for this dataset.

## 6) Retrieval index summary
- `num_docs`: 7,626
- `num_labels`: 16
- `source_counts`:
  - `train_example`: 7,594
  - `factor_description`: 16
  - `alias_profile`: 16
- `alias_terms`: 551

## 7) Output artifacts currently available
- `outputs/retrieval_eval_metrics.csv`
- `outputs/retrieval_eval_metrics.json`
- `outputs/ablation_predictions/ablation_*.csv`
- `outputs/bodywash_test_predictions_retrieval.csv`
- `outputs/bodywash_test_predictions_retrieval_audit.csv`

## 8) Reproducibility commands
```bash
python -m retrieval.build_index \
  --train "bodywash-train.xlsx - cbw_kwbase.csv" \
  --config configs/retrieval.yaml \
  --output artifacts/retrieval_index.pkl

python -m retrieval.evaluate \
  --train "bodywash-train.xlsx - cbw_kwbase.csv" \
  --config configs/retrieval.yaml \
  --output-metrics outputs/retrieval_eval_metrics.csv \
  --output-predictions-dir outputs/ablation_predictions

python -m retrieval.predict \
  --index artifacts/retrieval_index.pkl \
  --test "bodywash-test.xlsx - Sheet1.csv" \
  --config configs/retrieval.yaml \
  --mode hybrid_rerank \
  --output outputs/bodywash_test_predictions_retrieval.csv \
  --audit-output outputs/bodywash_test_predictions_retrieval_audit.csv
```
