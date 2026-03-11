# Bodywash Factor Classification

This README now includes both the project runbook and the assignment report summary (merged from `bodywash_assignment_report.md`).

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

## 3) Implemented system

Two runnable pipelines are included:
1. `retrieval/` modular multi-stage retrieval + constrained classifier (no BERT)
2. `bodywash_llm_classifier.py` Gemini-based retrieval-augmented classifier

Core pipeline:
1. Query normalization and token cleanup
2. Retrieval corpus built from:
   - labeled train examples
   - auto-generated factor descriptions
   - alias/synonym profiles inferred from train vocabulary
3. First-stage retrieval:
   - lexical BM25-equivalent retriever
   - dense semantic retriever (TF-IDF + LSA)
4. Candidate fusion with reciprocal rank fusion (RRF)
5. Second-stage reranking
6. Constrained label scoring and final multi-label output with confidence

## 4) Tools and reasoning
- Python, pandas, numpy, scikit-learn
- BM25-equivalent lexical retriever (`retrieval/lexical.py`)
- Dense semantic retriever with TruncatedSVD (`retrieval/dense.py`)
- Fusion and rerank (`retrieval/fuse.py`, `retrieval/rerank.py`)
- End-to-end prediction/evaluation CLIs (`retrieval/predict.py`, `retrieval/evaluate.py`)
- Gemini script (`bodywash_llm_classifier.py`)
  - generation default: `gemini-2.5-flash`
  - embedding default: `gemini-embedding-001`
  - model fallback logic for endpoint availability

Why this design:
- Short product text benefits from retrieval context.
- Hybrid lexical + dense retrieval is more robust than either alone.
- Constrained label selection reduces ontology drift.
- Lightweight approach is reproducible and assignment-friendly.

## 5) Environment setup

```bash
conda create -n bodywash-nlp python=3.11 -y
conda activate bodywash-nlp
pip install -r requirements.txt
pip install google-genai
```

If shell activation fails once:

```bash
conda init zsh
```

## 6) Config

Main config: `configs/retrieval.yaml`

Key knobs:
- `top_k_lexical`
- `top_k_dense`
- `top_k_fused`
- `rerank_k`
- `classification.mode` (`single` or `multi`)
- `min_confidence`, `margin_threshold`

## 7) Commands

### A) Build retrieval index

```bash
python -m retrieval.build_index \
  --train "bodywash-train.xlsx - cbw_kwbase.csv" \
  --config configs/retrieval.yaml \
  --output artifacts/retrieval_index.pkl
```

### B) Evaluate + ablations

```bash
python -m retrieval.evaluate \
  --train "bodywash-train.xlsx - cbw_kwbase.csv" \
  --config configs/retrieval.yaml \
  --output-metrics outputs/retrieval_eval_metrics.csv \
  --output-predictions-dir outputs/ablation_predictions
```

### C) Predict on test + audit output

```bash
python -m retrieval.predict \
  --index artifacts/retrieval_index.pkl \
  --test "bodywash-test.xlsx - Sheet1.csv" \
  --config configs/retrieval.yaml \
  --mode hybrid_rerank \
  --output outputs/bodywash_test_predictions_retrieval.csv \
  --audit-output outputs/bodywash_test_predictions_retrieval_audit.csv
```

### D) Run Gemini script

Set key in `.env`:

```bash
GEMINI_API_KEY=your_key_here
```

Inference:

```bash
python bodywash_llm_classifier.py \
  --train "bodywash-train.xlsx - cbw_kwbase.csv" \
  --test "bodywash-test.xlsx - Sheet1.csv" \
  --model "gemini-2.5-flash" \
  --embedding-model "gemini-embedding-001" \
  --output outputs/bodywash_test_predictions_from_gemini.csv
```

Validation:

```bash
python bodywash_llm_classifier.py \
  --train "bodywash-train.xlsx - cbw_kwbase.csv" \
  --eval
```

## 8) Evaluation snapshot (latest local)

Validation split (`n_samples=700`):

| mode | retrieval_recall_at_k | retrieval_mrr | exact_match | micro_f1 | macro_f1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lexical_only | 0.938165 | 0.682444 | 0.234286 | 0.547272 | 0.269446 |
| hybrid_rerank | 0.925343 | 0.747761 | 0.254286 | 0.546672 | 0.255663 |
| hybrid_fused | 0.919212 | 0.744966 | 0.250000 | 0.533277 | 0.224584 |
| dense_only | 0.895831 | 0.768565 | 0.235714 | 0.518836 | 0.206401 |

Interpretation:
- `hybrid_rerank` gives the best exact-match.
- `lexical_only` gives the highest recall and slightly higher micro/macro F1 on this split.

## 9) Retrieval index summary
- `num_docs`: 7,626
- `num_labels`: 16
- `source_counts`:
  - `train_example`: 7,594
  - `factor_description`: 16
  - `alias_profile`: 16
- `alias_terms`: 551

## 10) Accuracy notes

`bodywash-test.xlsx - Sheet1.csv` is unlabeled, so true test accuracy cannot be computed from that file alone.

Use:
1. Validation metrics from `bodywash_llm_classifier.py --eval`
2. Retrieval ablation metrics from `outputs/retrieval_eval_metrics.csv`

## 11) Output files
- `outputs/retrieval_eval_metrics.csv`
- `outputs/retrieval_eval_metrics.json`
- `outputs/ablation_predictions/ablation_*.csv`
- `outputs/bodywash_test_predictions_retrieval.csv`
- `outputs/bodywash_test_predictions_retrieval_audit.csv`
- `outputs/bodywash_test_predictions_from_gemini.csv` (if LLM inference is run)
