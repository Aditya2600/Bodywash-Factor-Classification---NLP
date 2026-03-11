import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

from .build_index import build_index, load_config
from .predict import RETRIEVAL_MODES, predict_one
from .preprocess import normalize_text, split_labels


@dataclass
class EvalItem:
    text: str
    norm_text: str
    labels: Set[str]
    primary_label: str


def _aggregate_items(df: pd.DataFrame) -> List[EvalItem]:
    grouped: Dict[str, Dict] = {}
    for text_raw, label_raw in df[["Core Item", "Level 1 Factors"]].itertuples(index=False, name=None):
        text = str(text_raw)
        norm = normalize_text(text)
        labels = set(split_labels(label_raw))
        if not norm or not labels:
            continue
        if norm not in grouped:
            grouped[norm] = {"text": text, "labels": set()}
        grouped[norm]["labels"].update(labels)

    label_freq: Dict[str, int] = {}
    for g in grouped.values():
        for label in g["labels"]:
            label_freq[label] = label_freq.get(label, 0) + 1

    items = []
    for norm, g in grouped.items():
        labels = set(g["labels"])
        primary = sorted(labels, key=lambda x: (-label_freq.get(x, 0), x))[0]
        items.append(EvalItem(text=g["text"], norm_text=norm, labels=labels, primary_label=primary))
    return items


def _split_items(items: List[EvalItem], val_size: float, random_state: int) -> Tuple[List[EvalItem], List[EvalItem]]:
    if not items:
        raise ValueError("No data available for evaluation split.")
    labels = [it.primary_label for it in items]
    label_counts = pd.Series(labels).value_counts()
    stratify_labels = labels if (label_counts >= 2).all() else None
    train_items, val_items = train_test_split(
        items,
        test_size=val_size,
        random_state=random_state,
        stratify=stratify_labels,
    )
    return train_items, val_items


def _items_to_train_df(items: Sequence[EvalItem]) -> pd.DataFrame:
    rows = []
    for item in items:
        for label in sorted(item.labels):
            rows.append({"Core Item": item.text, "Level 1 Factors": label})
    return pd.DataFrame(rows)


def _retrieval_metrics(hits: List[dict], true_labels: Set[str], label_by_doc: Dict[int, str], retrieval_eval_k: int) -> Tuple[float, float]:
    if not true_labels:
        return 0.0, 0.0
    top_hits = hits[:retrieval_eval_k]
    retrieved_labels = []
    first_relevant_rank = None
    for rank, hit in enumerate(top_hits, start=1):
        label = label_by_doc.get(hit["doc_id"], "")
        if not label:
            continue
        retrieved_labels.append(label)
        if first_relevant_rank is None and label in true_labels:
            first_relevant_rank = rank
    recall = len(set(retrieved_labels).intersection(true_labels)) / max(1, len(true_labels))
    mrr = 0.0 if first_relevant_rank is None else 1.0 / first_relevant_rank
    return recall, mrr


def evaluate_mode(
    index,
    val_items: Sequence[EvalItem],
    config: Dict,
    mode: str,
    retrieval_eval_k: int,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    y_true: List[Set[str]] = []
    y_pred: List[Set[str]] = []
    recall_vals: List[float] = []
    mrr_vals: List[float] = []
    pred_rows = []

    label_by_doc = {doc.doc_id: doc.label for doc in index.docs}

    for i, item in enumerate(val_items, start=1):
        result = predict_one(index=index, query_text=item.text, config=config, mode=mode)
        pred_labels = set(result["labels"])
        recall, mrr = _retrieval_metrics(
            hits=result["hits"],
            true_labels=item.labels,
            label_by_doc=label_by_doc,
            retrieval_eval_k=retrieval_eval_k,
        )
        recall_vals.append(recall)
        mrr_vals.append(mrr)
        y_true.append(set(item.labels))
        y_pred.append(pred_labels)

        pred_rows.append(
            {
                "Core Item": item.text,
                "true_labels": ", ".join(sorted(item.labels)),
                "predicted_labels": ", ".join(sorted(pred_labels)),
                "confidence_json": json.dumps(result["top_confidences"], ensure_ascii=False),
                "mode": mode,
                "retrieval_recall_at_k": recall,
                "retrieval_mrr": mrr,
            }
        )
        if i % 50 == 0:
            print(f"[{mode}] evaluated {i}/{len(val_items)}")

    label_space = sorted(index.labels)
    mlb = MultiLabelBinarizer(classes=label_space)
    y_true_bin = mlb.fit_transform([sorted(s) for s in y_true])
    y_pred_bin = mlb.transform([sorted(s) for s in y_pred])

    metrics = {
        "mode": mode,
        "n_samples": len(val_items),
        "retrieval_recall_at_k": float(sum(recall_vals) / max(1, len(recall_vals))),
        "retrieval_mrr": float(sum(mrr_vals) / max(1, len(mrr_vals))),
        "exact_match": float(sum(int(t == p) for t, p in zip(y_true, y_pred)) / max(1, len(y_true))),
        "micro_f1": float(f1_score(y_true_bin, y_pred_bin, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true_bin, y_pred_bin, average="macro", zero_division=0)),
    }
    return metrics, pd.DataFrame(pred_rows)


def run_evaluation(
    train_path: str,
    config: Dict,
    modes: Sequence[str],
    output_metrics: str,
    output_predictions_dir: str,
) -> pd.DataFrame:
    full_df = pd.read_csv(train_path)
    items = _aggregate_items(full_df)
    val_size = float(config["evaluation"]["val_size"])
    random_state = int(config["evaluation"]["random_state"])
    retrieval_eval_k = int(config["evaluation"]["retrieval_eval_k"])

    train_items, val_items = _split_items(items=items, val_size=val_size, random_state=random_state)
    train_split_df = _items_to_train_df(train_items)

    tmp_train_path = os.path.join(output_predictions_dir, "_tmp_train_split.csv")
    os.makedirs(output_predictions_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_metrics) or ".", exist_ok=True)
    train_split_df.to_csv(tmp_train_path, index=False)

    index = build_index(train_path=tmp_train_path, config=config)

    metrics_rows = []
    for mode in modes:
        metrics, pred_df = evaluate_mode(
            index=index,
            val_items=val_items,
            config=config,
            mode=mode,
            retrieval_eval_k=retrieval_eval_k,
        )
        metrics_rows.append(metrics)
        pred_df.to_csv(os.path.join(output_predictions_dir, f"ablation_{mode}.csv"), index=False)

    metrics_df = pd.DataFrame(metrics_rows).sort_values("micro_f1", ascending=False).reset_index(drop=True)
    metrics_df.to_csv(output_metrics, index=False)
    with open(output_metrics.replace(".csv", ".json"), "w", encoding="utf-8") as f:
        json.dump(metrics_rows, f, indent=2)

    return metrics_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval + constrained classification with ablations.")
    parser.add_argument("--train", required=True, help="Path to train CSV.")
    parser.add_argument("--config", default="configs/retrieval.yaml", help="Path to config YAML/JSON.")
    parser.add_argument(
        "--modes",
        default="lexical_only,dense_only,hybrid_fused,hybrid_rerank",
        help="Comma-separated modes.",
    )
    parser.add_argument("--output-metrics", default="outputs/retrieval_eval_metrics.csv", help="Output metrics CSV.")
    parser.add_argument(
        "--output-predictions-dir",
        default="outputs/ablation_predictions",
        help="Directory for per-mode prediction CSVs.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for mode in modes:
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"Unsupported mode: {mode}")

    metrics_df = run_evaluation(
        train_path=args.train,
        config=config,
        modes=modes,
        output_metrics=args.output_metrics,
        output_predictions_dir=args.output_predictions_dir,
    )
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
