import argparse
import json
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .build_index import RetrievalIndex, build_index, load_config, load_index
from .fuse import reciprocal_rank_fusion
from .preprocess import expand_query_tokens, normalize_text, tokenize

RETRIEVAL_MODES = {"lexical_only", "dense_only", "hybrid_fused", "hybrid_rerank"}


def _normalize_ranking_scores(hits: List[dict]) -> List[dict]:
    if not hits:
        return hits
    scores = np.array([float(h["score"]) for h in hits], dtype=np.float32)
    smin, smax = float(scores.min()), float(scores.max())
    if smax - smin < 1e-9:
        for i, hit in enumerate(hits):
            hit["score_norm"] = 1.0 / float(i + 1)
        return hits
    for hit, score in zip(hits, scores):
        hit["score_norm"] = float((score - smin) / (smax - smin))
    return hits


def _hits_to_dicts(hits: Sequence[Tuple[int, float]], source_name: str) -> List[dict]:
    out = []
    for rank, (doc_id, score) in enumerate(hits, start=1):
        out.append(
            {
                "doc_id": int(doc_id),
                "score": float(score),
                "provenance": {source_name: rank},
                "stage_source": source_name,
            }
        )
    return out


def retrieve_candidates(
    index: RetrievalIndex,
    query_text: str,
    mode: str,
    config: Dict,
) -> Tuple[List[dict], Dict[str, List[dict]], List[str], str]:
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"Unsupported mode: {mode}. Expected one of {sorted(RETRIEVAL_MODES)}")

    norm_query = normalize_text(query_text)
    remove_stopwords = bool(config["preprocess"]["remove_stopwords"])
    query_tokens = tokenize(norm_query, remove_stopwords=remove_stopwords)
    expanded_tokens = expand_query_tokens(
        query_tokens,
        alias_map=index.alias_map,
        max_expansion_per_token=int(config["preprocess"]["query_alias_expansion_per_token"]),
    )
    expanded_query_text = " ".join(expanded_tokens)

    lexical_hits = _hits_to_dicts(
        index.lexical.query(expanded_tokens, top_k=int(config["lexical"]["top_k_lexical"])),
        source_name="lexical",
    )
    dense_hits = _hits_to_dicts(
        index.dense.query(expanded_query_text, top_k=int(config["dense"]["top_k_dense"])),
        source_name="dense",
    )
    stage_hits = {
        "lexical": _normalize_ranking_scores(lexical_hits),
        "dense": _normalize_ranking_scores(dense_hits),
    }

    if mode == "lexical_only":
        final_hits = stage_hits["lexical"]
    elif mode == "dense_only":
        final_hits = stage_hits["dense"]
    else:
        fused_hits = reciprocal_rank_fusion(
            rankings={
                "lexical": [(h["doc_id"], h["score_norm"]) for h in stage_hits["lexical"]],
                "dense": [(h["doc_id"], h["score_norm"]) for h in stage_hits["dense"]],
            },
            rrf_k=int(config["fuse"]["rrf_k"]),
            top_k=int(config["fuse"]["top_k_fused"]),
            source_weights={k: float(v) for k, v in config["fuse"]["source_weights"].items()},
        )
        fused_hits = _normalize_ranking_scores(fused_hits)
        stage_hits["fused"] = fused_hits
        if mode == "hybrid_fused":
            final_hits = fused_hits
        else:
            rerank_k = int(config["rerank"]["rerank_k"])
            rerank_input = fused_hits[:rerank_k]
            reranked = index.reranker.rerank(
                query_text=expanded_query_text,
                query_tokens=expanded_tokens,
                candidates=rerank_input,
                top_k=rerank_k,
            )
            final_hits = _normalize_ranking_scores(reranked)
            stage_hits["reranked"] = final_hits

    return final_hits, stage_hits, expanded_tokens, expanded_query_text


def _score_labels(index: RetrievalIndex, hits: List[dict], config: Dict) -> Tuple[Dict[str, float], Dict[str, List[dict]]]:
    source_weights = {k: float(v) for k, v in config["classification"]["source_weights"].items()}
    label_scores: Dict[str, float] = defaultdict(float)
    label_evidence: Dict[str, List[dict]] = defaultdict(list)

    for rank, hit in enumerate(hits, start=1):
        doc = index.docs[int(hit["doc_id"])]
        if not doc.label:
            continue
        source_weight = source_weights.get(doc.source, 1.0)
        base = float(hit.get("score_norm", hit.get("score", 0.0)))
        contribution = max(0.0, base) * source_weight
        label_scores[doc.label] += contribution
        label_evidence[doc.label].append(
            {
                "rank": rank,
                "source": doc.source,
                "text": doc.text,
                "score": float(hit.get("score", 0.0)),
                "score_norm": base,
                "contribution": contribution,
            }
        )

    total = sum(label_scores.values())
    if total <= 0:
        return {}, label_evidence
    confidences = {label: score / total for label, score in label_scores.items()}
    return confidences, label_evidence


def _select_labels(confidences: Dict[str, float], config: Dict) -> List[str]:
    if not confidences:
        return []
    ranked = sorted(confidences.items(), key=lambda x: x[1], reverse=True)
    mode = str(config["classification"]["mode"]).strip().lower()
    if mode == "single":
        return [ranked[0][0]]

    min_conf = float(config["classification"]["min_confidence"])
    margin = float(config["classification"]["margin_threshold"])
    max_labels = int(config["classification"]["max_labels"])
    top_conf = ranked[0][1]
    selected = [label for label, conf in ranked if conf >= min_conf and (top_conf - conf) <= margin]
    if not selected:
        selected = [ranked[0][0]]
    return selected[:max_labels]


def _build_evidence_summary(
    label_evidence: Dict[str, List[dict]],
    selected_labels: List[str],
    evidence_per_label: int,
) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for label in selected_labels:
        ev = sorted(label_evidence.get(label, []), key=lambda x: x["contribution"], reverse=True)
        train_examples = [e for e in ev if e["source"] == "train_example"]
        if not train_examples:
            train_examples = ev
        snippets = [f"{e['text'][:180]} (src={e['source']}, c={e['contribution']:.3f})" for e in train_examples[:evidence_per_label]]
        out[label] = snippets
    return out


def predict_one(
    index: RetrievalIndex,
    query_text: str,
    config: Dict,
    mode: str,
) -> Dict:
    hits, stage_hits, expanded_tokens, expanded_query_text = retrieve_candidates(
        index=index,
        query_text=query_text,
        mode=mode,
        config=config,
    )
    confidences, label_evidence = _score_labels(index=index, hits=hits, config=config)
    selected_labels = _select_labels(confidences=confidences, config=config)
    if not selected_labels:
        for hit in hits:
            label = index.docs[int(hit["doc_id"])].label
            if label:
                selected_labels = [label]
                break
    evidence_summary = _build_evidence_summary(
        label_evidence=label_evidence,
        selected_labels=selected_labels,
        evidence_per_label=int(config["classification"]["evidence_per_label"]),
    )

    top_candidates = []
    for hit in hits[:12]:
        doc = index.docs[int(hit["doc_id"])]
        top_candidates.append(
            {
                "label": doc.label,
                "source": doc.source,
                "score": round(float(hit.get("score", 0.0)), 6),
                "score_norm": round(float(hit.get("score_norm", 0.0)), 6),
                "text": doc.text[:200],
            }
        )

    top_conf = {label: round(float(confidences.get(label, 0.0)), 6) for label in selected_labels}
    return {
        "labels": selected_labels,
        "confidences": confidences,
        "top_confidences": top_conf,
        "hits": hits,
        "stage_hits": stage_hits,
        "expanded_tokens": expanded_tokens,
        "expanded_query_text": expanded_query_text,
        "audit_candidates": top_candidates,
        "evidence_summary": evidence_summary,
    }


def run_prediction(
    index: RetrievalIndex,
    test_df: pd.DataFrame,
    config: Dict,
    mode: str = "hybrid_rerank",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pred_rows = []
    audit_rows = []
    for i, row in enumerate(test_df.itertuples(index=False), start=1):
        query_text = str(getattr(row, "Core_Item"))
        result = predict_one(index=index, query_text=query_text, config=config, mode=mode)
        labels = result["labels"]
        pred_rows.append(
            {
                "Core Item": query_text,
                "Level 1 Factors": ", ".join(labels),
                "confidence_json": json.dumps(result["top_confidences"], ensure_ascii=False),
                "retrieval_mode": mode,
            }
        )
        audit_rows.append(
            {
                "query_item": query_text,
                "retrieved_candidates": json.dumps(result["audit_candidates"], ensure_ascii=False),
                "top_predicted_factors": ", ".join(labels),
                "confidence": json.dumps(result["top_confidences"], ensure_ascii=False),
                "evidence_examples": json.dumps(result["evidence_summary"], ensure_ascii=False),
            }
        )
        if i % 50 == 0:
            print(f"Predicted {i}/{len(test_df)}")

    pred_df = pd.DataFrame(pred_rows)
    audit_df = pd.DataFrame(audit_rows)
    return pred_df, audit_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run retrieval-based factor prediction.")
    parser.add_argument("--test", required=True, help="Path to test CSV.")
    parser.add_argument("--config", default="configs/retrieval.yaml", help="Path to config YAML/JSON.")
    parser.add_argument("--index", default=None, help="Path to prebuilt retrieval index pickle.")
    parser.add_argument("--train", default=None, help="Train CSV path if building index on the fly.")
    parser.add_argument("--mode", default="hybrid_rerank", choices=sorted(RETRIEVAL_MODES), help="Retrieval mode.")
    parser.add_argument("--output", default="bodywash_test_predictions_retrieval.csv", help="Prediction CSV output.")
    parser.add_argument("--audit-output", default="bodywash_test_predictions_retrieval_audit.csv", help="Audit CSV output.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.index:
        index = load_index(args.index)
    else:
        if not args.train:
            raise ValueError("Provide --index or --train.")
        index = build_index(train_path=args.train, config=config)

    test_df = pd.read_csv(args.test)
    if "Core Item" not in test_df.columns:
        raise ValueError("Test CSV must contain 'Core Item'.")
    test_df = test_df[["Core Item"]].rename(columns={"Core Item": "Core_Item"})

    pred_df, audit_df = run_prediction(index=index, test_df=test_df, config=config, mode=args.mode)
    pred_df.to_csv(args.output, index=False)
    audit_df.to_csv(args.audit_output, index=False)

    print(
        json.dumps(
            {
                "predictions_path": args.output,
                "audit_path": args.audit_output,
                "rows": len(pred_df),
                "mode": args.mode,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
