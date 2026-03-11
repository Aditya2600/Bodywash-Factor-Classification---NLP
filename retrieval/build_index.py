import argparse
import json
import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set

import pandas as pd

from .dense import LSADenseRetriever
from .lexical import BM25Retriever
from .preprocess import (
    build_factor_descriptions,
    infer_alias_map,
    normalize_text,
    split_labels,
    tokenize,
)
from .rerank import SimilarityReranker


@dataclass
class CorpusDoc:
    doc_id: int
    text: str
    norm_text: str
    tokens: List[str]
    label: str
    source: str


@dataclass
class RetrievalIndex:
    docs: List[CorpusDoc]
    lexical: BM25Retriever
    dense: LSADenseRetriever
    reranker: SimilarityReranker
    alias_map: Dict[str, List[str]]
    factor_descriptions: Dict[str, str]
    factor_keywords: Dict[str, List[str]]
    labels: List[str]
    config: Dict


DEFAULT_CONFIG = {
    "preprocess": {
        "remove_stopwords": False,
        "alias_min_token_freq": 8,
        "alias_max_per_token": 4,
        "query_alias_expansion_per_token": 3,
    },
    "lexical": {"bm25_k1": 1.5, "bm25_b": 0.75, "top_k_lexical": 60},
    "dense": {
        "top_k_dense": 60,
        "max_features": 60000,
        "min_df": 2,
        "ngram_range": [1, 2],
        "svd_components": 256,
        "random_state": 42,
    },
    "fuse": {
        "rrf_k": 60,
        "top_k_fused": 80,
        "source_weights": {"lexical": 1.0, "dense": 1.0},
    },
    "rerank": {
        "rerank_k": 40,
        "word_max_features": 50000,
        "char_max_features": 50000,
        "w_base": 0.25,
        "w_word": 0.35,
        "w_char": 0.30,
        "w_jaccard": 0.10,
    },
    "classification": {
        "mode": "multi",
        "min_confidence": 0.20,
        "margin_threshold": 0.06,
        "max_labels": 3,
        "evidence_per_label": 2,
        "source_weights": {
            "train_example": 1.00,
            "factor_description": 0.85,
            "alias_profile": 0.70,
        },
    },
    "evaluation": {
        "val_size": 0.2,
        "random_state": 42,
        "retrieval_eval_k": 20,
    },
}


def _deep_update(base: Dict, updates: Dict) -> Dict:
    out = dict(base)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: Optional[str]) -> Dict:
    if not path:
        return DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    parsed = None
    try:
        import yaml  # type: ignore

        parsed = yaml.safe_load(raw)
    except Exception:
        parsed = json.loads(raw)
    if not parsed:
        return DEFAULT_CONFIG
    return _deep_update(DEFAULT_CONFIG, parsed)


def save_index(index: RetrievalIndex, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    payload = {
        "docs": [doc.__dict__ for doc in index.docs],
        "lexical": index.lexical,
        "dense": index.dense,
        "reranker": index.reranker,
        "alias_map": index.alias_map,
        "factor_descriptions": index.factor_descriptions,
        "factor_keywords": index.factor_keywords,
        "labels": index.labels,
        "config": index.config,
    }
    with open(output_path, "wb") as f:
        pickle.dump(payload, f)


def load_index(path: str) -> RetrievalIndex:
    with open(path, "rb") as f:
        payload = pickle.load(f)
    if isinstance(payload, RetrievalIndex):
        return payload
    if not isinstance(payload, dict):
        raise TypeError("Invalid index file format.")

    docs = [CorpusDoc(**doc_dict) for doc_dict in payload["docs"]]
    return RetrievalIndex(
        docs=docs,
        lexical=payload["lexical"],
        dense=payload["dense"],
        reranker=payload["reranker"],
        alias_map=payload["alias_map"],
        factor_descriptions=payload["factor_descriptions"],
        factor_keywords=payload["factor_keywords"],
        labels=payload["labels"],
        config=payload["config"],
    )


def _load_train_df(train_path: str) -> pd.DataFrame:
    df = pd.read_csv(train_path)
    required = {"Core Item", "Level 1 Factors"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Train CSV missing columns: {sorted(missing)}")
    return df


def _build_example_rows(train_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for text_raw, label_raw in train_df[["Core Item", "Level 1 Factors"]].itertuples(index=False, name=None):
        norm_text = normalize_text(text_raw)
        if not norm_text:
            continue
        labels = split_labels(label_raw)
        for label in labels:
            rows.append(
                {
                    "Core Item": text_raw,
                    "norm_text": norm_text,
                    "label": label,
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError("No valid training rows found after preprocessing.")
    out = out.drop_duplicates(subset=["norm_text", "label"]).reset_index(drop=True)
    return out


def _build_corpus_docs(example_df: pd.DataFrame, config: Dict) -> tuple[List[CorpusDoc], Dict[str, List[str]], Dict[str, str], Dict[str, List[str]], List[str]]:
    remove_stopwords = bool(config["preprocess"]["remove_stopwords"])
    alias_map = infer_alias_map(
        texts=example_df["Core Item"].astype(str).tolist(),
        min_token_freq=int(config["preprocess"]["alias_min_token_freq"]),
        max_aliases_per_token=int(config["preprocess"]["alias_max_per_token"]),
    )

    factor_source_df = example_df.rename(columns={"label": "Level 1 Factors"})
    factor_descriptions, factor_keywords = build_factor_descriptions(
        train_df=factor_source_df[["Core Item", "Level 1 Factors"]],
        text_col="Core Item",
        label_col="Level 1 Factors",
        remove_stopwords=remove_stopwords,
    )

    docs: List[CorpusDoc] = []
    labels = sorted(example_df["label"].unique().tolist())

    for core_item, norm_text, label in example_df[["Core Item", "norm_text", "label"]].itertuples(index=False, name=None):
        doc_id = len(docs)
        tokens = tokenize(norm_text, remove_stopwords=remove_stopwords)
        docs.append(
            CorpusDoc(
                doc_id=doc_id,
                text=str(core_item),
                norm_text=norm_text,
                tokens=tokens,
                label=label,
                source="train_example",
            )
        )

    for label in labels:
        desc_text = factor_descriptions.get(label, "")
        if not desc_text:
            continue
        norm_desc = normalize_text(desc_text)
        tokens = tokenize(norm_desc, remove_stopwords=remove_stopwords)
        docs.append(
            CorpusDoc(
                doc_id=len(docs),
                text=desc_text,
                norm_text=norm_desc,
                tokens=tokens,
                label=label,
                source="factor_description",
            )
        )

    for label in labels:
        kws = factor_keywords.get(label, [])
        alias_terms = []
        for kw in kws:
            alias_terms.extend(alias_map.get(kw, []))
        if not alias_terms:
            for token, variants in alias_map.items():
                if token in kws or any(v in kws for v in variants):
                    alias_terms.extend([token] + variants)
        if not alias_terms:
            alias_terms = kws[:6]
        alias_terms = list(dict.fromkeys(alias_terms))
        if not alias_terms:
            continue
        alias_text = (
            f"{label} alias terms: {', '.join(alias_terms[:20])}. "
            f"seed terms: {', '.join(kws[:10])}"
        )
        norm_alias = normalize_text(alias_text)
        tokens = tokenize(norm_alias, remove_stopwords=remove_stopwords)
        docs.append(
            CorpusDoc(
                doc_id=len(docs),
                text=alias_text,
                norm_text=norm_alias,
                tokens=tokens,
                label=label,
                source="alias_profile",
            )
        )

    return docs, alias_map, factor_descriptions, factor_keywords, labels


def build_index(train_path: str, config: Optional[Dict] = None) -> RetrievalIndex:
    config = config or DEFAULT_CONFIG
    train_df = _load_train_df(train_path)
    example_df = _build_example_rows(train_df)
    docs, alias_map, factor_descriptions, factor_keywords, labels = _build_corpus_docs(example_df, config=config)

    lexical = BM25Retriever(
        k1=float(config["lexical"]["bm25_k1"]),
        b=float(config["lexical"]["bm25_b"]),
    ).fit([doc.tokens for doc in docs])

    dense = LSADenseRetriever(
        max_features=int(config["dense"]["max_features"]),
        min_df=int(config["dense"]["min_df"]),
        ngram_range=tuple(config["dense"]["ngram_range"]),
        n_components=int(config["dense"]["svd_components"]),
        random_state=int(config["dense"]["random_state"]),
    ).fit([doc.norm_text for doc in docs])

    reranker = SimilarityReranker(
        word_max_features=int(config["rerank"]["word_max_features"]),
        char_max_features=int(config["rerank"]["char_max_features"]),
        w_base=float(config["rerank"]["w_base"]),
        w_word=float(config["rerank"]["w_word"]),
        w_char=float(config["rerank"]["w_char"]),
        w_jaccard=float(config["rerank"]["w_jaccard"]),
    ).fit([doc.norm_text for doc in docs], [set(doc.tokens) for doc in docs])

    return RetrievalIndex(
        docs=docs,
        lexical=lexical,
        dense=dense,
        reranker=reranker,
        alias_map=alias_map,
        factor_descriptions=factor_descriptions,
        factor_keywords=factor_keywords,
        labels=labels,
        config=config,
    )


def _summary(index: RetrievalIndex) -> Dict:
    source_counts: Dict[str, int] = {}
    for doc in index.docs:
        source_counts[doc.source] = source_counts.get(doc.source, 0) + 1
    return {
        "num_docs": len(index.docs),
        "num_labels": len(index.labels),
        "source_counts": source_counts,
        "alias_terms": len(index.alias_map),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build retrieval index for bodywash factor classification.")
    parser.add_argument("--train", required=True, help="Path to train CSV.")
    parser.add_argument("--config", default="configs/retrieval.yaml", help="Path to retrieval config YAML/JSON.")
    parser.add_argument("--output", default="artifacts/retrieval_index.pkl", help="Output pickle path.")
    args = parser.parse_args()

    config = load_config(args.config)
    index = build_index(train_path=args.train, config=config)
    save_index(index, args.output)
    print(json.dumps({"index_path": args.output, "summary": _summary(index)}, indent=2))


if __name__ == "__main__":
    main()
