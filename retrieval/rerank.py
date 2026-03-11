from typing import Dict, List, Sequence, Set

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 0.0
    inter = len(a.intersection(b))
    union = len(a.union(b))
    return inter / max(1, union)


class SimilarityReranker:
    """Second-stage lightweight reranker using lexical and character overlap."""

    def __init__(
        self,
        word_max_features: int = 50000,
        char_max_features: int = 50000,
        word_ngram_range: tuple = (1, 2),
        char_ngram_range: tuple = (3, 5),
        w_base: float = 0.25,
        w_word: float = 0.35,
        w_char: float = 0.30,
        w_jaccard: float = 0.10,
    ):
        self.word_vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=word_ngram_range,
            lowercase=False,
            max_features=word_max_features,
            min_df=1,
            sublinear_tf=True,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=char_ngram_range,
            lowercase=False,
            max_features=char_max_features,
            min_df=1,
            sublinear_tf=True,
        )
        self.w_base = w_base
        self.w_word = w_word
        self.w_char = w_char
        self.w_jaccard = w_jaccard
        self.word_matrix = None
        self.char_matrix = None
        self.corpus_token_sets: List[Set[str]] = []

    def fit(self, corpus_texts: Sequence[str], corpus_token_sets: Sequence[Set[str]]) -> "SimilarityReranker":
        self.word_matrix = self.word_vectorizer.fit_transform(corpus_texts)
        self.char_matrix = self.char_vectorizer.fit_transform(corpus_texts)
        self.corpus_token_sets = list(corpus_token_sets)
        return self

    def rerank(
        self,
        query_text: str,
        query_tokens: Sequence[str],
        candidates: List[dict],
        top_k: int = 30,
    ) -> List[dict]:
        if not candidates:
            return []
        if self.word_matrix is None or self.char_matrix is None:
            raise RuntimeError("SimilarityReranker must be fitted before reranking.")

        candidate_ids = [c["doc_id"] for c in candidates]
        base_scores = np.array([max(float(c.get("score", 0.0)), 0.0) for c in candidates], dtype=np.float32)
        if base_scores.max() > 0:
            base_scores = base_scores / base_scores.max()

        q_word = self.word_vectorizer.transform([query_text])
        q_char = self.char_vectorizer.transform([query_text])

        word_scores = (self.word_matrix[candidate_ids] @ q_word.T).toarray().ravel()
        char_scores = (self.char_matrix[candidate_ids] @ q_char.T).toarray().ravel()

        q_token_set = set(query_tokens)
        jaccard_scores = np.array(
            [_jaccard(q_token_set, self.corpus_token_sets[doc_id]) for doc_id in candidate_ids],
            dtype=np.float32,
        )

        final_scores = (
            self.w_base * base_scores
            + self.w_word * word_scores
            + self.w_char * char_scores
            + self.w_jaccard * jaccard_scores
        )

        reranked = []
        for i, cand in enumerate(candidates):
            reranked.append(
                {
                    "doc_id": cand["doc_id"],
                    "score": float(final_scores[i]),
                    "base_score": float(base_scores[i]),
                    "word_score": float(word_scores[i]),
                    "char_score": float(char_scores[i]),
                    "jaccard_score": float(jaccard_scores[i]),
                    "provenance": cand.get("provenance", {}),
                }
            )

        reranked.sort(key=lambda x: x["score"], reverse=True)
        return reranked[:top_k]
