import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple


class BM25Retriever:
    """BM25 retriever with an in-memory inverted index."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_len: List[int] = []
        self.avg_doc_len: float = 0.0
        self.idf: Dict[str, float] = {}
        self.postings: Dict[str, List[Tuple[int, int]]] = {}
        self.num_docs: int = 0

    def fit(self, tokenized_docs: Sequence[Sequence[str]]) -> "BM25Retriever":
        self.num_docs = len(tokenized_docs)
        if self.num_docs == 0:
            raise ValueError("Cannot fit BM25Retriever with empty corpus.")

        self.doc_len = [len(doc) for doc in tokenized_docs]
        self.avg_doc_len = sum(self.doc_len) / max(1, self.num_docs)

        postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        doc_freq = Counter()

        for doc_id, tokens in enumerate(tokenized_docs):
            tf = Counter(tokens)
            for token, freq in tf.items():
                postings[token].append((doc_id, freq))
            doc_freq.update(tf.keys())

        self.postings = dict(postings)
        self.idf = {
            token: math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1.0)
            for token, df in doc_freq.items()
        }
        return self

    def query(self, query_tokens: Sequence[str], top_k: int = 50) -> List[Tuple[int, float]]:
        if not query_tokens:
            return []

        scores: Dict[int, float] = defaultdict(float)
        qtf = Counter(query_tokens)

        for token, _ in qtf.items():
            if token not in self.postings:
                continue
            idf = self.idf.get(token, 0.0)
            for doc_id, tf in self.postings[token]:
                dl = self.doc_len[doc_id]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / max(1e-9, self.avg_doc_len))
                score = idf * (tf * (self.k1 + 1)) / max(1e-9, denom)
                scores[doc_id] += score

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
