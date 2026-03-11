from typing import List, Optional, Sequence, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


class LSADenseRetriever:
    """
    Dense semantic retriever based on TF-IDF + TruncatedSVD (LSA).
    No transformer/BERT dependency.
    """

    def __init__(
        self,
        max_features: int = 60000,
        min_df: int = 2,
        ngram_range: Tuple[int, int] = (1, 2),
        n_components: int = 256,
        random_state: int = 42,
    ):
        self.vectorizer = TfidfVectorizer(
            lowercase=False,
            analyzer="word",
            ngram_range=ngram_range,
            min_df=min_df,
            max_features=max_features,
            sublinear_tf=True,
        )
        self.n_components = n_components
        self.random_state = random_state
        self.svd: Optional[TruncatedSVD] = None
        self.doc_matrix: Optional[np.ndarray] = None

    def fit(self, texts: Sequence[str]) -> "LSADenseRetriever":
        tfidf = self.vectorizer.fit_transform(texts)
        max_components = min(tfidf.shape[0] - 1, tfidf.shape[1] - 1, self.n_components)
        max_components = max(2, max_components)
        self.svd = TruncatedSVD(n_components=max_components, random_state=self.random_state)
        dense = self.svd.fit_transform(tfidf)
        self.doc_matrix = _l2_normalize(dense.astype(np.float32))
        return self

    def query(self, text: str, top_k: int = 50) -> List[Tuple[int, float]]:
        if self.svd is None or self.doc_matrix is None:
            raise RuntimeError("LSADenseRetriever must be fitted before querying.")
        q_tfidf = self.vectorizer.transform([text])
        q_dense = self.svd.transform(q_tfidf).astype(np.float32)
        q_dense = _l2_normalize(q_dense)[0]
        sims = self.doc_matrix @ q_dense
        idx = np.argsort(sims)[::-1][:top_k]
        return [(int(i), float(sims[i])) for i in idx]
