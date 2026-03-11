from collections import defaultdict
from typing import Dict, List, Optional, Tuple


def reciprocal_rank_fusion(
    rankings: Dict[str, List[Tuple[int, float]]],
    rrf_k: int = 60,
    top_k: int = 80,
    source_weights: Optional[Dict[str, float]] = None,
) -> List[dict]:
    source_weights = source_weights or {}
    fused_scores = defaultdict(float)
    provenance: Dict[int, Dict[str, int]] = defaultdict(dict)

    for source, hits in rankings.items():
        weight = source_weights.get(source, 1.0)
        for rank, (doc_id, _) in enumerate(hits, start=1):
            fused_scores[doc_id] += weight * (1.0 / (rrf_k + rank))
            provenance[doc_id][source] = rank

    ranked_doc_ids = sorted(fused_scores, key=lambda x: fused_scores[x], reverse=True)[:top_k]
    return [
        {
            "doc_id": int(doc_id),
            "score": float(fused_scores[doc_id]),
            "provenance": provenance[doc_id],
        }
        for doc_id in ranked_doc_ids
    ]
