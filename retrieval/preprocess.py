import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd

DOMAIN_TOKENS: Set[str] = {
    "men",
    "women",
    "neem",
    "aloe",
    "scrub",
    "moisturizing",
    "fragrance",
    "shower",
    "gel",
    "body",
    "wash",
    "bodywash",
    "showergel",
}

STOPWORDS: Set[str] = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "for",
    "of",
    "to",
    "in",
    "on",
    "with",
    "from",
    "by",
    "at",
    "is",
    "it",
    "its",
    "this",
    "that",
    "these",
    "those",
    "be",
    "as",
    "are",
    "was",
    "were",
    "will",
    "can",
    "very",
    "really",
    "just",
    "my",
    "your",
    "our",
    "their",
    "you",
    "i",
    "we",
    "they",
    "me",
    "us",
    "them",
    "have",
    "has",
    "had",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")


def split_labels(label_text: str) -> List[str]:
    if label_text is None or (isinstance(label_text, float) and pd.isna(label_text)):
        return []
    return [x.strip() for x in str(label_text).split(",") if x.strip()]


def normalize_text(text: str) -> str:
    text = "" if text is None else str(text)
    text = text.lower()
    text = text.replace("&", " and ")
    text = text.replace("|", " ")
    text = text.replace("/", " ")
    text = text.replace("\\", " ")
    text = text.replace("+", " ")
    text = text.replace("_", " ")
    text = text.replace("-", " ")
    text = re.sub(r"\bbody\s*wash\b", "body wash", text)
    text = re.sub(r"\bbodywash\b", "body wash", text)
    text = re.sub(r"\bshower\s*gel\b", "shower gel", text)
    text = re.sub(r"\bshowergel\b", "shower gel", text)
    text = re.sub(r"\b(\d+)\s*(milliliters?|ml)\b", r"\1 ml", text)
    text = re.sub(r"\b(\d+)\s*(ounces?|oz)\b", r"\1 oz", text)
    text = re.sub(r"\b(\d+)\s*fl\s*oz\b", r"\1 fl oz", text)
    text = re.sub(r"\b(\d+)\s*x\s*(\d+)\b", r"\1 by \2", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(
    text: str,
    remove_stopwords: bool = False,
    preserve_tokens: Optional[Set[str]] = None,
) -> List[str]:
    preserve_tokens = preserve_tokens or DOMAIN_TOKENS
    tokens = TOKEN_RE.findall(text.lower())
    if not remove_stopwords:
        return tokens
    out = []
    for token in tokens:
        if token in preserve_tokens:
            out.append(token)
        elif token in STOPWORDS:
            continue
        else:
            out.append(token)
    return out


def _canonical_token(token: str) -> str:
    token = token.lower()
    for suffix in ("ingly", "ing", "ized", "izer", "izes", "ize", "ers", "er", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) > len(suffix) + 2:
            token = token[: -len(suffix)]
            break
    return token


def infer_alias_map(
    texts: Sequence[str],
    min_token_freq: int = 8,
    max_aliases_per_token: int = 4,
) -> Dict[str, List[str]]:
    token_counts = Counter()
    for text in texts:
        token_counts.update(tokenize(normalize_text(text)))

    root_groups: Dict[str, List[str]] = defaultdict(list)
    for token, count in token_counts.items():
        if count < min_token_freq or len(token) < 3:
            continue
        root = _canonical_token(token)
        root_groups[root].append(token)

    alias_map: Dict[str, List[str]] = defaultdict(list)
    for variants in root_groups.values():
        if len(variants) < 2:
            continue
        variants = sorted(set(variants), key=lambda t: (-token_counts[t], t))
        for token in variants:
            others = [v for v in variants if v != token][:max_aliases_per_token]
            if others:
                alias_map[token].extend(others)

    vocab = {t for t, c in token_counts.items() if c >= min_token_freq}
    for token in list(vocab):
        if len(token) < 7:
            continue
        for i in range(3, len(token) - 2):
            left, right = token[:i], token[i:]
            if left in vocab and right in vocab:
                phrase = f"{left} {right}"
                alias_map[token].append(phrase)
                alias_map[left].append(token)
                alias_map[right].append(token)
                break

    normalized_alias_map: Dict[str, List[str]] = {}
    for token, aliases in alias_map.items():
        deduped: List[str] = []
        seen = set()
        for alias in aliases:
            if alias == token:
                continue
            if alias in seen:
                continue
            seen.add(alias)
            deduped.append(alias)
        if deduped:
            normalized_alias_map[token] = deduped[:max_aliases_per_token]
    return normalized_alias_map


def expand_query_tokens(
    query_tokens: Sequence[str],
    alias_map: Dict[str, List[str]],
    max_expansion_per_token: int = 3,
) -> List[str]:
    expanded: List[str] = []
    for token in query_tokens:
        expanded.append(token)
        for alias in alias_map.get(token, [])[:max_expansion_per_token]:
            expanded.extend(alias.split())
    return expanded


def build_factor_descriptions(
    train_df: pd.DataFrame,
    text_col: str = "Core Item",
    label_col: str = "Level 1 Factors",
    top_tokens_per_factor: int = 12,
    examples_per_factor: int = 2,
    remove_stopwords: bool = False,
) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    label_to_texts: Dict[str, List[str]] = defaultdict(list)
    global_counts = Counter()

    for text_raw, labels_raw in train_df[[text_col, label_col]].itertuples(index=False, name=None):
        text = normalize_text(text_raw)
        labels = split_labels(labels_raw)
        if not text or not labels:
            continue
        tokens = tokenize(text, remove_stopwords=remove_stopwords)
        global_counts.update(tokens)
        for label in labels:
            label_to_texts[label].append(text)

    descriptions: Dict[str, str] = {}
    label_keywords: Dict[str, List[str]] = {}

    for label, texts in sorted(label_to_texts.items()):
        token_counts = Counter()
        unique_texts = list(dict.fromkeys(texts))
        for text in unique_texts:
            token_counts.update(tokenize(text, remove_stopwords=remove_stopwords))

        scored_tokens = []
        for token, tf in token_counts.items():
            if len(token) <= 2:
                continue
            score = tf / max(1, global_counts[token])
            scored_tokens.append((token, score, tf))
        scored_tokens.sort(key=lambda x: (-x[1], -x[2], x[0]))
        top_tokens = [t for t, _, _ in scored_tokens[:top_tokens_per_factor]]
        label_keywords[label] = top_tokens

        if top_tokens:
            token_set = set(top_tokens)
            ranked_examples = sorted(
                unique_texts,
                key=lambda txt: (
                    -sum(1 for tok in tokenize(txt, remove_stopwords=False) if tok in token_set),
                    len(txt),
                    txt,
                ),
            )
        else:
            ranked_examples = sorted(unique_texts, key=lambda txt: (len(txt), txt))
        reps = ranked_examples[:examples_per_factor]

        description = (
            f"{label} signal terms: {', '.join(top_tokens)}. "
            f"Representative examples: {' || '.join(reps)}"
        )
        descriptions[label] = description.strip()

    return descriptions, label_keywords
