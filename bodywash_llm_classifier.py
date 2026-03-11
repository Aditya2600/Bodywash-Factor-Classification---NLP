import os
import re
import json
import time
import argparse
from dataclasses import dataclass
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

try:
    from google import genai as google_genai
    from google.genai import types as google_genai_types
except Exception:  # pragma: no cover - handled by runtime fallback
    google_genai = None
    google_genai_types = None

try:
    import google.generativeai as legacy_genai
except Exception:  # pragma: no cover - handled by runtime fallback
    legacy_genai = None

EMBEDDING_MODEL_FALLBACKS = [
    "gemini-embedding-001",
    "embedding-001",
    "text-embedding-004",
]

GENERATION_MODEL_FALLBACKS = [
    "gemini-2.5-flash"
]

ALLOWED_LABELS = [
    "Accessibility",
    "Brand Accountability",
    "Brand For Me",
    "Brand Value",
    "Cleansing",
    "Companion Approval",
    "Convenience",
    "Efficacy",
    "Feel / Finish",
    "Fragrance",
    "Packaging",
    "Price",
    "Product Safety",
    "Product Texture",
    "Skin Care",
    "Skin Texture Improvement",
]

LABEL_DEFINITIONS = {
    "Accessibility": "Availability, store presence, ease of finding or buying the product.",
    "Brand Accountability": "Claims, ethics, transparency, cruelty, environment, misleading marketing, ingredient trust.",
    "Brand For Me": "Personal fit over time, only product that works for me, specific compatibility with the user.",
    "Brand Value": "Overall preference, favorite brand/product, perceived quality, loyalty.",
    "Cleansing": "How well it cleans, removes dirt/sweat/oil, leaves the user clean.",
    "Companion Approval": "Reaction from spouse/partner/family/friends to product or scent.",
    "Convenience": "Ease of use, all-in-one utility, gym/travel portability, simple routine.",
    "Efficacy": "Whether it works and delivers the promised result.",
    "Feel / Finish": "How the product feels after use: fresh, residue-free, refreshed finish.",
    "Fragrance": "Smell, scent, aroma, fragrance strength or longevity.",
    "Packaging": "Bottle, pump, cap, canister, pack size, dispenser, packaging issues.",
    "Price": "Price, value, deal, affordability, worth, expensive/cheap.",
    "Product Safety": "Gentleness, rash, irritation, harsh chemicals, sensitive skin, ingredients safety.",
    "Product Texture": "Foam, lather, gel thickness, watery/runny consistency, beads, texture.",
    "Skin Care": "Moisturizing, hydration, helping dry skin, nourishing care.",
    "Skin Texture Improvement": "Softness, smoothness, clearer-looking skin, skin texture improvement after use.",
}

SYSTEM_PROMPT = """You are an expert NLP aspect classifier.

Task:
Map a bodywash-related text to the most appropriate Level 1 Factor(s) from the allowed ontology.

Rules:
- Use ONLY labels from the allowed list.
- Prefer 1 label if the evidence strongly points to one factor.
- Use 2 labels only when the text clearly contains two equally strong, distinct aspects.
- Never invent labels.
- Return valid JSON only.

Output schema:
{"labels": ["<label1>", "<label2>"], "reason": "<one short sentence>"}
"""

def normalize_text(text: str) -> str:
    text = "" if text is None else str(text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def normalize_label_string(label_text: str) -> List[str]:
    if label_text is None or (isinstance(label_text, float) and pd.isna(label_text)):
        return []
    parts = [p.strip() for p in str(label_text).split(",")]
    return [p for p in parts if p in ALLOWED_LABELS]

@dataclass
class GeminiClient:
    api_key: str

    def __post_init__(self):
        self.mode = ""
        self.client = None
        if google_genai is not None:
            self.client = google_genai.Client(api_key=self.api_key)
            self.mode = "google-genai"
            return
        if legacy_genai is not None:
            legacy_genai.configure(api_key=self.api_key)
            self.mode = "legacy-google-generativeai"
            return
        raise ImportError(
            "Install either `google-genai` or `google-generativeai` to use Gemini."
        )

    def embed_texts(
        self,
        texts: List[str],
        model: str,
        task_type: str,
        batch_size: int = 64,
    ) -> np.ndarray:
        tried_models = [model] + [m for m in EMBEDDING_MODEL_FALLBACKS if m != model]
        vectors: List[List[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            batch_vectors = self._embed_batch_with_fallback(
                batch=batch,
                models=tried_models,
                task_type=task_type,
            )
            vectors.extend(batch_vectors)
        arr = np.asarray(vectors, dtype=np.float32)
        return l2_normalize(arr)

    def _embed_batch_with_fallback(
        self,
        batch: List[str],
        models: List[str],
        task_type: str,
    ) -> List[List[float]]:
        last_error = None
        for model in models:
            try:
                return self._embed_batch(batch=batch, model=model, task_type=task_type)
            except Exception as exc:
                msg = str(exc).lower()
                is_not_found = "404" in msg or "not_found" in msg or "not found" in msg
                if is_not_found:
                    last_error = exc
                    continue
                raise
        tried = ", ".join(models)
        raise RuntimeError(
            f"No embedding model was available. Tried: {tried}. "
            "Set --embedding-model to a model returned by ListModels."
        ) from last_error

    def _embed_batch(self, batch: List[str], model: str, task_type: str) -> List[List[float]]:
        if self.mode == "google-genai":
            config = google_genai_types.EmbedContentConfig(task_type=task_type)
            try:
                response = self.client.models.embed_content(
                    model=model,
                    contents=batch,
                    config=config,
                )
            except TypeError:
                # Older SDK variants may not accept config for embed_content.
                response = self.client.models.embed_content(model=model, contents=batch)
            raw_embeddings = getattr(response, "embeddings", None)
            if raw_embeddings:
                out: List[List[float]] = []
                for emb in raw_embeddings:
                    values = getattr(emb, "values", None)
                    if values is None and isinstance(emb, dict):
                        values = emb.get("values")
                    if values is None:
                        raise ValueError("Gemini embedding response missing values.")
                    out.append(list(values))
                return out
            single = getattr(response, "embedding", None)
            if single is not None:
                values = getattr(single, "values", None)
                if values is None and isinstance(single, dict):
                    values = single.get("values")
                if values is None:
                    raise ValueError("Gemini embedding response missing values.")
                return [list(values)]
            raise ValueError("Unexpected embedding response shape from google-genai SDK.")

        model_name = model if model.startswith("models/") else f"models/{model}"
        response = legacy_genai.embed_content(
            model=model_name,
            content=batch,
            task_type=task_type.lower(),
        )
        if hasattr(response, "to_dict"):
            response = response.to_dict()
        embeddings = response.get("embedding")
        if embeddings and isinstance(embeddings[0], (int, float)):
            return [embeddings]
        if embeddings and isinstance(embeddings[0], (list, tuple)):
            return [list(v) for v in embeddings]
        embeddings = response.get("embeddings")
        if embeddings:
            out = []
            for emb in embeddings:
                if isinstance(emb, dict):
                    if "values" in emb:
                        out.append(emb["values"])
                    elif "embedding" in emb:
                        out.append(emb["embedding"])
            if out:
                return out
        raise ValueError("Unexpected embedding response shape from legacy Gemini SDK.")

    def generate_json(self, model: str, system_prompt: str, user_prompt: str) -> str:
        tried_models = [model] + [m for m in GENERATION_MODEL_FALLBACKS if m != model]
        last_error = None
        for candidate_model in tried_models:
            try:
                if self.mode == "google-genai":
                    config = google_genai_types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0,
                        response_mime_type="application/json",
                    )
                    response = self.client.models.generate_content(
                        model=candidate_model,
                        contents=user_prompt,
                        config=config,
                    )
                    text = getattr(response, "text", None)
                    if text:
                        return text
                    candidates = getattr(response, "candidates", None) or []
                    for cand in candidates:
                        content = getattr(cand, "content", None)
                        parts = getattr(content, "parts", None) or []
                        for part in parts:
                            ptext = getattr(part, "text", None)
                            if ptext:
                                return ptext
                    return ""

                generation_config = legacy_genai.GenerationConfig(
                    temperature=0,
                    response_mime_type="application/json",
                )
                model_obj = legacy_genai.GenerativeModel(
                    model_name=candidate_model,
                    system_instruction=system_prompt,
                )
                response = model_obj.generate_content(
                    user_prompt,
                    generation_config=generation_config,
                )
                return getattr(response, "text", "") or ""
            except Exception as exc:
                msg = str(exc).lower()
                is_not_found = "404" in msg or "not_found" in msg or "not found" in msg
                if is_not_found:
                    last_error = exc
                    continue
                raise

        tried = ", ".join(tried_models)
        raise RuntimeError(
            f"No generation model was available. Tried: {tried}. "
            "Pass --model with a generateContent-supported model from ListModels."
        ) from last_error

@dataclass
class Retriever:
    matrix: np.ndarray
    df: pd.DataFrame
    client: GeminiClient
    embedding_model: str

    def query(self, text: str, top_k: int = 8) -> pd.DataFrame:
        q = self.client.embed_texts(
            [normalize_text(text)],
            model=self.embedding_model,
            task_type="RETRIEVAL_QUERY",
        )[0]
        sims = self.matrix @ q
        idx = np.argsort(sims)[::-1][:top_k]
        out = self.df.iloc[idx].copy()
        out["similarity"] = sims[idx]
        return out

def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms

def build_retriever(train_df: pd.DataFrame, client: GeminiClient, embedding_model: str) -> Retriever:
    train_texts = train_df["Core Item"].map(normalize_text).tolist()
    matrix = client.embed_texts(
        train_texts,
        model=embedding_model,
        task_type="RETRIEVAL_DOCUMENT",
    )
    return Retriever(
        matrix=matrix,
        df=train_df.reset_index(drop=True),
        client=client,
        embedding_model=embedding_model,
    )

def build_user_prompt(item_text: str, examples_df: pd.DataFrame) -> str:
    ontology_lines = [f"- {k}: {v}" for k, v in LABEL_DEFINITIONS.items()]
    ex_lines = []
    for _, row in examples_df.iterrows():
        ex_lines.append(
            f'Text: "{normalize_text(row["Core Item"])}"\nLabel: {row["label"]}'
        )
    prompt = f"""
Allowed labels:
{chr(10).join(ontology_lines)}

Nearest labeled examples:
{chr(10).join(ex_lines)}

Item to classify:
"{normalize_text(item_text)}"

Return JSON only.
"""
    return prompt.strip()

def parse_llm_json(raw_text: str) -> List[str]:
    raw_text = raw_text.strip()
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
        if not match:
            return []
        data = json.loads(match.group(0))

    labels = data.get("labels", [])
    if isinstance(labels, str):
        labels = [labels]
    cleaned = []
    for label in labels:
        label = str(label).strip()
        if label in ALLOWED_LABELS and label not in cleaned:
            cleaned.append(label)
    return cleaned

def call_gemini(client: GeminiClient, model: str, item_text: str, examples_df: pd.DataFrame) -> List[str]:
    prompt = build_user_prompt(item_text, examples_df)
    raw = client.generate_json(
        model=model,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=prompt,
    )
    labels = parse_llm_json(raw)
    return labels[:2]

def prepare_train_df(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Core Item"] = df["Core Item"].map(normalize_text)
    df["label_list"] = df["Level 1 Factors"].map(normalize_label_string)
    df["label"] = df["label_list"].map(lambda x: x[0] if x else "")
    df = df[df["label"].isin(ALLOWED_LABELS)].copy()
    return df

def prepare_test_df(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Core Item"] = df["Core Item"].map(normalize_text)
    return df

def run_inference(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model: str,
    embedding_model: str,
    sleep_s: float = 0.25,
) -> pd.DataFrame:
    client = GeminiClient(api_key=get_gemini_api_key())
    retriever = build_retriever(train_df=train_df, client=client, embedding_model=embedding_model)
    preds = []
    for i, text in enumerate(test_df["Core Item"].tolist()):
        examples = retriever.query(text, top_k=8)
        labels = call_gemini(client, model=model, item_text=text, examples_df=examples)
        preds.append(", ".join(labels) if labels else "")
        time.sleep(sleep_s)
        if (i + 1) % 20 == 0:
            print(f"Processed {i+1}/{len(test_df)}")
    out = test_df.copy()
    out["Level 1 Factors"] = preds
    return out

def run_eval(
    train_df: pd.DataFrame,
    model: str,
    embedding_model: str,
    sample: Optional[int] = None,
) -> Dict[str, float]:
    tr, va = train_test_split(
        train_df,
        test_size=0.2,
        random_state=42,
        stratify=train_df["label"],
    )
    if sample is not None:
        va = va.sample(min(sample, len(va)), random_state=42)

    client = GeminiClient(api_key=get_gemini_api_key())
    retriever = build_retriever(train_df=tr, client=client, embedding_model=embedding_model)

    y_true = []
    y_pred = []

    for i, row in enumerate(va.itertuples(index=False), start=1):
        examples = retriever.query(row._0 if False else row[0], top_k=8)  # keep mypy calm
        labels = call_gemini(client, model=model, item_text=row[0], examples_df=examples)
        pred = labels[0] if labels else ""
        y_true.append(row.label)
        y_pred.append(pred)
        time.sleep(0.25)
        if i % 20 == 0:
            print(f"Eval processed {i}/{len(va)}")

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
    }
    return metrics

def load_env_file(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if (value.startswith('"') and value.endswith('"')) or (
                value.startswith("'") and value.endswith("'")
            ):
                value = value[1:-1]
            os.environ.setdefault(key, value)

def get_gemini_api_key() -> str:
    for key_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMENI_API_KEY"):
        value = os.environ.get(key_name)
        if value:
            return value
    raise EnvironmentError(
        "Set GEMINI_API_KEY (or GOOGLE_API_KEY) in .env before running this script."
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, help="Path to training CSV")
    parser.add_argument("--test", help="Path to test CSV")
    parser.add_argument("--output", default="bodywash_test_predictions_from_gemini.csv")
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--embedding-model", default="gemini-embedding-001")
    parser.add_argument("--eval", action="store_true", help="Run validation split evaluation")
    parser.add_argument("--sample", type=int, default=None, help="Optional sample size for faster validation")
    args = parser.parse_args()

    load_env_file()
    _ = get_gemini_api_key()

    train_df = prepare_train_df(args.train)

    if args.eval:
        metrics = run_eval(
            train_df=train_df,
            model=args.model,
            embedding_model=args.embedding_model,
            sample=args.sample,
        )
        print(json.dumps(metrics, indent=2))
        return

    if not args.test:
        raise ValueError("--test is required when not using --eval")

    test_df = prepare_test_df(args.test)
    out_df = run_inference(
        train_df=train_df,
        test_df=test_df,
        model=args.model,
        embedding_model=args.embedding_model,
    )
    out_df.to_csv(args.output, index=False)
    print(f"Saved predictions to: {args.output}")

if __name__ == "__main__":
    main()
