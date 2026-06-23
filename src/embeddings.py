from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime, timezone
from hashlib import sha1
from pathlib import Path
from typing import Any

from .models import BranchObservation


DEFAULT_JINA_MODEL = "jina-embeddings-v3"
DEFAULT_GEMINI_MODEL = "gemini-embedding-2"
DEFAULT_HUGGINGFACE_MODEL = "ibm-granite/granite-embedding-97m-multilingual-r2"
DEFAULT_COHERE_MODEL = "embed-multilingual-light-v3.0"
DEFAULT_SENTENCE_TRANSFORMERS_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class EmbeddingProviderError(RuntimeError):
    pass


class MissingAPIKeyError(EmbeddingProviderError):
    pass


class EmbeddingProvider:
    name: str
    model: str

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def short_text(text: str, limit: int = 240) -> str:
    one_line = re.sub(r"\s+", " ", text or "").strip()
    if len(one_line) <= limit:
        return one_line
    return one_line[: limit - 1].rstrip() + "…"


def text_hash(text: str) -> str:
    return sha1(text.encode("utf-8", errors="ignore")).hexdigest()


def cache_key(provider_name: str, model_name: str, text: str) -> str:
    return sha1(f"{provider_name}\u241f{model_name}\u241f{text_hash(text)}".encode("utf-8")).hexdigest()


def normalize_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [float(value) / norm for value in vector]


def parse_vector(value: Any) -> list[float]:
    if isinstance(value, dict):
        for key in ("embedding", "values", "vector"):
            if key in value:
                return parse_vector(value[key])
    if isinstance(value, list):
        if not value:
            return []
        if all(isinstance(item, (int, float)) for item in value):
            return [float(item) for item in value]
        if len(value) == 1:
            return parse_vector(value[0])
        if all(isinstance(item, list) for item in value):
            # Some feature extraction APIs return token vectors. Mean-pool them.
            vectors = [parse_vector(item) for item in value if parse_vector(item)]
            if not vectors:
                return []
            width = min(len(vector) for vector in vectors)
            return [sum(vector[idx] for vector in vectors) / len(vectors) for idx in range(width)]
    return []


def parse_embedding_response(payload: Any, expected_count: int | None = None) -> list[list[float]]:
    vectors: list[list[float]] = []
    if isinstance(payload, dict):
        if isinstance(payload.get("data"), list):
            vectors.extend(parse_vector(item) for item in payload["data"])
        elif isinstance(payload.get("embeddings"), list):
            vectors.extend(parse_vector(item) for item in payload["embeddings"])
        elif isinstance(payload.get("embedding"), dict | list):  # type: ignore[arg-type]
            vectors.append(parse_vector(payload["embedding"]))
        elif isinstance(payload.get("values"), list):
            vectors.append(parse_vector(payload["values"]))
    elif isinstance(payload, list):
        if expected_count == 1:
            vectors.append(parse_vector(payload))
        else:
            vectors.extend(parse_vector(item) for item in payload)
    return [normalize_vector(vector) for vector in vectors if vector]


def observation_to_embedding_text(obs: BranchObservation, max_chars: int = 1200) -> str:
    parts = [
        f"entity: {obs.entity}",
        f"aspect: {obs.aspect}",
        f"action: {obs.action}",
        f"verb: {obs.verb}",
        f"stance: {obs.stance}",
        f"emotion: {', '.join(obs.emotion)}",
        f"mode: {obs.mode}",
        f"evidence: {short_text(obs.evidence_text, 520)}",
        f"context: {short_text(obs.context, 360)}",
    ]
    return short_text("\n".join(part for part in parts if part.split(": ", 1)[-1]), max_chars)


class EmbeddingCache:
    def __init__(self, path: str | Path, store_text: bool = False) -> None:
        self.path = Path(path)
        self.store_text = store_text
        self.records: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = str(record.get("cache_key") or "")
                vector = record.get("vector")
                if key and isinstance(vector, list):
                    self.records[key] = record

    def get(self, provider_name: str, model_name: str, text: str) -> list[float] | None:
        key = cache_key(provider_name, model_name, text)
        record = self.records.get(key)
        if not record:
            self.misses += 1
            return None
        vector = parse_vector(record.get("vector"))
        if not vector:
            self.misses += 1
            return None
        self.hits += 1
        return normalize_vector(vector)

    def set(self, provider_name: str, model_name: str, text: str, vector: list[float]) -> None:
        key = cache_key(provider_name, model_name, text)
        record: dict[str, Any] = {
            "cache_key": key,
            "provider": provider_name,
            "model": model_name,
            "text_hash": text_hash(text),
            "vector": normalize_vector(vector),
            "created_at": utc_now(),
        }
        if self.store_text:
            record["text"] = text
        self.records[key] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


class CachedEmbeddingProvider(EmbeddingProvider):
    def __init__(self, provider: EmbeddingProvider, cache: EmbeddingCache) -> None:
        self.provider = provider
        self.cache = cache
        self.name = provider.name
        self.model = provider.model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float] | None] = []
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        for idx, text in enumerate(texts):
            vector = self.cache.get(self.name, self.model, text)
            vectors.append(vector)
            if vector is None:
                missing_indices.append(idx)
                missing_texts.append(text)

        if missing_texts:
            embedded = self.provider.embed_texts(missing_texts)
            if len(embedded) != len(missing_texts):
                raise EmbeddingProviderError(f"{self.name} returned {len(embedded)} vectors for {len(missing_texts)} texts")
            for idx, text, vector in zip(missing_indices, missing_texts, embedded, strict=True):
                normalized = normalize_vector(vector)
                self.cache.set(self.name, self.model, text, normalized)
                vectors[idx] = normalized

        return [vector for vector in vectors if vector is not None]


class DummyEmbeddingProvider(EmbeddingProvider):
    name = "dummy"

    def __init__(self, model: str | None = None, dimensions: int = 96) -> None:
        self.model = model or "deterministic-hash-v1"
        self.dimensions = dimensions

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        lower = text.lower()
        tokens = re.findall(r"[A-Za-z][A-Za-z0-9_+#.-]{1,}|[\u3040-\u30ff\u3400-\u9fff]{2,}", lower)
        for token in tokens:
            digest = sha1(token.encode("utf-8")).digest()
            vector[digest[0] % self.dimensions] += 1.0 + digest[1] / 255.0
        if not any(vector):
            vector[0] = 1.0
        return normalize_vector(vector)


class JinaEmbeddingProvider(EmbeddingProvider):
    name = "jina"

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: int = 60, batch_size: int = 64) -> None:
        self.model = model or os.environ.get("JINA_EMBEDDING_MODEL") or DEFAULT_JINA_MODEL
        self.api_key = api_key or os.environ.get("JINA_API_KEY")
        self.timeout = timeout
        self.batch_size = batch_size
        if not self.api_key:
            raise MissingAPIKeyError("JINA_API_KEY is not set")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._embed_batch(batch, include_task=True))
        return vectors

    def _embed_batch(self, texts: list[str], include_task: bool) -> list[list[float]]:
        import requests

        payload: dict[str, Any] = {"model": self.model, "input": texts}
        if include_task:
            payload["task"] = "separation"
        response = requests.post(
            "https://api.jina.ai/v1/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=self.timeout,
        )
        if response.status_code >= 400 and include_task:
            return self._embed_batch(texts, include_task=False)
        if response.status_code >= 400:
            raise EmbeddingProviderError(f"Jina API error {response.status_code}: {response.text[:300]}")
        vectors = parse_embedding_response(response.json(), expected_count=len(texts))
        if len(vectors) != len(texts):
            raise EmbeddingProviderError(f"Jina API returned {len(vectors)} vectors for {len(texts)} texts")
        return vectors


class GeminiEmbeddingProvider(EmbeddingProvider):
    name = "gemini"

    def __init__(self, model: str | None = None, api_key: str | None = None, output_dimensionality: int = 768, timeout: int = 60) -> None:
        self.model = model or os.environ.get("GEMINI_EMBEDDING_MODEL") or DEFAULT_GEMINI_MODEL
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.output_dimensionality = output_dimensionality
        self.timeout = timeout
        if not self.api_key:
            raise MissingAPIKeyError("GEMINI_API_KEY is not set")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        import requests

        model_path = self.model if self.model.startswith("models/") else f"models/{self.model}"
        model_name = model_path.split("/", 1)[1]
        payload = {
            "model": model_path,
            "content": {"parts": [{"text": text}]},
            "output_dimensionality": self.output_dimensionality,
            "embedContentConfig": {"outputDimensionality": self.output_dimensionality},
        }
        response = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:embedContent",
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
            json=payload,
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            raise EmbeddingProviderError(f"Gemini API error {response.status_code}: {response.text[:300]}")
        vectors = parse_embedding_response(response.json(), expected_count=1)
        if not vectors:
            raise EmbeddingProviderError("Gemini API returned no embedding")
        return vectors[0]


class HuggingFaceEmbeddingProvider(EmbeddingProvider):
    name = "huggingface"

    def __init__(self, model: str | None = None, token: str | None = None, provider: str = "hf-inference") -> None:
        self.model = model or os.environ.get("HF_EMBEDDING_MODEL") or DEFAULT_HUGGINGFACE_MODEL
        self.token = token or os.environ.get("HF_TOKEN")
        self.provider = provider
        if not self.token:
            raise MissingAPIKeyError("HF_TOKEN is not set")
        try:
            from huggingface_hub import InferenceClient
        except Exception as exc:
            raise EmbeddingProviderError("huggingface_hub is not installed") from exc
        try:
            self.client = InferenceClient(model=self.model, token=self.token, provider=self.provider)
        except TypeError:
            self.client = InferenceClient(model=self.model, token=self.token)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            result = self.client.feature_extraction(text)
            vector = parse_vector(result.tolist() if hasattr(result, "tolist") else result)
            if not vector:
                raise EmbeddingProviderError("Hugging Face returned no embedding")
            vectors.append(normalize_vector(vector))
        return vectors


class CohereEmbeddingProvider(EmbeddingProvider):
    name = "cohere"

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: int = 60, batch_size: int = 96) -> None:
        self.model = model or os.environ.get("COHERE_EMBEDDING_MODEL") or DEFAULT_COHERE_MODEL
        self.api_key = api_key or os.environ.get("COHERE_API_KEY")
        self.timeout = timeout
        self.batch_size = batch_size
        if not self.api_key:
            raise MissingAPIKeyError("COHERE_API_KEY is not set")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self.batch_size]))
        return vectors

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        import requests

        response = requests.post(
            "https://api.cohere.com/v2/embed",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={"model": self.model, "texts": texts, "input_type": "clustering", "embedding_types": ["float"]},
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            raise EmbeddingProviderError(f"Cohere API error {response.status_code}: {response.text[:300]}")
        payload = response.json()
        embeddings = payload.get("embeddings") if isinstance(payload, dict) else None
        if isinstance(embeddings, dict):
            vectors = [normalize_vector(parse_vector(vector)) for vector in embeddings.get("float", [])]
        else:
            vectors = parse_embedding_response(payload, expected_count=len(texts))
        if len(vectors) != len(texts):
            raise EmbeddingProviderError(f"Cohere API returned {len(vectors)} vectors for {len(texts)} texts")
        return vectors


class SentenceTransformersEmbeddingProvider(EmbeddingProvider):
    name = "sentence-transformers"

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.environ.get("SENTENCE_TRANSFORMERS_MODEL") or DEFAULT_SENTENCE_TRANSFORMERS_MODEL
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise EmbeddingProviderError("sentence-transformers is not installed") from exc
        self.encoder = SentenceTransformer(self.model)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors = self.encoder.encode(texts, normalize_embeddings=True)
        return [parse_vector(vector.tolist() if hasattr(vector, "tolist") else vector) for vector in vectors]


def create_embedding_provider(provider_name: str, model: str | None = None) -> EmbeddingProvider:
    provider = (provider_name or "dummy").lower()
    if provider == "dummy":
        return DummyEmbeddingProvider(model)
    if provider == "jina":
        return JinaEmbeddingProvider(model)
    if provider == "gemini":
        return GeminiEmbeddingProvider(model)
    if provider in {"huggingface", "hf", "hf-inference"}:
        return HuggingFaceEmbeddingProvider(model)
    if provider == "cohere":
        return CohereEmbeddingProvider(model)
    if provider in {"sentence-transformers", "sentence_transformers"}:
        return SentenceTransformersEmbeddingProvider(model)
    if provider == "tfidf":
        raise EmbeddingProviderError("tfidf is a clustering fallback, not an EmbeddingProvider")
    raise EmbeddingProviderError(f"Unknown embedding provider: {provider_name}")
