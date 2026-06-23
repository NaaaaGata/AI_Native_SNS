from __future__ import annotations

import os
import inspect
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.embeddings import (
    CachedEmbeddingProvider,
    DummyEmbeddingProvider,
    EmbeddingCache,
    JinaEmbeddingProvider,
    MissingAPIKeyError,
    observation_to_embedding_text,
)
from src.main import cluster_observations, read_json, write_jsonl
from src.models import BranchObservation


def sample_observation(observation_id: str, entity: str, aspect: str, evidence: str) -> BranchObservation:
    return BranchObservation(
        observation_id=observation_id,
        chunk_id=f"chunk_{observation_id}",
        source_type="notion",
        entity=entity,
        aspect=aspect,
        action="observe_or_reflect",
        verb="観察する / 振り返る",
        stance="mixed",
        emotion=["reflective_interest"],
        intensity=0.7,
        context=f"{entity}についての短い文脈",
        evidence_text=evidence,
        confidence=0.82,
        recency="recent",
        mode="philosophical",
        speaker="user",
        evidence_quality_score=0.82,
        self_authored_score=1.0,
        reflective_depth_score=0.6,
        project_relevance_score=0.5,
        philosophical_depth_score=0.5,
        noise_score=0.0,
    )


class EmbeddingProviderTest(unittest.TestCase):
    def test_dummy_embedding_has_no_domain_semantic_groups(self) -> None:
        source = inspect.getsource(DummyEmbeddingProvider)
        self.assertNotIn("semantic_groups", source)
        for term in ["育児", "投資", "SNS", "自己理解", "創作"]:
            self.assertNotIn(term, source)
        provider = DummyEmbeddingProvider()
        self.assertEqual(provider.model, "deterministic-hash-v1")

    def test_jina_provider_requires_key_or_fallback(self) -> None:
        with mock.patch.dict(os.environ, {"JINA_API_KEY": ""}, clear=False):
            os.environ.pop("JINA_API_KEY", None)
            with self.assertRaises(MissingAPIKeyError):
                JinaEmbeddingProvider()

            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                write_jsonl(
                    out / "branch_observations.jsonl",
                    [sample_observation("obs_child", "育児", "子育て", "子どもの生活リズムを整える話。")],
                )
                clusters = cluster_observations(out, out, embedding_provider_name="jina")
                stats = read_json(out / "embedding_stats.json")
                self.assertTrue(clusters)
                self.assertEqual(stats["embedding_provider_requested"], "jina")
                self.assertEqual(stats["embedding_provider_used"], "dummy")
                self.assertIn("JINA_API_KEY", stats["embedding_fallback_reason"])

    def test_embedding_cache_hit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = EmbeddingCache(Path(tmp) / "embedding_cache.jsonl")
            provider = CachedEmbeddingProvider(DummyEmbeddingProvider(), cache)
            provider.embed_texts(["同じテキスト"])
            self.assertEqual(cache.misses, 1)
            provider.embed_texts(["同じテキスト"])
            self.assertEqual(cache.hits, 1)

    def test_observation_to_embedding_text_does_not_include_raw_chunk(self) -> None:
        obs = sample_observation("obs", "SNS", "情報環境", "短い根拠文。")
        raw_document_body = "RAW_DOCUMENT_SHOULD_NOT_APPEAR" * 200
        text = observation_to_embedding_text(obs)
        self.assertLessEqual(len(text), 1200)
        self.assertIn("entity: SNS", text)
        self.assertNotIn(raw_document_body, text)


if __name__ == "__main__":
    unittest.main()
