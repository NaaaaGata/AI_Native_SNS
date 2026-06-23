from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.main import cluster_observations, read_json, read_jsonl, run_pipeline, write_jsonl
from src.models import BranchObservation, ObservationCluster


def obs(observation_id: str, entity: str, aspect: str, evidence: str) -> BranchObservation:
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
        context=f"{entity} / {aspect}",
        evidence_text=evidence,
        confidence=0.84,
        recency="recent",
        mode="learning",
        speaker="user",
        evidence_quality_score=0.82,
        self_authored_score=1.0,
        reflective_depth_score=0.6,
        project_relevance_score=0.5,
        philosophical_depth_score=0.5,
        noise_score=0.0,
    )


class EmbeddingClusteringTest(unittest.TestCase):
    class MockDomainEmbeddingProvider:
        name = "jina-mock"
        model = "mock-domain-vectors"

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            vectors = []
            for text in texts:
                if any(word in text for word in ["育児", "子育て", "保育", "子ども"]):
                    vectors.append([1.0, 0.0])
                elif any(word in text for word in ["投資", "金融", "株", "資産"]):
                    vectors.append([0.0, 1.0])
                else:
                    vectors.append([0.5, 0.5])
            return vectors

    def test_dummy_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_jsonl(out / "branch_observations.jsonl", [obs("obs_a", "育児", "子育て", "育児では子どもの睡眠と食事を整えたい。")])
            cluster_observations(out, out, embedding_provider_name="jina")
            stats = read_json(out / "embedding_stats.json")
            self.assertEqual(stats["embedding_provider_used"], "dummy")
            self.assertTrue((out / "embedding_cache.jsonl").exists())

    def test_embedding_cluster_different_domains(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            observations = [
                obs("child_1", "育児", "子育て", "育児では子どもの睡眠と生活リズムを整えたい。"),
                obs("child_2", "子育て", "保育", "子どもの発達を見ながら保育と教育を考える。"),
                obs("invest_1", "投資", "資産形成", "投資ではNISAと株式市場のリスクを考える。"),
                obs("invest_2", "金融", "市場分析", "株価と利回りを見て資産配分を調整する。"),
            ]
            write_jsonl(out / "branch_observations.jsonl", observations)
            with mock.patch("src.main.create_embedding_provider", return_value=self.MockDomainEmbeddingProvider()):
                clusters = cluster_observations(out, out, threshold=0.95, embedding_provider_name="jina")
            cluster_sets = [set(cluster.observation_ids) for cluster in clusters]
            self.assertTrue(any({"child_1", "child_2"} <= cluster_set for cluster_set in cluster_sets))
            self.assertTrue(any({"invest_1", "invest_2"} <= cluster_set for cluster_set in cluster_sets))
            self.assertFalse(any({"child_1", "invest_1"} <= cluster_set for cluster_set in cluster_sets))

    def test_cluster_metadata_embedding_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_jsonl(
                out / "branch_observations.jsonl",
                [
                    obs("obs_a", "育児", "子育て", "育児では生活リズムを整えたい。"),
                    obs("obs_b", "育児", "保育", "子どもの発達を見たい。"),
                ],
            )
            cluster_observations(out, out, threshold=0.45, embedding_provider_name="dummy")
            clusters = [ObservationCluster(**row) for row in read_jsonl(out / "observation_clusters.jsonl")]
            self.assertTrue(clusters)
            for cluster in clusters:
                self.assertEqual(cluster.embedding_provider, "dummy")
                self.assertEqual(cluster.clustering_method, "embedding_cosine")
                self.assertGreater(cluster.similarity_threshold, 0)
                self.assertTrue(cluster.centroid_vector_hash)

    def test_technical_report_embedding_stats(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        fixture = repo / "tests" / "fixtures" / "raw"
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            out = Path(tmp) / "out"
            shutil.copytree(fixture, raw)
            run_pipeline(raw, out, embedding_provider_name="dummy")
            report = (out / "technical_report.md").read_text(encoding="utf-8")
            self.assertIn("embedding_provider_requested", report)
            self.assertIn("embedding_cache_hits", report)
            self.assertIn("external_embedding_api_used: false", report)
            self.assertIn("fixed_vocabulary_dependency_report", report)
            self.assertIn("rule_based_extractor_marked_as_fallback: true", report)

    def test_fixed_vocabulary_dependency_report_exists(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        fixture = repo / "tests" / "fixtures" / "raw"
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            out = Path(tmp) / "out"
            shutil.copytree(fixture, raw)
            run_pipeline(raw, out)
            report = (out / "technical_report.md").read_text(encoding="utf-8")
            self.assertIn("fixed_vocabulary_dependency_report", report)
            self.assertIn("fixed_entity_pattern_count", report)
            self.assertIn("fixed_aspect_pattern_count", report)
            self.assertIn("fixed_value_axis_seed_count", report)
            self.assertIn("fixed_scoring_word_count", report)
            self.assertIn("embedding_cluster_used", report)

    def test_rule_based_extractor_marked_as_fallback(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        fixture = repo / "tests" / "fixtures" / "raw"
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            out = Path(tmp) / "out"
            shutil.copytree(fixture, raw)
            run_pipeline(raw, out, extractor_name="rule")
            stats = read_json(out / "extraction_stats.json")
            self.assertTrue(stats["rule_based_extractor_used"])
            self.assertTrue(stats["rule_based_extractor_marked_as_fallback"])
            self.assertEqual(stats["extractor_role"], "fallback_local_only_debug")

    def test_default_provider_is_not_domain_specific_dummy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_jsonl(out / "branch_observations.jsonl", [obs("obs_a", "育児", "子育て", "育児では生活リズムを整えたい。")])
            cluster_observations(out, out)
            stats = read_json(out / "embedding_stats.json")
            self.assertEqual(stats["embedding_provider_requested"], "tfidf")
            self.assertEqual(stats["embedding_provider_used"], "tfidf")

    def test_cluster_metadata_records_seed_vs_data_derived_value_axis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_jsonl(
                out / "branch_observations.jsonl",
                [
                    obs("obs_a", "設計", "説明", "透明性を守りたい。判断の基準として透明性が重要だと思う。"),
                    obs("obs_b", "設計", "説明", "透明性を保ちながら説明責任を重視したい。"),
                ],
            )
            cluster_observations(out, out)
            clusters = [ObservationCluster(**row) for row in read_jsonl(out / "observation_clusters.jsonl")]
            self.assertTrue(clusters)
            self.assertTrue(any(cluster.possible_value_source in {"data_derived", "seed"} for cluster in clusters))
            self.assertTrue(any(cluster.data_derived_value_axis for cluster in clusters))


if __name__ == "__main__":
    unittest.main()
