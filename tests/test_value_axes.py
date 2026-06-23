from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from src.llm import MockLLMProvider
from src.main import (
    build_dag,
    build_parser,
    export_outputs,
    generate_insights_and_policy,
    generate_value_axis_candidates_with_stats,
    read_json,
    run_pipeline,
    write_jsonl,
)
from src.models import BranchObservation, ObservationCluster


def obs(observation_id: str, evidence: str, aspect: str = "関係の負担") -> BranchObservation:
    return BranchObservation(
        observation_id=observation_id,
        chunk_id=f"chunk_{observation_id}",
        source_type="notion",
        entity="生活設計",
        aspect=aspect,
        action="observe_or_reflect",
        verb="観察する / 振り返る",
        stance="mixed",
        emotion=["need_for_integrity"],
        intensity=0.78,
        context=evidence,
        evidence_text=evidence,
        confidence=0.84,
        recency="recent",
        mode="philosophical",
        speaker="user",
        evidence_quality_score=0.86,
        self_authored_score=1.0,
        reflective_depth_score=0.7,
        project_relevance_score=0.5,
        philosophical_depth_score=0.65,
        noise_score=0.0,
    )


def cluster(cluster_id: str, observation_ids: list[str]) -> ObservationCluster:
    return ObservationCluster(
        cluster_id=cluster_id,
        label="生活設計 / 関係の負担",
        summary="家族や相手に負担を押しつけないことへの関心がまとまっている。",
        observation_ids=observation_ids,
        dominant_entities=["生活設計"],
        dominant_aspects=["関係の負担"],
        dominant_actions=["observe_or_reflect"],
        dominant_stances=["mixed"],
        dominant_emotions=["need_for_integrity"],
        confidence=0.82,
        cluster_claim="生活設計 / 関係の負担 に対して observe_or_reflect が繰り返し現れている",
        common_problem="関係の負担 に関する問題意識",
        common_desire="関係の負担 を改善・理解したい欲求",
        possible_value="",
        possible_value_source="",
        evidence_quality_score=0.86,
    )


class ValueAxisExtractionTest(unittest.TestCase):
    def test_rule_based_family_burden_generates_data_derived_axis(self) -> None:
        observations = [
            obs("obs_family", "家族に迷惑をかけたくない"),
            obs("obs_partner", "相手に負担を押しつけたくない"),
        ]
        clusters = [cluster("cluster_family", [item.observation_id for item in observations])]

        candidates, stats = generate_value_axis_candidates_with_stats(clusters, observations)
        derived = [candidate for candidate in candidates if candidate.source == "derived_rule"]

        self.assertTrue(any(candidate.label == "他者への配慮" for candidate in derived))
        axis = next(candidate for candidate in derived if candidate.label == "他者への配慮")
        self.assertEqual(axis.status, "accepted")
        self.assertTrue(axis.supporting_cluster_ids)
        self.assertEqual(len(axis.supporting_observation_ids), 2)
        self.assertGreater(axis.evidence_quality_score, 0.7)
        self.assertEqual(stats["derived_rule_value_axis_count"], 1)

    def test_seed_and_data_derived_axes_are_distinct_sources(self) -> None:
        observations = [obs("obs_choice", "自分で納得して選びたい", aspect="意思決定")]
        clusters = [cluster("cluster_choice", ["obs_choice"])]

        candidates, _ = generate_value_axis_candidates_with_stats(clusters, observations)
        sources = {candidate.source for candidate in candidates}

        self.assertIn("seed", sources)
        self.assertIn("derived_rule", sources)
        self.assertTrue(any(candidate.source == "seed" and candidate.status == "seed" for candidate in candidates))

    def test_llm_mock_provider_generates_value_axis_candidate(self) -> None:
        evidence = "根拠がないまま断定したくない"
        observations = [obs("obs_reason", evidence, aspect="根拠")]
        clusters = [cluster("cluster_reason", ["obs_reason"])]
        provider = MockLLMProvider(
            payload={
                "label": "根拠への誠実さ",
                "description": "根拠がないまま断定しない価値軸。",
                "supporting_evidence_texts": [evidence],
                "confidence": 0.76,
            }
        )

        candidates, stats = generate_value_axis_candidates_with_stats(
            clusters,
            observations,
            value_axis_provider_name="mock",
            llm_provider=provider,
        )
        derived_llm = [candidate for candidate in candidates if candidate.source == "derived_llm"]

        self.assertEqual(stats["value_axis_provider_used"], "mock")
        self.assertEqual(stats["derived_llm_value_axis_count"], 1)
        self.assertEqual(derived_llm[0].label, "根拠への誠実さ")
        self.assertEqual(derived_llm[0].status, "accepted")

    def test_llm_supporting_evidence_not_in_members_is_rejected(self) -> None:
        observations = [obs("obs_practice", "作ることで理解したい", aspect="実践")]
        clusters = [cluster("cluster_practice", ["obs_practice"])]
        provider = MockLLMProvider(
            payload={
                "label": "実践を通じた理解",
                "description": "作ることで理解する価値軸。",
                "supporting_evidence_texts": ["元evidenceにはない文"],
                "confidence": 0.81,
            }
        )

        candidates, stats = generate_value_axis_candidates_with_stats(
            clusters,
            observations,
            value_axis_provider_name="mock",
            llm_provider=provider,
        )
        rejected = [candidate for candidate in candidates if candidate.source == "derived_llm" and candidate.status == "rejected"]

        self.assertTrue(rejected)
        self.assertIn("supporting_evidence_not_found", rejected[0].rejection_reason)
        self.assertGreaterEqual(stats["value_axis_evidence_validation_fail_count"], 1)

    def test_graph_metadata_records_value_axis_stats(self) -> None:
        observations = [obs("obs_family", "家族に迷惑をかけたくない")]
        clusters = [cluster("cluster_family", ["obs_family"])]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_jsonl(out / "branch_observations.jsonl", observations)
            write_jsonl(out / "argument_units.jsonl", [])
            write_jsonl(out / "observation_clusters.jsonl", clusters)

            build_dag(out, out)
            metadata = read_json(out / "graph_metadata.json")

            self.assertEqual(metadata["value_axis_provider_requested"], "rule")
            self.assertEqual(metadata["value_axis_provider_used"], "rule")
            self.assertGreaterEqual(metadata["seed_value_axis_count"], 1)
            self.assertGreaterEqual(metadata["derived_rule_value_axis_count"], 1)
            self.assertIn("value_axis_evidence_validation_fail_count", metadata)

    def test_human_report_shows_value_axis_source_status_confidence(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        fixture = repo / "tests" / "fixtures" / "raw"
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            out = Path(tmp) / "out"
            shutil.copytree(fixture, raw)
            run_pipeline(raw, out)

            report = (out / "human_readable_report.md").read_text(encoding="utf-8")
            self.assertIn("## ValueAxisCandidate", report)
            self.assertIn("source=", report)
            self.assertIn("status=", report)
            self.assertIn("confidence=", report)
            self.assertIn("supporting_cluster_count=", report)
            self.assertIn("supporting_observation_count=", report)

    def test_parser_accepts_value_axis_provider(self) -> None:
        args = build_parser().parse_args(
            ["build-graph", "--input", "in", "--output", "out", "--value-axis-provider", "mock"]
        )
        self.assertEqual(args.value_axis_provider, "mock")


if __name__ == "__main__":
    unittest.main()
