from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from src.llm import MockLLMProvider
from src.main import build_dag, export_outputs, generate_insights_and_policy, read_json, read_jsonl, run_pipeline, write_jsonl
from src.models import BranchObservation, ObservationCluster, PsychologicalConstructMapping
from src.theory import generate_theory_grounded_inference


def obs(observation_id: str, evidence: str, aspect: str = "判断", action: str = "aspire_or_request") -> BranchObservation:
    return BranchObservation(
        observation_id=observation_id,
        chunk_id=f"chunk_{observation_id}",
        source_type="notion",
        entity="生活設計",
        aspect=aspect,
        action=action,
        verb="選ぶ / 実践する",
        stance="mixed",
        emotion=["need_for_integrity"],
        intensity=0.76,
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


def cluster(cluster_id: str, observation_ids: list[str], label: str = "判断 / 根拠") -> ObservationCluster:
    return ObservationCluster(
        cluster_id=cluster_id,
        label=label,
        summary="根拠や納得に関する発言がまとまっている。",
        observation_ids=observation_ids,
        dominant_entities=["生活設計"],
        dominant_aspects=["判断"],
        dominant_actions=["aspire_or_request"],
        dominant_stances=["mixed"],
        dominant_emotions=["need_for_integrity"],
        confidence=0.82,
        cluster_claim=f"{label} に対して aspire_or_request が繰り返し現れている",
        common_problem="判断 に関する問題意識",
        common_desire="判断 を改善・理解したい欲求",
        evidence_quality_score=0.86,
    )


class TheoryInferenceTest(unittest.TestCase):
    def test_rule_provider_generates_qualitative_code_from_evidence(self) -> None:
        observations = [obs("obs_reason", "根拠がないまま断定したくない")]
        clusters = [cluster("cluster_reason", ["obs_reason"])]

        result = generate_theory_grounded_inference(clusters, observations)

        self.assertTrue(any(code.label == "根拠を確認したい" for code in result.codes))
        self.assertTrue(any(theme.label == "納得して判断したい" for theme in result.themes))
        self.assertTrue(any(mapping.construct == "autonomy" for mapping in result.mappings))

    def test_mock_llm_provider_generates_theory_records(self) -> None:
        evidence = "自分で納得して選びたい"
        observations = [obs("obs_choice", evidence)]
        clusters = [cluster("cluster_choice", ["obs_choice"])]
        provider = MockLLMProvider(
            payload={
                "codes": [{"label": "納得して選びたい", "supporting_evidence_texts": [evidence], "confidence": 0.78}],
                "themes": [
                    {
                        "label": "納得して判断したい",
                        "supporting_code_labels": ["納得して選びたい"],
                        "supporting_evidence_texts": [evidence],
                        "confidence": 0.76,
                    }
                ],
                "construct_mappings": [
                    {
                        "theme_label": "納得して判断したい",
                        "framework": "self_determination_theory",
                        "construct": "autonomy",
                        "supporting_evidence_texts": [evidence],
                        "confidence": 0.72,
                    }
                ],
                "hypotheses": [],
            }
        )

        result = generate_theory_grounded_inference(clusters, observations, provider_name="mock", llm_provider=provider)

        self.assertEqual(result.stats["theory_provider_used"], "mock")
        self.assertEqual(len(result.codes), 1)
        self.assertEqual(len(result.themes), 1)
        self.assertEqual(result.mappings[0].construct, "autonomy")
        self.assertTrue(result.hypotheses)

    def test_unmatched_supporting_evidence_rejects_records_and_counts_validation_fail(self) -> None:
        observations = [obs("obs_reason", "根拠がないまま断定したくない")]
        clusters = [cluster("cluster_reason", ["obs_reason"])]
        provider = MockLLMProvider(
            payload={
                "codes": [{"label": "根拠を確認したい", "supporting_evidence_texts": ["存在しない根拠"], "confidence": 0.9}],
                "themes": [{"label": "納得して判断したい", "supporting_evidence_texts": ["存在しない根拠"], "confidence": 0.9}],
                "construct_mappings": [],
                "hypotheses": [],
            }
        )

        result = generate_theory_grounded_inference(clusters, observations, provider_name="mock", llm_provider=provider)

        self.assertGreater(result.stats["evidence_validation_fail_count"], 0)
        self.assertTrue(any(code.status == "rejected" for code in result.codes))
        self.assertTrue(any(hypothesis.status == "insufficient_evidence" for hypothesis in result.hypotheses))

    def test_construct_allowlist_maps_unknown_construct(self) -> None:
        evidence = "自分で納得して選びたい"
        observations = [obs("obs_choice", evidence)]
        clusters = [cluster("cluster_choice", ["obs_choice"])]
        provider = MockLLMProvider(
            payload={
                "codes": [{"label": "納得して選びたい", "supporting_evidence_texts": [evidence], "confidence": 0.8}],
                "themes": [{"label": "納得して判断したい", "supporting_evidence_texts": [evidence], "confidence": 0.8}],
                "construct_mappings": [
                    {
                        "theme_label": "納得して判断したい",
                        "framework": "self_determination_theory",
                        "construct": "invented_construct",
                        "supporting_evidence_texts": [evidence],
                        "confidence": 0.8,
                    }
                ],
                "hypotheses": [],
            }
        )

        result = generate_theory_grounded_inference(clusters, observations, provider_name="mock", llm_provider=provider)

        self.assertEqual(result.mappings[0].construct, "unknown")
        self.assertGreaterEqual(result.stats["construct_validation_fail_count"], 1)

    def test_one_evidence_hypothesis_is_weak(self) -> None:
        observations = [obs("obs_one", "作ることで理解したい", aspect="実践", action="build_or_design")]
        clusters = [cluster("cluster_one", ["obs_one"], label="実践 / 理解")]

        result = generate_theory_grounded_inference(clusters, observations)

        theory_hypotheses = [item for item in result.hypotheses if item.claim != "insufficient_evidence"]
        self.assertTrue(theory_hypotheses)
        self.assertEqual(theory_hypotheses[0].status, "weak")

    def test_three_evidence_with_construct_mapping_is_accepted(self) -> None:
        observations = [
            obs("obs_a", "根拠がないまま断定したくない", aspect="根拠"),
            obs("obs_b", "自分で納得して選びたい", aspect="選択"),
            obs("obs_c", "短期的な数字に振り回されたくない", aspect="評価"),
        ]
        clusters = [
            cluster("cluster_a", ["obs_a", "obs_b"], label="判断 / 根拠"),
            cluster("cluster_b", ["obs_c"], label="評価 / 自律"),
        ]

        result = generate_theory_grounded_inference(clusters, observations)

        self.assertTrue(any(hypothesis.status == "accepted" for hypothesis in result.hypotheses))

    def test_insufficient_evidence_case(self) -> None:
        observations = [obs("obs_noise", "今日は晴れている", aspect="天気", action="observe_or_reflect")]
        clusters = [cluster("cluster_noise", ["obs_noise"], label="天気")]

        result = generate_theory_grounded_inference(clusters, observations)

        self.assertTrue(any(hypothesis.status == "insufficient_evidence" for hypothesis in result.hypotheses))

    def test_graph_metadata_and_reports_include_theory_stats(self) -> None:
        observations = [
            obs("obs_a", "根拠がないまま断定したくない", aspect="根拠"),
            obs("obs_b", "自分で納得して選びたい", aspect="選択"),
            obs("obs_c", "短期的な数字に振り回されたくない", aspect="評価"),
        ]
        clusters = [
            cluster("cluster_a", ["obs_a", "obs_b"], label="判断 / 根拠"),
            cluster("cluster_b", ["obs_c"], label="評価 / 自律"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_jsonl(out / "branch_observations.jsonl", observations)
            write_jsonl(out / "argument_units.jsonl", [])
            write_jsonl(out / "observation_clusters.jsonl", clusters)

            build_dag(out, out)
            generate_insights_and_policy(out, out)
            export_outputs(out, out)

            metadata = read_json(out / "graph_metadata.json")
            technical = (out / "technical_report.md").read_text(encoding="utf-8")
            human = (out / "human_readable_report.md").read_text(encoding="utf-8")

            self.assertEqual(metadata["theory_provider_requested"], "rule")
            self.assertFalse(metadata["external_theory_api_used"])
            self.assertGreaterEqual(metadata["qualitative_code_count"], 3)
            self.assertIn("theory_provider_requested", technical)
            self.assertIn("Theory-Grounded Hypotheses", human)

    def test_value_hypothesis_and_root_metadata_include_theory_grounding(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        fixture = repo / "tests" / "fixtures" / "raw"
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            out = Path(tmp) / "out"
            shutil.copytree(fixture, raw)
            run_pipeline(raw, out)

            value_hypotheses = read_jsonl(out / "value_hypothesis_candidates.jsonl")
            roots = read_jsonl(out / "anthropological_root_principle_candidates.jsonl")
            metadata = read_json(out / "graph_metadata.json")

            self.assertIn("external_theory_api_used", metadata)
            self.assertFalse(metadata["external_theory_api_used"])
            self.assertTrue(all("theory_grounded_hypothesis_ids" in item for item in value_hypotheses))
            self.assertTrue(roots)
            self.assertTrue(all("theory_grounding_score" in root.get("confidence_components", {}) for root in roots if root.get("status") == "accepted"))


if __name__ == "__main__":
    unittest.main()
