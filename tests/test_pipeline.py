from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.main import (
    compose_candidate_claim,
    evidence_quality_components,
    find_cycle,
    generate_anthropological_root_principle_candidates,
    is_shallow_root_claim,
    read_jsonl,
    run_pipeline,
)
from src.models import BranchObservation, GraphEdge, GraphNode, ObservationCluster, ValueHypothesisCandidate
from src.scoring import evaluate_tl_candidate, extract_candidate_features, score_tl_candidate


class PipelineTest(unittest.TestCase):
    def _obs(
        self,
        observation_id: str,
        entity: str,
        aspect: str,
        mode: str,
        source_type: str = "notion",
        created_at: str = "2024-01-01T00:00:00+00:00",
    ) -> BranchObservation:
        return BranchObservation(
            observation_id=observation_id,
            chunk_id=f"chunk_{observation_id}",
            source_type=source_type,
            entity=entity,
            aspect=aspect,
            action="build_or_design",
            verb="設計する / 実装する",
            stance="mixed",
            emotion=["determination", "need_for_integrity"],
            intensity=0.8,
            context=f"{entity} / {aspect}",
            evidence_text=f"{aspect}について、人間が自分で判断し、根拠に基づいて創造へつなげることが重要だと思う。",
            confidence=0.86,
            recency="recent",
            mode=mode,
            created_at=created_at,
            speaker="user",
            evidence_quality_score=0.9,
            self_authored_score=1.0,
            reflective_depth_score=0.7,
            project_relevance_score=0.7,
            philosophical_depth_score=0.8,
            noise_score=0.0,
        )

    def _vh(
        self,
        candidate_id: str,
        axis: str,
        observation_ids: list[str],
        cluster_ids: list[str],
        confidence: float = 0.8,
    ) -> ValueHypothesisCandidate:
        return ValueHypothesisCandidate(
            candidate_id=candidate_id,
            claim=f"{axis}に関する問題意識を、{axis}を軸に、行動へつなげるべきだという仮説",
            description="test value hypothesis",
            value_axis=axis,
            value_axis_candidate_id=f"axis_{candidate_id}",
            supporting_cluster_ids=cluster_ids,
            supporting_observation_ids=observation_ids,
            source_diversity=1.0,
            time_span_days=120,
            project_coverage=0.8,
            abstraction_score=0.7,
            evidence_quality_score=0.9,
            confidence=confidence,
            falsification_condition="test",
            derived_core_values=[axis],
            derived_world_beliefs=[f"{axis}が複数文脈で現れる"],
            derived_problem_beliefs=[f"{axis}から切り離されることを問題視する"],
            derived_motives=[f"{axis}を保ちたい"],
            derived_goals=[f"{axis}を行動へ接続する"],
            status="accepted",
        )

    def test_full_pipeline_on_fixtures(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        fixture = repo / "tests" / "fixtures" / "raw"
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            out = Path(tmp) / "out"
            shutil.copytree(fixture, raw)
            run_pipeline(raw, out, embedding_provider_name="tfidf")

            for name in [
                "documents.jsonl",
                "chunks.jsonl",
                "branch_observations.jsonl",
                "argument_units.jsonl",
                "observation_clusters.jsonl",
                "value_axis_candidates.jsonl",
                "value_hypothesis_candidates.jsonl",
                "anthropological_root_principle_candidates.jsonl",
                "nodes.jsonl",
                "edges.jsonl",
                "insights.jsonl",
                "tl_policy_rules.jsonl",
                "personal_graph.sqlite",
                "personal_graph.mmd",
            ]:
                self.assertTrue((out / name).exists(), name)

            self.assertGreaterEqual(len(read_jsonl(out / "documents.jsonl")), 2)
            self.assertGreaterEqual(len(read_jsonl(out / "chunks.jsonl")), 2)

            observations = [BranchObservation(**row) for row in read_jsonl(out / "branch_observations.jsonl")]
            self.assertGreaterEqual(len(observations), 2)
            for obs in observations:
                self.assertTrue(obs.entity)
                self.assertTrue(obs.aspect)
                self.assertTrue(obs.action)
                self.assertTrue(obs.stance)
                self.assertTrue(obs.emotion)
                self.assertGreater(obs.intensity, 0)
                self.assertTrue(obs.context)
                self.assertTrue(obs.evidence_text)
                self.assertGreater(obs.confidence, 0)
                self.assertTrue(obs.recency)
                self.assertGreaterEqual(obs.evidence_quality_score, 0)
                self.assertGreaterEqual(obs.self_authored_score, 0)
                self.assertGreaterEqual(obs.reflective_depth_score, 0)
                self.assertGreaterEqual(obs.project_relevance_score, 0)
                self.assertGreaterEqual(obs.philosophical_depth_score, 0)
                self.assertGreaterEqual(obs.noise_score, 0)

            candidates = [ValueHypothesisCandidate(**row) for row in read_jsonl(out / "value_hypothesis_candidates.jsonl")]
            self.assertTrue(candidates)
            accepted = [candidate for candidate in candidates if candidate.status == "accepted"]
            self.assertTrue(accepted)
            for candidate in accepted:
                self.assertTrue(candidate.value_axis)
                self.assertTrue(candidate.supporting_cluster_ids)
                self.assertGreater(candidate.source_diversity, 0)
                self.assertGreaterEqual(candidate.time_span_days, 0)
                self.assertTrue(candidate.falsification_condition)
                self.assertEqual(candidate.generation_method, "bottom_up_value_hypothesis")
                self.assertNotEqual(candidate.claim, "AIが好き")

            nodes = [GraphNode(**row) for row in read_jsonl(out / "nodes.jsonl")]
            edges = [GraphEdge(**row) for row in read_jsonl(out / "edges.jsonl")]
            self.assertTrue(nodes)
            self.assertTrue(edges)
            roots = [node for node in nodes if node.node_type == "RootPrinciple"]
            self.assertTrue(roots)
            shallow_words = {"AI", "SNS", "TL", "AISNS", "ChatGPT", "Notion"}
            for root in roots:
                self.assertNotIn(root.label, shallow_words)
                self.assertNotIn("べきだという仮説", root.label)
                self.assertFalse(root.supporting_observation_ids)
                self.assertTrue(root.metadata.get("supporting_value_hypothesis_ids"))
                self.assertTrue(root.metadata.get("indirect_supporting_observation_ids"))
                self.assertTrue(root.falsification_condition)
                self.assertEqual(root.metadata.get("graph_layer"), "main_dag")

            self.assertFalse(find_cycle([node.node_id for node in nodes], edges))
            self.assertTrue([node for node in nodes if node.metadata.get("graph_layer") == "evidence_graph"])
            main_edges = [edge for edge in edges if edge.is_main_dag_edge]
            self.assertFalse(find_cycle([node.node_id for node in nodes], main_edges))
            self.assertTrue(any(node.node_type == "ValueHypothesis" and node.metadata.get("graph_layer") == "main_dag" for node in nodes))
            self.assertTrue(any(node.node_type == "Project" and node.metadata.get("graph_layer") == "main_dag" for node in nodes))
            self.assertTrue(read_jsonl(out / "insights.jsonl"))
            self.assertTrue(read_jsonl(out / "tl_policy_rules.jsonl"))
            self.assertIn("flowchart TD", (out / "personal_graph.mmd").read_text(encoding="utf-8"))

            conn = sqlite3.connect(out / "personal_graph.sqlite")
            try:
                count = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
            finally:
                conn.close()
            self.assertGreater(count, 0)

    def test_no_theme_root_claim_template_in_source(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "src" / "main.py").read_text(encoding="utf-8")
        self.assertNotIn("THEMES", source)
        self.assertNotIn('"root_claim"', source)
        self.assertNotIn("人間は巨大な情報システム", source)
        self.assertNotIn("技術は人間の注意や欲望", source)

    def test_shallow_root_rejector(self) -> None:
        for claim in ["AIが好き", "SNSに興味がある", "実装したい", "Notionを使う"]:
            self.assertTrue(is_shallow_root_claim(claim))
        self.assertTrue(is_shallow_root_claim("TL最適化の問題意識を、判断の自律性を軸に、納得できる行動へつなげるべきだという仮説"))
        self.assertFalse(is_shallow_root_claim("人間は、技術や社会環境の中で、根拠に基づく納得と自律的な判断を通じて自己の判断と創造を保とうとする存在である"))

    def test_compose_candidate_claim_format_does_not_promote_to_root(self) -> None:
        obs = self._obs("obs_claim", "SNS", "TL最適化", "product_design")
        cluster = ObservationCluster(
            cluster_id="cluster_claim",
            label="SNS / TL最適化",
            summary="",
            observation_ids=[obs.observation_id],
            dominant_entities=["SNS"],
            dominant_aspects=["TL最適化"],
            dominant_actions=["build_or_design"],
            dominant_stances=["critical"],
            dominant_emotions=["frustration_or_concern"],
            confidence=0.8,
            common_problem="TL最適化 に関する問題意識",
            common_desire="TL最適化 を改善・理解したい欲求",
        )
        claim = compose_candidate_claim("判断の自律性", [cluster], [obs])
        self.assertIn("べきだという仮説", claim)
        self.assertTrue(is_shallow_root_claim(claim))

    def test_ai_affinity_alone_does_not_become_root(self) -> None:
        self.assertTrue(is_shallow_root_claim("AIが好き"))
        hypothesis = self._vh("vh_ai", "技術と人間の関係", ["obs_ai"], ["cluster_ai"], confidence=0.8)
        roots = generate_anthropological_root_principle_candidates([hypothesis], [self._obs("obs_ai", "AI", "技術設計", "technical_design")])
        self.assertFalse([root for root in roots if root.status == "accepted"])

    def test_less_than_two_value_hypotheses_do_not_generate_root(self) -> None:
        hypothesis = self._vh("vh_one", "根拠に基づく納得", ["obs_one"], ["cluster_one"], confidence=0.8)
        roots = generate_anthropological_root_principle_candidates([hypothesis], [self._obs("obs_one", "議論", "議論の精度", "philosophical")])
        self.assertFalse([root for root in roots if root.status == "accepted"])
        self.assertEqual(roots[0].rejection_reason, "requires_two_or_more_value_hypotheses")

    def test_cross_value_hypotheses_generate_anthropological_root(self) -> None:
        observations = [
            self._obs("obs_a", "議論", "議論の精度", "philosophical", "notion", "2024-01-01T00:00:00+00:00"),
            self._obs("obs_b", "プロジェクト", "技術設計", "technical_design", "chatgpt", "2024-06-01T00:00:00+00:00"),
            self._obs("obs_c", "自己理解", "自己理解", "philosophical", "notion", "2024-09-01T00:00:00+00:00"),
        ]
        hypotheses = [
            self._vh("vh_a", "根拠に基づく納得", ["obs_a", "obs_b"], ["cluster_a", "cluster_b"], confidence=0.82),
            self._vh("vh_b", "探究と実装による創造", ["obs_c"], ["cluster_c", "cluster_d"], confidence=0.80),
        ]
        roots = generate_anthropological_root_principle_candidates(hypotheses, observations)
        accepted = [root for root in roots if root.status == "accepted"]
        self.assertTrue(accepted)
        self.assertIn("人間", accepted[0].claim)
        self.assertNotIn("べきだという仮説", accepted[0].claim)
        self.assertEqual(set(accepted[0].supporting_value_hypothesis_ids), {"vh_a", "vh_b"})

    def test_low_quality_evidence_scoring(self) -> None:
        quiz = BranchObservation(
            observation_id="obs_quiz",
            chunk_id="chunk",
            source_type="chatgpt",
            entity="SNS",
            aspect="TL",
            action="observe",
            verb="観察",
            stance="neutral",
            emotion=["reflective_interest"],
            intensity=0.3,
            context="",
            evidence_text="Q1. 次の空欄にあてはまるものをア〜エから選び答えなさい。",
            confidence=0.7,
            recency="recent",
            mode="learning",
            speaker="user",
        )
        code = quiz.model_copy(update={"observation_id": "obs_code", "evidence_text": "Traceback (most recent call last): sqlite3.OperationalError: no such table"})
        reflective = quiz.model_copy(
            update={
                "observation_id": "obs_reflective",
                "evidence_text": "既存SNSでは怒りが伸びやすく、人間が自分で判断する自由を失いやすいのが問題だと思う。なぜそうなるのかを根拠付きで設計に戻したい。",
                "action": "build_or_design",
                "stance": "mixed",
                "mode": "product_design",
            }
        )
        self.assertGreater(evidence_quality_components(quiz)["noise_score"], 0.3)
        self.assertGreater(evidence_quality_components(code)["noise_score"], 0.3)
        self.assertGreater(evidence_quality_components(reflective)["evidence_quality_score"], 0.65)

    def test_tl_candidate_evaluator_uses_features(self) -> None:
        deep = "GraphRAGをローカルで実装し、根拠付きでTL候補を評価する方法。設計、検証、反証条件まで説明する。"
        rage = "許せない相手を晒して炎上させよう。今すぐクリック、知らないと損。"
        deep_eval = evaluate_tl_candidate(deep, {"graph_dir": "out"})
        rage_eval = evaluate_tl_candidate(rage, {"graph_dir": "out"})
        self.assertTrue(deep_eval["candidate_observation"])
        self.assertTrue(deep_eval["recommended_display_mode"])
        self.assertGreater(rage_eval["feature_scores"]["anger_loop_risk"], deep_eval["feature_scores"]["anger_loop_risk"])
        self.assertNotEqual(deep_eval["final_score"], rage_eval["final_score"])
        self.assertGreater(extract_candidate_features(deep)["practical_value"], extract_candidate_features(rage)["practical_value"])
        self.assertNotEqual(
            score_tl_candidate(extract_candidate_features(deep)),
            score_tl_candidate(extract_candidate_features(rage)),
        )


if __name__ == "__main__":
    unittest.main()
