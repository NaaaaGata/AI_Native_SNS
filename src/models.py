from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Record(BaseModel):
    """Base record with a version-tolerant dump helper."""

    def to_dict(self) -> dict[str, Any]:
        if hasattr(self, "model_dump"):
            return self.model_dump(mode="json")
        return self.dict()


class Document(Record):
    document_id: str
    source_type: str
    source_path: str
    title: str
    created_at: str = ""
    updated_at: str = ""
    raw_text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(Record):
    chunk_id: str
    document_id: str
    source_type: str
    text: str
    start_offset: int
    end_offset: int
    timestamp: str = ""
    speaker: str = ""
    surrounding_context: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class BranchObservation(Record):
    observation_id: str
    chunk_id: str
    source_type: str
    entity: str
    aspect: str
    action: str
    verb: str
    stance: str
    emotion: list[str] = Field(default_factory=list)
    intensity: float
    context: str
    evidence_text: str
    confidence: float
    recency: str
    mode: str
    created_at: str = ""
    speaker: str = ""
    evidence_quality_score: float = 0.0
    self_authored_score: float = 0.0
    reflective_depth_score: float = 0.0
    project_relevance_score: float = 0.0
    philosophical_depth_score: float = 0.0
    noise_score: float = 0.0


class ArgumentUnit(Record):
    argument_id: str
    chunk_id: str
    claim: str = ""
    reason: str = ""
    premise: str = ""
    evidence_text: str = ""
    counterargument: str = ""
    question: str = ""
    conclusion: str = ""
    confidence: float = 0.0
    evidence_quality_score: float = 0.0
    self_authored_score: float = 0.0
    reflective_depth_score: float = 0.0
    project_relevance_score: float = 0.0
    philosophical_depth_score: float = 0.0
    noise_score: float = 0.0


class ObservationCluster(Record):
    cluster_id: str
    label: str
    summary: str
    observation_ids: list[str] = Field(default_factory=list)
    dominant_entities: list[str] = Field(default_factory=list)
    dominant_aspects: list[str] = Field(default_factory=list)
    dominant_actions: list[str] = Field(default_factory=list)
    dominant_stances: list[str] = Field(default_factory=list)
    dominant_emotions: list[str] = Field(default_factory=list)
    confidence: float
    inferred_topic_node_id: str = ""
    cluster_claim: str = ""
    common_problem: str = ""
    common_desire: str = ""
    possible_motive: str = ""
    possible_value: str = ""
    possible_value_source: str = ""
    seed_value_axis: str = ""
    data_derived_value_axis: str = ""
    evidence_quality_score: float = 0.0
    clustering_method: str = ""
    embedding_provider: str = ""
    embedding_model: str = ""
    similarity_threshold: float = 0.0
    centroid_vector_hash: str = ""
    member_similarity_mean: float = 0.0
    member_similarity_min: float = 0.0
    member_similarity_max: float = 0.0
    summary_method: str = ""


class ValueAxisCandidate(Record):
    axis_id: str
    label: str
    description: str = ""
    keywords: list[str] = Field(default_factory=list)
    source: str = "seed"
    supporting_cluster_ids: list[str] = Field(default_factory=list)
    supporting_observation_ids: list[str] = Field(default_factory=list)
    evidence_quality_score: float = 0.0
    confidence: float = 0.0
    status: str = "accepted"
    rejection_reason: str = ""


class ValueHypothesisCandidate(Record):
    candidate_id: str
    claim: str
    description: str
    value_axis: str = ""
    value_axis_candidate_id: str = ""
    supporting_cluster_ids: list[str] = Field(default_factory=list)
    supporting_observation_ids: list[str] = Field(default_factory=list)
    supporting_argument_ids: list[str] = Field(default_factory=list)
    source_diversity: float = 0.0
    time_span_days: int = 0
    project_coverage: float = 0.0
    abstraction_score: float = 0.0
    evidence_quality_score: float = 0.0
    contradiction_score: float = 0.0
    confidence: float = 0.0
    counterevidence: str = ""
    falsification_condition: str = ""
    derived_core_values: list[str] = Field(default_factory=list)
    derived_world_beliefs: list[str] = Field(default_factory=list)
    derived_problem_beliefs: list[str] = Field(default_factory=list)
    derived_motives: list[str] = Field(default_factory=list)
    derived_goals: list[str] = Field(default_factory=list)
    tl_implications: dict[str, Any] = Field(default_factory=dict)
    generation_method: str = "bottom_up_value_hypothesis"
    status: str = "accepted"
    rejection_reason: str = ""
    confidence_components: dict[str, float] = Field(default_factory=dict)
    theory_grounded_hypothesis_ids: list[str] = Field(default_factory=list)


class QualitativeCode(Record):
    code_id: str
    label: str
    description: str = ""
    supporting_observation_ids: list[str] = Field(default_factory=list)
    supporting_evidence_texts: list[str] = Field(default_factory=list)
    source: str = "rule"
    confidence: float = 0.0
    status: str = "accepted"
    rejection_reason: str = ""


class ThemeCandidate(Record):
    theme_id: str
    label: str
    description: str = ""
    supporting_code_ids: list[str] = Field(default_factory=list)
    supporting_observation_ids: list[str] = Field(default_factory=list)
    supporting_evidence_texts: list[str] = Field(default_factory=list)
    source: str = "rule"
    confidence: float = 0.0
    status: str = "accepted"
    rejection_reason: str = ""


class PsychologicalConstructMapping(Record):
    mapping_id: str
    theme_id: str
    framework: str
    construct_name: str = Field(default="", alias="construct")
    explanation: str = ""
    supporting_evidence_texts: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    status: str = "accepted"
    rejection_reason: str = ""

    @property
    def construct(self) -> str:
        return self.construct_name

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        payload["construct"] = payload.pop("construct_name", "")
        return payload


class TheoryGroundedHypothesis(Record):
    hypothesis_id: str
    claim: str
    description: str = ""
    supporting_theme_ids: list[str] = Field(default_factory=list)
    supporting_mapping_ids: list[str] = Field(default_factory=list)
    supporting_observation_ids: list[str] = Field(default_factory=list)
    supporting_evidence_texts: list[str] = Field(default_factory=list)
    frameworks: list[str] = Field(default_factory=list)
    constructs: list[str] = Field(default_factory=list)
    evidence_quality_score: float = 0.0
    construct_alignment_score: float = 0.0
    source_diversity: float = 0.0
    topic_diversity: float = 0.0
    action_evidence_score: float = 0.0
    counterevidence: str = ""
    falsification_condition: str = ""
    confidence: float = 0.0
    status: str = "accepted"
    rejection_reason: str = ""
    generation_method: str = "theory_grounded_inference"
    confidence_components: dict[str, float] = Field(default_factory=dict)


class AnthropologicalRootPrincipleCandidate(Record):
    candidate_id: str
    claim: str
    description: str
    supporting_value_hypothesis_ids: list[str] = Field(default_factory=list)
    indirect_supporting_cluster_ids: list[str] = Field(default_factory=list)
    indirect_supporting_observation_ids: list[str] = Field(default_factory=list)
    source_diversity: float = 0.0
    time_span_days: int = 0
    value_hypothesis_count: int = 0
    independence_score: float = 0.0
    topic_coverage: float = 0.0
    project_coverage: float = 0.0
    abstraction_score: float = 0.0
    confidence: float = 0.0
    counterevidence: str = ""
    falsification_condition: str = ""
    anthropological_terms: list[str] = Field(default_factory=list)
    derived_core_values: list[str] = Field(default_factory=list)
    derived_world_beliefs: list[str] = Field(default_factory=list)
    derived_problem_beliefs: list[str] = Field(default_factory=list)
    derived_motives: list[str] = Field(default_factory=list)
    derived_goals: list[str] = Field(default_factory=list)
    tl_implications: dict[str, Any] = Field(default_factory=dict)
    generation_method: str = "cross_value_hypothesis_anthropological_abstraction"
    status: str = "accepted"
    rejection_reason: str = ""
    confidence_components: dict[str, float] = Field(default_factory=dict)


class GraphNode(Record):
    node_id: str
    node_type: str
    label: str
    description: str
    abstraction_level: int
    confidence: float
    evidence_count: int
    supporting_observation_ids: list[str] = Field(default_factory=list)
    supporting_argument_ids: list[str] = Field(default_factory=list)
    counterevidence: str = ""
    falsification_condition: str = ""
    first_seen_at: str = ""
    last_seen_at: str = ""
    status: str = "hypothesis"
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(Record):
    edge_id: str
    from_node_id: str
    to_node_id: str
    relation: str
    confidence: float
    evidence_ids: list[str] = Field(default_factory=list)
    explanation: str = ""
    created_at: str = ""
    is_main_dag_edge: bool = True


class Insight(Record):
    insight_id: str
    claim: str
    root_node_ids: list[str] = Field(default_factory=list)
    supporting_node_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: float
    counterevidence: str = ""
    falsification_condition: str = ""
    ranking_effect: dict[str, Any] = Field(default_factory=dict)
    explanation_for_user: str = ""
    explanation_for_ranker: str = ""


class TLPolicyRule(Record):
    rule_id: str
    derived_from_insight_id: str
    rule_type: str
    condition: dict[str, Any] = Field(default_factory=dict)
    action: dict[str, Any] = Field(default_factory=dict)
    weight: float
    confidence: float
    reason: str
    evidence_ids: list[str] = Field(default_factory=list)
