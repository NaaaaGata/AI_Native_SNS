from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha1
from typing import Any, Iterable

from .llm import LLMInvalidJSONError, LLMProvider, LLMProviderError
from .models import (
    BranchObservation,
    ObservationCluster,
    PsychologicalConstructMapping,
    QualitativeCode,
    ThemeCandidate,
    TheoryGroundedHypothesis,
    ValueHypothesisCandidate,
)


THEORY_GENERATION_METHOD = "theory_grounded_inference"
THEORY_EVIDENCE_LIMIT = 20
SDT_CONSTRUCTS = {"autonomy", "competence", "relatedness", "unknown"}
SCHWARTZ_CONSTRUCTS = {
    "self_direction",
    "stimulation",
    "hedonism",
    "achievement",
    "power",
    "security",
    "conformity",
    "tradition",
    "benevolence",
    "universalism",
    "unknown",
}
ACT_CONSTRUCTS = {"valued_direction", "committed_action", "experiential_avoidance", "psychological_flexibility", "unknown"}
THEMATIC_CONSTRUCTS = {"theme", "unknown"}
ALLOWED_CONSTRUCTS = {
    "thematic_analysis": THEMATIC_CONSTRUCTS,
    "self_determination_theory": SDT_CONSTRUCTS,
    "schwartz_basic_values": SCHWARTZ_CONSTRUCTS,
    "act_values": ACT_CONSTRUCTS,
}


@dataclass
class TheoryInferenceResult:
    codes: list[QualitativeCode]
    themes: list[ThemeCandidate]
    mappings: list[PsychologicalConstructMapping]
    hypotheses: list[TheoryGroundedHypothesis]
    stats: dict[str, Any]


def stable_id(prefix: str, *parts: Any) -> str:
    joined = "\u241f".join(str(part) for part in parts)
    return f"{prefix}_{sha1(joined.encode('utf-8', errors='ignore')).hexdigest()[:16]}"


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def short_text(text: str, limit: int = 240) -> str:
    one_line = re.sub(r"\s+", " ", text or "").strip()
    if len(one_line) <= limit:
        return one_line
    return one_line[: limit - 1].rstrip() + "…"


def normalize_evidence(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def contains_any(text: str, needles: Iterable[str]) -> bool:
    return any(needle and needle in text for needle in needles)


def dominant(values: Iterable[str], limit: int = 5) -> list[str]:
    return [value for value, _ in Counter(value for value in values if value).most_common(limit)]


def evidence_matches(candidate: str, evidence_text: str) -> bool:
    if not candidate or not evidence_text:
        return False
    if candidate == evidence_text:
        return True
    candidate_norm = normalize_evidence(candidate)
    evidence_norm = normalize_evidence(evidence_text)
    if candidate_norm == evidence_norm:
        return True
    return bool(candidate_norm and candidate_norm in evidence_norm)


def observations_for_evidence(
    evidence_texts: list[str],
    observations: list[BranchObservation],
) -> tuple[list[BranchObservation], int]:
    matched: dict[str, BranchObservation] = {}
    failures = 0
    for evidence in evidence_texts:
        hits = [obs for obs in observations if evidence_matches(evidence, obs.evidence_text)]
        if not hits:
            failures += 1
            continue
        for obs in hits:
            matched[obs.observation_id] = obs
    return list(matched.values()), failures


RULE_PATTERNS: list[dict[str, Any]] = [
    {
        "needles": ["根拠がないまま断定したくない", "根拠なく断定", "断定したくない", "根拠"],
        "code": "根拠を確認したい",
        "theme": "納得して判断したい",
        "description": "断定をそのまま受け取らず、理由や前提を確認したいという発言。",
        "constructs": {
            "thematic_analysis": ["theme"],
            "self_determination_theory": ["autonomy"],
            "schwartz_basic_values": ["self_direction"],
            "act_values": ["valued_direction"],
        },
    },
    {
        "needles": ["自分で納得して選びたい", "納得して選びたい", "自分で選びたい", "納得して決めたい"],
        "code": "自分で納得して選びたい",
        "theme": "納得して判断したい",
        "description": "外部から流されず、自分で納得した選択をしたいという発言。",
        "constructs": {
            "thematic_analysis": ["theme"],
            "self_determination_theory": ["autonomy"],
            "schwartz_basic_values": ["self_direction"],
            "act_values": ["valued_direction"],
        },
    },
    {
        "needles": ["作ることで理解したい", "実装して理解", "作って理解", "手を動かして理解", "実装したい"],
        "code": "実践を通じて理解したい",
        "theme": "実践を通じた理解",
        "description": "考えるだけでなく、作ることを通じて理解したいという発言。",
        "constructs": {
            "thematic_analysis": ["theme"],
            "self_determination_theory": ["competence"],
            "schwartz_basic_values": ["self_direction"],
            "act_values": ["valued_direction", "committed_action"],
        },
    },
    {
        "needles": ["相手に負担を押しつけたくない", "家族に迷惑をかけたくない", "負担をかけたくない", "迷惑をかけたくない"],
        "code": "他者に負担をかけたくない",
        "theme": "関係の中で責任を果たしたい",
        "description": "相手や家族に過度な負担を押しつけないようにしたいという発言。",
        "constructs": {
            "thematic_analysis": ["theme"],
            "self_determination_theory": ["relatedness"],
            "schwartz_basic_values": ["benevolence"],
            "act_values": ["valued_direction"],
        },
    },
    {
        "needles": ["短期的な数字に振り回されたくない", "数字に振り回されたくない", "外部評価に振り回", "評価に振り回"],
        "code": "外部評価に振り回されたくない",
        "theme": "自律的に判断したい",
        "description": "短期的な数字や外部評価だけで判断を動かされたくないという発言。",
        "constructs": {
            "thematic_analysis": ["theme"],
            "self_determination_theory": ["autonomy"],
            "schwartz_basic_values": ["self_direction", "security"],
            "act_values": ["psychological_flexibility"],
        },
    },
]


def pattern_for_observation(obs: BranchObservation) -> dict[str, Any] | None:
    for pattern in RULE_PATTERNS:
        if contains_any(obs.evidence_text, pattern["needles"]):
            return pattern
    return None


def is_action_evidence(obs: BranchObservation) -> bool:
    return obs.action in {"build_or_design", "aspire_or_request", "structure_or_explain"} or contains_any(
        obs.evidence_text,
        ["したい", "作る", "実装", "選びたい", "避けたい", "押しつけたくない", "断定したくない"],
    )


def valid_observations(observations: list[BranchObservation], evidence_quality_threshold: float) -> list[BranchObservation]:
    return [
        obs
        for obs in observations
        if obs.evidence_quality_score >= evidence_quality_threshold
        and obs.noise_score <= 0.35
        and (obs.source_type == "notion" or obs.speaker in {"user", "unknown"})
    ]


def cluster_payload(cluster: ObservationCluster, members: list[BranchObservation]) -> dict[str, Any]:
    return {
        "cluster_label": cluster.label,
        "cluster_summary": cluster.summary,
        "cluster_claim": cluster.cluster_claim,
        "common_problem": cluster.common_problem,
        "common_desire": cluster.common_desire,
        "observations": [
            {
                "evidence_text": short_text(obs.evidence_text, 360),
                "aspect": obs.aspect,
                "action": obs.action,
                "stance": obs.stance,
                "emotion": obs.emotion,
                "mode": obs.mode,
                "source_type": obs.source_type,
                "speaker": obs.speaker,
            }
            for obs in members[:THEORY_EVIDENCE_LIMIT]
        ],
    }


def build_rule_codes(observations: list[BranchObservation]) -> list[QualitativeCode]:
    codes: list[QualitativeCode] = []
    for obs in observations:
        pattern = pattern_for_observation(obs)
        if not pattern:
            continue
        codes.append(
            QualitativeCode(
                code_id=stable_id("qcode", "rule", pattern["code"], obs.observation_id),
                label=pattern["code"],
                description=pattern["description"],
                supporting_observation_ids=[obs.observation_id],
                supporting_evidence_texts=[obs.evidence_text],
                source="rule",
                confidence=round(clamp(0.58 + obs.evidence_quality_score * 0.32), 3),
                status="accepted",
            )
        )
    return codes


def build_themes_from_codes(codes: list[QualitativeCode], observations_by_id: dict[str, BranchObservation], source: str) -> list[ThemeCandidate]:
    grouped: dict[str, list[QualitativeCode]] = defaultdict(list)
    for code in codes:
        obs = observations_by_id.get(code.supporting_observation_ids[0]) if code.supporting_observation_ids else None
        pattern = pattern_for_observation(obs) if obs else None
        grouped[pattern["theme"] if pattern else code.label].append(code)
    themes: list[ThemeCandidate] = []
    for label, members in grouped.items():
        observation_ids = list(dict.fromkeys(obs_id for code in members for obs_id in code.supporting_observation_ids))
        evidence = list(dict.fromkeys(text for code in members for text in code.supporting_evidence_texts))
        confidence = sum(code.confidence for code in members) / max(1, len(members))
        themes.append(
            ThemeCandidate(
                theme_id=stable_id("theme", source, label, ",".join(observation_ids[:12])),
                label=label,
                description=f"{len(members)}個のqualitative codeから生成したtheme。",
                supporting_code_ids=[code.code_id for code in members],
                supporting_observation_ids=observation_ids,
                supporting_evidence_texts=evidence,
                source=source,
                confidence=round(clamp(confidence), 3),
                status="accepted" if evidence else "rejected",
                rejection_reason="" if evidence else "no_supporting_evidence",
            )
        )
    return themes


def mapping_specs_for_theme(theme: ThemeCandidate, observations_by_id: dict[str, BranchObservation]) -> list[tuple[str, str, str]]:
    evidence_text = " ".join(theme.supporting_evidence_texts)
    matched_patterns = []
    for obs_id in theme.supporting_observation_ids:
        pattern = pattern_for_observation(observations_by_id.get(obs_id)) if obs_id in observations_by_id else None
        if pattern:
            matched_patterns.append(pattern)
    constructs_by_framework: dict[str, set[str]] = defaultdict(set)
    for pattern in matched_patterns:
        for framework, constructs in pattern["constructs"].items():
            constructs_by_framework[framework].update(constructs)
    if not constructs_by_framework:
        constructs_by_framework["thematic_analysis"].add("theme")
        constructs_by_framework["self_determination_theory"].add("unknown")
        constructs_by_framework["schwartz_basic_values"].add("unknown")
        constructs_by_framework["act_values"].add("unknown")
    specs: list[tuple[str, str, str]] = []
    for framework, constructs in constructs_by_framework.items():
        for construct in sorted(constructs):
            specs.append((framework, construct, f"{theme.label} は evidence: {short_text(evidence_text, 120)} に基づく対応候補。"))
    return specs


def build_mappings_from_themes(themes: list[ThemeCandidate], observations_by_id: dict[str, BranchObservation], source: str) -> list[PsychologicalConstructMapping]:
    mappings: list[PsychologicalConstructMapping] = []
    for theme in themes:
        for framework, construct, explanation in mapping_specs_for_theme(theme, observations_by_id):
            mappings.append(
                PsychologicalConstructMapping(
                    mapping_id=stable_id("mapping", source, theme.theme_id, framework, construct),
                    theme_id=theme.theme_id,
                    framework=framework,
                    construct=construct if construct in ALLOWED_CONSTRUCTS.get(framework, {"unknown"}) else "unknown",
                    explanation=explanation,
                    supporting_evidence_texts=theme.supporting_evidence_texts,
                    confidence=round(clamp(theme.confidence - (0.08 if construct == "unknown" else 0.0)), 3),
                    status="weak" if construct == "unknown" else "accepted",
                    rejection_reason="unknown_construct" if construct == "unknown" else "",
                )
            )
    return mappings


def hypothesis_status(
    support: list[BranchObservation],
    theme_ids: list[str],
    constructs: list[str],
    evidence_quality_score: float,
    action_evidence_score: float,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    known_constructs = [construct for construct in constructs if construct != "unknown"]
    cluster_or_topic_count = len({obs.aspect for obs in support})
    if not support:
        return "rejected", ["unverified_evidence"]
    if any(obs.noise_score > 0.45 or (obs.source_type == "chatgpt" and obs.speaker not in {"user", "unknown"}) for obs in support):
        return "rejected", ["noisy_or_assistant_evidence"]
    if len(support) < 3:
        reasons.append("requires_three_or_more_evidence_for_acceptance")
    if cluster_or_topic_count < 2 and len(theme_ids) < 2:
        reasons.append("requires_multiple_topics_or_themes_for_acceptance")
    if not known_constructs:
        reasons.append("unknown_construct_only")
    if action_evidence_score <= 0:
        reasons.append("no_action_evidence")
    if evidence_quality_score < 0.65:
        reasons.append("low_evidence_quality")
    return ("accepted", []) if not reasons else ("weak", reasons)


def build_hypotheses(
    themes: list[ThemeCandidate],
    mappings: list[PsychologicalConstructMapping],
    observations_by_id: dict[str, BranchObservation],
    source: str,
) -> list[TheoryGroundedHypothesis]:
    mappings_by_theme: dict[str, list[PsychologicalConstructMapping]] = defaultdict(list)
    for mapping in mappings:
        mappings_by_theme[mapping.theme_id].append(mapping)
    hypotheses: list[TheoryGroundedHypothesis] = []
    for theme in themes:
        if theme.status == "rejected":
            continue
        support = [observations_by_id[obs_id] for obs_id in theme.supporting_observation_ids if obs_id in observations_by_id]
        theme_mappings = mappings_by_theme.get(theme.theme_id, [])
        frameworks = dominant(mapping.framework for mapping in theme_mappings)
        constructs = dominant(mapping.construct for mapping in theme_mappings)
        evidence_quality = round(sum(obs.evidence_quality_score for obs in support) / max(1, len(support)), 3)
        construct_alignment = round(len([c for c in constructs if c != "unknown"]) / max(1, len(constructs)), 3)
        source_diversity = round(len({obs.source_type for obs in support}) / 2, 3)
        topic_diversity = round(clamp(len({obs.aspect for obs in support}) / 3), 3)
        action_evidence = round(sum(1 for obs in support if is_action_evidence(obs)) / max(1, len(support)), 3)
        status, reasons = hypothesis_status(support, [theme.theme_id], constructs, evidence_quality, action_evidence)
        confidence = round(
            clamp(evidence_quality * 0.32 + construct_alignment * 0.25 + topic_diversity * 0.16 + action_evidence * 0.17 + theme.confidence * 0.10),
            3,
        )
        if status == "weak":
            confidence = min(confidence, 0.62)
        hypotheses.append(
            TheoryGroundedHypothesis(
                hypothesis_id=stable_id("tgh", source, theme.theme_id, ",".join(constructs)),
                claim=f"{theme.label} を重視している可能性がある。",
                description="Thematic Analysisのthemeと心理学的構成概念対応から生成した、診断ではない根拠付き仮説。",
                supporting_theme_ids=[theme.theme_id],
                supporting_mapping_ids=[mapping.mapping_id for mapping in theme_mappings],
                supporting_observation_ids=[obs.observation_id for obs in support],
                supporting_evidence_texts=theme.supporting_evidence_texts,
                frameworks=frameworks,
                constructs=constructs,
                evidence_quality_score=evidence_quality,
                construct_alignment_score=construct_alignment,
                source_diversity=clamp(source_diversity),
                topic_diversity=topic_diversity,
                action_evidence_score=action_evidence,
                counterevidence="explicit_counterevidence_not_found",
                falsification_condition="追加の高品質evidenceで同じthemeやconstructが再現せず、別の動機が優勢な場合、この仮説は弱まる。",
                confidence=confidence,
                status=status,
                rejection_reason=", ".join(reasons),
                generation_method=THEORY_GENERATION_METHOD,
                confidence_components={
                    "evidence_quality_score": evidence_quality,
                    "construct_alignment_score": construct_alignment,
                    "source_diversity": clamp(source_diversity),
                    "topic_diversity": topic_diversity,
                    "action_evidence_score": action_evidence,
                    "theme_confidence": theme.confidence,
                    "confidence": confidence,
                },
            )
        )
    accepted_or_weak_themes = [theme for theme in themes if theme.status in {"accepted", "weak"}]
    if len(accepted_or_weak_themes) >= 2:
        observation_ids = list(dict.fromkeys(obs_id for theme in accepted_or_weak_themes for obs_id in theme.supporting_observation_ids))
        support = [observations_by_id[obs_id] for obs_id in observation_ids if obs_id in observations_by_id]
        theme_ids = [theme.theme_id for theme in accepted_or_weak_themes]
        integrated_mappings = [
            mapping
            for mapping in mappings
            if mapping.theme_id in set(theme_ids) and mapping.status in {"accepted", "weak"}
        ]
        frameworks = dominant(mapping.framework for mapping in integrated_mappings)
        constructs = dominant(mapping.construct for mapping in integrated_mappings)
        evidence = list(dict.fromkeys(text for theme in accepted_or_weak_themes for text in theme.supporting_evidence_texts))
        evidence_quality = round(sum(obs.evidence_quality_score for obs in support) / max(1, len(support)), 3)
        construct_alignment = round(len([c for c in constructs if c != "unknown"]) / max(1, len(constructs)), 3)
        source_diversity = round(len({obs.source_type for obs in support}) / 2, 3)
        topic_diversity = round(clamp(len({obs.aspect for obs in support}) / 3), 3)
        action_evidence = round(sum(1 for obs in support if is_action_evidence(obs)) / max(1, len(support)), 3)
        status, reasons = hypothesis_status(support, theme_ids, constructs, evidence_quality, action_evidence)
        confidence = round(
            clamp(evidence_quality * 0.32 + construct_alignment * 0.25 + topic_diversity * 0.16 + action_evidence * 0.17 + 0.10),
            3,
        )
        if status == "weak":
            confidence = min(confidence, 0.64)
        hypotheses.append(
            TheoryGroundedHypothesis(
                hypothesis_id=stable_id("tgh", source, "integrated", ",".join(theme_ids[:12])),
                claim="複数の根拠文にまたがって、納得・自律・実践を重視している可能性がある。",
                description="複数themeと心理学的構成概念の対応から生成した、診断ではない統合理論仮説。",
                supporting_theme_ids=theme_ids,
                supporting_mapping_ids=[mapping.mapping_id for mapping in integrated_mappings],
                supporting_observation_ids=[obs.observation_id for obs in support],
                supporting_evidence_texts=evidence,
                frameworks=frameworks,
                constructs=constructs,
                evidence_quality_score=evidence_quality,
                construct_alignment_score=construct_alignment,
                source_diversity=clamp(source_diversity),
                topic_diversity=topic_diversity,
                action_evidence_score=action_evidence,
                counterevidence="explicit_counterevidence_not_found",
                falsification_condition="追加の高品質evidenceで複数themeが再現せず、別の動機が優勢な場合、この仮説は弱まる。",
                confidence=confidence,
                status=status,
                rejection_reason=", ".join(reasons),
                generation_method=THEORY_GENERATION_METHOD,
                confidence_components={
                    "evidence_quality_score": evidence_quality,
                    "construct_alignment_score": construct_alignment,
                    "source_diversity": clamp(source_diversity),
                    "topic_diversity": topic_diversity,
                    "action_evidence_score": action_evidence,
                    "confidence": confidence,
                },
            )
        )
    if not any(h.status in {"accepted", "weak"} for h in hypotheses):
        hypotheses.append(
            TheoryGroundedHypothesis(
                hypothesis_id=stable_id("tgh", source, "insufficient_evidence"),
                claim="insufficient_evidence",
                description="Theory-grounded hypothesisに必要な検証済み根拠・theme・construct mappingが不足している。",
                status="insufficient_evidence",
                rejection_reason="requires_validated_codes_themes_construct_mappings",
                counterevidence="explicit_counterevidence_not_found",
                falsification_condition="検証可能な自己発話evidenceが追加されれば再評価する。",
            )
        )
    return hypotheses


def validate_construct(framework: str, construct: str) -> tuple[str, bool]:
    allowed = ALLOWED_CONSTRUCTS.get(framework)
    if allowed is None:
        return "unknown", False
    if construct not in allowed:
        return "unknown", False
    return construct, True


def build_llm_records(
    payload: dict[str, Any],
    cluster: ObservationCluster,
    members: list[BranchObservation],
    source: str,
) -> tuple[list[QualitativeCode], list[ThemeCandidate], list[PsychologicalConstructMapping], list[TheoryGroundedHypothesis], int, int]:
    evidence_failures = 0
    construct_failures = 0
    codes: list[QualitativeCode] = []
    themes: list[ThemeCandidate] = []
    mappings: list[PsychologicalConstructMapping] = []
    hypotheses: list[TheoryGroundedHypothesis] = []
    observations_by_id = {obs.observation_id: obs for obs in members}

    for row in payload.get("codes", []) if isinstance(payload.get("codes"), list) else []:
        evidence_texts = [str(text) for text in row.get("supporting_evidence_texts", []) if str(text).strip()] if isinstance(row, dict) else []
        support, failures = observations_for_evidence(evidence_texts, members)
        evidence_failures += failures
        status = "accepted" if support and row.get("label") else "rejected"
        codes.append(
            QualitativeCode(
                code_id=stable_id("qcode", source, row.get("label", ""), cluster.cluster_id, len(codes)),
                label=short_text(str(row.get("label") or "insufficient_evidence"), 80),
                description=str(row.get("description") or ""),
                supporting_observation_ids=[obs.observation_id for obs in support],
                supporting_evidence_texts=[obs.evidence_text for obs in support],
                source=source,
                confidence=round(clamp(float(row.get("confidence", 0.0) or 0.0)), 3),
                status=status,
                rejection_reason="" if status == "accepted" else "unverified_evidence_or_empty_label",
            )
        )

    code_by_label = {code.label: code for code in codes}
    for row in payload.get("themes", []) if isinstance(payload.get("themes"), list) else []:
        evidence_texts = [str(text) for text in row.get("supporting_evidence_texts", []) if str(text).strip()] if isinstance(row, dict) else []
        support, failures = observations_for_evidence(evidence_texts, members)
        evidence_failures += failures
        code_labels = [str(label) for label in row.get("supporting_code_labels", [])] if isinstance(row.get("supporting_code_labels"), list) else []
        support_code_ids = [code_by_label[label].code_id for label in code_labels if label in code_by_label]
        status = "accepted" if support and row.get("label") else "rejected"
        themes.append(
            ThemeCandidate(
                theme_id=stable_id("theme", source, row.get("label", ""), cluster.cluster_id, len(themes)),
                label=short_text(str(row.get("label") or "insufficient_evidence"), 100),
                description=str(row.get("description") or ""),
                supporting_code_ids=support_code_ids,
                supporting_observation_ids=[obs.observation_id for obs in support],
                supporting_evidence_texts=[obs.evidence_text for obs in support],
                source=source,
                confidence=round(clamp(float(row.get("confidence", 0.0) or 0.0)), 3),
                status=status,
                rejection_reason="" if status == "accepted" else "unverified_evidence_or_empty_label",
            )
        )

    theme_by_label = {theme.label: theme for theme in themes}
    for row in payload.get("construct_mappings", []) if isinstance(payload.get("construct_mappings"), list) else []:
        evidence_texts = [str(text) for text in row.get("supporting_evidence_texts", []) if str(text).strip()] if isinstance(row, dict) else []
        support, failures = observations_for_evidence(evidence_texts, members)
        evidence_failures += failures
        theme = theme_by_label.get(str(row.get("theme_label") or ""))
        framework = str(row.get("framework") or "unknown")
        construct, ok = validate_construct(framework, str(row.get("construct") or "unknown"))
        if not ok:
            construct_failures += 1
        status = "accepted" if support and theme and construct != "unknown" else "weak" if support and theme else "rejected"
        mappings.append(
            PsychologicalConstructMapping(
                mapping_id=stable_id("mapping", source, row.get("theme_label", ""), framework, construct, len(mappings)),
                theme_id=theme.theme_id if theme else "",
                framework=framework if framework in ALLOWED_CONSTRUCTS else "unknown",
                construct=construct,
                explanation=str(row.get("explanation") or ""),
                supporting_evidence_texts=[obs.evidence_text for obs in support],
                confidence=round(clamp(float(row.get("confidence", 0.0) or 0.0)), 3),
                status=status,
                rejection_reason="" if status == "accepted" else "unknown_construct_or_unverified_evidence",
            )
        )

    # LLM hypotheses still go through deterministic acceptance logic by rebuilding
    # hypotheses from validated themes/mappings instead of trusting final labels.
    hypotheses = build_hypotheses(themes, mappings, observations_by_id, source)
    return codes, themes, mappings, hypotheses, evidence_failures, construct_failures


def theory_stats(
    *,
    provider_requested: str,
    provider_used: str,
    external_api_used: bool,
    codes: list[QualitativeCode],
    themes: list[ThemeCandidate],
    mappings: list[PsychologicalConstructMapping],
    hypotheses: list[TheoryGroundedHypothesis],
    construct_validation_fail_count: int,
    evidence_validation_fail_count: int,
) -> dict[str, Any]:
    return {
        "theory_provider_requested": provider_requested,
        "theory_provider_used": provider_used,
        "external_theory_api_used": external_api_used,
        "qualitative_code_count": len(codes),
        "theme_candidate_count": len(themes),
        "construct_mapping_count": len(mappings),
        "theory_grounded_hypothesis_count": len(hypotheses),
        "accepted_theory_grounded_hypothesis_count": sum(1 for item in hypotheses if item.status == "accepted"),
        "weak_theory_grounded_hypothesis_count": sum(1 for item in hypotheses if item.status == "weak"),
        "rejected_theory_grounded_hypothesis_count": sum(1 for item in hypotheses if item.status == "rejected"),
        "unknown_construct_mapping_count": sum(1 for item in mappings if item.construct == "unknown"),
        "construct_validation_fail_count": construct_validation_fail_count,
        "evidence_validation_fail_count": evidence_validation_fail_count,
        "insufficient_evidence_count": sum(1 for item in hypotheses if item.status == "insufficient_evidence"),
    }


def generate_theory_grounded_inference(
    clusters: list[ObservationCluster],
    observations: list[BranchObservation],
    *,
    provider_name: str = "rule",
    llm_provider: LLMProvider | None = None,
    evidence_quality_threshold: float = 0.65,
) -> TheoryInferenceResult:
    observations_by_id = {obs.observation_id: obs for obs in observations}
    valid_by_id = {obs.observation_id: obs for obs in valid_observations(observations, evidence_quality_threshold)}
    cluster_members = {
        cluster.cluster_id: [valid_by_id[obs_id] for obs_id in cluster.observation_ids if obs_id in valid_by_id]
        for cluster in clusters
    }
    provider_used = "rule"
    external_api_used = False
    evidence_failures = 0
    construct_failures = 0

    if provider_name == "rule":
        all_valid = list(valid_by_id.values())
        codes = build_rule_codes(all_valid)
        themes = build_themes_from_codes(codes, observations_by_id, "rule")
        mappings = build_mappings_from_themes(themes, observations_by_id, "rule")
        hypotheses = build_hypotheses(themes, mappings, observations_by_id, "rule")
    else:
        codes = []
        themes = []
        mappings = []
        hypotheses = []
        if llm_provider is None:
            raise ValueError("llm_provider is required for theory provider llm/mock")
        provider_used = llm_provider.name
        external_api_used = bool(llm_provider.external_api)
        for cluster in clusters:
            members = cluster_members.get(cluster.cluster_id, [])
            if not members:
                continue
            try:
                payload = llm_provider.infer_theory_grounding(cluster_payload(cluster, members))
            except (LLMInvalidJSONError, LLMProviderError):
                evidence_failures += 1
                continue
            c, t, m, h, evidence_fail, construct_fail = build_llm_records(payload, cluster, members, llm_provider.name)
            codes.extend(c)
            themes.extend(t)
            mappings.extend(m)
            hypotheses.extend(h)
            evidence_failures += evidence_fail
            construct_failures += construct_fail
        if not any(item.status in {"accepted", "weak"} for item in hypotheses):
            hypotheses.append(
                TheoryGroundedHypothesis(
                    hypothesis_id=stable_id("tgh", provider_used, "insufficient_evidence"),
                    claim="insufficient_evidence",
                    description="LLM-assisted theory inference did not produce validated evidence-grounded hypotheses.",
                    status="insufficient_evidence",
                    rejection_reason="requires_validated_llm_theory_output",
                )
            )

    stats = theory_stats(
        provider_requested=provider_name,
        provider_used=provider_used,
        external_api_used=external_api_used,
        codes=codes,
        themes=themes,
        mappings=mappings,
        hypotheses=hypotheses,
        construct_validation_fail_count=construct_failures,
        evidence_validation_fail_count=evidence_failures,
    )
    return TheoryInferenceResult(codes=codes, themes=themes, mappings=mappings, hypotheses=hypotheses, stats=stats)


def theory_hypothesis_ids_for_observations(
    observation_ids: list[str],
    hypotheses: list[TheoryGroundedHypothesis],
) -> list[str]:
    source_ids = set(observation_ids)
    matched = [
        hypothesis.hypothesis_id
        for hypothesis in hypotheses
        if hypothesis.status in {"accepted", "weak"} and source_ids.intersection(hypothesis.supporting_observation_ids)
    ]
    return list(dict.fromkeys(matched))


def theory_grounding_score_for_hypotheses(
    theory_ids: list[str],
    hypotheses_by_id: dict[str, TheoryGroundedHypothesis],
) -> float:
    matched = [hypotheses_by_id[item] for item in theory_ids if item in hypotheses_by_id and hypotheses_by_id[item].status in {"accepted", "weak"}]
    if not matched:
        return 0.0
    score = sum(hypothesis.confidence for hypothesis in matched) / len(matched)
    accepted_bonus = min(0.18, sum(1 for hypothesis in matched if hypothesis.status == "accepted") * 0.06)
    return round(clamp(score + accepted_bonus), 3)


def attach_theory_grounding_to_value_hypotheses(
    value_hypotheses: list[ValueHypothesisCandidate],
    theory_hypotheses: list[TheoryGroundedHypothesis],
) -> list[ValueHypothesisCandidate]:
    by_id = {hypothesis.hypothesis_id: hypothesis for hypothesis in theory_hypotheses}
    for candidate in value_hypotheses:
        theory_ids = theory_hypothesis_ids_for_observations(candidate.supporting_observation_ids, theory_hypotheses)
        candidate.theory_grounded_hypothesis_ids = theory_ids
        score = theory_grounding_score_for_hypotheses(theory_ids, by_id)
        candidate.confidence_components["theory_grounding_score"] = score
        if theory_ids:
            candidate.confidence = round(clamp(candidate.confidence + score * 0.04), 3)
    return value_hypotheses
