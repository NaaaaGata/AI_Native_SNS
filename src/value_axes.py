from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from hashlib import sha1
from typing import Any, Iterable

from .llm import LLMInvalidJSONError, LLMProvider, LLMProviderError
from .models import BranchObservation, ObservationCluster, ValueAxisCandidate


SOURCE_SEED = "seed"
SOURCE_DERIVED_RULE = "derived_rule"
SOURCE_DERIVED_LLM = "derived_llm"
VALUE_AXIS_EVIDENCE_LIMIT = 10


@dataclass
class ValueAxisGenerationResult:
    candidates: list[ValueAxisCandidate]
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


def normalized_evidence(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def evidence_contains(needle: str, haystack: str) -> bool:
    needle_norm = normalized_evidence(needle)
    if not needle_norm:
        return False
    return needle_norm in normalized_evidence(haystack)


def contains_any(text: str, needles: Iterable[str]) -> bool:
    lower = text.lower()
    return any(needle and needle.lower() in lower for needle in needles)


def dominant(values: Iterable[str], limit: int = 5) -> list[str]:
    return [value for value, _ in Counter(value for value in values if value).most_common(limit)]


def score_seed_axis(text: str, words: list[str]) -> float:
    if not text:
        return 0.0
    hits = sum(1 for word in words if contains_any(text, [word]))
    return clamp(hits / max(3, min(len(words), 8)))


def infer_seed_values(text: str, seed_axes: list[dict[str, Any]], limit: int = 3) -> list[str]:
    scored: list[tuple[float, str]] = []
    for axis in seed_axes:
        score = score_seed_axis(text, list(axis.get("keywords", [])))
        if score > 0:
            scored.append((score, str(axis.get("label", ""))))
    scored.sort(reverse=True)
    return [label for _, label in scored[:limit] if label]


DATA_DERIVED_VALUE_STOPWORDS = {
    "こと",
    "もの",
    "ため",
    "これ",
    "それ",
    "ここ",
    "自分",
    "問題",
    "記録",
    "関心",
}
DATA_DERIVED_VALUE_NOISY_FRAGMENTS = ["とき", "みたい", "それ以外", "入力", "出力", "コード", "エラー", "ファイル"]


RULE_VALUE_AXIS_PATTERNS: list[dict[str, Any]] = [
    {
        "label": "他者への配慮",
        "description": "他者に迷惑や負担を押しつけないように関係を扱おうとする価値軸。",
        "needles": ["迷惑をかけたくない", "負担を押しつけたくない", "負担をかけたくない", "相手に負担", "家族に迷惑"],
        "keywords": ["家族", "相手", "迷惑", "負担", "押しつけ"],
    },
    {
        "label": "責任感",
        "description": "自分の行為が他者や場に与える影響を引き受けようとする価値軸。",
        "needles": ["責任", "迷惑をかけたくない", "放置したくない", "引き受けたい"],
        "keywords": ["責任", "迷惑", "引き受け", "放置"],
    },
    {
        "label": "納得に基づく選択",
        "description": "外から流されるのではなく、自分で納得して選ぼうとする価値軸。",
        "needles": ["納得して選びたい", "自分で納得", "自分で選びたい", "納得して決めたい"],
        "keywords": ["納得", "選びたい", "決めたい", "自分で"],
    },
    {
        "label": "外部評価からの自律",
        "description": "短期的な数字や外部評価に振り回されずに判断を保とうとする価値軸。",
        "needles": ["数字に振り回されたくない", "短期的な数字", "外部評価に振り回", "評価に振り回"],
        "keywords": ["数字", "短期", "外部評価", "評価", "振り回"],
    },
    {
        "label": "根拠への誠実さ",
        "description": "根拠がないまま断定せず、確かめられる理由に誠実であろうとする価値軸。",
        "needles": ["根拠がないまま断定したくない", "根拠なく断定", "根拠がないまま", "断定したくない"],
        "keywords": ["根拠", "断定", "誠実", "理由", "検証"],
    },
    {
        "label": "実践を通じた理解",
        "description": "作ることや試すことを通じて理解を深めようとする価値軸。",
        "needles": ["作ることで理解したい", "実践を通じて理解", "作って理解", "手を動かして理解"],
        "keywords": ["作る", "実践", "理解", "手を動か"],
    },
]


def extract_textual_value_axis_label(text: str) -> str:
    candidates: list[str] = []
    patterns = [
        r"([一-龥ぁ-んァ-ンA-Za-z0-9・ー]{2,24}(?:性|観|力|感|基準|姿勢|自由|判断|納得|創造|関係|理解|形成|探究))",
        r"(?:価値|大事|重要|守りたい|軸|基準)[はとして、:：\s]*([一-龥ぁ-んァ-ンA-Za-z0-9・ー]{2,24})",
        r"([一-龥ぁ-んァ-ンA-Za-z0-9・ー]{2,16})を(?:守り|保ち|大事に|重視)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            candidate = re.sub(r"^[のをにがは、。:：\s]+|[のをにがは、。:：\s]+$", "", match.group(1))
            if len(candidate) < 2 or candidate in DATA_DERIVED_VALUE_STOPWORDS:
                continue
            if len(candidate) > 14:
                continue
            if any(stop in candidate for stop in ["http", "json", "python", "sqlite", "```"] + DATA_DERIVED_VALUE_NOISY_FRAGMENTS):
                continue
            candidates.append(candidate)
    if not candidates:
        return ""
    return Counter(candidates).most_common(1)[0][0]


def seed_value_axis_candidates(seed_axes: list[dict[str, Any]]) -> list[ValueAxisCandidate]:
    return [
        ValueAxisCandidate(
            axis_id=stable_id("axis", SOURCE_SEED, axis["label"]),
            label=axis["label"],
            description="VALUE_AXES seedから作った初期ValueAxisCandidate。data-derivedではない。",
            keywords=list(axis["keywords"]),
            source=SOURCE_SEED,
            confidence=0.62,
            status=SOURCE_SEED,
        )
        for axis in seed_axes
    ]


def candidate_text(cluster: ObservationCluster, members: list[BranchObservation], limit: int = 10) -> str:
    return " ".join(
        [
            cluster.cluster_claim,
            cluster.common_problem,
            cluster.common_desire,
            cluster.possible_motive,
            cluster.label,
            cluster.summary,
        ]
        + [obs.evidence_text for obs in members[:limit]]
    )


def rule_match_score(rule: dict[str, Any], text: str) -> float:
    needle_hits = sum(1 for needle in rule["needles"] if needle in text)
    keyword_hits = sum(1 for keyword in rule["keywords"] if keyword in text)
    return needle_hits * 1.0 + min(1.0, keyword_hits / max(2, len(rule["keywords"]) / 2))


def support_for_rule(rule: dict[str, Any], members: list[BranchObservation]) -> list[BranchObservation]:
    support = []
    for obs in members:
        text = obs.evidence_text
        if any(needle in text for needle in rule["needles"]) or sum(1 for keyword in rule["keywords"] if keyword in text) >= 2:
            support.append(obs)
    return support


def extract_rule_based_value_axis(cluster: ObservationCluster, members: list[BranchObservation]) -> ValueAxisCandidate | None:
    if not members:
        return None
    text = candidate_text(cluster, members)
    scored_rules = sorted(
        ((rule_match_score(rule, text), rule) for rule in RULE_VALUE_AXIS_PATTERNS),
        key=lambda row: row[0],
        reverse=True,
    )
    label = ""
    description = ""
    keywords: list[str] = []
    support: list[BranchObservation] = []
    matched_explicit_rule = False
    if scored_rules and scored_rules[0][0] >= 1.0:
        rule = scored_rules[0][1]
        label = str(rule["label"])
        description = str(rule["description"])
        keywords = list(rule["keywords"])
        support = support_for_rule(rule, members) or members[:2]
        matched_explicit_rule = True
    else:
        textual_label = extract_textual_value_axis_label(text)
        if not textual_label:
            return None
        label = textual_label
        description = "cluster evidenceから抽出したdata-derived ValueAxisCandidate。明示的な価値パターンではないためneeds review。"
        keywords = dominant(cluster.dominant_aspects[:3] + cluster.dominant_entities[:3] + [textual_label], limit=8)
        support = [obs for obs in members if textual_label in obs.evidence_text] or members[:2]

    evidence_quality = round(sum(obs.evidence_quality_score for obs in support) / max(1, len(support)), 3)
    confidence_raw = clamp(
        0.26
        + min(0.20, len(support) * 0.08)
        + min(0.16, len({obs.chunk_id for obs in support}) * 0.04)
        + evidence_quality * 0.38
    )
    if not matched_explicit_rule:
        confidence_raw = min(confidence_raw, 0.44)
    confidence = round(
        clamp(
            confidence_raw
        ),
        3,
    )
    status = "accepted" if matched_explicit_rule and confidence >= 0.50 and support else "weak" if support else "rejected"
    rejection_reason = (
        ""
        if status == "accepted"
        else "needs_review_textual_axis" if support and not matched_explicit_rule else "low_axis_confidence" if support else "insufficient_evidence"
    )
    return ValueAxisCandidate(
        axis_id=stable_id("axis", SOURCE_DERIVED_RULE, label, cluster.cluster_id),
        label=label,
        description=description,
        keywords=keywords,
        source=SOURCE_DERIVED_RULE,
        supporting_cluster_ids=[cluster.cluster_id],
        supporting_observation_ids=[obs.observation_id for obs in support[:80]],
        evidence_quality_score=evidence_quality,
        confidence=confidence,
        status=status,
        rejection_reason=rejection_reason,
    )


def cluster_payload_for_llm(cluster: ObservationCluster, members: list[BranchObservation]) -> dict[str, Any]:
    evidence_texts = [short_text(obs.evidence_text, 360) for obs in members[:VALUE_AXIS_EVIDENCE_LIMIT] if obs.evidence_text]
    return {
        "cluster_label": cluster.label,
        "cluster_summary": cluster.summary,
        "cluster_claim": cluster.cluster_claim,
        "common_problem": cluster.common_problem,
        "common_desire": cluster.common_desire,
        "evidence_texts": evidence_texts,
    }


def validate_llm_value_axis_payload(
    payload: dict[str, Any],
    cluster: ObservationCluster,
    members: list[BranchObservation],
) -> tuple[ValueAxisCandidate, int]:
    label = str(payload.get("label") or "").strip()
    description = str(payload.get("description") or "").strip()
    support_texts_raw = payload.get("supporting_evidence_texts")
    try:
        confidence = clamp(float(payload.get("confidence", 0.0)))
    except Exception:
        confidence = 0.0
    if not isinstance(support_texts_raw, list):
        support_texts: list[str] = []
    else:
        support_texts = [str(text).strip() for text in support_texts_raw if str(text).strip()]

    validation_fail_count = 0
    support: list[BranchObservation] = []
    for evidence_text in support_texts:
        matching = [obs for obs in members if evidence_contains(evidence_text, obs.evidence_text)]
        if not matching:
            validation_fail_count += 1
            continue
        support.extend(matching)
    support = list(dict((obs.observation_id, obs) for obs in support).values())

    rejection_reasons: list[str] = []
    if not label:
        rejection_reasons.append("empty_label")
        label = "insufficient_evidence"
        validation_fail_count += 1
    if not support:
        rejection_reasons.append("supporting_evidence_not_found")
        validation_fail_count += 1
    if confidence < 0.45:
        rejection_reasons.append("low_axis_confidence")

    evidence_quality = round(sum(obs.evidence_quality_score for obs in support) / max(1, len(support)), 3)
    status = "rejected" if any(reason in rejection_reasons for reason in ["empty_label", "supporting_evidence_not_found"]) else "weak" if rejection_reasons else "accepted"
    return (
        ValueAxisCandidate(
            axis_id=stable_id("axis", SOURCE_DERIVED_LLM, label, cluster.cluster_id),
            label=short_text(label, 80),
            description=description or "LLMがcluster evidenceから命名したdata-derived ValueAxisCandidate。",
            keywords=dominant(re.findall(r"[\u3040-\u30ff\u3400-\u9fff]{2,}|[A-Za-z][A-Za-z0-9_+#.-]{1,}", label), limit=8),
            source=SOURCE_DERIVED_LLM,
            supporting_cluster_ids=[cluster.cluster_id],
            supporting_observation_ids=[obs.observation_id for obs in support[:80]],
            evidence_quality_score=evidence_quality,
            confidence=round(confidence, 3),
            status=status,
            rejection_reason=", ".join(rejection_reasons),
        ),
        validation_fail_count,
    )


def extract_llm_value_axis(
    cluster: ObservationCluster,
    members: list[BranchObservation],
    provider: LLMProvider,
) -> ValueAxisCandidate | None:
    candidate, _ = extract_llm_value_axis_with_validation(cluster, members, provider)
    return candidate


def extract_llm_value_axis_with_validation(
    cluster: ObservationCluster,
    members: list[BranchObservation],
    provider: LLMProvider,
) -> tuple[ValueAxisCandidate | None, int]:
    if not members:
        return None, 0
    try:
        payload = provider.extract_value_axis(cluster_payload_for_llm(cluster, members))
    except (LLMInvalidJSONError, LLMProviderError):
        return (
            ValueAxisCandidate(
                axis_id=stable_id("axis", SOURCE_DERIVED_LLM, "invalid_json", cluster.cluster_id),
                label="insufficient_evidence",
                description="LLM value axis output could not be validated as JSON.",
                source=SOURCE_DERIVED_LLM,
                supporting_cluster_ids=[cluster.cluster_id],
                confidence=0.0,
                status="rejected",
                rejection_reason="llm_invalid_json",
            ),
            1,
        )
    if not isinstance(payload, dict):
        return None, 1
    return validate_llm_value_axis_payload(payload, cluster, members)


def merge_axis_candidates(candidates: list[ValueAxisCandidate]) -> list[ValueAxisCandidate]:
    merged: dict[tuple[str, str], ValueAxisCandidate] = {}
    for candidate in candidates:
        key = (candidate.source, candidate.label)
        if key not in merged:
            merged[key] = candidate
            continue
        existing = merged[key]
        cluster_ids = list(dict.fromkeys(existing.supporting_cluster_ids + candidate.supporting_cluster_ids))
        observation_ids = list(dict.fromkeys(existing.supporting_observation_ids + candidate.supporting_observation_ids))
        confidence = max(existing.confidence, candidate.confidence)
        evidence_quality = max(existing.evidence_quality_score, candidate.evidence_quality_score)
        status_order = {"accepted": 3, "seed": 3, "weak": 2, "rejected": 1}
        status = existing.status if status_order.get(existing.status, 0) >= status_order.get(candidate.status, 0) else candidate.status
        reasons = [existing.rejection_reason, candidate.rejection_reason]
        existing.supporting_cluster_ids = cluster_ids
        existing.supporting_observation_ids = observation_ids[:240]
        existing.confidence = round(confidence, 3)
        existing.evidence_quality_score = round(evidence_quality, 3)
        existing.status = status
        existing.rejection_reason = ", ".join(dict.fromkeys(reason for reason in reasons if reason))
    return list(merged.values())


def value_axis_stats(
    *,
    candidates: list[ValueAxisCandidate],
    provider_requested: str,
    provider_used: str,
    validation_fail_count: int,
) -> dict[str, Any]:
    return {
        "value_axis_provider_requested": provider_requested,
        "value_axis_provider_used": provider_used,
        "seed_value_axis_count": sum(1 for candidate in candidates if candidate.source == SOURCE_SEED),
        "derived_rule_value_axis_count": sum(1 for candidate in candidates if candidate.source == SOURCE_DERIVED_RULE),
        "derived_llm_value_axis_count": sum(1 for candidate in candidates if candidate.source == SOURCE_DERIVED_LLM),
        "weak_value_axis_count": sum(1 for candidate in candidates if candidate.status == "weak"),
        "rejected_value_axis_count": sum(1 for candidate in candidates if candidate.status == "rejected"),
        "value_axis_evidence_validation_fail_count": validation_fail_count,
    }


def generate_value_axis_candidates(
    clusters: list[ObservationCluster],
    observations: list[BranchObservation],
    *,
    seed_axes: list[dict[str, Any]],
    evidence_quality_threshold: float,
    value_axis_provider: str = "rule",
    llm_provider: LLMProvider | None = None,
) -> ValueAxisGenerationResult:
    observations_by_id = {obs.observation_id: obs for obs in observations}
    candidates = seed_value_axis_candidates(seed_axes)
    seed_labels = {candidate.label for candidate in candidates}
    validation_fail_count = 0
    provider_requested = value_axis_provider
    provider_used = "rule"
    derived: list[ValueAxisCandidate] = []

    for cluster in clusters:
        members = [
            observations_by_id[obs_id]
            for obs_id in cluster.observation_ids
            if obs_id in observations_by_id
            and observations_by_id[obs_id].evidence_quality_score >= evidence_quality_threshold
            and observations_by_id[obs_id].noise_score <= 0.35
        ]
        if not members:
            continue
        if value_axis_provider == "rule":
            candidate = extract_rule_based_value_axis(cluster, members)
        elif value_axis_provider in {"llm", "mock"}:
            if llm_provider is None:
                continue
            provider_used = llm_provider.name
            candidate, fail_count = extract_llm_value_axis_with_validation(cluster, members, llm_provider)
            validation_fail_count += fail_count
        else:
            candidate = None
        if candidate is None:
            continue
        if candidate.label in seed_labels and candidate.source != SOURCE_DERIVED_LLM:
            continue
        derived.append(candidate)

    candidates.extend(merge_axis_candidates(derived))
    candidates = sorted(
        candidates,
        key=lambda item: (
            item.source == SOURCE_DERIVED_LLM,
            item.source == SOURCE_DERIVED_RULE,
            item.status == "accepted",
            item.confidence,
        ),
        reverse=True,
    )
    return ValueAxisGenerationResult(
        candidates=candidates,
        stats=value_axis_stats(
            candidates=candidates,
            provider_requested=provider_requested,
            provider_used=provider_used,
            validation_fail_count=validation_fail_count,
        ),
    )
