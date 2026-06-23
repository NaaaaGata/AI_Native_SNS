from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any


DEFAULT_TL_WEIGHTS: dict[str, float] = {
    "root_alignment_score": 1.35,
    "core_value_alignment_score": 1.20,
    "project_relevance_score": 1.10,
    "learning_value_score": 0.95,
    "autonomy_support_score": 1.10,
    "practical_value_score": 0.85,
    "preferred_depth_match": 0.70,
    "preferred_format_match": 0.45,
    "novelty_fit": 0.70,
    "evidence_strength": 0.80,
    "anger_loop_risk": -1.15,
    "manipulation_risk": -1.25,
    "shallow_content_penalty": -0.85,
    "repetition_fatigue_penalty": -0.55,
}

ANGER_WORDS = ["怒り", "炎上", "許せない", "最低", "叩", "晒", "悪口", "嫌味", "煽", "論破", "敵"]
MANIPULATION_WORDS = ["絶対", "今すぐ", "知らないと損", "完全終了", "真実", "洗脳", "クリック", "釣り", "バズ"]
TECH_WORDS = ["実装", "コード", "設計", "Python", "SQLite", "Graph", "RAG", "API", "ローカル", "検証"]
DEPTH_WORDS = ["根拠", "理由", "反証", "前提", "比較", "構造", "背景", "なぜ", "設計", "分析"]
AUTONOMY_WORDS = ["自由", "自律", "自己理解", "自己形成", "納得", "選べる", "判断", "非支配"]
SHALLOW_AI_WORDS = ["AIで稼ぐ", "AIだけで", "プロンプトだけ", "爆速", "最強AI", "自動で全部"]


def _contains_any(text: str, words: list[str]) -> bool:
    lower = text.lower()
    for word in words:
        if word.isascii() and len(word) <= 4:
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(word)}(?![A-Za-z0-9_])", text, re.I):
                return True
        elif word.lower() in lower:
            return True
    return False


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[A-Za-z][A-Za-z0-9_+#.-]{1,}|[\u3040-\u30ff\u3400-\u9fff]{2,}", text.lower()))
    for word in ANGER_WORDS + MANIPULATION_WORDS + TECH_WORDS + DEPTH_WORDS + AUTONOMY_WORDS:
        if _contains_any(text, [word]):
            tokens.add(word.lower())
    return tokens


def extract_candidate_features(text: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    metadata = metadata or {}
    length = len(text.strip())
    anger = _contains_any(text, ANGER_WORDS)
    manipulation = _contains_any(text, MANIPULATION_WORDS)
    technical = _contains_any(text, TECH_WORDS)
    depth = _contains_any(text, DEPTH_WORDS)
    autonomy = _contains_any(text, AUTONOMY_WORDS)
    shallow_ai = _contains_any(text, SHALLOW_AI_WORDS) or (_contains_any(text, ["AI"]) and length < 90 and not depth)

    if technical:
        entity = "技術・実装"
        aspect = "技術設計"
        action = "implement_or_explain"
    elif anger:
        entity = "社会・SNS"
        aspect = "怒り/炎上"
        action = "react_or_provoke"
    elif autonomy:
        entity = "自己理解"
        aspect = "自律性"
        action = "reflect_or_support"
    else:
        entity = str(metadata.get("entity") or "未分類候補")
        aspect = str(metadata.get("aspect") or "一般")
        action = "observe"

    if anger and manipulation:
        stance = "provocative"
    elif depth or autonomy:
        stance = "constructive"
    elif shallow_ai:
        stance = "promotional"
    else:
        stance = "neutral"

    depth_label = "deep" if length >= 500 or depth else "medium" if length >= 160 else "shallow"
    fmt = str(metadata.get("format") or ("thread" if "\n" in text.strip() else "short_text"))
    practical_value = 0.65 if technical else 0.45
    if _contains_any(text, ["手順", "コード", "実装", "設定", "検証", "方法"]):
        practical_value += 0.25
    if shallow_ai:
        practical_value -= 0.20

    anger_risk = 0.72 if anger else 0.20
    if "怒り" in text and _contains_any(text, ["構造", "問題", "解決", "抑制", "分析"]):
        anger_risk -= 0.20
    manipulation_risk = 0.70 if manipulation else 0.18
    if shallow_ai:
        manipulation_risk += 0.15

    return {
        "entity": entity,
        "aspect": aspect,
        "action": action,
        "stance": stance,
        "emotion_trigger": ["anger"] if anger else ["curiosity"] if depth else [],
        "intensity": _clamp(0.25 + length / 1600 + (0.25 if anger or manipulation else 0.0)),
        "context": text[:360],
        "topic": str(metadata.get("topic") or aspect),
        "depth": depth_label,
        "format": fmt,
        "source_type": str(metadata.get("source_type") or "tl_candidate"),
        "novelty": float(metadata.get("novelty", 0.55)),
        "controversy_level": _clamp(float(metadata.get("controversy_level", 0.68 if anger else 0.25))),
        "practical_value": _clamp(practical_value),
        "manipulation_risk": _clamp(manipulation_risk),
        "anger_loop_risk": _clamp(anger_risk),
        "shallow_ai_promo": shallow_ai,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _metadata_graph(metadata: dict[str, Any] | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    metadata = metadata or {}
    if "nodes" in metadata:
        return metadata.get("nodes", []), metadata.get("edges", []), metadata.get("insights", []), metadata.get("rules", [])
    graph_dir = Path(metadata.get("graph_dir", "out"))
    return (
        _load_jsonl(graph_dir / "nodes.jsonl"),
        _load_jsonl(graph_dir / "edges.jsonl"),
        _load_jsonl(graph_dir / "insights.jsonl"),
        _load_jsonl(graph_dir / "tl_policy_rules.jsonl"),
    )


def match_candidate_to_graph(candidate_features: dict[str, Any], metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    nodes, edges, insights, rules = _metadata_graph(metadata)
    candidate_text = " ".join(str(candidate_features.get(key, "")) for key in ["entity", "aspect", "action", "stance", "topic", "context"])
    candidate_tokens = _tokenize(candidate_text)

    matched_nodes: list[dict[str, Any]] = []
    for node in nodes:
        node_text = " ".join([str(node.get("label", "")), str(node.get("description", "")), json.dumps(node.get("metadata", {}), ensure_ascii=False)])
        node_tokens = _tokenize(node_text)
        if not node_tokens:
            continue
        overlap = len(candidate_tokens & node_tokens) / max(1, min(len(candidate_tokens), len(node_tokens)))
        if overlap >= 0.12:
            matched = dict(node)
            matched["match_score"] = round(_clamp(overlap), 3)
            matched_nodes.append(matched)
    matched_nodes.sort(key=lambda row: (row.get("match_score", 0), row.get("confidence", 0)), reverse=True)

    matched_node_ids = {node["node_id"] for node in matched_nodes[:40] if "node_id" in node}
    matched_insights = [
        insight
        for insight in insights
        if matched_node_ids & set(insight.get("root_node_ids", []) + insight.get("supporting_node_ids", []))
    ]
    matched_rules = []
    for rule in rules:
        condition = rule.get("condition", {})
        patterns = condition.get("match_any_patterns", [])
        if _contains_any(candidate_text, patterns):
            matched_rules.append(rule)

    adjacency = {}
    for edge in edges:
        if edge.get("is_main_dag_edge"):
            adjacency.setdefault(edge.get("from_node_id"), []).append(edge.get("to_node_id"))
    supporting_paths: list[list[str]] = []
    roots = [node for node in matched_nodes if node.get("node_type") == "RootPrinciple"]
    for root in roots[:3]:
        path = [root.get("node_id")]
        current = root.get("node_id")
        seen = set(path)
        for _ in range(7):
            children = [child for child in adjacency.get(current, []) if child not in seen]
            if not children:
                break
            current = children[0]
            seen.add(current)
            path.append(current)
        supporting_paths.append(path)

    return {
        "matched_nodes": matched_nodes[:20],
        "matched_insights": matched_insights[:10],
        "matched_rules": matched_rules[:10],
        "supporting_graph_paths": supporting_paths,
    }


def compute_feature_scores(
    candidate_features: dict[str, Any],
    graph_matches: dict[str, Any] | None = None,
) -> dict[str, float]:
    graph_matches = graph_matches or {}
    matched_nodes = graph_matches.get("matched_nodes", [])
    root_matches = [node for node in matched_nodes if node.get("node_type") == "RootPrinciple"]
    core_matches = [node for node in matched_nodes if node.get("node_type") == "CoreValue"]
    project_matches = [node for node in matched_nodes if node.get("node_type") in {"Project", "Strategy", "Goal"}]
    depth = candidate_features.get("depth")
    practical = float(candidate_features.get("practical_value", 0.0))
    anger = float(candidate_features.get("anger_loop_risk", 0.0))
    manipulation = float(candidate_features.get("manipulation_risk", 0.0))

    learning_value = 0.65 if candidate_features.get("action") in {"implement_or_explain", "reflect_or_support"} else 0.35
    if depth == "deep":
        learning_value += 0.20
    if candidate_features.get("shallow_ai_promo"):
        learning_value -= 0.20

    feature_scores = {
        "root_alignment_score": _clamp(max([node.get("match_score", 0.0) for node in root_matches] or [0.0])),
        "core_value_alignment_score": _clamp(max([node.get("match_score", 0.0) for node in core_matches] or [0.0])),
        "project_relevance_score": _clamp(max([node.get("match_score", 0.0) for node in project_matches] or [0.0]) + (0.20 if _contains_any(candidate_features.get("context", ""), TECH_WORDS) else 0.0)),
        "learning_value_score": _clamp(learning_value),
        "autonomy_support_score": _clamp(0.75 if _contains_any(candidate_features.get("context", ""), AUTONOMY_WORDS) else 0.35),
        "practical_value_score": _clamp(practical),
        "preferred_depth_match": 0.85 if depth == "deep" else 0.58 if depth == "medium" else 0.22,
        "preferred_format_match": 0.65 if candidate_features.get("format") in {"thread", "article", "long_text"} else 0.45,
        "novelty_fit": _clamp(float(candidate_features.get("novelty", 0.5))),
        "evidence_strength": 0.80 if _contains_any(candidate_features.get("context", ""), DEPTH_WORDS) else 0.35,
        "anger_loop_risk": _clamp(anger),
        "manipulation_risk": _clamp(manipulation),
        "shallow_content_penalty": _clamp(0.82 if candidate_features.get("shallow_ai_promo") or depth == "shallow" and practical < 0.4 else 0.15),
        "repetition_fatigue_penalty": _clamp(float(candidate_features.get("repetition_fatigue", 0.20))),
    }
    return {key: round(value, 3) for key, value in feature_scores.items()}


def score_tl_candidate(
    candidate_features: dict[str, Any],
    feature_scores: dict[str, float] | None = None,
    weights: dict[str, float] | None = None,
) -> float:
    """Score a TL candidate using the candidate features, not only external scores."""

    active_weights = dict(DEFAULT_TL_WEIGHTS)
    if weights:
        active_weights.update(weights)
    if feature_scores is None:
        feature_scores = compute_feature_scores(candidate_features)

    weighted = sum(feature_scores.get(name, 0.0) * weight for name, weight in active_weights.items())
    # Candidate-level direct modifiers keep risks effective even when callers
    # pass partial feature_scores.
    weighted += float(candidate_features.get("practical_value", 0.0)) * 0.25
    weighted -= float(candidate_features.get("anger_loop_risk", 0.0)) * 0.30
    weighted -= float(candidate_features.get("manipulation_risk", 0.0)) * 0.30
    return round(weighted, 3)


def choose_display_mode(final_score: float, candidate_features: dict[str, Any], feature_scores: dict[str, float]) -> str:
    if candidate_features.get("manipulation_risk", 0.0) >= 0.80 or feature_scores.get("shallow_content_penalty", 0.0) >= 0.85:
        return "hide"
    if feature_scores.get("anger_loop_risk", 0.0) >= 0.68 and final_score < 1.8:
        return "downrank"
    if feature_scores.get("root_alignment_score", 0.0) >= 0.25 and feature_scores.get("evidence_strength", 0.0) >= 0.65:
        return "background_context"
    if final_score >= 3.0:
        return "boost"
    if final_score <= 0.6:
        return "downrank"
    if candidate_features.get("depth") == "shallow" and candidate_features.get("controversy_level", 0.0) > 0.55:
        return "summarize"
    return "normal"


def evaluate_tl_candidate(text: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    candidate_observation = extract_candidate_features(text, metadata)
    graph_matches = match_candidate_to_graph(candidate_observation, metadata)
    feature_scores = compute_feature_scores(candidate_observation, graph_matches)
    final_score = score_tl_candidate(candidate_observation, feature_scores, (metadata or {}).get("weights"))
    display_mode = choose_display_mode(final_score, candidate_observation, feature_scores)

    reasons = []
    if feature_scores["project_relevance_score"] >= 0.55:
        reasons.append("project relevance is high")
    if feature_scores["anger_loop_risk"] >= 0.65:
        reasons.append("anger loop risk is high")
    if feature_scores["shallow_content_penalty"] >= 0.65:
        reasons.append("content appears shallow or promotional")
    if feature_scores["evidence_strength"] >= 0.65:
        reasons.append("candidate contains reasons/background")
    reason = "; ".join(reasons) or "candidate scored by graph alignment and risk features"

    return {
        "candidate_observation": candidate_observation,
        "matched_nodes": graph_matches["matched_nodes"],
        "matched_insights": graph_matches["matched_insights"],
        "feature_scores": feature_scores,
        "final_score": final_score,
        "recommended_display_mode": display_mode,
        "reason": reason,
        "supporting_graph_paths": graph_matches["supporting_graph_paths"],
    }
