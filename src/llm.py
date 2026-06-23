from __future__ import annotations

import json
import os
import re
from typing import Any

import requests


DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class LLMProviderError(RuntimeError):
    pass


class MissingLLMAPIKeyError(LLMProviderError):
    pass


class LLMInvalidJSONError(LLMProviderError):
    pass


class LLMProvider:
    name = "base"
    model = ""
    external_api = False

    def extract_observations(self, chunk_text: str, metadata: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def extract_value_axis(self, cluster_payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def infer_theory_grounding(self, cluster_payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


def parse_json_payload(text: str) -> dict[str, Any]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMInvalidJSONError(f"LLM response was not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise LLMInvalidJSONError("LLM response JSON must be an object")
    return payload


def first_evidence_snippet(text: str, limit: int = 180) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""
    parts = re.split(r"(?<=[。！？!?])\s*", cleaned)
    snippet = next((part.strip() for part in parts if len(part.strip()) >= 6), cleaned)
    return snippet[:limit].strip()


class MockLLMProvider(LLMProvider):
    name = "mock"
    external_api = False

    def __init__(self, payload: dict[str, Any] | str | None = None, model: str | None = None) -> None:
        self.payload = payload
        self.model = model or "mock-llm-json-v1"

    def extract_observations(self, chunk_text: str, metadata: dict[str, Any]) -> dict[str, Any]:
        if isinstance(self.payload, str):
            return parse_json_payload(self.payload)
        if isinstance(self.payload, dict):
            return self.payload
        evidence = first_evidence_snippet(chunk_text)
        return {
            "observations": [
                {
                    "entity": metadata.get("title") or "記録された関心",
                    "aspect": "LLM抽出",
                    "action": "observe_or_reflect",
                    "verb": "観察する / 振り返る",
                    "stance": "mixed",
                    "emotion": ["reflective_interest"],
                    "evidence_text": evidence,
                    "confidence": 0.74,
                    "mode": "other",
                }
            ]
        }

    def extract_value_axis(self, cluster_payload: dict[str, Any]) -> dict[str, Any]:
        if isinstance(self.payload, str):
            return parse_json_payload(self.payload)
        if isinstance(self.payload, dict) and "label" in self.payload:
            return self.payload
        evidence = ""
        for item in cluster_payload.get("evidence_texts", []):
            if isinstance(item, str) and item.strip():
                evidence = item.strip()
                break
        return {
            "label": "mock value axis",
            "description": "Mock provider generated this value axis from cluster evidence.",
            "supporting_evidence_texts": [evidence] if evidence else [],
            "confidence": 0.72,
        }

    def infer_theory_grounding(self, cluster_payload: dict[str, Any]) -> dict[str, Any]:
        if isinstance(self.payload, str):
            return parse_json_payload(self.payload)
        if isinstance(self.payload, dict) and any(key in self.payload for key in ["codes", "themes", "construct_mappings", "hypotheses"]):
            return self.payload
        evidence = ""
        for item in cluster_payload.get("observations", []):
            if isinstance(item, dict) and item.get("evidence_text"):
                evidence = str(item["evidence_text"])
                break
        return {
            "codes": [
                {
                    "label": "mock qualitative code",
                    "description": "Mock code from evidence.",
                    "supporting_evidence_texts": [evidence] if evidence else [],
                    "confidence": 0.72,
                }
            ],
            "themes": [
                {
                    "label": "mock theme",
                    "description": "Mock theme from code.",
                    "supporting_code_labels": ["mock qualitative code"],
                    "supporting_evidence_texts": [evidence] if evidence else [],
                    "confidence": 0.70,
                }
            ],
            "construct_mappings": [
                {
                    "theme_label": "mock theme",
                    "framework": "self_determination_theory",
                    "construct": "unknown",
                    "explanation": "Mock mapping.",
                    "supporting_evidence_texts": [evidence] if evidence else [],
                    "confidence": 0.60,
                }
            ],
            "hypotheses": [
                {
                    "claim": "mock theory-grounded hypothesis",
                    "description": "Mock hypothesis from evidence.",
                    "supporting_theme_labels": ["mock theme"],
                    "frameworks": ["self_determination_theory"],
                    "constructs": ["unknown"],
                    "supporting_evidence_texts": [evidence] if evidence else [],
                    "confidence": 0.55,
                }
            ],
        }


class GroqLLMProvider(LLMProvider):
    name = "groq"
    external_api = True

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: int = 45) -> None:
        self.model = model or os.environ.get("GROQ_LLM_MODEL") or DEFAULT_GROQ_MODEL
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        self.timeout = timeout
        if not self.api_key:
            raise MissingLLMAPIKeyError("GROQ_API_KEY is required when --llm-provider groq is selected")

    def extract_observations(self, chunk_text: str, metadata: dict[str, Any]) -> dict[str, Any]:
        system_prompt = (
            "You extract grounded personal knowledge graph observations. "
            "Return JSON only. Do not include markdown. "
            "Every evidence_text must be an exact substring from the provided chunk text. "
            "If there is no grounded observation, return {\"observations\": []}."
        )
        user_payload = {
            "metadata": metadata,
            "chunk_text": chunk_text,
            "schema": {
                "observations": [
                    {
                        "entity": "short subject",
                        "aspect": "short aspect",
                        "action": "observe_or_reflect | build_or_design | aspire_or_request | structure_or_explain",
                        "verb": "natural language verb",
                        "stance": "positive | negative | critical | mixed | uncertain | aspirational",
                        "emotion": ["short emotion labels"],
                        "evidence_text": "exact substring from chunk_text",
                        "confidence": 0.0,
                        "mode": "work | learning | product_design | philosophical | other",
                    }
                ]
            },
        }
        response = requests.post(
            f"{GROQ_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
                "temperature": 0,
                "response_format": {"type": "json_object"},
            },
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            raise LLMProviderError(f"Groq API error {response.status_code}: {response.text[:300]}")
        payload = response.json()
        try:
            content = payload["choices"][0]["message"]["content"]
        except Exception as exc:
            raise LLMProviderError("Groq API response did not contain choices[0].message.content") from exc
        if not isinstance(content, str):
            raise LLMInvalidJSONError("Groq response content was not a string")
        return parse_json_payload(content)

    def extract_value_axis(self, cluster_payload: dict[str, Any]) -> dict[str, Any]:
        system_prompt = (
            "You name a grounded value-axis candidate for a personal knowledge graph. "
            "Return JSON only. Do not include markdown. "
            "Use only the provided cluster evidence. Do not infer personality traits beyond evidence. "
            "Every supporting_evidence_text must be an exact substring from the provided evidence_texts. "
            "If evidence is insufficient, return a low confidence candidate with an empty label."
        )
        user_payload = {
            "cluster": cluster_payload,
            "schema": {
                "label": "short abstract value-axis label",
                "description": "brief evidence-grounded description",
                "supporting_evidence_texts": ["exact evidence_text substring"],
                "confidence": 0.0,
            },
        }
        response = requests.post(
            f"{GROQ_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
                "temperature": 0,
                "response_format": {"type": "json_object"},
            },
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            raise LLMProviderError(f"Groq API error {response.status_code}: {response.text[:300]}")
        payload = response.json()
        try:
            content = payload["choices"][0]["message"]["content"]
        except Exception as exc:
            raise LLMProviderError("Groq API response did not contain choices[0].message.content") from exc
        if not isinstance(content, str):
            raise LLMInvalidJSONError("Groq response content was not a string")
        return parse_json_payload(content)

    def infer_theory_grounding(self, cluster_payload: dict[str, Any]) -> dict[str, Any]:
        system_prompt = (
            "You assist theory-grounded qualitative inference. Return JSON only. "
            "Do not diagnose, treat, or evaluate personality. "
            "Use only provided evidence. Every supporting_evidence_text must be an exact substring from the provided observation evidence. "
            "You suggest codes, themes, construct mappings, and hypotheses; final acceptance is decided by deterministic validation."
        )
        user_payload = {
            "cluster": cluster_payload,
            "allowed_frameworks": [
                "thematic_analysis",
                "self_determination_theory",
                "schwartz_basic_values",
                "act_values",
            ],
            "allowed_constructs": {
                "self_determination_theory": ["autonomy", "competence", "relatedness", "unknown"],
                "schwartz_basic_values": [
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
                ],
                "act_values": [
                    "valued_direction",
                    "committed_action",
                    "experiential_avoidance",
                    "psychological_flexibility",
                    "unknown",
                ],
            },
            "schema": {
                "codes": [
                    {
                        "label": "qualitative code",
                        "description": "grounded description",
                        "supporting_evidence_texts": ["exact evidence substring"],
                        "confidence": 0.0,
                    }
                ],
                "themes": [
                    {
                        "label": "theme",
                        "description": "grounded theme",
                        "supporting_code_labels": ["qualitative code"],
                        "supporting_evidence_texts": ["exact evidence substring"],
                        "confidence": 0.0,
                    }
                ],
                "construct_mappings": [
                    {
                        "theme_label": "theme",
                        "framework": "self_determination_theory | schwartz_basic_values | act_values",
                        "construct": "allowed construct or unknown",
                        "explanation": "why this mapping may fit",
                        "supporting_evidence_texts": ["exact evidence substring"],
                        "confidence": 0.0,
                    }
                ],
                "hypotheses": [
                    {
                        "claim": "tentative hypothesis, not diagnosis",
                        "description": "evidence-grounded description",
                        "supporting_theme_labels": ["theme"],
                        "frameworks": ["framework ids"],
                        "constructs": ["construct ids"],
                        "supporting_evidence_texts": ["exact evidence substring"],
                        "confidence": 0.0,
                    }
                ],
            },
        }
        response = requests.post(
            f"{GROQ_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
                "temperature": 0,
                "response_format": {"type": "json_object"},
            },
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            raise LLMProviderError(f"Groq API error {response.status_code}: {response.text[:300]}")
        payload = response.json()
        try:
            content = payload["choices"][0]["message"]["content"]
        except Exception as exc:
            raise LLMProviderError("Groq API response did not contain choices[0].message.content") from exc
        if not isinstance(content, str):
            raise LLMInvalidJSONError("Groq response content was not a string")
        return parse_json_payload(content)


def create_llm_provider(provider_name: str = "groq", model: str | None = None) -> LLMProvider:
    provider = (provider_name or "groq").lower()
    if provider == "groq":
        return GroqLLMProvider(model=model)
    if provider == "mock":
        return MockLLMProvider(model=model)
    raise LLMProviderError(f"Unknown LLM provider: {provider_name}")
