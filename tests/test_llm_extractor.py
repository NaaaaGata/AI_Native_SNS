from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.llm import MissingLLMAPIKeyError, MockLLMProvider, create_llm_provider
from src.main import extract_branch_observations, main, read_json, read_jsonl, write_jsonl
from src.models import Chunk


def sample_chunk(text: str = "透明性を守りながら、判断の根拠を説明できる設計にしたい。") -> Chunk:
    return Chunk(
        chunk_id="chunk_llm_test",
        document_id="doc_llm_test",
        source_type="notion",
        text=text,
        start_offset=0,
        end_offset=len(text),
        timestamp="2024-01-01T00:00:00+00:00",
        speaker="user",
        metadata={
            "title": "LLM extractor test",
            "source_path": "/private/raw/export.md",
            "unused": "this should not be sent",
        },
    )


def valid_payload(evidence: str = "透明性を守りながら、判断の根拠を説明できる設計にしたい。") -> dict:
    return {
        "observations": [
            {
                "entity": "設計",
                "aspect": "透明性",
                "action": "build_or_design",
                "verb": "設計する",
                "stance": "aspirational",
                "emotion": ["need_for_integrity"],
                "evidence_text": evidence,
                "confidence": 0.82,
                "mode": "product_design",
            }
        ]
    }


class CapturingProvider(MockLLMProvider):
    def __init__(self) -> None:
        super().__init__(payload=valid_payload())
        self.seen_chunk_text = ""
        self.seen_metadata: dict = {}

    def extract_observations(self, chunk_text: str, metadata: dict) -> dict:
        self.seen_chunk_text = chunk_text
        self.seen_metadata = metadata
        return super().extract_observations(chunk_text, metadata)


class LLMExtractorTest(unittest.TestCase):
    def _write_chunks(self, out: Path, chunk: Chunk | None = None) -> None:
        write_jsonl(out / "chunks.jsonl", [chunk or sample_chunk()])

    def test_mock_provider_accepts_evidence_in_chunk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self._write_chunks(out)
            provider = MockLLMProvider(payload=valid_payload())

            observations, arguments = extract_branch_observations(
                out,
                out,
                extractor_name="llm",
                llm_provider_name="mock",
                llm_provider=provider,
            )
            stats = read_json(out / "extraction_stats.json")

            self.assertEqual(len(observations), 1)
            self.assertEqual(len(arguments), 1)
            self.assertEqual(stats["llm_provider_used"], "mock")
            self.assertTrue(stats["llm_extractor_used"])
            self.assertFalse(stats["external_llm_api_used"])
            self.assertEqual(stats["llm_observation_count"], 1)
            self.assertEqual(stats["accepted_llm_observation_count"], 1)
            self.assertEqual(stats["rejected_llm_observation_count"], 0)

    def test_hallucinated_evidence_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self._write_chunks(out)
            provider = MockLLMProvider(payload=valid_payload("chunkには存在しない根拠文です。"))

            observations, _ = extract_branch_observations(
                out,
                out,
                extractor_name="llm",
                llm_provider_name="mock",
                llm_provider=provider,
            )
            stats = read_json(out / "extraction_stats.json")

            self.assertEqual(observations, [])
            self.assertEqual(stats["llm_observation_count"], 1)
            self.assertEqual(stats["accepted_llm_observation_count"], 0)
            self.assertEqual(stats["rejected_llm_observation_count"], 1)
            self.assertEqual(stats["hallucinated_evidence_count"], 1)

    def test_invalid_json_is_counted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self._write_chunks(out)
            provider = MockLLMProvider(payload="not json")

            observations, _ = extract_branch_observations(
                out,
                out,
                extractor_name="llm",
                llm_provider_name="mock",
                llm_provider=provider,
            )
            stats = read_json(out / "extraction_stats.json")

            self.assertEqual(observations, [])
            self.assertEqual(stats["invalid_json_count"], 1)
            self.assertEqual(stats["accepted_llm_observation_count"], 0)

    def test_validation_error_is_counted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self._write_chunks(out)
            provider = MockLLMProvider(payload={"observations": [{"entity": "設計"}]})

            observations, _ = extract_branch_observations(
                out,
                out,
                extractor_name="llm",
                llm_provider_name="mock",
                llm_provider=provider,
            )
            stats = read_json(out / "extraction_stats.json")

            self.assertEqual(observations, [])
            self.assertEqual(stats["validation_error_count"], 1)
            self.assertEqual(stats["rejected_llm_observation_count"], 1)

    def test_cli_extract_llm_mock_works_without_external_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self._write_chunks(out)

            result = main(["extract", "--input", str(out), "--output", str(out), "--extractor", "llm", "--llm-provider", "mock"])
            stats = read_json(out / "extraction_stats.json")
            observations = read_jsonl(out / "branch_observations.jsonl")

            self.assertEqual(result, 0)
            self.assertEqual(stats["llm_provider_used"], "mock")
            self.assertFalse(stats["external_llm_api_used"])
            self.assertEqual(len(observations), 1)

    def test_groq_provider_requires_api_key(self) -> None:
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            os.environ.pop("GROQ_API_KEY", None)
            with self.assertRaises(MissingLLMAPIKeyError):
                create_llm_provider("groq")

    def test_llm_input_limits_metadata_and_chunk_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            chunk = sample_chunk("透明性を守りながら、判断の根拠を説明できる設計にしたい。" + "追加文。" * 3000)
            self._write_chunks(out, chunk)
            provider = CapturingProvider()

            extract_branch_observations(
                out,
                out,
                extractor_name="llm",
                llm_provider_name="mock",
                llm_provider=provider,
            )

            self.assertLessEqual(len(provider.seen_chunk_text), 4000)
            self.assertEqual(set(provider.seen_metadata), {"title", "source_type", "speaker", "timestamp"})
            self.assertNotIn("source_path", provider.seen_metadata)


if __name__ == "__main__":
    unittest.main()
