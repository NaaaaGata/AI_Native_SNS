from __future__ import annotations

import inspect
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from src.llm import MissingLLMAPIKeyError
from src.main import build_parser, cluster_observations, create_extractor, read_json, run_pipeline


STALE_DEFAULT_DUMMY_PATTERNS = [
    "default dummy",
    "default is dummy",
    "default provider is dummy",
    "default embedding provider is dummy",
    "default=`dummy`",
    "default = `dummy`",
    "デフォルトは `dummy`",
    "デフォルトproviderは `dummy`",
    "デフォルト provider は dummy",
]


def normalized_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


class ReportDriftTest(unittest.TestCase):
    def _run_default_pipeline(self, tmp: str) -> tuple[Path, Path]:
        repo = Path(__file__).resolve().parents[1]
        fixture = repo / "tests" / "fixtures" / "raw"
        raw = Path(tmp) / "raw"
        out = Path(tmp) / "out"
        shutil.copytree(fixture, raw)
        run_pipeline(raw, out)
        return repo, out

    def assertNoStaleDefaultDummyText(self, *texts: str) -> None:
        combined = normalized_text("\n".join(texts))
        for pattern in STALE_DEFAULT_DUMMY_PATTERNS:
            self.assertNotIn(pattern.lower(), combined)

    def test_default_pipeline_reports_match_stats_and_readme(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, out = self._run_default_pipeline(tmp)

            readme = (repo / "README.md").read_text(encoding="utf-8")
            technical_report = (out / "technical_report.md").read_text(encoding="utf-8")
            generated_readme = (out / "README_generated.md").read_text(encoding="utf-8")
            embedding_stats = read_json(out / "embedding_stats.json")
            extraction_stats = read_json(out / "extraction_stats.json")

            self.assertEqual(embedding_stats["embedding_provider_requested"], "tfidf")
            self.assertEqual(embedding_stats["embedding_provider_used"], "tfidf")
            self.assertEqual(embedding_stats["embedding_model"], "tfidf-keyword-char-ngram")
            self.assertEqual(embedding_stats["clustering_method"], "tfidf_cosine")
            self.assertFalse(embedding_stats["external_embedding_api_used"])

            self.assertIn("デフォルトproviderは `tfidf`", readme)
            self.assertIn("defaultは最初から `tfidf`", readme)
            self.assertIn(f"- embedding_provider_requested: {embedding_stats['embedding_provider_requested']}", technical_report)
            self.assertIn(f"- embedding_provider_used: {embedding_stats['embedding_provider_used']}", technical_report)
            self.assertIn(f"- embedding_model: {embedding_stats['embedding_model']}", technical_report)
            self.assertIn(f"- clustering_method: {embedding_stats['clustering_method']}", technical_report)
            self.assertIn("- external_embedding_api_used: false", technical_report)

            self.assertIn("テスト・debug専用", readme)
            self.assertIn("dummyはhashのみのdebug/test provider", technical_report)
            self.assertNoStaleDefaultDummyText(readme, technical_report, generated_readme)

            self.assertEqual(extraction_stats["extractor_requested"], "rule")
            self.assertEqual(extraction_stats["extractor_used"], "rule")
            self.assertEqual(extraction_stats["extractor_role"], "fallback_local_only_debug")
            self.assertTrue(extraction_stats["rule_based_extractor_used"])
            self.assertTrue(extraction_stats["rule_based_extractor_marked_as_fallback"])
            self.assertFalse(extraction_stats["llm_extractor_used"])
            self.assertEqual(extraction_stats["llm_provider_requested"], "groq")
            self.assertEqual(extraction_stats["llm_provider_used"], "")
            self.assertFalse(extraction_stats["external_llm_api_used"])
            self.assertEqual(extraction_stats["hallucinated_evidence_count"], 0)

            self.assertIn("RuleBasedExtractorをlocal-only fallback/debug extractor", technical_report)
            self.assertIn("local-only fallback/debug extractor", readme)
            self.assertIn(f"- extractor_requested: {extraction_stats['extractor_requested']}", technical_report)
            self.assertIn(f"- extractor_used: {extraction_stats['extractor_used']}", technical_report)
            self.assertIn(f"- extractor_role: {extraction_stats['extractor_role']}", technical_report)
            self.assertIn("- rule_based_extractor_marked_as_fallback: true", technical_report)
            self.assertIn("- llm_extractor_used: false", technical_report)
            self.assertIn("- llm_provider_requested: groq", technical_report)
            self.assertIn("- external_llm_api_used: false", technical_report)
            self.assertIn("- hallucinated_evidence_count: 0", technical_report)

            self.assertIn("LLMExtractor", readme)
            self.assertIn("Groq", readme)
            self.assertIn("mock", readme)
            self.assertIn("default runは外部APIを使いません", readme)
            self.assertIn("LLM privacy note", technical_report)
            self.assertIn("Groq provider", technical_report)
            self.assertIn("evidence_textがchunk.textに含まれないobservationはreject", technical_report)
            self.assertIn("AGENTS.md alignment gap", technical_report)

    def test_implementation_defaults_are_tfidf_and_rule_fallback(self) -> None:
        self.assertEqual(inspect.signature(run_pipeline).parameters["embedding_provider_name"].default, "tfidf")
        self.assertEqual(inspect.signature(cluster_observations).parameters["embedding_provider_name"].default, "tfidf")

        parser = build_parser()
        run_args = parser.parse_args(["run", "--input", "in", "--output", "out"])
        cluster_args = parser.parse_args(["cluster", "--input", "in", "--output", "out"])

        self.assertEqual(run_args.embedding_provider, "tfidf")
        self.assertEqual(cluster_args.embedding_provider, "tfidf")
        self.assertEqual(run_args.extractor, "rule")
        self.assertEqual(run_args.llm_provider, "groq")

        extractor, stats = create_extractor("rule")
        self.assertEqual(extractor.__class__.__name__, "RuleBasedExtractor")
        self.assertEqual(stats["extractor_role"], "fallback_local_only_debug")
        self.assertTrue(stats["rule_based_extractor_used"])
        self.assertFalse(stats["llm_extractor_used"])

        llm_extractor, llm_stats = create_extractor("llm", llm_provider_name="mock")
        self.assertEqual(llm_extractor.__class__.__name__, "LLMExtractor")
        self.assertTrue(llm_stats["llm_extractor_used"])
        self.assertEqual(llm_stats["llm_provider_used"], "mock")
        self.assertFalse(llm_stats["external_llm_api_used"])

        with self.assertRaises(MissingLLMAPIKeyError):
            create_extractor("llm")


if __name__ == "__main__":
    unittest.main()
