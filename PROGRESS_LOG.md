# PROGRESS_LOG.md

This file records completed work, test results, remaining tasks, and the next resume point.

Every agent should append a short entry after meaningful work.

## Current Resume Point

Start with `NEXT_ACTIONS.md` Task 4: Add Optional LLM Cluster Summarization.

Before coding, read:

1. `AGENTS.md`
2. `ROADMAP.md`
3. `NEXT_ACTIONS.md`
4. `README.md`
5. latest `out/technical_report.md`
6. latest `out/human_readable_report.md`

## 2026-06-24: GitHub Upload Preparation

Work completed:

- Read `AGENTS.md` and confirmed the requested GitHub target: `NaaaaGata/AI_Native_SNS`.
- Added `.gitignore` rules so root raw exports, generated personal outputs, local virtualenvs, and secrets stay out of the public repository.
- Verified staged publish scope excluded root `Chatgpt_Export/`, `Discord_Export/`, `Notion_Export/`, `.venv/`, `out/`, `.DS_Store`, `__pycache__`, and `*.pyc`.
- Included only small synthetic test fixtures under `tests/fixtures/`.
- Pushed `codex/upload-local-mvp` and opened draft PR `https://github.com/NaaaaGata/AI_Native_SNS/pull/1`.
- After user approval to overwrite, fast-forwarded GitHub `main` to the uploaded MVP commit without force-pushing.
- Confirmed PR #1 is merged and remote `main` points at the uploaded MVP.

Tests:

- `.venv/bin/python -m unittest discover -s tests`
- Result: passed, 46 tests in 0.749s locally, 46 tests in 0.382s from the temporary publish checkout, and 46 tests in 0.268s immediately before updating `main`.

Remaining tasks:

- Continue with `NEXT_ACTIONS.md` Task 4 after merge.

Next resume point:

- Begin `NEXT_ACTIONS.md` Task 4: Add Optional LLM Cluster Summarization.

## 2026-06-23: LLM-Assisted Theory-Grounded Inference

Work completed:

- Read `AGENTS.md`, `ROADMAP.md`, `NEXT_ACTIONS.md`, and `PROGRESS_LOG.md`.
- Added Task 3.5 to the task queue, then completed it and removed it from `NEXT_ACTIONS.md`.
- Added qualitative-code, theme-candidate, psychological-construct-mapping, and theory-grounded-hypothesis models.
- Added `src/theory.py` for the explicit pipeline: evidence_text -> qualitative code -> theme -> psychological construct mapping -> theory-grounded value hypothesis -> accepted/weak/rejected.
- Supported `--theory-provider rule|mock|llm`; default remains local-only with the rule provider.
- Added optional Groq/mock LLM theory assistance through existing LLM providers while keeping final acceptance deterministic in code.
- Limited LLM theory input to cluster metadata and capped observation evidence, never raw exports, document paths, or API keys.
- Added construct allowlists for Thematic Analysis, Self-Determination Theory, Schwartz Basic Values, and ACT Values.
- Validated all theory evidence against `BranchObservation.evidence_text`; invalid support is rejected or counted.
- Added JSONL outputs: `qualitative_codes.jsonl`, `theme_candidates.jsonl`, `psychological_construct_mappings.jsonl`, and `theory_grounded_hypotheses.jsonl`.
- Added SQLite export tables for the new theory-grounding records.
- Connected `TheoryGroundedHypothesis` IDs into `ValueHypothesisCandidate` metadata and added `theory_grounding_score` to RootPrinciple confidence components.
- Updated generated reports, README, and ROADMAP with theory-grounding, privacy, and non-diagnostic notes.
- Added `tests/test_theory_inference.py`.

Tests:

- `python3 -m unittest discover -s tests`
- Result: passed, 46 tests in 0.644s.

Remaining tasks:

- Start `NEXT_ACTIONS.md` Task 4.
- Validate theory mappings across broader non-AISNS fixtures.
- Add optional LLM cluster summarization without allowing unsupported claims.

Next resume point:

- Begin `NEXT_ACTIONS.md` Task 4: Add Optional LLM Cluster Summarization.

## 2026-06-23: Improved Data-Derived ValueAxis Extraction

Work completed:

- Read `AGENTS.md`, `ROADMAP.md`, `NEXT_ACTIONS.md`, and `PROGRESS_LOG.md`.
- Added `src/value_axes.py` to separate seed, rule-derived, and LLM-derived value axis extraction.
- Added `derived_rule` extraction from cluster evidence for general patterns such as avoiding burden to others, choosing with納得, resisting short-term numbers, avoiding unsupported assertions, and understanding through practice.
- Added optional `derived_llm` value axis naming through existing LLM providers.
- Added JSON/evidence validation for LLM value axis output.
- Added `--value-axis-provider rule|llm|mock` to `run` and `build-graph`.
- Kept default local-only: default value axis provider remains `rule`.
- Added graph metadata and technical report stats for value axis provider/source/status/evidence validation.
- Improved human report ValueAxisCandidate rows with source, status, confidence, support counts, and rejection reason.
- Updated README and ROADMAP for seed / derived_rule / derived_llm behavior and privacy notes.
- Added `tests/test_value_axes.py`.
- Regenerated latest `out/` graph/report files with `build-graph`, `generate-policy`, and `export`.
- Removed completed Task 3 from `NEXT_ACTIONS.md`.

Tests:

- `python3 -m unittest discover -s tests`
- Result: passed, 37 tests in 0.987s.

Remaining tasks:

- Start `NEXT_ACTIONS.md` Task 4.
- Validate rule-derived value axis quality on broader non-AISNS fixtures.
- Add richer local-first or LLM summarization for cluster themes.

Next resume point:

- Begin `NEXT_ACTIONS.md` Task 4: Add Optional LLM Cluster Summarization.

## 2026-06-23: Groq LLMExtractor Backend

Work completed:

- Read `AGENTS.md`, `ROADMAP.md`, `NEXT_ACTIONS.md`, and `PROGRESS_LOG.md`.
- Added `src/llm.py` with `LLMProvider`, `GroqLLMProvider`, `MockLLMProvider`, and LLM provider errors.
- Enabled `--extractor llm` with `--llm-provider groq|mock` and `--llm-model`.
- Kept default execution local-only: default extractor remains `rule`, default embedding remains `tfidf`.
- Limited LLM input to capped `chunk.text` plus `title`, `source_type`, `speaker`, and `timestamp`.
- Added JSON-only parsing, schema validation, and evidence_text substring validation.
- Added LLM extraction stats for provider/model, external API use, accepted/rejected observations, hallucinated evidence, invalid JSON, and validation errors.
- Updated generated `technical_report.md` logic and README privacy/configuration notes.
- Regenerated latest `out/extraction_stats.json` via `python3 -m src.main extract --input ./out --output ./out --extractor rule`.
- Regenerated latest `out/technical_report.md` via `python3 -m src.main export --input ./out --output ./out`.
- Updated `ROADMAP.md` Phase 4 status.
- Added `tests/test_llm_extractor.py` and updated report drift tests.
- Removed completed Task 2 from `NEXT_ACTIONS.md`.

Tests:

- `python3 -m unittest discover -s tests`
- Result: passed, 30 tests in 0.597s.

Remaining tasks:

- Start `NEXT_ACTIONS.md` Task 3.
- Add local-first LLM provider such as Ollama later if desired.
- Validate Groq output quality with privacy-safe sample data before recommending it beyond experiments.

Next resume point:

- Begin `NEXT_ACTIONS.md` Task 3: Improve Data-Derived ValueAxis Extraction.

## 2026-06-23: Report Drift Tests

Work completed:

- Read `AGENTS.md`, `ROADMAP.md`, `NEXT_ACTIONS.md`, and `PROGRESS_LOG.md`.
- Added report drift tests in `tests/test_report_drift.py`.
- Tested that default pipeline stats and generated `technical_report.md` agree on `tfidf`.
- Tested that README and generated reports do not contain stale "default dummy" style wording.
- Tested that dummy is described as test/debug only.
- Tested that `RuleBasedExtractor` is reported as fallback/local-only/debug.
- Tested that `LLMExtractor` remains interface-only/not implemented and `--extractor llm` raises a clear error.
- Tested that generated `technical_report.md` includes an `AGENTS.md alignment gap`.
- Removed completed Task 1 from `NEXT_ACTIONS.md`.

Tests:

- `python3 -m unittest discover -s tests`
- Result: passed, 23 tests in 0.555s.

Remaining tasks:

- Start `NEXT_ACTIONS.md` Task 2.

Next resume point:

- Begin `NEXT_ACTIONS.md` Task 2: Implement A Real LLMExtractor Backend.

## 2026-06-23: Agent Continuity Docs

Work completed:

- Confirmed `AGENTS.md` exists and read it.
- Added `ROADMAP.md` for the long-term completion plan.
- Added `NEXT_ACTIONS.md` as the ordered task queue for future Codex/agent work.
- Added this `PROGRESS_LOG.md`.
- Updated `README.md` with the agent resume procedure.

Tests:

- `python3 -m unittest discover -s tests`
- Result: passed, 21 tests in 0.882s.


Remaining tasks:

- Start `NEXT_ACTIONS.md` Task 1.

Next resume point:

- Begin `NEXT_ACTIONS.md` Task 1: Add Report Drift Tests.

## Previous Important Work

Summary:

- Added `AGENTS.md` as standing project instruction.
- Split ValueHypothesis from AnthropologicalRootPrinciple.
- Added embedding providers and local-first fallback behavior.
- Changed default embedding provider to `tfidf`.
- Removed domain semantic groups from dummy embeddings.
- Added fixed vocabulary dependency reporting.
- Added extractor selection with `--extractor rule|llm|hybrid`.

Known limitations:

- RuleBasedExtractor remains fallback/debug and still drives default extraction.
- LLMExtractor has Groq/mock providers, but local-first Ollama-style backend is not implemented.
- Cluster summarization is still rule-based.
- Theory-grounded mappings are evidence-validated but still need broader cross-domain validation.
- TL candidate evaluation remains partly fixed-word based.
- User review UI is not implemented.
