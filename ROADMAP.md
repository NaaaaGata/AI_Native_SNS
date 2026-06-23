# ROADMAP.md

This roadmap turns `AGENTS.md` into a long-running implementation plan.

Every agent must read `AGENTS.md`, then this file, then `NEXT_ACTIONS.md` before making changes.

## Final Product Goal

Build a trustworthy, evidence-grounded personal knowledge graph and AISNS prototype that many users can run locally, inspect, review, and gradually improve with optional semantic or LLM backends.

The final system should:

- import ChatGPT / Notion exports without sending raw data externally by default
- extract grounded BranchObservations
- score evidence quality and noise honestly
- cluster observations semantically
- generate ClusterThemes, ValueAxisCandidates, ValueHypothesisCandidates, and AnthropologicalRootPrincipleCandidates
- generate qualitative codes, themes, psychological construct mappings, and theory-grounded hypotheses
- build an inspectable DAG plus evidence graph
- generate TL insights and policy rules
- expose confidence, counterevidence, fallback status, fixed vocabulary dependency, and privacy behavior
- support user review and correction

## Phase 0: Project Governance

Status: implemented_documentation, ongoing

- Keep `AGENTS.md` as the standing instruction.
- Keep this roadmap current.
- Keep `NEXT_ACTIONS.md` sorted by execution priority.
- Log completed work in `PROGRESS_LOG.md`.
- Ensure README points agents to these files.

Exit criteria:

- Agents can resume work without reading the conversation history.
- Tests pass after documentation-only changes.

## Phase 1: Correctness And Honesty

Status: partially_implemented

Current implementation already reports:

- fixed vocabulary dependency
- extractor type
- embedding provider and fallback
- root generation method
- DAG cycle check
- evidence quality summary

Remaining work:

- remove all stale generated-report wording when behavior changes
- add tests that fail on stale provider defaults or report drift
- make insufficient-evidence states more visible in the HTML viewer

Exit criteria:

- README, generated README, technical report, human report, and metadata agree on defaults and implemented/fallback/planned status.

## Phase 2: Multi-User Readiness

Status: partially_implemented

Current implementation has:

- default `tfidf` local-only clustering
- optional external embedding providers
- dummy provider without domain-specific semantic groups
- seed / derived_rule / derived_llm value axis metadata
- non-AISNS fixture coverage

Remaining work:

- expand fixtures across at least five non-AISNS domains
- reduce `ENTITY_PATTERNS`, `ASPECT_PATTERNS`, fixed scoring words, and `VALUE_AXES` from core inference paths
- validate data-derived axis extraction across more real-world domains

Exit criteria:

- The pipeline produces reasonable clusters and value hypotheses for unrelated domains without adding new fixed terms.

## Phase 3: Semantic Clustering

Status: implemented_with_fallbacks, needs_validation

Current implementation supports:

- `tfidf`
- `dummy`
- `sentence-transformers`
- `jina`
- `gemini`
- `huggingface`
- `cohere`
- embedding cache
- provider/fallback reporting

Remaining work:

- validate Jina behavior with a real key in a privacy-safe sample
- improve clustering thresholds per provider
- add optional local sentence-transformers fixture tests when dependency is installed
- improve cluster quality metrics beyond cosine mean/min/max

Exit criteria:

- External embedding use is explicit, cached, tested with mocks, and documented.
- Local-only default remains safe.

## Phase 4: Real LLMExtractor

Status: implemented_groq_and_mock, needs_validation

Goal:

Replace `RuleBasedExtractor` as the primary extraction path with a strict, evidence-grounded LLM extractor while keeping rule-based extraction as fallback/debug.

Current implementation:

- `--extractor llm`
- Groq provider via OpenAI-compatible API
- mock provider for tests/debug
- strict JSON-only parsing
- evidence_text substring validation against chunk.text
- extraction stats for provider, model, external API use, rejected evidence, invalid JSON, and validation errors

Remaining work:

- local-first option, such as Ollama
- compare LLM output against RuleBasedExtractor in tests
- validate Groq output quality with privacy-safe samples

Exit criteria:

- `--extractor llm` runs with a configured backend.
- Missing Groq API key produces a clear error.
- Invalid LLM evidence is rejected or flagged.

## Phase 5: LLM Cluster Summarization

Status: not_implemented

Goal:

Replace or augment rule-based ClusterTheme summarization with optional evidence-only LLM summarization.

Requirements:

- input only representative BranchObservation evidence and metadata
- structured JSON output
- no unsupported claims
- fallback to rule-based summary
- confidence and summary_method metadata

Exit criteria:

- Cluster summaries are better than keyword summaries while remaining traceable to evidence.

## Phase 6: Value And Root Inference Quality

Status: partially_implemented

Current implementation:

- separates ValueHypothesis from AnthropologicalRootPrinciple
- rejects unsupported roots
- keeps root evidence indirect through ValueHypothesis
- separates seed, rule-derived, and LLM-derived ValueAxisCandidate sources
- validates LLM-derived ValueAxisCandidate support against cluster evidence
- adds theory-grounded inference from evidence to qualitative codes, themes, psychological construct mappings, and hypotheses
- connects theory-grounded hypotheses to ValueHypothesis and RootPrinciple confidence metadata

Remaining work:

- add counterevidence search beyond keyword heuristics
- improve ValueHypothesis independence scoring
- add review metadata for accepted/rejected candidates
- validate theory mappings against broader non-AISNS datasets

Exit criteria:

- RootPrinciples are rare, cross-domain, evidence-linked, and not topic summaries.
- Theory-grounded hypotheses remain non-diagnostic and evidence-validated.

## Phase 7: TL Candidate Evaluation

Status: implemented_rule_based

Goal:

Move TL scoring from fixed word-list feature extraction toward semantic graph alignment.

Requirements:

- embed or LLM-normalize candidate posts
- match candidates to graph nodes semantically
- keep anger/manipulation heuristics as safety signals
- report which signals are semantic and which are fixed safety heuristics

Exit criteria:

- TL candidate scores change based on graph alignment, not mainly fixed keywords.

## Phase 8: User Review UI

Status: not_implemented

Goal:

Let users correct the graph and feed review decisions back into generation.

Review actions:

- correct
- wrong
- too strong
- outdated
- not enough evidence
- do not use this for TL
- merge with another node
- split this node

Exit criteria:

- HTML or local UI can record review actions.
- Review data affects future graph generation or is at least exported for future use.

## Phase 9: Packaging And Long-Term Operation

Status: planned

Goal:

Make the project usable by new users without handholding.

Requirements:

- stable CLI
- documented environment variables
- predictable output folders
- privacy-first defaults
- fixture-based regression tests
- sample datasets without private data

Exit criteria:

- A new user can follow README, run the pipeline, open the graph viewer, and understand limitations.
