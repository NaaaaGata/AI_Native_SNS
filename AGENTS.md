# AGENTS.md

This file is the standing instruction for every coding agent working on this repository.

You must read and follow this file before making changes.

## Project Goal

Build a working MVP of a personal evidence graph / AISNS pipeline that can be tested by many users.

The system should ingest ChatGPT / Notion exports, extract user-grounded observations, cluster them, infer value hypotheses and root-principle candidates, build a DAG / personal knowledge graph, and generate TL policy rules.

The final product must be usable as a prototype, not merely a collection of scripts.

## Core Product Direction

The product is not a generic summary tool.

It must help infer, with evidence and uncertainty, why a user cares about certain things, what repeated motives and values appear in their data, and how that should affect a personalized timeline or information environment.

The system must prioritize:

* evidence-grounded inference
* user reviewability
* privacy
* extensibility
* multi-user generality
* clear reports
* runnable code
* tests

## Non-Negotiable Principles

### 1. Do not fake completion

Never claim a feature is implemented unless it is actually implemented and tested.

If something is a placeholder, label it as a placeholder.

If something is rule-based, say it is rule-based.

If something depends on fixed vocabulary, report that dependency.

If something requires an API key, say so clearly.

### 2. Evidence first

Every high-level claim must be traceable to lower-level evidence.

RootPrinciple, ValueHypothesis, Insight, and TLPolicyRule must not be generated without supporting observations, clusters, or evidence.

Do not produce attractive personality analysis without evidence.

### 3. Fixed vocabulary must not be hidden

Fixed vocabulary is allowed only as fallback, seed, debug, or safety heuristics.

It must not be silently presented as general intelligence.

Whenever fixed vocabulary is used, report it in technical_report.md.

Track at least:

* extractor fixed entity pattern count
* extractor fixed aspect pattern count
* evidence quality keyword count
* value axis seed count
* TL scoring fixed word count
* rule-based extractor usage
* embedding provider used
* LLM extractor usage

### 4. General-user readiness matters

The system should not be overfitted to one user's AISNS vocabulary.

Avoid hardcoding user-specific terms as the main mechanism.

Do not rely on terms such as AISNS, SNS, TL, Notion, ChatGPT, DAG, AI, self-understanding, or non-domination as required vocabulary for the system to work.

Those terms can exist as seed or fallback terms, but the main pipeline should increasingly support arbitrary user domains.

Example domains that should work:

* parenting
* work stress
* study
* investment
* caregiving
* health
* creative work
* relationships
* hobbies
* politics
* religion
* local community
* software development

### 5. Privacy by default

Do not send raw export files or full documents to external APIs by default.

Default execution must be local-only.

External APIs such as Jina, OpenAI, Gemini, Hugging Face, or Cohere must be used only when explicitly selected by the user.

When external APIs are used:

* send the smallest necessary text
* prefer BranchObservation-level text, not raw documents
* cache embeddings
* do not store raw text in cache by default
* write clear privacy notes in README and technical_report.md

### 6. Keep pipeline runnable

After every meaningful change, the pipeline should still run.

Do not leave the project in a broken state.

At minimum, ensure:

```bash
python3 -m unittest discover -s tests
```

passes, unless a known failing test is explicitly documented with a reason.

Prefer small, complete changes over large incomplete rewrites.

### 7. Always update reports

If the pipeline behavior changes, update:

* README.md
* technical_report.md generation
* human_readable_report.md generation if relevant
* tests
* output metadata files

Reports must reflect the actual implementation.

Do not leave stale text such as “default is dummy” if the code default is tfidf.

### 8. Separate implemented, fallback, and future work

Every feature should be classified honestly.

Use these labels when appropriate:

* implemented
* implemented_rule_based
* implemented_embedding_based
* fallback
* debug_only
* placeholder
* not_implemented
* planned

Do not blur these categories.

## Current Architecture

The intended pipeline is:

```text
import
↓
chunk
↓
extract BranchObservation
↓
score evidence quality
↓
cluster observations
↓
summarize clusters
↓
generate ValueAxisCandidate
↓
generate ValueHypothesisCandidate
↓
generate AnthropologicalRootPrincipleCandidate
↓
build DAG
↓
generate insights
↓
generate TL policy rules
↓
export JSONL / SQLite / GraphML / Mermaid / HTML / reports
```

## Key Data Types

Maintain these conceptual layers:

```text
Document
Chunk
BranchObservation
ObservationCluster
ClusterTheme
ValueAxisCandidate
ValueHypothesisCandidate
AnthropologicalRootPrincipleCandidate
GraphNode
GraphEdge
Insight
TLPolicyRule
```

Do not collapse everything into a single summary.

## BranchObservation Requirements

BranchObservation should represent one atomic observation from a user-authored chunk.

It should include:

* entity
* aspect
* action
* verb
* stance
* emotion
* intensity
* context
* evidence_text
* confidence
* recency
* mode
* speaker
* evidence_quality_score
* noise_score

If the extractor is rule-based, mark it as rule-based.

If the extractor is LLM-based, validate its JSON strictly.

If evidence_text does not appear in the source chunk, reject or flag the observation.

## ObservationCluster Requirements

ObservationCluster should group semantically similar BranchObservations.

The system should support:

* tfidf clustering
* embedding clustering
* fallback clustering

Cluster metadata must include:

* clustering_method
* embedding_provider
* embedding_model
* similarity_threshold
* member_similarity_mean
* member_similarity_min
* member_similarity_max
* possible_value_source
* seed_value_axis
* data_derived_value_axis
* summary_method

If clustering is based on fixed keyword TF-IDF, say so.

If clustering is based on embedding cosine similarity, say so.

## Embedding Requirements

Embedding providers should be modular.

Supported providers may include:

* tfidf
* dummy
* sentence-transformers
* jina
* gemini
* huggingface
* cohere

Default must not call an external API.

External embedding APIs must be explicit.

Dummy embedding must be deterministic hash only and must not include domain-specific semantic groups.

Embedding cache must avoid storing raw text by default.

## ValueAxisCandidate Requirements

ValueAxisCandidate should distinguish:

* seed axes
* data-derived axes
* weak axes
* rejected axes

Seed axes are allowed, but they must not be silently treated as discovered values.

Data-derived value axes should be generated from cluster evidence when possible.

Report how many axes are seed-derived versus data-derived.

## ValueHypothesis Requirements

ValueHypothesisCandidate is not the same as RootPrinciple.

A ValueHypothesis can be somewhat closer to a cluster-level abstraction.

It must include:

* claim
* description
* supporting_cluster_ids
* supporting_observation_ids
* evidence_quality_score
* confidence
* confidence_components
* counterevidence
* falsification_condition
* status
* rejection_reason

Do not use attractive but unsupported value claims.

## AnthropologicalRootPrinciple Requirements

AnthropologicalRootPrincipleCandidate should be generated only when two or more accepted ValueHypothesisCandidates can be explained by a deeper cross-domain human principle.

It should not be a topic summary.

It should not have AI, SNS, TL, Notion, ChatGPT, Discord, or another specific topic as its subject.

It should describe a deeper relation involving concepts such as:

* human beings
* self
* freedom
* judgment
* creativity
* society
* technology
* autonomy
* evidence
* meaning
* agency

It must include:

* supporting_value_hypothesis_ids
* indirect_supporting_cluster_ids
* indirect_supporting_observation_ids
* independence_score
* topic_coverage
* project_coverage
* abstraction_score
* confidence_components
* counterevidence
* falsification_condition

If the evidence is insufficient, output insufficient_evidence instead of inventing a root.

## TL Policy Requirements

TL policy rules should be generated from accepted insights and roots.

However, current TL scoring may still be rule-based.

If TL scoring uses fixed word lists, report that clearly.

Future direction:

* replace fixed TL feature extraction with LLM or embedding-based candidate feature extraction
* match candidate posts to graph nodes semantically
* keep anger/manipulation detection as safety heuristics, not the whole ranking system

## Required Reports

The output folder should include:

```text
documents.jsonl
chunks.jsonl
branch_observations.jsonl
argument_units.jsonl
observation_clusters.jsonl
value_axis_candidates.jsonl
value_hypothesis_candidates.jsonl
anthropological_root_principle_candidates.jsonl
nodes.jsonl
edges.jsonl
insights.jsonl
tl_policy_rules.jsonl
embedding_stats.json
extraction_stats.json
graph_metadata.json
personal_graph.sqlite
personal_graph.graphml
personal_graph.mmd
personal_graph.html
human_readable_report.md
technical_report.md
README_generated.md
```

If any file is not generated, explain why.

## Tests Required

Maintain and expand tests.

Tests should cover at least:

* import
* chunk
* BranchObservation extraction
* evidence quality scoring
* embedding provider fallback
* embedding cache
* dummy provider has no domain-specific semantic groups
* default provider is not domain-specific dummy
* observation clustering
* cluster metadata
* seed versus data-derived value axis metadata
* ValueHypothesis generation
* AnthropologicalRootPrinciple rejection when evidence is insufficient
* DAG cycle check
* SQLite export
* HTML export
* TL scoring changes when candidate features change
* fixed vocabulary dependency report

Run tests after changes.

## Development Behavior

When working as an agent:

1. Read this file.
2. Inspect current code and reports.
3. Identify the highest-priority incomplete feature.
4. Implement the smallest meaningful improvement.
5. Add or update tests.
6. Run tests.
7. Regenerate outputs if relevant.
8. Update README and reports.
9. Write a concise work log.
10. Continue to the next incomplete item unless blocked.

Do not stop after only explaining what should be done.

Do not only update documentation when code is required.

Do not only create placeholders.

Do not hide limitations.

## Priority Roadmap

Work in this order unless there is a strong reason not to.

### Priority 1: Correctness and honesty

* make reports match implementation
* remove stale report text
* expose fixed vocabulary dependencies
* ensure tests pass

### Priority 2: Multi-user readiness

* reduce fixed vocabulary reliance
* keep fixed vocabulary as fallback only
* support arbitrary domains in tests
* add data-derived value axis detection

### Priority 3: Semantic clustering

* support Jina embeddings
* support local sentence-transformers
* keep tfidf fallback
* cache embeddings
* report provider and fallback behavior

### Priority 4: LLMExtractor

Implement a real LLMExtractor backend.

Requirements:

* provider selection
* strict JSON schema
* evidence_text must appear in chunk
* do not send raw exports wholesale
* support local or explicitly selected external provider
* reject hallucinated evidence
* compare output against RuleBasedExtractor

### Priority 5: LLM cluster summarization

Replace rule-based cluster summary with optional LLM summary.

Requirements:

* evidence-only input
* structured JSON output
* no unsupported claims
* fallback to rule-based summary

### Priority 6: LLM or embedding-based TL candidate evaluation

Replace fixed TL word-list feature extraction with semantic candidate feature extraction.

Keep anger/manipulation heuristics as safety signals.

### Priority 7: User review UI

Add review/feedback mechanisms.

Users should be able to mark:

* correct
* wrong
* too strong
* outdated
* not enough evidence
* do not use this for TL
* merge with another node
* split this node

## Blocking Rules

If blocked by missing API keys, unavailable dependency, or missing data:

* do not stop entirely
* implement fallback
* add clear error messages
* add tests using mocks
* document how to enable the blocked feature
* continue with another unblocked task

## Definition of Done

The project is not done until all of these are true:

1. A new user can run the pipeline from README instructions.
2. The default run does not call external APIs.
3. External API use is explicit and documented.
4. Tests pass.
5. Reports are generated.
6. The graph viewer opens.
7. The system clearly reports whether extraction was rule-based, embedding-based, LLM-based, or fallback.
8. Fixed vocabulary dependency is visible.
9. At least one non-AISNS sample domain works in tests.
10. Unsupported RootPrinciple generation is rejected rather than invented.
11. The output is understandable to a human.
12. The limitations are clearly stated.

## Final Reminder

The goal is not to make the output look intelligent.

The goal is to build a trustworthy, evidence-grounded, inspectable system that can gradually move from rule-based MVP toward semantic and LLM-assisted personal modeling.

Prefer honest incomplete output over fake complete output.
