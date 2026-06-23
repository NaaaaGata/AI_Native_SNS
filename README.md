# Local Personal Knowledge Graph

ChatGPT export と Notion export をローカルで読み込み、根拠付きの DAG / Personal Knowledge Graph と TL 構成用 policy rule を生成するMVPです。

この実装はdefaultでは外部APIへ入力全文を送りません。MVPは local-only fallback の `RuleBasedExtractor`、明示指定時の Groq / mock `LLMExtractor`、evidence quality scoring、TF-IDF / external embedding clustering、ClusterTheme summarization、ValueAxisCandidate generation、ValueHypothesis generation、AnthropologicalRootPrinciple validation で動きます。将来のローカルLLM / Ollama provider も `LLMExtractor` に追加できる設計です。

## Agent Instructions

All coding agents must read `AGENTS.md` before making changes.

`AGENTS.md` defines the project goal, non-negotiable principles, implementation priorities, privacy rules, testing requirements, and definition of done.

## Development Workflow

Before starting a task, read:

1. `AGENTS.md`
2. `ROADMAP.md`
3. `NEXT_ACTIONS.md`
4. `README.md`
5. latest `out/technical_report.md`
6. latest `out/human_readable_report.md`

## Agent Resume Procedure

For future Codex/agent work:

1. Read `AGENTS.md`.
2. Read `ROADMAP.md`.
3. Start from the first unfinished task in `NEXT_ACTIONS.md`.
4. When a task is completed, record the work and test result in `PROGRESS_LOG.md`.
5. Leave unfinished work in `NEXT_ACTIONS.md` so the next agent can continue.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

依存を入れない場合でも、現在のMVPは標準ライブラリと Pydantic だけで基本動作します。`networkx` と `scikit-learn` は今後の高度化用に requirements に含めています。

## Run

全処理:

```bash
python -m src.main run --input ./ --output ./out
```

個別処理:

```bash
python -m src.main import --input ./ --output ./out
python -m src.main chunk --input ./out --output ./out
python -m src.main extract --input ./out --output ./out
python -m src.main cluster --input ./out --output ./out
python -m src.main build-graph --input ./out --output ./out
python -m src.main generate-policy --input ./out --output ./out
python -m src.main export --input ./out --output ./out
```

## Embedding API providers

デフォルトproviderは `tfidf` です。勝手に外部APIへ個人データを送らず、かつdummyのようなテスト用ベクトルを通常実行に混ぜないためです。Jina / Gemini / Hugging Face / Cohere / sentence-transformers / dummy は明示指定した時だけ使います。

外部APIへ送るtextは `BranchObservation` 由来の短いembedding textだけです。含まれるのは `entity`, `aspect`, `action`, `verb`, `stance`, `emotion`, `mode`, `evidence_text`, 短く切った `context` です。raw export全文、chunk全文、document全文は送りません。デフォルトではcacheにもtext本文を保存せず、`text_hash` とvectorだけを保存します。

### Jina

推奨providerです。クラスタリング用途では `jina-embeddings-v3` と `task=separation` を使います。APIがtask付きrequestを拒否した場合は、taskなしで自動再試行します。

```bash
export JINA_API_KEY=...
python -m src.main run --input ./ --output ./out --embedding-provider jina
python -m src.main cluster --input ./out --output ./out --embedding-provider jina
```

modelはCLIまたは環境変数で変更できます。

```bash
python -m src.main run --input ./ --output ./out --embedding-provider jina --embedding-model jina-embeddings-v3
export JINA_EMBEDDING_MODEL=jina-embeddings-v3
```

### Gemini

```bash
export GEMINI_API_KEY=...
python -m src.main run --input ./ --output ./out --embedding-provider gemini --embedding-model gemini-embedding-2
```

注意: Geminiの無料枠や個人向け設定では、送信データがサービス改善に使われる可能性があります。個人データや第三者の発話を含むexportでは慎重に使ってください。

### Hugging Face

```bash
export HF_TOKEN=...
python -m src.main run --input ./ --output ./out --embedding-provider huggingface --embedding-model ibm-granite/granite-embedding-97m-multilingual-r2
```

`huggingface_hub` が未インストール、provider側でモデルが使えない、rate limitに当たるなどの場合はpipelineを止めずfallbackします。

### Cohere

```bash
export COHERE_API_KEY=...
python -m src.main run --input ./ --output ./out --embedding-provider cohere --embedding-model embed-multilingual-light-v3.0
```

注意: Cohere trial keyは実験用途です。production / commercial利用には使わないでください。

### Local-only

```bash
python -m src.main run --input ./ --output ./out --embedding-provider tfidf
python -m src.main run --input ./ --output ./out --embedding-provider sentence-transformers
python -m src.main run --input ./ --output ./out --embedding-provider dummy
```

`sentence-transformers` はインストールされている場合だけ使えます。`dummy` はhashのみの決定的ベクトルで、domain semantic groupsは持ちません。通常分析用ではなく、テスト・debug専用です。

fallback順は `指定provider → dummy → tfidf` です。ただしdefaultは最初から `tfidf` です。fallbackさせずに失敗を見たい場合は `--no-embedding-fallback` を付けます。

```bash
python -m src.main cluster --input ./out --output ./out --embedding-provider jina --no-embedding-fallback
```

cache pathを変える場合:

```bash
python -m src.main run --input ./ --output ./out --embedding-provider jina --embedding-cache ./out/embedding_cache.jsonl
```

## Extractors

```bash
python -m src.main run --input ./ --output ./out --extractor rule
python -m src.main extract --input ./out --output ./out --extractor rule
python -m src.main extract --input ./out --output ./out --extractor llm --llm-provider mock
```

defaultでは `rule` がlocal-only fallback/debug extractorです。外部LLM APIは使いません。`llm` は明示指定時だけ使い、最初の実providerはGroqです。`mock` は外部APIなしのテスト/debug用providerです。

GroqでLLMExtractorを使う場合:

```bash
export GROQ_API_KEY=...
python -m src.main run --input ./ --output ./out --extractor llm --llm-provider groq
```

Groq + Jina embeddingを明示して使う場合:

```bash
export GROQ_API_KEY=...
export JINA_API_KEY=...
python -m src.main run --input ./ --output ./out --extractor llm --llm-provider groq --embedding-provider jina
```

Groqのdefault modelは `llama-3.1-8b-instant` です。変更する場合:

```bash
python -m src.main run --input ./ --output ./out --extractor llm --llm-provider groq --llm-model llama-3.1-8b-instant
```

LLMExtractorはJSONのみ受け付け、`evidence_text` が元の `chunk.text` に含まれないobservationをrejectします。Groqにはraw export全文ではなく、最大文字数で切った `chunk.text` と `title`, `source_type`, `speaker`, `timestamp` だけを送ります。Jinaには `BranchObservation` 由来の短いembedding textだけを送ります。default runは外部APIを使いません。

`technical_report.md` には `rule_based_extractor_used`, `llm_extractor_used`, `llm_provider_used`, `external_llm_api_used`, `hallucinated_evidence_count`, `rejected_llm_observation_count`, `rule_based_extractor_marked_as_fallback` を出します。

## Value Axis Extraction

ValueAxisCandidate は3種類に分けます。

- `seed`: 固定の `VALUE_AXES` から作る初期候補。発見された価値ではなく、照合用のseedです。
- `derived_rule`: ObservationCluster の `evidence_text` からrule-basedに抽出したdata-derived候補。
- `derived_llm`: ObservationCluster の限定されたevidenceからLLMで命名したdata-derived候補。

defaultは `--value-axis-provider rule` です。外部APIは使いません。

```bash
python -m src.main build-graph --input ./out --output ./out --value-axis-provider rule
```

LLM-based value axis naming を使う場合:

```bash
export GROQ_API_KEY=...
python -m src.main build-graph --input ./out --output ./out --value-axis-provider llm --llm-provider groq
```

テスト/debug用:

```bash
python -m src.main build-graph --input ./out --output ./out --value-axis-provider mock
```

Groqを使う場合、raw export全文は送りません。送信するのは `cluster label`, `cluster summary`, `cluster_claim`, `common_problem`, `common_desire`, `evidence_text` 最大10件です。LLM出力の `supporting_evidence_texts` が元のcluster member evidenceに含まれない場合、そのValueAxisCandidateはrejectされるか、validation failとして記録されます。

rule-based extraction は「家族に迷惑をかけたくない」「相手に負担を押しつけたくない」「自分で納得して選びたい」「短期的な数字に振り回されたくない」「根拠がないまま断定したくない」「作ることで理解したい」のような一般的な価値シグナルを拾います。ただし意味理解ではないため、`technical_report.md` と `graph_metadata.json` に provider/source/status/rejection counts を出します。

## Theory-Grounded Inference

Theory-Grounded Inference は、価値観をLLMに丸投げして推定させる機能ではありません。次の段階を明示的に通します。

```text
evidence_text
↓
qualitative code
↓
theme
↓
psychological construct mapping
↓
theory-grounded value hypothesis
↓
accept / weak / rejected
```

これは心理診断・治療・心理評価ではありません。BranchObservation の根拠文に基づく仮説生成であり、ユーザー確認と反証で更新する前提です。

使用する枠組み:

- Thematic Analysis
- Self-Determination Theory: `autonomy`, `competence`, `relatedness`
- Schwartz Basic Values: `self_direction`, `benevolence`, `security` など
- ACT Values: `valued_direction`, `committed_action`, `psychological_flexibility` など

defaultはlocal-onlyのrule providerです。

```bash
python -m src.main build-graph --input ./out --output ./out --theory-provider rule
```

mock provider:

```bash
python -m src.main build-graph --input ./out --output ./out --theory-provider mock --llm-provider mock
```

GroqでLLM-assisted coding/theme/mappingを使う場合:

```bash
export GROQ_API_KEY=...
python -m src.main build-graph --input ./out --output ./out --theory-provider llm --llm-provider groq
```

Groqを使う場合、raw export全文やdocument全体は送りません。送信するのは cluster label / summary / claim / common problem / common desire と、BranchObservation の `evidence_text` 最大20件および最小限の observation metadata です。LLMはコード付け・theme候補・construct mapping候補を出す補助役で、最終的な採用判定はコード側のevidence validationと採用条件で行います。

## Outputs

`out/` に以下を生成します。

- `documents.jsonl`
- `chunks.jsonl`
- `branch_observations.jsonl`
- `argument_units.jsonl`
- `extraction_stats.json`
- `observation_clusters.jsonl`
- `value_axis_candidates.jsonl`
- `qualitative_codes.jsonl`
- `theme_candidates.jsonl`
- `psychological_construct_mappings.jsonl`
- `theory_grounded_hypotheses.jsonl`
- `value_hypothesis_candidates.jsonl`
- `anthropological_root_principle_candidates.jsonl`
- `embedding_cache.jsonl`
- `embedding_stats.json`
- `nodes.jsonl`
- `edges.jsonl`
- `insights.jsonl`
- `tl_policy_rules.jsonl`
- `personal_graph.sqlite`
- `personal_graph.graphml`
- `personal_graph.mmd`
- `personal_graph.html`
- `human_readable_report.md`
- `technical_report.md`
- `README_generated.md`
- `tl_scoring_weights.json`

## 実装済み

- ChatGPT / Notion export の自動検出と正規化
- chunk化とBranch Observation抽出
- `evidence_quality_score`, `self_authored_score`, `reflective_depth_score`, `project_relevance_score`, `philosophical_depth_score`, `noise_score`
- クイズ文、規約文、コード断片、ログ、短い単発質問のnoise判定
- observation cluster summarization as `ClusterTheme`
- Jina / Gemini / Hugging Face / Cohere / sentence-transformers / dummy / tfidf embedding provider selection
- `embedding_cache.jsonl` によるAPI call cache
- external embedding失敗時のdummy→tfidf fallback
- Groq / mock LLMExtractor provider selection
- LLMExtractor JSON validation and evidence_text verification
- fixed vocabulary dependency report in `technical_report.md`
- seed `VALUE_AXES`、`derived_rule`、`derived_llm` の `ValueAxisCandidate`
- theory-grounded inference: qualitative code / theme / psychological construct mapping / theory-grounded hypothesis
- `ValueHypothesisCandidate` のbottom-up生成
- `AnthropologicalRootPrincipleCandidate` の横断validation
- shallow RootPrinciple rejector: topic依存、テンプレ語、単なるクラスタ要約、人間観/自由観/存在観の浅さを検査
- ValueHypothesis confidence: evidence quality / source diversity / time diversity / project coverage / cluster coverage / abstraction / consistency / noise / contradiction
- AnthropologicalRootPrinciple confidence: ValueHypothesis数 / 互いの独立性 / source diversity / time diversity / topic/project coverage / anthropological depth
- main_dag と evidence_graph の分離
- TL candidate evaluator: `extract_candidate_features` → `match_candidate_to_graph` → `compute_feature_scores` → `score_tl_candidate` → `choose_display_mode`

## MVPの限界

- AnthropologicalRootPrinciple claimの自然文生成はrule-basedです。意味の圧縮や言い換え品質はlocal LLMで改善余地があります。
- tfidf fallbackでは、日本語形態素解析なしのキーワード・簡易n-gram中心です。
- dummy providerはhashのみで意味理解をしません。テスト・debug用です。
- RuleBasedExtractorは固定entity/aspect/value/scoring語彙に依存しています。この依存は `technical_report.md` に数として出します。LLMExtractorは明示指定時だけ使います。
- `derived_rule` value axis extraction は一般パターンに基づくfallbackです。unsupportedな価値分析を避けるため、evidence不足ならweak/rejectedになります。
- counterevidence探索はヒューリスティックです。反対価値の厳密なargument miningは未実装です。
- Groq LLMExtractorを使う場合、chunk単位のテキストが外部providerへ送られます。raw export全文は送りません。
- Groq value axis namingを使う場合、cluster evidence 最大10件が外部providerへ送られます。defaultでは送信しません。
- Groq theory providerを使う場合、cluster evidence 最大20件が外部providerへ送られます。defaultでは送信しません。
- 外部Embedding APIを使う場合、短いembedding textでも個人データが外部providerへ送られます。
- ValueHypothesisは単一クラスタでも高品質なら候補として残します。RootPrinciple採用は複数ValueHypothesis横断時だけです。
- Discord importerは未実装です。
- HTML viewerは静的ビューアです。候補の手動承認・却下UIは未実装です。
- `AGENTS.md` が求める最終状態に対して、defaultはまだ RuleBasedExtractor / TF-IDF / fixed scoring words に依存しています。これは `technical_report.md` の fixed vocabulary dependency report に出します。
- `AGENTS.md` の Priority 5-7 にある LLM cluster summarization、semantic TL candidate evaluation、user review UI は未実装です。

## 未実装 / 次の改善

- `AGENTS.md` alignment: stale report textが出ないよう、生成レポートとREADMEを継続的に同期する
- Ollama等のlocal LLM backend
- 日本語tokenizer / embedding backendの精度改善
- ValueHypothesis / AnthropologicalRootPrinciple の手動レビューUI
- TL候補投稿の履歴ベース fatigue tracking
- Discord履歴のimporter

## Tests

```bash
python -m unittest discover -s tests
```
