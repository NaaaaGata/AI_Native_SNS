# Local Self Profile Analyzer

Notion export と ChatGPT export をローカルで読み込み、個人情報を正規表現ベースでマスクしたうえで、自己理解用レポートとSNSのTL推薦用JSONを生成するCLIツールです。

このツールは性格診断や精神状態の断定を目的にしていません。出力はエクスポートデータから見える「仮説」であり、すべて本人確認を前提にします。

## 使い方

```bash
python analyze_self.py \
  --chatgpt Chatgpt_Export \
  --notion Notion_Export \
  --out outputs
```

ChatGPT export は `conversations.json` と、`conversations-000.json` のような分割ファイルの両方に対応しています。

## 出力

`outputs/` に以下を生成します。

- `chunks.jsonl`: マスク済み・正規化済みチャンク
- `signals.jsonl`: 抽出した `UserSignal`
- `profile.json`: 自己理解と推薦に使う統合プロファイル
- `tl_profile.json`: TL推薦用の軽量JSON
- `self_profile_report.md`: 自己分析レポート
- `run_summary.md`: 読み込み件数、チャンク数、マスク件数、エラー
- `signals.csv`
- `top_topics.csv`
- `source_stats.csv`

元のexportファイルや未マスクの生データは `outputs/` へコピーしません。根拠も原文引用ではなく、短い根拠要約を中心に保存します。

## LLMを使う場合

`.env` に以下を設定し、`--use-llm` を付けます。

```env
OPENAI_API_KEY=
MODEL=
```

```bash
python analyze_self.py \
  --chatgpt Chatgpt_Export \
  --notion Notion_Export \
  --out outputs \
  --use-llm
```

LLM利用時もマスク済みチャンクだけを送り、OpenAI Responses API に `store: false` を付けます。APIキーがない場合は、ローカルのチャンク作成と簡易キーワード分析だけで最後まで実行できます。

大量データでAPI利用量を抑えたい場合:

```bash
python analyze_self.py \
  --chatgpt Chatgpt_Export \
  --notion Notion_Export \
  --out outputs \
  --use-llm \
  --max-llm-chunks 30
```

## 方針

- ChatGPTは `user` role の発言を中心に分析し、`assistant` role は低重みの文脈として扱います。
- Notionは長期的関心、プロジェクト意図、価値観の抽出を重視します。
- 精神疾患、政治思想、宗教、性的指向などのセンシティブ属性は推測分類しません。
- 「この人はこういう人」と断定せず、`confidence` と `evidence` 付きの傾向として出力します。
- 個人情報マスクは完全ではありません。公開や共有の前には必ず人間が確認してください。

## 必要環境

- Python 3.11 以上
- 追加必須ライブラリなし

## 主なオプション

```bash
python analyze_self.py --help
```

- `--chatgpt`: ChatGPT export ディレクトリ、または会話JSONファイル
- `--notion`: Notion export ディレクトリ
- `--out`: 出力ディレクトリ
- `--use-llm`: OpenAI APIを使った抽出を追加
- `--max-llm-chunks`: LLMに送る最大チャンク数。`0` 以下で全チャンク
- `--chunk-min`: 1チャンクの目安最小文字数
- `--chunk-max`: 1チャンクの目安最大文字数
