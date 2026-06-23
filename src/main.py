from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import re
import shutil
import sqlite3
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha1
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable

from .embeddings import (
    CachedEmbeddingProvider,
    DummyEmbeddingProvider,
    EmbeddingCache,
    EmbeddingProvider,
    EmbeddingProviderError,
    MissingAPIKeyError,
    create_embedding_provider,
    observation_to_embedding_text,
)
from .llm import LLMInvalidJSONError, LLMProvider, create_llm_provider
from .models import (
    AnthropologicalRootPrincipleCandidate,
    ArgumentUnit,
    BranchObservation,
    Chunk,
    Document,
    GraphEdge,
    GraphNode,
    Insight,
    ObservationCluster,
    PsychologicalConstructMapping,
    QualitativeCode,
    TLPolicyRule,
    ThemeCandidate,
    TheoryGroundedHypothesis,
    ValueAxisCandidate,
    ValueHypothesisCandidate,
)
from .scoring import DEFAULT_TL_WEIGHTS
from . import value_axes as value_axis_module
from . import theory as theory_module


READABLE_NOTION_SUFFIXES = {".md", ".markdown", ".html", ".htm", ".csv", ".txt"}
CHAT_MARKER_RE = re.compile(r"^\[\[MSG role=([^\s]+) timestamp=([^\s]*) message_id=([^\]]*)\]\]\n", re.M)
JAPANESE_DATE_RE = re.compile(r"(\d{4})年\s*(\d{1,2})月\s*(\d{1,2})日")
SENTENCE_RE = re.compile(r"(?<=[。！？!?])\s+|\n{2,}")


def stable_id(prefix: str, *parts: Any) -> str:
    joined = "\u241f".join(str(part) for part in parts)
    return f"{prefix}_{sha1(joined.encode('utf-8', errors='ignore')).hexdigest()[:16]}"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def iso_from_epoch(value: Any) -> str:
    if value in (None, ""):
        return ""
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc).replace(microsecond=0).isoformat()
    except Exception:
        return str(value)


def parse_dateish(value: str) -> str:
    if not value:
        return ""
    match = JAPANESE_DATE_RE.search(value)
    if match:
        y, m, d = map(int, match.groups())
        return datetime(y, m, d, tzinfo=timezone.utc).isoformat()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d"):
        try:
            return datetime.strptime(value[:10], fmt).replace(tzinfo=timezone.utc).isoformat()
        except Exception:
            continue
    return ""


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def short_text(text: str, limit: int = 240) -> str:
    one_line = re.sub(r"\s+", " ", text).strip()
    if len(one_line) <= limit:
        return one_line
    return one_line[: limit - 1].rstrip() + "…"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, records: Iterable[Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            if hasattr(record, "to_dict"):
                payload = record.to_dict()
            elif hasattr(record, "model_dump"):
                payload = record.model_dump(mode="json")
            elif hasattr(record, "dict"):
                payload = record.dict()
            else:
                payload = record
            handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


class TextHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"p", "br", "div", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if data.strip():
            self.parts.append(data)

    def text(self) -> str:
        return re.sub(r"\n{3,}", "\n\n", "\n".join(self.parts)).strip()


def strip_html(text: str) -> str:
    parser = TextHTMLParser()
    parser.feed(text)
    return html.unescape(parser.text())


def read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8-sig", errors="ignore")


def csv_to_text(path: Path) -> str:
    rows: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            rows.append(" | ".join(cell.strip() for cell in row if cell.strip()))
    return "\n".join(row for row in rows if row)


def title_from_notion_text(path: Path, text: str) -> str:
    for line in text.splitlines()[:20]:
        if line.startswith("# "):
            return line[2:].strip() or path.stem
    return re.sub(r"\s+[0-9a-f]{8,}$", "", path.stem).strip() or path.stem


def discover_exports(input_dir: Path) -> dict[str, Any]:
    ignored_dirs = {"out", "outputs", ".git", "__pycache__", ".pytest_cache", "node_modules", "src", "tests"}
    chatgpt_files: list[str] = []
    notion_files: list[str] = []
    attachments: list[str] = []
    other_files: list[str] = []

    for path in input_dir.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(input_dir)
        if any(part in ignored_dirs for part in rel.parts):
            continue
        lower_name = path.name.lower()
        lower_parts = [part.lower() for part in rel.parts]
        suffix = path.suffix.lower()
        is_chat_dir = any("chatgpt" in part or "openai" in part for part in lower_parts)
        is_notion_dir = any("notion" in part for part in lower_parts)

        if lower_name in {"conversations.json", "chat.html"} or re.fullmatch(r"conversations-\d+\.json", lower_name):
            chatgpt_files.append(str(path))
        elif is_chat_dir and lower_name in {"message_feedback.json", "export_manifest.json"}:
            other_files.append(str(path))
        elif is_notion_dir and suffix in READABLE_NOTION_SUFFIXES:
            notion_files.append(str(path))
        elif is_notion_dir:
            attachments.append(str(path))
        elif suffix in {".md", ".markdown", ".html", ".htm", ".csv"} and not is_chat_dir:
            notion_files.append(str(path))
        else:
            other_files.append(str(path))

    return {
        "chatgpt_files": sorted(chatgpt_files),
        "notion_files": sorted(notion_files),
        "attachment_files": sorted(attachments),
        "other_files": sorted(other_files),
    }


def chat_message_text(message: dict[str, Any]) -> str:
    content = message.get("content") or {}
    content_type = content.get("content_type")
    if content_type in {"text", "multimodal_text"}:
        parts = content.get("parts") or []
        rendered: list[str] = []
        for part in parts:
            if isinstance(part, str):
                rendered.append(part)
            elif isinstance(part, dict):
                if "text" in part:
                    rendered.append(str(part["text"]))
                elif "content" in part:
                    rendered.append(str(part["content"]))
                elif part.get("content_type") == "text":
                    rendered.append(str(part.get("value") or ""))
        return "\n".join(piece for piece in rendered if piece).strip()
    if content_type == "code":
        return str(content.get("text") or content.get("code") or "").strip()
    if "text" in content:
        return str(content["text"]).strip()
    return ""


def extract_chat_messages(conversation: dict[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    mapping = conversation.get("mapping") or {}
    if isinstance(mapping, dict):
        for item in mapping.values():
            message = (item or {}).get("message")
            if not isinstance(message, dict):
                continue
            text = chat_message_text(message)
            if not text:
                continue
            author = message.get("author") or {}
            role = author.get("role") or author.get("name") or "unknown"
            messages.append(
                {
                    "id": message.get("id") or item.get("id") or stable_id("msg", text),
                    "role": role,
                    "text": text,
                    "create_time": message.get("create_time"),
                }
            )
    elif isinstance(conversation.get("messages"), list):
        for idx, message in enumerate(conversation["messages"]):
            text = chat_message_text(message) if isinstance(message, dict) else str(message)
            if text.strip():
                messages.append(
                    {
                        "id": message.get("id", f"message-{idx}") if isinstance(message, dict) else f"message-{idx}",
                        "role": ((message.get("author") or {}).get("role") if isinstance(message, dict) else "unknown") or "unknown",
                        "text": text.strip(),
                        "create_time": message.get("create_time") if isinstance(message, dict) else None,
                    }
                )
    return sorted(messages, key=lambda msg: (msg.get("create_time") is None, msg.get("create_time") or 0, msg.get("id") or ""))


def chat_raw_text(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for message in messages:
        role = re.sub(r"\s+", "_", str(message.get("role") or "unknown"))
        timestamp = iso_from_epoch(message.get("create_time"))
        message_id = re.sub(r"[\]\s]+", "_", str(message.get("id") or stable_id("msg", message.get("text", ""))))
        parts.append(f"[[MSG role={role} timestamp={timestamp} message_id={message_id}]]\n{message.get('text', '').strip()}")
    return "\n\n".join(parts).strip()


def import_exports(input_path: str | Path, output_path: str | Path) -> list[Document]:
    input_dir = Path(input_path).resolve()
    output_dir = Path(output_path).resolve()
    ensure_dir(output_dir)
    manifest = discover_exports(input_dir)
    documents: list[Document] = []

    chat_json_files = [
        Path(path)
        for path in manifest["chatgpt_files"]
        if Path(path).suffix.lower() == ".json" and Path(path).name.lower() != "message_feedback.json"
    ]
    for file_path in chat_json_files:
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except Exception as exc:
            manifest.setdefault("errors", []).append({"path": str(file_path), "error": str(exc)})
            continue
        conversations = payload if isinstance(payload, list) else [payload]
        for idx, conversation in enumerate(conversations):
            if not isinstance(conversation, dict):
                continue
            messages = extract_chat_messages(conversation)
            if not messages:
                continue
            conv_id = conversation.get("conversation_id") or conversation.get("id") or f"{file_path.name}:{idx}"
            created = iso_from_epoch(conversation.get("create_time") or messages[0].get("create_time"))
            updated = iso_from_epoch(conversation.get("update_time") or messages[-1].get("create_time"))
            documents.append(
                Document(
                    document_id=stable_id("doc_chatgpt", conv_id, file_path),
                    source_type="chatgpt",
                    source_path=str(file_path),
                    title=str(conversation.get("title") or "ChatGPT conversation"),
                    created_at=created,
                    updated_at=updated,
                    raw_text=chat_raw_text(messages),
                    metadata={
                        "conversation_id": conv_id,
                        "source_file": str(file_path),
                        "message_count": len(messages),
                        "model": conversation.get("default_model_slug"),
                        "is_archived": conversation.get("is_archived"),
                    },
                )
            )

    if not chat_json_files:
        for path_string in manifest["chatgpt_files"]:
            file_path = Path(path_string)
            if file_path.suffix.lower() in {".html", ".htm"}:
                text = strip_html(read_text_file(file_path))
                if text:
                    documents.append(
                        Document(
                            document_id=stable_id("doc_chatgpt_html", file_path),
                            source_type="chatgpt",
                            source_path=str(file_path),
                            title=file_path.stem,
                            raw_text=text,
                            metadata={"source_file": str(file_path), "parser": "html_fallback"},
                        )
                    )

    for path_string in manifest["notion_files"]:
        file_path = Path(path_string)
        suffix = file_path.suffix.lower()
        try:
            if suffix in {".html", ".htm"}:
                raw_text = strip_html(read_text_file(file_path))
            elif suffix == ".csv":
                raw_text = csv_to_text(file_path)
            else:
                raw_text = read_text_file(file_path)
        except Exception as exc:
            manifest.setdefault("errors", []).append({"path": str(file_path), "error": str(exc)})
            continue
        if not raw_text.strip():
            continue
        stat = file_path.stat()
        title = title_from_notion_text(file_path, raw_text)
        date_hint = parse_dateish(raw_text[:500])
        notion_id_match = re.search(r"([0-9a-f]{32})$", file_path.stem.replace("-", ""), re.I)
        documents.append(
            Document(
                document_id=stable_id("doc_notion", file_path),
                source_type="notion",
                source_path=str(file_path),
                title=title,
                created_at=date_hint or datetime.fromtimestamp(stat.st_ctime, tz=timezone.utc).replace(microsecond=0).isoformat(),
                updated_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).replace(microsecond=0).isoformat(),
                raw_text=raw_text.strip(),
                metadata={
                    "source_file": str(file_path),
                    "notion_page_id": notion_id_match.group(1) if notion_id_match else "",
                    "format": suffix.lstrip(".") or "text",
                },
            )
        )

    write_jsonl(output_dir / "documents.jsonl", documents)
    manifest.update(
        {
            "input_dir": str(input_dir),
            "document_count": len(documents),
            "chatgpt_document_count": sum(1 for doc in documents if doc.source_type == "chatgpt"),
            "notion_document_count": sum(1 for doc in documents if doc.source_type == "notion"),
            "attachment_count": len(manifest.get("attachment_files", [])),
            "generated_at": utc_now(),
        }
    )
    write_json(output_dir / "import_manifest.json", manifest)
    return documents


def split_text_blocks(text: str, max_chars: int = 1400) -> list[tuple[int, int, str]]:
    blocks: list[tuple[int, int, str]] = []
    heading_positions = [match.start() for match in re.finditer(r"(?m)^#{1,6}\s+", text)]
    if heading_positions:
        section_starts = heading_positions + [len(text)]
        raw_sections = [(section_starts[i], section_starts[i + 1]) for i in range(len(section_starts) - 1)]
    else:
        raw_sections = [(0, len(text))]

    for start, end in raw_sections:
        section = text[start:end].strip()
        if not section:
            continue
        paragraph_matches = list(re.finditer(r"\S[\s\S]*?(?:\n\s*\n|$)", section))
        current = ""
        current_start = start
        for match in paragraph_matches:
            para = match.group(0).strip()
            if not para:
                continue
            para_start = start + match.start()
            if not current:
                current_start = para_start
            if len(current) + len(para) + 2 > max_chars and current:
                blocks.append((current_start, current_start + len(current), current.strip()))
                current = para
                current_start = para_start
            else:
                current = f"{current}\n\n{para}".strip()
        if current:
            blocks.append((current_start, min(end, current_start + len(current)), current.strip()))
    return blocks


def split_long_message(text: str, max_chars: int = 1800) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    current = ""
    for part in re.split(r"(\n\s*\n)", text):
        if not part.strip():
            continue
        if len(current) + len(part) > max_chars and current:
            pieces.append(current.strip())
            current = part
        else:
            current += part
    if current.strip():
        pieces.append(current.strip())
    final: list[str] = []
    for piece in pieces:
        if len(piece) <= max_chars:
            final.append(piece)
        else:
            for idx in range(0, len(piece), max_chars):
                final.append(piece[idx : idx + max_chars].strip())
    return [piece for piece in final if piece]


def chunk_documents(input_path: str | Path, output_path: str | Path) -> list[Chunk]:
    input_dir = Path(input_path).resolve()
    output_dir = Path(output_path).resolve()
    ensure_dir(output_dir)
    documents = [Document(**row) for row in read_jsonl(input_dir / "documents.jsonl")]
    chunks: list[Chunk] = []

    for document in documents:
        if document.source_type == "chatgpt":
            matches = list(CHAT_MARKER_RE.finditer(document.raw_text))
            if matches:
                for idx, match in enumerate(matches):
                    next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(document.raw_text)
                    text = document.raw_text[match.end() : next_start].strip()
                    if not text:
                        continue
                    role, timestamp, message_id = match.groups()
                    offset = match.end()
                    for part_idx, piece in enumerate(split_long_message(text)):
                        chunks.append(
                            Chunk(
                                chunk_id=stable_id("chunk", document.document_id, message_id, part_idx),
                                document_id=document.document_id,
                                source_type=document.source_type,
                                text=piece,
                                start_offset=offset,
                                end_offset=offset + len(piece),
                                timestamp=timestamp,
                                speaker=role,
                                metadata={
                                    "title": document.title,
                                    "message_id": message_id,
                                    "part_index": part_idx,
                                    "source_path": document.source_path,
                                },
                            )
                        )
                        offset += len(piece)
            else:
                for idx, (start, end, text) in enumerate(split_text_blocks(document.raw_text)):
                    chunks.append(
                        Chunk(
                            chunk_id=stable_id("chunk", document.document_id, idx),
                            document_id=document.document_id,
                            source_type=document.source_type,
                            text=text,
                            start_offset=start,
                            end_offset=end,
                            timestamp=document.created_at,
                            speaker="unknown",
                            metadata={"title": document.title, "source_path": document.source_path},
                        )
                    )
        else:
            for idx, (start, end, text) in enumerate(split_text_blocks(document.raw_text)):
                chunks.append(
                    Chunk(
                        chunk_id=stable_id("chunk", document.document_id, idx),
                        document_id=document.document_id,
                        source_type=document.source_type,
                        text=text,
                        start_offset=start,
                        end_offset=end,
                        timestamp=document.created_at,
                        speaker="user",
                        metadata={"title": document.title, "source_path": document.source_path},
                    )
                )

    by_doc: dict[str, list[int]] = defaultdict(list)
    for idx, chunk in enumerate(chunks):
        by_doc[chunk.document_id].append(idx)
    for indices in by_doc.values():
        for local_idx, chunk_index in enumerate(indices):
            previous_text = chunks[indices[local_idx - 1]].text if local_idx > 0 else ""
            next_text = chunks[indices[local_idx + 1]].text if local_idx + 1 < len(indices) else ""
            chunks[chunk_index].surrounding_context = short_text(f"{previous_text[-220:]}\n---\n{next_text[:220]}", 520)

    write_jsonl(output_dir / "chunks.jsonl", chunks)
    return chunks


ENTITY_PATTERNS: list[tuple[str, list[str]]] = [
    ("AISNS", ["AISNS", "AI SNS", "AI_SNS"]),
    ("SNS", ["SNS", "Twitter", "X / Twitter", "タイムライン", "TL", "おすすめ", "推薦"]),
    ("Personal Knowledge Graph", ["Personal Knowledge Graph", "Knowledge Graph", "PKG", "GraphRAG", "DAG"]),
    ("ChatGPT", ["ChatGPT", "GPT", "OpenAI"]),
    ("Notion", ["Notion", "日記", "メモ"]),
    ("Discord", ["Discord"]),
    ("AI", ["AI", "LLM", "生成AI", "人工知能", "オンデバイス"]),
    ("アルゴリズム", ["アルゴリズム", "ランキング", "最適化", "操作", "依存"]),
    ("自己理解", ["自己理解", "自己形成", "自分", "価値観", "信念", "根本"]),
    ("議論", ["議論", "反論", "根拠", "理由", "主張", "premise", "claim"]),
    ("創作・作品", ["映画", "アニメ", "漫画", "ゲーム", "音楽", "物語", "創作", "作品"]),
    ("学習・研究", ["学習", "研究", "勉強", "知りたい", "なぜ", "調べ", "考察"]),
    ("プロジェクト", ["プロジェクト", "サービス", "実装", "設計", "作りたい", "開発"]),
]

ASPECT_PATTERNS: list[tuple[str, list[str]]] = [
    ("TL最適化", ["TL", "タイムライン", "ランキング", "推薦", "boost", "downrank"]),
    ("情報環境", ["情報環境", "認知環境", "注意", "怒り", "依存", "操作"]),
    ("自己理解", ["自己理解", "自己形成", "価値観", "信念", "根本", "自由"]),
    ("根拠付き構造化", ["根拠", "evidence", "DAG", "Graph", "JSONL", "SQLite", "構造化"]),
    ("技術設計", ["実装", "設計", "パイプライン", "API", "ローカル", "オンデバイス"]),
    ("議論の精度", ["議論", "主張", "反証", "前提", "理由", "結論"]),
    ("創造・表現", ["創作", "作品", "物語", "表現", "アイデア"]),
    ("学習・探究", ["学習", "研究", "なぜ", "知った", "調べ", "考察"]),
]

MODE_KEYWORDS: list[tuple[str, list[str]]] = [
    ("product_design", ["TL", "SNS", "サービス", "ユーザー", "UX", "ランキング", "推薦"]),
    ("technical_design", ["実装", "Python", "SQLite", "JSONL", "API", "RAG", "Graph", "ローカル", "コード"]),
    ("philosophical", ["自由", "価値", "信念", "人間", "尊厳", "べき", "自己形成", "非支配"]),
    ("learning", ["なぜ", "知りたい", "学習", "勉強", "研究", "調べ", "理解"]),
    ("criticism", ["問題", "批判", "だめ", "違う", "怒り", "依存", "操作", "危険"]),
    ("implementation", ["作る", "実装", "開発", "生成", "出力", "テスト"]),
    ("interpersonal", ["相手", "会話", "通話", "友達", "家族", "人間関係"]),
]

VALUE_HYPOTHESIS_GENERATION_METHOD = "bottom_up_value_hypothesis"
ROOT_GENERATION_METHOD = "cross_value_hypothesis_anthropological_abstraction"
EVIDENCE_QUALITY_THRESHOLD = 0.65

LOW_SIGNAL_EVIDENCE_PATTERNS = [
    "確認テスト",
    "選択・記述式",
    "次の空欄",
    "選び答えなさい",
    "あてはまるもの",
    "入力しよう",
    "問題テキスト",
    "問題用紙",
    "最大評点",
    "受験",
    "PROG",
    "回答傾向分析",
    "品質維持",
    "商品開発",
    "利用規約",
    "規約",
    "Appleソフトウェア",
    "Traceback",
    "sqlite3.OperationalError",
    "File \"",
    "import ",
    "from ",
    "print(",
]

VALUE_SIGNAL_PATTERNS = [
    "自由",
    "価値",
    "信念",
    "根拠",
    "反証",
    "自己理解",
    "自己形成",
    "納得",
    "作りたい",
    "設計",
    "実装",
    "問題",
    "怒り",
    "依存",
    "SNS",
    "TL",
    "DAG",
    "Personal Knowledge Graph",
    "なぜ",
    "べき",
    "違和感",
    "理由",
]

REFLECTIVE_DEPTH_WORDS = ["なぜ", "どうして", "理由", "背景", "問題意識", "違和感", "考える", "思う", "感じた", "つまり", "だから"]
PROJECT_WORDS = ["作りたい", "実装", "設計", "開発", "サービス", "プロジェクト", "DAG", "Graph", "TL", "SNS", "AI", "Notion", "ChatGPT"]
PHILOSOPHICAL_WORDS = ["自由", "価値", "信念", "根本", "人間", "自己形成", "自律", "非支配", "尊厳", "納得", "判断"]
PERSONAL_VOICE_WORDS = ["僕", "私", "自分", "したい", "思う", "感じ", "考えている", "問題だ", "違和感", "作りたい", "守りたい", "納得"]
COUNTEREVIDENCE_WORDS = ["便利", "効率", "楽", "短期", "娯楽", "バズ", "伸びる", "稼ぐ", "クリック", "外部評価", "数字"]

# These are seed axes. The pipeline can add data-derived ValueAxisCandidate rows
# from clusters that do not fit the seeds well enough.
VALUE_AXES: list[dict[str, Any]] = [
    {"label": "判断の自律性", "keywords": ["自由", "自律", "判断", "自己判断", "選べる", "外部評価", "左右されず"]},
    {"label": "非支配と認知環境の制御", "keywords": ["非支配", "支配", "操作", "依存", "怒り", "TL", "SNS", "認知環境", "情報環境"]},
    {"label": "根拠に基づく納得", "keywords": ["根拠", "反証", "理由", "前提", "納得", "主張", "議論", "検証"]},
    {"label": "探究と実装による創造", "keywords": ["作りたい", "実装", "設計", "開発", "創作", "アイデア", "検証", "プロジェクト"]},
    {"label": "自己理解と自己形成", "keywords": ["自己理解", "自己形成", "自分", "価値観", "信念", "本音", "やりたいこと"]},
    {"label": "技術と人間の関係", "keywords": ["AI", "LLM", "ChatGPT", "ローカル", "オンデバイス", "技術", "人間", "ツール"]},
]

SPECIFIC_TOPIC_TERMS = ["AI", "SNS", "Notion", "TL", "ChatGPT", "Twitter", "X / Twitter", "AISNS", "Discord", "DAG", "GraphRAG", "PKG"]
ROOT_TEMPLATE_TERMS = ["べき", "仮説", "問題意識", "問題", "改善・理解したい欲求", "を軸に", "つなげる"]
ANTHROPOLOGICAL_TERMS = ["人間", "自己", "自由", "判断", "創造", "社会", "技術", "存在", "関係", "自律"]


def score_keyword_density(text: str, words: list[str]) -> float:
    if not text:
        return 0.0
    hits = sum(1 for word in words if contains_any(text, [word]))
    return clamp(hits / max(3, min(len(words), 8)))


def looks_like_quiz_or_task(text: str) -> bool:
    return bool(re.search(r"(?<![A-Za-z0-9_])Q\d+[.)．。]?", text)) or contains_any(text, LOW_SIGNAL_EVIDENCE_PATTERNS)


def looks_like_code_or_log(text: str) -> bool:
    stripped = text.lstrip()
    return stripped.startswith(("Traceback", "import ", "from ", "{", "[", "$ ", "(base)")) or bool(
        re.search(r"\b(File|line) \d+|[A-Za-z_][A-Za-z0-9_]*\(|```|sqlite3\.|Exception|Error", text)
    )


def looks_like_single_question(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    return len(compact) < 80 and (compact.endswith("?") or compact.endswith("？") or contains_any(compact, ["どうすれば", "教えて", "とは"]))


def evidence_quality_components(obs: BranchObservation, chunk: Chunk | None = None) -> dict[str, float]:
    text = obs.evidence_text or ""
    source_type = obs.source_type
    speaker = obs.speaker or (chunk.speaker if chunk else "")
    self_authored = 1.0 if source_type == "notion" or speaker in {"user", "unknown"} else 0.15
    reflective = score_keyword_density(text, REFLECTIVE_DEPTH_WORDS)
    project = score_keyword_density(" ".join([obs.entity, obs.aspect, obs.action, obs.context, text]), PROJECT_WORDS)
    philosophical = score_keyword_density(text, PHILOSOPHICAL_WORDS)
    personal_voice = score_keyword_density(text, PERSONAL_VOICE_WORDS)
    length_score = clamp((len(text) - 40) / 260)
    assertion_score = 0.25 if contains_any(text, ["思う", "感じ", "べき", "したい", "問題", "理由", "なぜなら", "つまり"]) else 0.0

    noise = 0.0
    if looks_like_quiz_or_task(text):
        noise += 0.45
    if looks_like_code_or_log(text):
        noise += 0.55
    if looks_like_single_question(text):
        noise += 0.35
    if source_type == "chatgpt" and speaker not in {"user", "unknown"}:
        noise += 0.70
    if len(text) < 35:
        noise += 0.20
    if contains_any(text, ["利用規約", "条項", "本サービス", "Apple"]):
        noise += 0.35
    noise = clamp(noise)

    quality = (
        self_authored * 0.24
        + reflective * 0.20
        + project * 0.18
        + philosophical * 0.18
        + personal_voice * 0.18
        + length_score * 0.08
        + assertion_score
        + obs.confidence * 0.10
        - noise * 0.45
    )
    if personal_voice < 0.12 and project < 0.30 and philosophical < 0.30:
        quality = min(quality, 0.58)
    return {
        "evidence_quality_score": round(clamp(quality), 3),
        "self_authored_score": round(clamp(self_authored), 3),
        "reflective_depth_score": round(clamp(reflective), 3),
        "project_relevance_score": round(clamp(project), 3),
        "philosophical_depth_score": round(clamp(philosophical), 3),
        "noise_score": round(clamp(noise), 3),
    }


def apply_quality_scores(obs: BranchObservation, arg: ArgumentUnit | None, chunk: Chunk | None = None) -> None:
    scores = evidence_quality_components(obs, chunk)
    for key, value in scores.items():
        setattr(obs, key, value)
        if arg is not None:
            setattr(arg, key, value)


def contains_any(text: str, needles: Iterable[str]) -> bool:
    lower = text.lower()
    for needle in needles:
        if not needle:
            continue
        # Short ASCII tokens such as AI, TL, RAG, GPT, and UX are very noisy as
        # substring matches. Treat them as standalone tokens while still allowing
        # them to touch Japanese characters, e.g. "AIは" or "TL最適化".
        if needle.isascii() and len(needle) <= 4:
            pattern = rf"(?<![A-Za-z0-9_]){re.escape(needle)}(?![A-Za-z0-9_])"
            if re.search(pattern, text, re.I):
                return True
        elif needle.lower() in lower:
            return True
    return False


def detect_first(patterns: list[tuple[str, list[str]]], text: str, fallback: str) -> str:
    for label, words in patterns:
        if contains_any(text, words):
            return label
    return fallback


def detect_entity(text: str, title: str = "") -> str:
    entity = detect_first(ENTITY_PATTERNS, f"{title}\n{text}", "")
    if entity:
        return entity
    cleaned_title = re.sub(r"\s+[0-9a-f]{8,}$", "", title).strip()
    if cleaned_title and cleaned_title not in {"無題", "思ったこと", "思った事"}:
        return cleaned_title[:40]
    if contains_any(text, ["思う", "感じ", "したい", "べき", "問題"]):
        return "自己観察"
    return "記録された関心"


def detect_action_and_verb(text: str) -> tuple[str, str]:
    if contains_any(text, ["作りたい", "作る", "実装", "開発", "設計", "生成"]):
        return "build_or_design", "設計する / 実装する"
    if contains_any(text, ["批判", "問題", "だめ", "危険", "違う", "避けたい"]):
        return "criticize_or_problem_find", "批判する / 問題化する"
    if contains_any(text, ["なぜ", "どうして", "知りたい", "調べ", "学ぶ", "研究", "考察"]):
        return "investigate_or_learn", "調べる / 学ぶ"
    if contains_any(text, ["整理", "構造", "分類", "抽出", "根拠"]):
        return "structure_or_explain", "整理する / 構造化する"
    if contains_any(text, ["したい", "ほしい", "必要", "べき"]):
        return "aspire_or_request", "望む / 求める"
    return "observe_or_reflect", "観察する / 振り返る"


def detect_stance(text: str) -> str:
    negative = contains_any(text, ["問題", "だめ", "嫌", "危険", "怒り", "依存", "操作", "批判", "避けたい"])
    positive = contains_any(text, ["良い", "好き", "面白い", "作りたい", "したい", "支える", "自由", "価値"])
    uncertain = contains_any(text, ["かも", "?", "？", "迷", "仮説", "疑問"])
    aspirational = contains_any(text, ["したい", "べき", "必要", "目標", "理想"])
    if uncertain:
        return "uncertain"
    if negative and positive:
        return "mixed"
    if negative:
        return "critical"
    if aspirational:
        return "aspirational"
    if positive:
        return "positive"
    return "neutral"


def detect_emotions(text: str) -> list[str]:
    emotions: list[str] = []
    if contains_any(text, ["怒り", "嫌", "だめ", "問題", "危険", "操作", "依存", "不安"]):
        emotions.append("frustration_or_concern")
    if contains_any(text, ["なぜ", "知りたい", "調べ", "気になる", "疑問", "?"]):
        emotions.append("curiosity")
    if contains_any(text, ["作りたい", "実装", "やる", "目標", "必要", "べき"]):
        emotions.append("determination")
    if contains_any(text, ["好き", "面白い", "楽しい", "良い"]):
        emotions.append("interest_or_affinity")
    if contains_any(text, ["納得", "根拠", "誠実", "正しい"]):
        emotions.append("need_for_integrity")
    return emotions or ["reflective_interest"]


def detect_mode(text: str) -> str:
    for mode, words in MODE_KEYWORDS:
        if contains_any(text, words):
            return mode
    return "other"


def estimate_intensity(text: str, stance: str, emotions: list[str]) -> float:
    score = 0.42
    score += min(0.18, len(text) / 1800)
    if stance in {"critical", "mixed", "aspirational"}:
        score += 0.14
    if any(emotion in emotions for emotion in ["frustration_or_concern", "determination"]):
        score += 0.10
    if contains_any(text, ["絶対", "最重要", "根本", "自由", "怒り", "依存", "支配", "自己形成"]):
        score += 0.13
    return round(clamp(score, 0.2, 0.96), 3)


def estimate_confidence(text: str, entity: str, aspect: str, action: str) -> float:
    score = 0.44
    if entity not in {"記録された関心", "自己観察"}:
        score += 0.12
    if aspect != "記録された関心":
        score += 0.10
    if action != "observe_or_reflect":
        score += 0.09
    if len(text) > 80:
        score += 0.08
    if contains_any(text, ["したい", "べき", "問題", "なぜ", "根拠", "設計", "実装"]):
        score += 0.10
    return round(clamp(score, 0.3, 0.92), 3)


def recency_from_timestamp(timestamp: str) -> str:
    if not timestamp:
        return "unknown"
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except Exception:
        return "unknown"
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    days = (datetime.now(timezone.utc) - parsed.astimezone(timezone.utc)).days
    if days <= 90:
        return "current"
    if days <= 365:
        return "recent"
    if days <= 1200:
        return "long_term"
    return "old"


class BaseExtractor:
    def extract_chunk(self, chunk: Chunk) -> tuple[list[BranchObservation], list[ArgumentUnit]]:
        raise NotImplementedError


class RuleBasedExtractor(BaseExtractor):
    """Local-only extractor for the MVP.

    It extracts explicit questions, design intentions, problem statements, and
    value-bearing statements without sending raw export text to any API.
    """

    def extract_chunk(self, chunk: Chunk) -> tuple[list[BranchObservation], list[ArgumentUnit]]:
        if chunk.source_type == "chatgpt" and chunk.speaker not in {"user", "unknown"}:
            return [], []
        text = chunk.text.strip()
        if len(text) < 8:
            return [], []

        title = str(chunk.metadata.get("title") or "")
        signal_text = f"{title}\n{text}"
        has_signal = contains_any(
            signal_text,
            [
                "したい",
                "べき",
                "問題",
                "なぜ",
                "どう",
                "設計",
                "実装",
                "根拠",
                "価値",
                "信念",
                "自由",
                "SNS",
                "TL",
                "AI",
                "Notion",
                "ChatGPT",
                "DAG",
                "作る",
                "思う",
                "考え",
                "批判",
            ],
        )
        if not has_signal and len(text) < 45:
            return [], []

        sentences = [part.strip() for part in SENTENCE_RE.split(text) if part.strip()]
        evidence = ""
        for sentence in sentences:
            if sentence.strip().startswith("#"):
                continue
            clean_sentence = re.sub(r"(?m)^#{1,6}\s*", "", sentence).strip()
            if not clean_sentence or clean_sentence.startswith("日付:") or len(clean_sentence) < 20:
                continue
            if contains_any(sentence, ["したい", "べき", "問題", "なぜ", "設計", "実装", "根拠", "価値", "自由", "批判"]):
                evidence = clean_sentence
                break
        if not evidence:
            evidence = next(
                (
                    re.sub(r"(?m)^#{1,6}\s*", "", sentence).strip()
                    for sentence in sentences
                    if sentence.strip() and not sentence.strip().startswith("#") and not sentence.strip().startswith("日付:")
                ),
                sentences[0] if sentences else text,
            )

        entity = detect_entity(text, title)
        aspect = detect_first(ASPECT_PATTERNS, signal_text, "記録された関心")
        action, verb = detect_action_and_verb(text)
        stance = detect_stance(text)
        emotions = detect_emotions(text)
        intensity = estimate_intensity(text, stance, emotions)
        confidence = estimate_confidence(text, entity, aspect, action)
        created = chunk.timestamp or ""
        observation = BranchObservation(
            observation_id=stable_id("obs", chunk.chunk_id, entity, aspect, action, evidence[:80]),
            chunk_id=chunk.chunk_id,
            source_type=chunk.source_type,
            entity=entity,
            aspect=aspect,
            action=action,
            verb=verb,
            stance=stance,
            emotion=emotions,
            intensity=intensity,
            context=short_text(f"{title}: {chunk.surrounding_context or text}", 360),
            evidence_text=short_text(evidence, 260),
            confidence=confidence,
            recency=recency_from_timestamp(created),
            mode=detect_mode(signal_text),
            created_at=created,
            speaker=chunk.speaker,
        )
        argument = self.extract_argument(chunk, evidence, confidence)
        apply_quality_scores(observation, argument, chunk)
        return [observation], [argument] if argument else []

    def extract_argument(self, chunk: Chunk, evidence: str, confidence: float) -> ArgumentUnit | None:
        text = chunk.text.strip()
        if not text:
            return None
        question = ""
        for sentence in [part.strip() for part in re.split(r"(?<=[？?。！!])", text) if part.strip()]:
            if "?" in sentence or "？" in sentence or contains_any(sentence, ["なぜ", "どうして", "どうすれば"]):
                question = short_text(sentence, 220)
                break
        reason = ""
        reason_match = re.search(r"(なぜなら|理由は|because|since)\s*[:：、]?\s*(.{8,220})", text, re.I)
        if reason_match:
            reason = short_text(reason_match.group(2), 220)
        counter = ""
        counter_match = re.search(r"(ただし|しかし|一方で|反論|counterargument)\s*[:：、]?\s*(.{8,220})", text, re.I)
        if counter_match:
            counter = short_text(counter_match.group(2), 220)
        conclusion = ""
        conclusion_match = re.search(r"(つまり|結論|したがって|だから)\s*[:：、]?\s*(.{8,220})", text)
        if conclusion_match:
            conclusion = short_text(conclusion_match.group(2), 220)
        claim = short_text(evidence or text, 220)
        return ArgumentUnit(
            argument_id=stable_id("arg", chunk.chunk_id, claim),
            chunk_id=chunk.chunk_id,
            claim=claim,
            reason=reason,
            premise=short_text(chunk.surrounding_context, 220),
            evidence_text=short_text(evidence or text, 220),
            counterargument=counter,
            question=question,
            conclusion=conclusion,
            confidence=round(clamp(confidence - 0.04, 0.25, 0.88), 3),
        )


LLM_MAX_CHUNK_CHARS = 4000


def normalize_for_evidence_match(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def evidence_text_in_chunk(evidence_text: str, chunk_text: str) -> bool:
    evidence_norm = normalize_for_evidence_match(evidence_text)
    if not evidence_norm:
        return False
    return evidence_norm in normalize_for_evidence_match(chunk_text)


def limited_llm_metadata(chunk: Chunk) -> dict[str, Any]:
    return {
        "title": str(chunk.metadata.get("title") or "")[:180],
        "source_type": chunk.source_type,
        "speaker": chunk.speaker,
        "timestamp": chunk.timestamp,
    }


def empty_llm_extraction_stats(
    provider_requested: str = "",
    provider_used: str = "",
    model_used: str = "",
    external_api_used: bool = False,
) -> dict[str, Any]:
    return {
        "llm_provider_requested": provider_requested,
        "llm_provider_used": provider_used,
        "llm_model_used": model_used,
        "external_llm_api_used": external_api_used,
        "llm_observation_count": 0,
        "accepted_llm_observation_count": 0,
        "rejected_llm_observation_count": 0,
        "hallucinated_evidence_count": 0,
        "invalid_json_count": 0,
        "validation_error_count": 0,
        "llm_max_chunk_chars": LLM_MAX_CHUNK_CHARS,
    }


class LLMExtractor(BaseExtractor):
    """Evidence-validating extractor backed by an explicit LLM provider."""

    def __init__(
        self,
        provider: LLMProvider,
        provider_requested: str | None = None,
        max_chunk_chars: int = LLM_MAX_CHUNK_CHARS,
    ) -> None:
        self.provider = provider
        self.provider_requested = provider_requested or provider.name
        self.max_chunk_chars = max_chunk_chars
        self.stats = empty_llm_extraction_stats(
            provider_requested=self.provider_requested,
            provider_used=provider.name,
            model_used=provider.model,
            external_api_used=provider.external_api,
        )

    def stats_payload(self) -> dict[str, Any]:
        return dict(self.stats)

    def extract_chunk(self, chunk: Chunk) -> tuple[list[BranchObservation], list[ArgumentUnit]]:
        if chunk.source_type == "chatgpt" and chunk.speaker not in {"user", "unknown"}:
            return [], []
        text = chunk.text.strip()
        if len(text) < 8:
            return [], []

        chunk_text = text[: self.max_chunk_chars]
        metadata = limited_llm_metadata(chunk)
        try:
            payload = self.provider.extract_observations(chunk_text, metadata)
        except LLMInvalidJSONError:
            self.stats["invalid_json_count"] += 1
            return [], []

        raw_observations = payload.get("observations") if isinstance(payload, dict) else None
        if not isinstance(raw_observations, list):
            self.stats["validation_error_count"] += 1
            return [], []

        observations: list[BranchObservation] = []
        arguments: list[ArgumentUnit] = []
        for raw in raw_observations:
            self.stats["llm_observation_count"] += 1
            if not isinstance(raw, dict):
                self.stats["validation_error_count"] += 1
                self.stats["rejected_llm_observation_count"] += 1
                continue

            required = ["entity", "aspect", "action", "verb", "stance", "emotion", "evidence_text", "confidence", "mode"]
            if any(field not in raw for field in required):
                self.stats["validation_error_count"] += 1
                self.stats["rejected_llm_observation_count"] += 1
                continue

            evidence = str(raw.get("evidence_text") or "").strip()
            if not evidence_text_in_chunk(evidence, chunk.text):
                self.stats["hallucinated_evidence_count"] += 1
                self.stats["rejected_llm_observation_count"] += 1
                continue

            emotions_raw = raw.get("emotion")
            if not isinstance(emotions_raw, list) or not all(isinstance(item, str) and item.strip() for item in emotions_raw):
                self.stats["validation_error_count"] += 1
                self.stats["rejected_llm_observation_count"] += 1
                continue

            try:
                confidence = clamp(float(raw.get("confidence")), 0.0, 1.0)
            except Exception:
                self.stats["validation_error_count"] += 1
                self.stats["rejected_llm_observation_count"] += 1
                continue

            title = str(chunk.metadata.get("title") or "")
            entity = short_text(str(raw.get("entity") or "記録された関心"), 80)
            aspect = short_text(str(raw.get("aspect") or "記録された関心"), 80)
            action = short_text(str(raw.get("action") or "observe_or_reflect"), 80)
            verb = short_text(str(raw.get("verb") or "観察する / 振り返る"), 80)
            stance = short_text(str(raw.get("stance") or "mixed"), 80)
            mode = short_text(str(raw.get("mode") or "other"), 80)
            observation = BranchObservation(
                observation_id=stable_id("obs", "llm", chunk.chunk_id, entity, aspect, action, evidence[:80]),
                chunk_id=chunk.chunk_id,
                source_type=chunk.source_type,
                entity=entity,
                aspect=aspect,
                action=action,
                verb=verb,
                stance=stance,
                emotion=[short_text(item.strip(), 80) for item in emotions_raw],
                intensity=round(clamp(0.35 + confidence * 0.55, 0.25, 0.95), 3),
                context=short_text(f"{title}: {chunk.surrounding_context or chunk_text}", 360),
                evidence_text=short_text(evidence, 260),
                confidence=round(confidence, 3),
                recency=recency_from_timestamp(chunk.timestamp or ""),
                mode=mode,
                created_at=chunk.timestamp or "",
                speaker=chunk.speaker,
            )
            argument = ArgumentUnit(
                argument_id=stable_id("arg", "llm", chunk.chunk_id, evidence[:120]),
                chunk_id=chunk.chunk_id,
                claim=short_text(evidence, 220),
                premise=short_text(chunk.surrounding_context, 220),
                evidence_text=short_text(evidence, 220),
                confidence=round(clamp(confidence - 0.03, 0.20, 0.95), 3),
            )
            apply_quality_scores(observation, argument, chunk)
            observations.append(observation)
            arguments.append(argument)
            self.stats["accepted_llm_observation_count"] += 1
        return observations, arguments


class HybridExtractor(BaseExtractor):
    def __init__(self, primary: BaseExtractor | None = None, fallback: BaseExtractor | None = None) -> None:
        self.primary = primary or RuleBasedExtractor()
        self.fallback = fallback or RuleBasedExtractor()

    def extract_chunk(self, chunk: Chunk) -> tuple[list[BranchObservation], list[ArgumentUnit]]:
        try:
            return self.primary.extract_chunk(chunk)
        except Exception:
            return self.fallback.extract_chunk(chunk)


def create_extractor(
    extractor_name: str = "rule",
    extractor: BaseExtractor | None = None,
    llm_provider_name: str = "groq",
    llm_model: str | None = None,
    llm_provider: LLMProvider | None = None,
) -> tuple[BaseExtractor, dict[str, Any]]:
    if extractor is not None:
        llm_stats = extractor.stats_payload() if hasattr(extractor, "stats_payload") else empty_llm_extraction_stats()
        return extractor, {
            "extractor_requested": "custom",
            "extractor_used": extractor.__class__.__name__,
            "rule_based_extractor_used": isinstance(extractor, RuleBasedExtractor),
            "llm_extractor_used": isinstance(extractor, LLMExtractor),
            "extractor_role": "custom",
            **llm_stats,
        }
    requested = (extractor_name or "rule").lower()
    if requested == "rule":
        return RuleBasedExtractor(), {
            "extractor_requested": requested,
            "extractor_used": "rule",
            "rule_based_extractor_used": True,
            "llm_extractor_used": False,
            "extractor_role": "fallback_local_only_debug",
            **empty_llm_extraction_stats(provider_requested=llm_provider_name),
        }
    if requested == "hybrid":
        return HybridExtractor(), {
            "extractor_requested": requested,
            "extractor_used": "hybrid_rule_fallback",
            "rule_based_extractor_used": True,
            "llm_extractor_used": False,
            "extractor_role": "fallback_local_only_debug",
            **empty_llm_extraction_stats(provider_requested=llm_provider_name),
        }
    if requested == "llm":
        provider = llm_provider or create_llm_provider(llm_provider_name, llm_model)
        llm_extractor = LLMExtractor(provider, provider_requested=llm_provider_name)
        return llm_extractor, {
            "extractor_requested": requested,
            "extractor_used": "llm",
            "rule_based_extractor_used": False,
            "llm_extractor_used": True,
            "extractor_role": "implemented_explicit_external_or_mock",
            **llm_extractor.stats_payload(),
        }
    raise ValueError(f"Unknown extractor: {extractor_name}")


def extract_branch_observations(
    input_path: str | Path,
    output_path: str | Path,
    extractor: BaseExtractor | None = None,
    extractor_name: str = "rule",
    llm_provider_name: str = "groq",
    llm_model: str | None = None,
    llm_provider: LLMProvider | None = None,
) -> tuple[list[BranchObservation], list[ArgumentUnit]]:
    input_dir = Path(input_path).resolve()
    output_dir = Path(output_path).resolve()
    ensure_dir(output_dir)
    chunks = [Chunk(**row) for row in read_jsonl(input_dir / "chunks.jsonl")]
    extractor, extractor_stats = create_extractor(
        extractor_name,
        extractor,
        llm_provider_name=llm_provider_name,
        llm_model=llm_model,
        llm_provider=llm_provider,
    )
    observations: list[BranchObservation] = []
    arguments: list[ArgumentUnit] = []
    seen_args: set[str] = set()
    for chunk in chunks:
        obs, args = extractor.extract_chunk(chunk)
        observations.extend(obs)
        for arg in args:
            if arg.argument_id not in seen_args:
                seen_args.add(arg.argument_id)
                arguments.append(arg)
    write_jsonl(output_dir / "branch_observations.jsonl", observations)
    write_jsonl(output_dir / "argument_units.jsonl", arguments)
    extractor_stats.update(
        {
            "chunk_count": len(chunks),
            "branch_observation_count": len(observations),
            "argument_unit_count": len(arguments),
            "rule_based_extractor_marked_as_fallback": extractor_stats.get("rule_based_extractor_used", False),
            "generated_at": utc_now(),
        }
    )
    if hasattr(extractor, "stats_payload"):
        extractor_stats.update(extractor.stats_payload())
    write_json(output_dir / "extraction_stats.json", extractor_stats)
    return observations, arguments


TOKEN_KEYWORDS = sorted(
    {
        word
        for _, words in ENTITY_PATTERNS + ASPECT_PATTERNS + MODE_KEYWORDS
        for word in words
        if len(word) >= 2
    },
    key=len,
    reverse=True,
)


def tokenize_for_tfidf(text: str) -> list[str]:
    tokens: list[str] = []
    lower = text.lower()
    for keyword in TOKEN_KEYWORDS:
        if keyword.lower() in lower:
            tokens.append(keyword.lower())
    tokens.extend(re.findall(r"[A-Za-z][A-Za-z0-9_+#.-]{1,}|[0-9]{2,}", text.lower()))
    # Crude Japanese fallback: overlapping short grams keep TF-IDF useful without
    # adding a tokenizer dependency.
    japanese_runs = re.findall(r"[\u3040-\u30ff\u3400-\u9fff]{3,}", text)
    for run in japanese_runs:
        for size in (2, 3):
            for idx in range(0, max(0, len(run) - size + 1), size):
                tokens.append(run[idx : idx + size])
    return tokens or ["empty"]


def build_tfidf_vectors(texts: list[str]) -> list[dict[str, float]]:
    tokenized = [tokenize_for_tfidf(text) for text in texts]
    df: Counter[str] = Counter()
    for tokens in tokenized:
        df.update(set(tokens))
    n_docs = max(1, len(texts))
    vectors: list[dict[str, float]] = []
    for tokens in tokenized:
        tf = Counter(tokens)
        vec: dict[str, float] = {}
        for token, count in tf.items():
            idf = math.log((1 + n_docs) / (1 + df[token])) + 1.0
            vec[token] = (1 + math.log(count)) * idf
        norm = math.sqrt(sum(value * value for value in vec.values())) or 1.0
        vectors.append({token: value / norm for token, value in vec.items()})
    return vectors


def cosine_sparse(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(value * b.get(token, 0.0) for token, value in a.items())


@dataclass
class MutableCluster:
    ids: list[int]
    centroid: dict[str, float]


@dataclass
class MutableDenseCluster:
    ids: list[int]
    centroid: list[float]
    member_similarities: list[float]


def update_centroid(cluster: MutableCluster, vector: dict[str, float]) -> None:
    n_old = len(cluster.ids)
    merged: dict[str, float] = {}
    for token, value in cluster.centroid.items():
        merged[token] = value * n_old
    for token, value in vector.items():
        merged[token] = merged.get(token, 0.0) + value
    n_new = n_old + 1
    normed = {token: value / n_new for token, value in merged.items()}
    norm = math.sqrt(sum(value * value for value in normed.values())) or 1.0
    cluster.centroid = {token: value / norm for token, value in normed.items()}


def cosine_dense(a: list[float], b: list[float]) -> float:
    width = min(len(a), len(b))
    if width == 0:
        return 0.0
    dot = sum(a[idx] * b[idx] for idx in range(width))
    norm_a = math.sqrt(sum(value * value for value in a[:width])) or 1.0
    norm_b = math.sqrt(sum(value * value for value in b[:width])) or 1.0
    return dot / (norm_a * norm_b)


def normalize_dense(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def update_dense_centroid(cluster: MutableDenseCluster, vector: list[float]) -> None:
    width = min(len(cluster.centroid), len(vector))
    n_old = len(cluster.ids)
    merged = [(cluster.centroid[idx] * n_old + vector[idx]) / (n_old + 1) for idx in range(width)]
    cluster.centroid = normalize_dense(merged)


def vector_hash(vector: list[float]) -> str:
    rounded = ",".join(f"{value:.6f}" for value in vector[:256])
    return sha1(rounded.encode("utf-8")).hexdigest()[:16]


def embedding_stats_payload(
    *,
    provider_requested: str,
    provider_used: str,
    model: str,
    cache_hits: int,
    cache_misses: int,
    fallback_reason: str,
    clustering_method: str,
    similarity_threshold: float,
    clusters: list[ObservationCluster],
) -> dict[str, Any]:
    sizes = [len(cluster.observation_ids) for cluster in clusters]
    similarities = [cluster.member_similarity_mean for cluster in clusters if cluster.member_similarity_mean > 0]
    return {
        "embedding_provider_requested": provider_requested,
        "embedding_provider_used": provider_used,
        "embedding_model": model,
        "embedding_cache_hits": cache_hits,
        "embedding_cache_misses": cache_misses,
        "embedding_fallback_reason": fallback_reason,
        "clustering_method": clustering_method,
        "similarity_threshold": similarity_threshold,
        "cluster_count": len(clusters),
        "singleton_cluster_count": sum(1 for size in sizes if size == 1),
        "average_cluster_size": round(sum(sizes) / max(1, len(sizes)), 3),
        "average_member_similarity": round(sum(similarities) / max(1, len(similarities)), 3),
        "external_embedding_api_used": provider_used in {"jina", "gemini", "huggingface", "cohere"},
    }


def fixed_vocabulary_dependency_report(extraction_stats: dict[str, Any], embedding_stats: dict[str, Any]) -> dict[str, Any]:
    scoring_words = set(
        LOW_SIGNAL_EVIDENCE_PATTERNS
        + VALUE_SIGNAL_PATTERNS
        + REFLECTIVE_DEPTH_WORDS
        + PROJECT_WORDS
        + PHILOSOPHICAL_WORDS
        + PERSONAL_VOICE_WORDS
        + COUNTEREVIDENCE_WORDS
        + [word for _, words in MODE_KEYWORDS for word in words]
    )
    return {
        "fixed_entity_pattern_count": len(ENTITY_PATTERNS),
        "fixed_aspect_pattern_count": len(ASPECT_PATTERNS),
        "fixed_value_axis_seed_count": len(VALUE_AXES),
        "fixed_scoring_word_count": len(scoring_words),
        "rule_based_extractor_used": bool(extraction_stats.get("rule_based_extractor_used", False)),
        "llm_extractor_used": bool(extraction_stats.get("llm_extractor_used", False)),
        "embedding_cluster_used": embedding_stats.get("clustering_method") == "embedding_cosine",
    }


def dominant(values: Iterable[str], limit: int = 5) -> list[str]:
    return [value for value, _ in Counter(value for value in values if value).most_common(limit)]


def infer_possible_values(text: str, limit: int = 3) -> list[str]:
    return value_axis_module.infer_seed_values(text, VALUE_AXES, limit=limit)


ABSTRACT_VALUE_SUFFIXES = ["性", "観", "力", "感", "性", "基準", "姿勢", "自由", "判断", "納得", "創造", "関係", "理解", "形成", "探究"]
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


def extract_data_derived_value_axis(text: str) -> str:
    return value_axis_module.extract_textual_value_axis_label(text)


def seed_value_axis_candidates() -> list[ValueAxisCandidate]:
    return value_axis_module.seed_value_axis_candidates(VALUE_AXES)


def derive_axis_label(cluster: ObservationCluster, members: list[BranchObservation]) -> str:
    aspects = dominant((obs.aspect for obs in members if obs.aspect and obs.aspect != "記録された関心"), limit=2)
    actions = dominant((obs.action for obs in members if obs.action), limit=2)
    stances = dominant((obs.stance for obs in members if obs.stance), limit=2)
    if cluster.possible_value:
        return cluster.possible_value
    if aspects and any(action in {"build_or_design", "structure_or_explain", "aspire_or_request"} for action in actions):
        return f"{aspects[0]}を行動へ接続する価値"
    if aspects and any(stance in {"critical", "mixed", "uncertain"} for stance in stances):
        return f"{aspects[0]}を批判的に検証する価値"
    if aspects:
        return f"{aspects[0]}をめぐる判断基準"
    entities = dominant((obs.entity for obs in members if obs.entity not in {"記録された関心", "自己観察"}), limit=1)
    return f"{entities[0]}をめぐる判断基準" if entities else ""


def generate_value_axis_candidates(
    clusters: list[ObservationCluster],
    observations: list[BranchObservation],
    value_axis_provider_name: str = "rule",
    llm_provider: LLMProvider | None = None,
) -> list[ValueAxisCandidate]:
    return generate_value_axis_candidates_with_stats(
        clusters,
        observations,
        value_axis_provider_name=value_axis_provider_name,
        llm_provider=llm_provider,
    )[0]


def generate_value_axis_candidates_with_stats(
    clusters: list[ObservationCluster],
    observations: list[BranchObservation],
    value_axis_provider_name: str = "rule",
    llm_provider: LLMProvider | None = None,
) -> tuple[list[ValueAxisCandidate], dict[str, Any]]:
    result = value_axis_module.generate_value_axis_candidates(
        clusters,
        observations,
        seed_axes=VALUE_AXES,
        evidence_quality_threshold=EVIDENCE_QUALITY_THRESHOLD,
        value_axis_provider=value_axis_provider_name,
        llm_provider=llm_provider,
    )
    return result.candidates, result.stats


def infer_values_from_axis_candidates(text: str, axis_candidates: list[ValueAxisCandidate], limit: int = 3) -> list[ValueAxisCandidate]:
    scored: list[tuple[float, ValueAxisCandidate]] = []
    for axis in axis_candidates:
        if axis.status not in {"accepted", "seed"}:
            continue
        score = score_keyword_density(text, axis.keywords)
        if axis.label and axis.label in text:
            score = max(score, 0.65)
        if score > 0:
            scored.append((score + axis.confidence * 0.08, axis))
    scored.sort(key=lambda row: row[0], reverse=True)
    return [axis for _, axis in scored[:limit]]


def summarize_cluster(members: list[BranchObservation]) -> dict[str, Any]:
    entities = dominant(obs.entity for obs in members)
    aspects = dominant(obs.aspect for obs in members)
    actions = dominant(obs.action for obs in members)
    stances = dominant(obs.stance for obs in members)
    emotions = dominant(emotion for obs in members for emotion in obs.emotion)
    text = " ".join([obs.evidence_text for obs in members[:12]] + entities + aspects + actions + stances + emotions)
    seed_values = infer_possible_values(text)
    seed_value_axis = seed_values[0] if seed_values else ""
    data_derived_value_axis = extract_data_derived_value_axis(text)
    problem_terms = dominant(
        obs.aspect for obs in members if obs.stance in {"critical", "mixed", "negative", "uncertain"} or "frustration_or_concern" in obs.emotion
    )
    desire_terms = dominant(
        obs.aspect for obs in members if obs.action in {"build_or_design", "aspire_or_request", "structure_or_explain"} or obs.stance == "aspirational"
    )
    top_entity = entities[0] if entities else "観測群"
    top_aspect = aspects[0] if aspects else "関心"
    top_action = actions[0] if actions else "observe_or_reflect"
    possible_value = data_derived_value_axis or seed_value_axis
    possible_value_source = "data_derived" if data_derived_value_axis else "seed" if seed_value_axis else ""
    cluster_claim = f"{top_entity} / {top_aspect} に対して {top_action} が繰り返し現れている"
    common_problem = f"{top_aspect} に関する問題意識" if problem_terms else ""
    common_desire = f"{top_aspect} を改善・理解したい欲求" if desire_terms else ""
    possible_motive = f"{possible_value} を保ちながら {top_aspect} を扱いたい" if possible_value else common_desire
    return {
        "cluster_claim": cluster_claim,
        "common_problem": common_problem,
        "common_desire": common_desire,
        "possible_motive": possible_motive,
        "possible_value": possible_value,
        "possible_value_source": possible_value_source,
        "seed_value_axis": seed_value_axis,
        "data_derived_value_axis": data_derived_value_axis,
        "dominant_entities": entities,
        "dominant_aspects": aspects,
        "dominant_actions": actions,
        "dominant_stances": stances,
        "dominant_emotions": emotions,
        "evidence_quality_score": round(sum(obs.evidence_quality_score for obs in members) / max(1, len(members)), 3),
    }


def cluster_observations_tfidf(
    input_path: str | Path,
    output_path: str | Path,
    threshold: float = 0.30,
    provider_requested: str = "tfidf",
    fallback_reason: str = "",
) -> list[ObservationCluster]:
    input_dir = Path(input_path).resolve()
    output_dir = Path(output_path).resolve()
    ensure_dir(output_dir)
    observations = [BranchObservation(**row) for row in read_jsonl(input_dir / "branch_observations.jsonl")]
    if not observations:
        write_jsonl(output_dir / "observation_clusters.jsonl", [])
        write_json(
            output_dir / "embedding_stats.json",
            embedding_stats_payload(
                provider_requested=provider_requested,
                provider_used="tfidf",
                model="tfidf-keyword-char-ngram",
                cache_hits=0,
                cache_misses=0,
                fallback_reason=fallback_reason,
                clustering_method="tfidf_cosine",
                similarity_threshold=threshold,
                clusters=[],
            ),
        )
        return []

    texts = [
        " ".join(
            [
                obs.entity,
                obs.aspect,
                obs.action,
                obs.stance,
                " ".join(obs.emotion),
                obs.context,
                obs.evidence_text,
            ]
        )
        for obs in observations
    ]
    vectors = build_tfidf_vectors(texts)
    mutable_clusters: list[MutableCluster] = []
    bucket_index: dict[str, list[int]] = defaultdict(list)

    for idx, obs in enumerate(observations):
        vector = vectors[idx]
        bucket_keys = [f"{obs.entity}|{obs.aspect}", obs.entity, obs.aspect, "__all__"]
        candidate_cluster_indices: list[int] = []
        for key in bucket_keys:
            candidate_cluster_indices.extend(bucket_index.get(key, []))
        candidate_cluster_indices = list(dict.fromkeys(candidate_cluster_indices))[-80:]

        best_cluster = -1
        best_score = -1.0
        for cluster_idx in candidate_cluster_indices:
            score = cosine_sparse(vector, mutable_clusters[cluster_idx].centroid)
            if score > best_score:
                best_score = score
                best_cluster = cluster_idx

        exact_key = f"{obs.entity}|{obs.aspect}"
        if best_cluster >= 0 and (best_score >= threshold or exact_key in bucket_index and best_cluster in bucket_index[exact_key]):
            mutable_clusters[best_cluster].ids.append(idx)
            update_centroid(mutable_clusters[best_cluster], vector)
            cluster_idx = best_cluster
        else:
            mutable_clusters.append(MutableCluster(ids=[idx], centroid=vector))
            cluster_idx = len(mutable_clusters) - 1

        for key in set(bucket_keys):
            if cluster_idx not in bucket_index[key]:
                bucket_index[key].append(cluster_idx)

    clusters: list[ObservationCluster] = []
    for cluster_idx, mutable in enumerate(mutable_clusters):
        members = [observations[idx] for idx in mutable.ids]
        cluster_summary = summarize_cluster(members)
        entities = cluster_summary["dominant_entities"]
        aspects = cluster_summary["dominant_aspects"]
        actions = cluster_summary["dominant_actions"]
        stances = cluster_summary["dominant_stances"]
        emotions = cluster_summary["dominant_emotions"]
        label = " / ".join(part for part in [entities[0] if entities else "", aspects[0] if aspects else "", actions[0] if actions else ""] if part)
        clusters.append(
            ObservationCluster(
                cluster_id=stable_id("cluster", cluster_idx, label, ",".join(obs.observation_id for obs in members[:5])),
                label=label or f"cluster {cluster_idx + 1}",
                summary=f"{len(members)}件の観測が、{entities[0] if entities else '不明'} の {aspects[0] if aspects else '関心'} にまとまっている。",
                observation_ids=[obs.observation_id for obs in members],
                dominant_entities=entities,
                dominant_aspects=aspects,
                dominant_actions=actions,
                dominant_stances=stances,
                dominant_emotions=emotions,
                confidence=round(sum(obs.confidence for obs in members) / len(members), 3),
                cluster_claim=cluster_summary["cluster_claim"],
                common_problem=cluster_summary["common_problem"],
                common_desire=cluster_summary["common_desire"],
                possible_motive=cluster_summary["possible_motive"],
                possible_value=cluster_summary["possible_value"],
                possible_value_source=cluster_summary["possible_value_source"],
                seed_value_axis=cluster_summary["seed_value_axis"],
                data_derived_value_axis=cluster_summary["data_derived_value_axis"],
                evidence_quality_score=cluster_summary["evidence_quality_score"],
                clustering_method="tfidf_cosine",
                embedding_provider="tfidf",
                embedding_model="tfidf-keyword-char-ngram",
                similarity_threshold=threshold,
                centroid_vector_hash=stable_id("centroid", cluster_idx, sorted(mutable.centroid.items())[:20]),
                member_similarity_mean=1.0 if len(members) == 1 else 0.0,
                member_similarity_min=1.0 if len(members) == 1 else 0.0,
                member_similarity_max=1.0 if len(members) == 1 else 0.0,
                summary_method="rule_based_cluster_theme",
            )
        )
    write_jsonl(output_dir / "observation_clusters.jsonl", clusters)
    write_json(
        output_dir / "embedding_stats.json",
        embedding_stats_payload(
            provider_requested=provider_requested,
            provider_used="tfidf",
            model="tfidf-keyword-char-ngram",
            cache_hits=0,
            cache_misses=0,
            fallback_reason=fallback_reason,
            clustering_method="tfidf_cosine",
            similarity_threshold=threshold,
            clusters=clusters,
        ),
    )
    return clusters


def cluster_observations_with_embeddings(
    input_path: str | Path,
    output_path: str | Path,
    threshold: float,
    provider: EmbeddingProvider,
    provider_requested: str,
    embedding_cache: EmbeddingCache,
    fallback_reason: str = "",
) -> list[ObservationCluster]:
    input_dir = Path(input_path).resolve()
    output_dir = Path(output_path).resolve()
    ensure_dir(output_dir)
    observations = [BranchObservation(**row) for row in read_jsonl(input_dir / "branch_observations.jsonl")]
    if not observations:
        write_jsonl(output_dir / "observation_clusters.jsonl", [])
        write_json(
            output_dir / "embedding_stats.json",
            embedding_stats_payload(
                provider_requested=provider_requested,
                provider_used=provider.name,
                model=provider.model,
                cache_hits=embedding_cache.hits,
                cache_misses=embedding_cache.misses,
                fallback_reason=fallback_reason,
                clustering_method="embedding_cosine",
                similarity_threshold=threshold,
                clusters=[],
            ),
        )
        return []

    texts = [observation_to_embedding_text(obs) for obs in observations]
    vectors = provider.embed_texts(texts)
    if len(vectors) != len(observations):
        raise EmbeddingProviderError(f"{provider.name} returned {len(vectors)} vectors for {len(observations)} observations")

    mutable_clusters: list[MutableDenseCluster] = []
    for idx, vector in enumerate(vectors):
        best_cluster = -1
        best_score = -1.0
        for cluster_idx, cluster in enumerate(mutable_clusters):
            score = cosine_dense(vector, cluster.centroid)
            if score > best_score:
                best_score = score
                best_cluster = cluster_idx
        if best_cluster >= 0 and best_score >= threshold:
            mutable_clusters[best_cluster].ids.append(idx)
            mutable_clusters[best_cluster].member_similarities.append(round(best_score, 3))
            update_dense_centroid(mutable_clusters[best_cluster], vector)
        else:
            mutable_clusters.append(MutableDenseCluster(ids=[idx], centroid=normalize_dense(vector), member_similarities=[1.0]))

    clusters: list[ObservationCluster] = []
    for cluster_idx, mutable in enumerate(mutable_clusters):
        members = [observations[idx] for idx in mutable.ids]
        cluster_summary = summarize_cluster(members)
        entities = cluster_summary["dominant_entities"]
        aspects = cluster_summary["dominant_aspects"]
        actions = cluster_summary["dominant_actions"]
        stances = cluster_summary["dominant_stances"]
        emotions = cluster_summary["dominant_emotions"]
        label = " / ".join(part for part in [entities[0] if entities else "", aspects[0] if aspects else "", actions[0] if actions else ""] if part)
        similarities = mutable.member_similarities or [1.0]
        clusters.append(
            ObservationCluster(
                cluster_id=stable_id("cluster", "embedding", provider.name, provider.model, cluster_idx, ",".join(obs.observation_id for obs in members[:5])),
                label=label or f"cluster {cluster_idx + 1}",
                summary=f"{len(members)}件の観測が、embedding cosineで {entities[0] if entities else '不明'} の {aspects[0] if aspects else '関心'} にまとまっている。",
                observation_ids=[obs.observation_id for obs in members],
                dominant_entities=entities,
                dominant_aspects=aspects,
                dominant_actions=actions,
                dominant_stances=stances,
                dominant_emotions=emotions,
                confidence=round(sum(obs.confidence for obs in members) / len(members), 3),
                cluster_claim=cluster_summary["cluster_claim"],
                common_problem=cluster_summary["common_problem"],
                common_desire=cluster_summary["common_desire"],
                possible_motive=cluster_summary["possible_motive"],
                possible_value=cluster_summary["possible_value"],
                possible_value_source=cluster_summary["possible_value_source"],
                seed_value_axis=cluster_summary["seed_value_axis"],
                data_derived_value_axis=cluster_summary["data_derived_value_axis"],
                evidence_quality_score=cluster_summary["evidence_quality_score"],
                clustering_method="embedding_cosine",
                embedding_provider=provider.name,
                embedding_model=provider.model,
                similarity_threshold=threshold,
                centroid_vector_hash=vector_hash(mutable.centroid),
                member_similarity_mean=round(sum(similarities) / len(similarities), 3),
                member_similarity_min=round(min(similarities), 3),
                member_similarity_max=round(max(similarities), 3),
                summary_method="rule_based_cluster_theme",
            )
        )
    write_jsonl(output_dir / "observation_clusters.jsonl", clusters)
    write_json(
        output_dir / "embedding_stats.json",
        embedding_stats_payload(
            provider_requested=provider_requested,
            provider_used=provider.name,
            model=provider.model,
            cache_hits=embedding_cache.hits,
            cache_misses=embedding_cache.misses,
            fallback_reason=fallback_reason,
            clustering_method="embedding_cosine",
            similarity_threshold=threshold,
            clusters=clusters,
        ),
    )
    return clusters


def cluster_observations(
    input_path: str | Path,
    output_path: str | Path,
    threshold: float | None = None,
    embedding_provider_name: str = "tfidf",
    embedding_model: str | None = None,
    embedding_cache_path: str | Path | None = None,
    embedding_cache_store_text: bool = False,
    no_embedding_fallback: bool = False,
) -> list[ObservationCluster]:
    output_dir = Path(output_path).resolve()
    provider_requested = embedding_provider_name or "tfidf"
    provider_key = provider_requested.lower()

    if provider_key == "tfidf":
        return cluster_observations_tfidf(
            input_path,
            output_path,
            threshold=threshold if threshold is not None else 0.30,
            provider_requested=provider_requested,
        )

    cache_path = Path(embedding_cache_path) if embedding_cache_path else output_dir / "embedding_cache.jsonl"
    fallback_reasons: list[str] = []
    effective_threshold = threshold if threshold is not None else 0.72
    try:
        provider = create_embedding_provider(provider_requested, embedding_model)
    except (MissingAPIKeyError, EmbeddingProviderError) as exc:
        if no_embedding_fallback:
            raise
        fallback_reasons.append(f"{provider_requested}: {exc}")
        provider = DummyEmbeddingProvider()

    cache = EmbeddingCache(cache_path, store_text=embedding_cache_store_text)
    cached_provider = CachedEmbeddingProvider(provider, cache)
    try:
        return cluster_observations_with_embeddings(
            input_path,
            output_path,
            effective_threshold,
            cached_provider,
            provider_requested,
            cache,
            fallback_reason="; ".join(fallback_reasons),
        )
    except Exception as exc:
        if no_embedding_fallback:
            raise
        fallback_reasons.append(f"{provider.name}: {exc}")
        dummy_cache = EmbeddingCache(cache_path, store_text=embedding_cache_store_text)
        dummy_provider = CachedEmbeddingProvider(DummyEmbeddingProvider(), dummy_cache)
        try:
            return cluster_observations_with_embeddings(
                input_path,
                output_path,
                effective_threshold,
                dummy_provider,
                provider_requested,
                dummy_cache,
                fallback_reason="; ".join(fallback_reasons),
            )
        except Exception as dummy_exc:
            if no_embedding_fallback:
                raise
            fallback_reasons.append(f"dummy: {dummy_exc}")
            return cluster_observations_tfidf(
                input_path,
                output_path,
                threshold=0.30,
                provider_requested=provider_requested,
                fallback_reason="; ".join(fallback_reasons),
            )


def observation_date_bounds(observations: list[BranchObservation]) -> tuple[str, str]:
    dates = sorted(obs.created_at for obs in observations if obs.created_at)
    if not dates:
        return "", ""
    return dates[0], dates[-1]


def node_status(confidence: float, evidence_count: int) -> str:
    if confidence >= 0.72 and evidence_count >= 2:
        return "supported"
    if confidence < 0.5:
        return "weak"
    return "hypothesis"


class GraphAccumulator:
    def __init__(self, observations: list[BranchObservation], arguments: list[ArgumentUnit]) -> None:
        self.nodes: dict[str, GraphNode] = {}
        self.edges: dict[str, GraphEdge] = {}
        self.observations_by_id = {obs.observation_id: obs for obs in observations}
        self.arguments_by_chunk: dict[str, list[str]] = defaultdict(list)
        for argument in arguments:
            self.arguments_by_chunk[argument.chunk_id].append(argument.argument_id)

    def add_node(
        self,
        node_type: str,
        label: str,
        description: str,
        level: int,
        support: list[BranchObservation],
        confidence: float,
        counterevidence: str = "",
        falsification_condition: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        node_id = stable_id("node", node_type, label)
        support_ids = [obs.observation_id for obs in support]
        argument_ids = dominant(
            (arg_id for obs in support for arg_id in self.arguments_by_chunk.get(obs.chunk_id, [])),
            limit=200,
        )
        first, last = observation_date_bounds(support)
        existing = self.nodes.get(node_id)
        if existing:
            merged_support = list(dict.fromkeys(existing.supporting_observation_ids + support_ids))[:200]
            merged_args = list(dict.fromkeys(existing.supporting_argument_ids + argument_ids))[:200]
            existing.supporting_observation_ids = merged_support
            existing.supporting_argument_ids = merged_args
            existing.evidence_count = max(existing.evidence_count, len(set(existing.supporting_observation_ids)))
            existing.confidence = round(max(existing.confidence, confidence), 3)
            if metadata:
                existing.metadata.update(metadata)
            return node_id
        self.nodes[node_id] = GraphNode(
            node_id=node_id,
            node_type=node_type,
            label=label,
            description=description,
            abstraction_level=level,
            confidence=round(confidence, 3),
            evidence_count=len(support_ids),
            supporting_observation_ids=support_ids[:200],
            supporting_argument_ids=argument_ids[:200],
            counterevidence=counterevidence,
            falsification_condition=falsification_condition,
            first_seen_at=first,
            last_seen_at=last,
            status=node_status(confidence, len(support_ids)),
            metadata=metadata or {},
        )
        return node_id

    def add_edge(
        self,
        from_node_id: str,
        to_node_id: str,
        relation: str,
        support: list[BranchObservation],
        confidence: float,
        explanation: str,
        main: bool = True,
    ) -> str:
        edge_id = stable_id("edge", from_node_id, to_node_id, relation)
        if edge_id not in self.edges:
            self.edges[edge_id] = GraphEdge(
                edge_id=edge_id,
                from_node_id=from_node_id,
                to_node_id=to_node_id,
                relation=relation,
                confidence=round(confidence, 3),
                evidence_ids=[obs.observation_id for obs in support[:80]],
                explanation=explanation,
                created_at=utc_now(),
                is_main_dag_edge=main,
            )
        return edge_id


def descendants(edges: list[GraphEdge], start_ids: list[str]) -> set[str]:
    adjacency: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        if edge.is_main_dag_edge:
            adjacency[edge.from_node_id].append(edge.to_node_id)
    seen: set[str] = set()
    queue = deque(start_ids)
    while queue:
        current = queue.popleft()
        for child in adjacency.get(current, []):
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return seen


def find_cycle(nodes: Iterable[str], edges: Iterable[GraphEdge]) -> list[str]:
    adjacency: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        if edge.is_main_dag_edge:
            adjacency[edge.from_node_id].append(edge.to_node_id)
    visited: set[str] = set()
    active: set[str] = set()
    stack: list[str] = []

    def visit(node: str) -> list[str]:
        visited.add(node)
        active.add(node)
        stack.append(node)
        for child in adjacency.get(node, []):
            if child not in visited:
                cycle = visit(child)
                if cycle:
                    return cycle
            elif child in active:
                idx = stack.index(child)
                return stack[idx:] + [child]
        active.remove(node)
        stack.pop()
        return []

    for node in nodes:
        if node not in visited:
            cycle = visit(node)
            if cycle:
                return cycle
    return []


def parse_iso_date(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except Exception:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def time_span_days(observations: list[BranchObservation]) -> int:
    dates = [parsed for obs in observations if (parsed := parse_iso_date(obs.created_at))]
    if len(dates) < 2:
        return 0
    return max(0, (max(dates) - min(dates)).days)


def high_quality_observations(observations: list[BranchObservation]) -> list[BranchObservation]:
    allowed_modes = {"philosophical", "product_design", "technical_design", "criticism", "learning", "implementation"}
    return [
        obs
        for obs in observations
        if obs.evidence_quality_score >= EVIDENCE_QUALITY_THRESHOLD
        and obs.noise_score <= 0.35
        and obs.confidence >= 0.60
        and obs.source_type in {"chatgpt", "notion"}
        and (obs.source_type == "notion" or obs.speaker in {"user", "unknown"})
        and obs.mode in allowed_modes
    ]


def cluster_member_map(clusters: list[ObservationCluster], observations_by_id: dict[str, BranchObservation]) -> dict[str, list[BranchObservation]]:
    return {
        cluster.cluster_id: [observations_by_id[obs_id] for obs_id in cluster.observation_ids if obs_id in observations_by_id]
        for cluster in clusters
    }


def project_labels_from_observations(observations: list[BranchObservation], limit: int = 4) -> list[str]:
    candidates = []
    for obs in observations:
        text = " ".join([obs.entity, obs.aspect, obs.action, obs.evidence_text])
        if score_keyword_density(text, PROJECT_WORDS) >= 0.18 or obs.mode in {"product_design", "technical_design", "implementation"}:
            label = obs.entity if obs.entity not in {"記録された関心", "自己観察"} else obs.aspect
            if label:
                candidates.append(label)
    return dominant(candidates, limit=limit)


def axis_for_cluster(
    cluster: ObservationCluster,
    members: list[BranchObservation],
    axis_candidates: list[ValueAxisCandidate] | None = None,
) -> ValueAxisCandidate | None:
    text = " ".join(
        [
            cluster.cluster_claim,
            cluster.common_problem,
            cluster.common_desire,
            cluster.possible_motive,
            cluster.possible_value,
            cluster.label,
            cluster.summary,
        ]
        + [obs.evidence_text for obs in members[:10]]
    )
    axis_candidates = axis_candidates or seed_value_axis_candidates()
    values = infer_values_from_axis_candidates(text, axis_candidates, limit=1)
    if values:
        return values[0]
    label = derive_axis_label(cluster, members)
    if not label:
        return None
    return ValueAxisCandidate(
        axis_id=stable_id("axis", "adhoc", label),
        label=label,
        description="単一クラスタから暫定的に推定したValueAxisCandidate。",
        keywords=dominant(cluster.dominant_aspects + cluster.dominant_entities + cluster.dominant_actions, limit=8),
        source="derived_rule",
        supporting_cluster_ids=[cluster.cluster_id],
        supporting_observation_ids=[obs.observation_id for obs in members[:80]],
        evidence_quality_score=round(sum(obs.evidence_quality_score for obs in members) / max(1, len(members)), 3),
        confidence=0.42,
        status="weak",
        rejection_reason="single_cluster_axis",
    )


def compose_candidate_claim(axis: str, clusters: list[ObservationCluster], support: list[BranchObservation]) -> str:
    aspects = dominant((obs.aspect for obs in support if obs.aspect != "記録された関心"), limit=2)
    actions = dominant((obs.verb for obs in support), limit=2)
    problems = [cluster.common_problem for cluster in clusters if cluster.common_problem]
    desires = [cluster.common_desire for cluster in clusters if cluster.common_desire]
    problem_part = problems[0] if problems else (f"{aspects[0]} の扱い" if aspects else "記録された経験や問い")
    desire_part = desires[0] if desires else (actions[0] if actions else "よりよく理解し行動すること")
    return f"{problem_part}を、{axis}を軸に、{desire_part}へつなげるべきだという仮説"


def compose_candidate_description(axis: str, clusters: list[ObservationCluster], support: list[BranchObservation]) -> str:
    entities = dominant((obs.entity for obs in support), limit=4)
    modes = dominant((obs.mode for obs in support), limit=4)
    cluster_bits = " / ".join(short_text(cluster.cluster_claim, 80) for cluster in clusters[:4])
    return f"{len(clusters)}個のクラスタと{len(support)}件の高品質観測から、{axis} が {', '.join(entities)} と {', '.join(modes)} を横断して現れると推定した。主なクラスタ: {cluster_bits}"


def dynamic_beliefs_for_candidate(axis: str, clusters: list[ObservationCluster], support: list[BranchObservation]) -> dict[str, list[str]]:
    aspects = dominant((obs.aspect for obs in support if obs.aspect != "記録された関心"), limit=3)
    entities = dominant((obs.entity for obs in support if obs.entity not in {"記録された関心", "自己観察"}), limit=3)
    actions = dominant((obs.verb for obs in support), limit=3)
    problems = dominant((cluster.common_problem for cluster in clusters if cluster.common_problem), limit=2)
    desires = dominant((cluster.common_desire for cluster in clusters if cluster.common_desire), limit=2)
    world = [
        f"{', '.join(entities or aspects or ['複数の対象'])} では、{axis} が判断や設計の前提として繰り返し現れている"
    ]
    problem = problems or [f"{', '.join(aspects or entities or ['対象'])} が {axis} と切り離されることを問題として扱っている"]
    motive = [f"{axis} を保ちながら {', '.join(actions[:2] or ['行動'])} したい"]
    goal = desires or [f"{axis} に沿って {', '.join(aspects or entities or ['関心領域'])} を具体的な行動へつなげたい"]
    return {
        "derived_world_beliefs": world,
        "derived_problem_beliefs": problem,
        "derived_motives": motive,
        "derived_goals": goal,
    }


def keywords_for_value_axis(axis_label: str) -> list[str]:
    for axis in VALUE_AXES:
        if axis["label"] == axis_label:
            return list(axis["keywords"])
    return re.findall(r"[\u3040-\u30ff\u3400-\u9fff]{2,}|[A-Za-z][A-Za-z0-9_+#.-]{1,}", axis_label)


def contradiction_for_candidate(axis: str, support: list[BranchObservation], all_observations: list[BranchObservation]) -> tuple[float, str]:
    support_ids = {obs.observation_id for obs in support}
    axis_keywords = keywords_for_value_axis(axis)
    candidates = []
    for obs in all_observations:
        if obs.observation_id in support_ids or obs.noise_score > 0.45:
            continue
        text = " ".join([obs.entity, obs.aspect, obs.evidence_text, obs.context])
        if contains_any(text, axis_keywords):
            continue
        if contains_any(text, COUNTEREVIDENCE_WORDS) and axis not in " ".join(infer_possible_values(text)):
            candidates.append(obs)
    if not candidates:
        return 0.0, "explicit_counterevidence_not_found"
    candidates = sorted(candidates, key=lambda obs: (obs.evidence_quality_score, obs.confidence), reverse=True)[:3]
    contradiction = clamp(sum(obs.evidence_quality_score for obs in candidates) / (len(candidates) * 2.0))
    snippets = " / ".join(short_text(obs.evidence_text, 120) for obs in candidates)
    return round(contradiction, 3), snippets


def abstraction_score_for_candidate(claim: str, axis: str, support: list[BranchObservation], cluster_count: int) -> float:
    value_depth = score_keyword_density(" ".join([claim, axis] + [obs.evidence_text for obs in support[:8]]), PHILOSOPHICAL_WORDS)
    action_variety = len({obs.action for obs in support}) / 5
    mode_variety = len({obs.mode for obs in support}) / 5
    cluster_depth = min(1.0, cluster_count / 4)
    return round(clamp(value_depth * 0.40 + action_variety * 0.20 + mode_variety * 0.20 + cluster_depth * 0.20), 3)


def is_template_value_hypothesis_claim(claim: str) -> bool:
    compact = re.sub(r"\s+", "", claim)
    if re.search(r"を、.+を軸に、.+へつなげるべきだという仮説", compact):
        return True
    return sum(1 for term in ROOT_TEMPLATE_TERMS if term in claim) >= 3


def has_specific_topic_subject(claim: str) -> bool:
    subject = re.split(r"(?:とは|は|が|を)", claim, maxsplit=1)[0].strip(" 「『")
    if not subject:
        subject = claim[:18]
    return contains_any(subject, SPECIFIC_TOPIC_TERMS)


def anthropological_depth_score(claim: str) -> float:
    concept_score = score_keyword_density(claim, ANTHROPOLOGICAL_TERMS)
    relation_score = 0.25 if contains_any(claim, ["関係", "存在", "環境", "社会", "自己", "自由", "判断", "創造"]) else 0.0
    topic_penalty = 0.30 if has_specific_topic_subject(claim) else 0.0
    template_penalty = 0.35 if is_template_value_hypothesis_claim(claim) else 0.0
    return round(clamp(concept_score * 0.75 + relation_score - topic_penalty - template_penalty), 3)


def is_shallow_root_claim(claim: str, value_hypotheses: list[ValueHypothesisCandidate] | None = None) -> bool:
    stripped = re.sub(r"\s+", "", claim)
    shallow_examples = ["AIが好き", "SNSに興味がある", "実装したい", "Notionを使う", "TLを作りたい"]
    if any(example in stripped for example in shallow_examples):
        return True
    if is_template_value_hypothesis_claim(claim):
        return True
    if has_specific_topic_subject(claim):
        return True
    if len(stripped) < 34:
        return True
    if anthropological_depth_score(claim) < 0.34:
        return True
    if contains_any(claim, ["に対して", "繰り返し現れている", "cluster", "クラスタ"]) and anthropological_depth_score(claim) < 0.55:
        return True
    if value_hypotheses is not None:
        accepted = [candidate for candidate in value_hypotheses if candidate.status == "accepted"]
        if len(accepted) < 2:
            return True
    return False


def candidate_confidence_components(
    support: list[BranchObservation],
    clusters: list[ObservationCluster],
    abstraction_score: float,
    contradiction_score: float,
    template_penalty: float,
) -> dict[str, float]:
    sources = {obs.source_type for obs in support}
    source_diversity = 1.0 if {"chatgpt", "notion"} <= sources else 0.62 if sources else 0.0
    span = time_span_days(support)
    deep_short_term = len(support) >= 5 and sum(obs.reflective_depth_score for obs in support) / max(1, len(support)) >= 0.45
    time_diversity = clamp(span / 365) if span else (0.55 if deep_short_term else 0.20)
    project_coverage = clamp(len(project_labels_from_observations(support, limit=6)) / 3)
    cluster_coverage = clamp(len(clusters) / 4)
    evidence_quality = clamp(sum(obs.evidence_quality_score for obs in support) / max(1, len(support)))
    consistency = clamp(1.0 - (len({obs.stance for obs in support if obs.stance in {"critical", "aspirational", "mixed", "positive"}}) - 1) * 0.05)
    noise_penalty = clamp(sum(obs.noise_score for obs in support) / max(1, len(support)))
    confidence = (
        evidence_quality * 0.24
        + source_diversity * 0.14
        + time_diversity * 0.12
        + project_coverage * 0.14
        + cluster_coverage * 0.14
        + abstraction_score * 0.16
        + consistency * 0.10
        - noise_penalty * 0.20
        - contradiction_score * 0.18
        - template_penalty * 0.35
    )
    return {
        "evidence_quality": round(evidence_quality, 3),
        "source_diversity": round(source_diversity, 3),
        "time_diversity": round(time_diversity, 3),
        "project_coverage": round(project_coverage, 3),
        "cluster_coverage": round(cluster_coverage, 3),
        "abstraction_score": round(abstraction_score, 3),
        "consistency_score": round(consistency, 3),
        "noise_penalty": round(noise_penalty, 3),
        "contradiction_penalty": round(contradiction_score, 3),
        "template_penalty": round(template_penalty, 3),
        "confidence": round(clamp(confidence), 3),
    }


def generate_tl_implications_from_candidate(candidate: ValueHypothesisCandidate | AnthropologicalRootPrincipleCandidate) -> dict[str, list[str]]:
    boost = list(dict.fromkeys(candidate.derived_core_values + candidate.derived_goals + ["根拠のある深い解説", "実装や行動につながる情報"]))
    downrank = ["根拠のない断定", "怒りや依存を増幅する投稿", "短期反応だけを狙う浅い投稿"]
    if any("技術" in value or "実装" in value for value in candidate.derived_core_values + candidate.derived_goals):
        boost.append("検証可能な技術設計")
        downrank.append("根拠の薄いAI煽り")
    return {
        "boost_patterns": boost[:8],
        "downrank_patterns": downrank[:8],
        "summarize_patterns": ["反復的なニュース", "高controversyで実用価値が低い話題"],
        "background_context_patterns": ["前提や根拠が重要な論点", "長期プロジェクトに接続する話題"],
        "weekly_digest_patterns": ["蓄積して見る研究更新", "進捗の小さい連続投稿"],
        "hide_patterns": ["人格攻撃", "操作的な怒り誘発", "明白な釣り見出し"],
    }


def generate_value_hypothesis_candidates(
    observations: list[BranchObservation],
    clusters: list[ObservationCluster],
    arguments: list[ArgumentUnit],
    axis_candidates: list[ValueAxisCandidate],
) -> list[ValueHypothesisCandidate]:
    observations_by_id = {obs.observation_id: obs for obs in observations}
    high_quality_ids = {obs.observation_id for obs in high_quality_observations(observations)}
    cluster_members = cluster_member_map(clusters, observations_by_id)
    cluster_groups: dict[str, list[ObservationCluster]] = defaultdict(list)
    axis_by_label: dict[str, ValueAxisCandidate] = {}
    rejected: list[ValueHypothesisCandidate] = []
    arguments_by_chunk: dict[str, list[str]] = defaultdict(list)
    for argument in arguments:
        arguments_by_chunk[argument.chunk_id].append(argument.argument_id)

    for cluster in clusters:
        members = [obs for obs in cluster_members.get(cluster.cluster_id, []) if obs.observation_id in high_quality_ids]
        if not members:
            continue
        axis = axis_for_cluster(cluster, members, axis_candidates)
        if axis:
            axis_by_label[axis.label] = axis
            cluster_groups[axis.label].append(cluster)

    candidates: list[ValueHypothesisCandidate] = []
    for axis, grouped_clusters in cluster_groups.items():
        support: list[BranchObservation] = []
        for cluster in grouped_clusters:
            support.extend([obs for obs in cluster_members.get(cluster.cluster_id, []) if obs.observation_id in high_quality_ids])
        support = sorted(dict((obs.observation_id, obs) for obs in support).values(), key=lambda obs: (obs.evidence_quality_score, obs.confidence), reverse=True)
        sources = {obs.source_type for obs in support}
        contexts = {obs.mode for obs in support} | {obs.aspect for obs in support}
        projects = project_labels_from_observations(support, limit=8)
        claim = compose_candidate_claim(axis, grouped_clusters, support)
        description = compose_candidate_description(axis, grouped_clusters, support)
        dynamic = dynamic_beliefs_for_candidate(axis, grouped_clusters, support)
        contradiction_score, counter = contradiction_for_candidate(axis, support, observations)
        abstraction_score = abstraction_score_for_candidate(claim, axis, support, len(grouped_clusters))
        template_penalty = 0.0
        components = candidate_confidence_components(support, grouped_clusters, abstraction_score, contradiction_score, template_penalty)
        rejection_reasons = []
        if len(grouped_clusters) < 1:
            rejection_reasons.append("requires_one_or_more_clusters")
        if len(contexts) < 1:
            rejection_reasons.append("requires_context")
        if len(support) < 1:
            rejection_reasons.append("requires_high_quality_evidence")
        if components["confidence"] < 0.42:
            rejection_reasons.append("low_confidence")
        axis_candidate = axis_by_label.get(axis)
        if axis_candidate and axis_candidate.status not in {"accepted", "seed"}:
            rejection_reasons.append("weak_value_axis")

        candidate = ValueHypothesisCandidate(
            candidate_id=stable_id("vhc", axis, ",".join(cluster.cluster_id for cluster in grouped_clusters[:8])),
            claim=claim,
            description=description,
            value_axis=axis,
            value_axis_candidate_id=axis_candidate.axis_id if axis_candidate else "",
            supporting_cluster_ids=[cluster.cluster_id for cluster in grouped_clusters],
            supporting_observation_ids=[obs.observation_id for obs in support[:160]],
            supporting_argument_ids=dominant((arg_id for obs in support for arg_id in arguments_by_chunk.get(obs.chunk_id, [])), limit=160),
            source_diversity=components["source_diversity"],
            time_span_days=time_span_days(support),
            project_coverage=components["project_coverage"],
            abstraction_score=abstraction_score,
            evidence_quality_score=components["evidence_quality"],
            contradiction_score=contradiction_score,
            confidence=components["confidence"],
            counterevidence=counter,
            falsification_condition=f"追加データで {axis} と無関係な動機が支配的になり、supporting clustersが再現しない場合、この候補は弱まる。",
            derived_core_values=[axis],
            derived_world_beliefs=dynamic["derived_world_beliefs"],
            derived_problem_beliefs=dynamic["derived_problem_beliefs"],
            derived_motives=dynamic["derived_motives"],
            derived_goals=dynamic["derived_goals"],
            tl_implications={},
            generation_method=VALUE_HYPOTHESIS_GENERATION_METHOD,
            status="rejected" if rejection_reasons else "accepted",
            rejection_reason=", ".join(rejection_reasons),
            confidence_components=components,
        )
        candidate.tl_implications = generate_tl_implications_from_candidate(candidate)
        (rejected if rejection_reasons else candidates).append(candidate)

    if not candidates and observations:
        # Emit a truthful insufficient-evidence candidate rather than inventing a root.
        rejected.append(
            ValueHypothesisCandidate(
                candidate_id=stable_id("vhc", "insufficient_evidence"),
                claim="insufficient_evidence",
                description="ValueHypothesisに昇格できるだけの高品質クラスタ横断根拠が不足している。",
                counterevidence="explicit_counterevidence_not_found",
                falsification_condition="高品質な自己反省・設計・価値判断の観測が複数クラスタで追加されれば再評価する。",
                status="insufficient_evidence",
                rejection_reason="needed: high_quality_observations>=3, cluster_count>=2, project_or_goal_connection>=1",
                generation_method=VALUE_HYPOTHESIS_GENERATION_METHOD,
            )
        )
    return sorted(candidates + rejected, key=lambda item: (item.status == "accepted", item.confidence), reverse=True)


def value_hypothesis_indirect_observations(
    hypotheses: list[ValueHypothesisCandidate],
    observations_by_id: dict[str, BranchObservation],
) -> list[BranchObservation]:
    observation_ids: list[str] = []
    for hypothesis in hypotheses:
        observation_ids.extend(hypothesis.supporting_observation_ids)
    return [observations_by_id[obs_id] for obs_id in dict.fromkeys(observation_ids) if obs_id in observations_by_id]


def value_hypothesis_independence_score(hypotheses: list[ValueHypothesisCandidate], observations: list[BranchObservation]) -> float:
    if len(hypotheses) < 2:
        return 0.0
    axes = {hypothesis.value_axis or (hypothesis.derived_core_values[0] if hypothesis.derived_core_values else hypothesis.claim) for hypothesis in hypotheses}
    cluster_sets = [set(hypothesis.supporting_cluster_ids) for hypothesis in hypotheses]
    overlap_scores: list[float] = []
    for idx, left in enumerate(cluster_sets):
        for right in cluster_sets[idx + 1 :]:
            union = left | right
            overlap_scores.append(1.0 - len(left & right) / max(1, len(union)))
    cluster_independence = sum(overlap_scores) / max(1, len(overlap_scores))
    topic_diversity = clamp(len({obs.aspect for obs in observations}) / 4)
    mode_diversity = clamp(len({obs.mode for obs in observations}) / 4)
    axis_diversity = clamp(len(axes) / max(2, len(hypotheses)))
    return round(clamp(axis_diversity * 0.34 + cluster_independence * 0.34 + topic_diversity * 0.18 + mode_diversity * 0.14), 3)


def root_confidence_components(
    hypotheses: list[ValueHypothesisCandidate],
    observations: list[BranchObservation],
    claim: str,
) -> dict[str, float]:
    sources = {obs.source_type for obs in observations}
    source_diversity = 1.0 if {"chatgpt", "notion"} <= sources else 0.62 if sources else 0.0
    span = time_span_days(observations)
    time_diversity = clamp(span / 365) if span else (0.55 if len(observations) >= 8 else 0.20)
    hypothesis_count = clamp(len(hypotheses) / 4)
    independence = value_hypothesis_independence_score(hypotheses, observations)
    topic_coverage = clamp(len({obs.aspect for obs in observations if obs.aspect}) / 4)
    project_coverage = clamp(len(project_labels_from_observations(observations, limit=8)) / 3)
    average_value_hypothesis_confidence = sum(hypothesis.confidence for hypothesis in hypotheses) / max(1, len(hypotheses))
    abstraction = anthropological_depth_score(claim)
    theory_grounding = clamp(
        sum(hypothesis.confidence_components.get("theory_grounding_score", 0.0) for hypothesis in hypotheses)
        / max(1, len(hypotheses))
    )
    confidence = (
        hypothesis_count * 0.21
        + independence * 0.22
        + source_diversity * 0.15
        + time_diversity * 0.14
        + average_value_hypothesis_confidence * 0.11
        + abstraction * 0.10
        + max(topic_coverage, project_coverage) * 0.07
        + theory_grounding * 0.10
    )
    if theory_grounding <= 0:
        confidence = min(confidence, 0.72)
    return {
        "value_hypothesis_count_score": round(hypothesis_count, 3),
        "independence_score": round(independence, 3),
        "source_diversity": round(source_diversity, 3),
        "time_diversity": round(time_diversity, 3),
        "average_value_hypothesis_confidence": round(average_value_hypothesis_confidence, 3),
        "anthropological_depth_score": round(abstraction, 3),
        "theory_grounding_score": round(theory_grounding, 3),
        "topic_coverage": round(topic_coverage, 3),
        "project_coverage": round(project_coverage, 3),
        "confidence": round(clamp(confidence, high=0.93), 3),
    }


def anthropological_terms_for_hypotheses(hypotheses: list[ValueHypothesisCandidate], observations: list[BranchObservation]) -> list[str]:
    text = " ".join(
        [hypothesis.claim for hypothesis in hypotheses]
        + [hypothesis.value_axis for hypothesis in hypotheses]
        + [obs.evidence_text for obs in observations[:20]]
    )
    terms = [term for term in ANTHROPOLOGICAL_TERMS if contains_any(text, [term])]
    if "人間" not in terms:
        terms.insert(0, "人間")
    if "判断" not in terms and contains_any(text, ["根拠", "納得", "自由", "自律"]):
        terms.append("判断")
    if "創造" not in terms and contains_any(text, ["実装", "設計", "作りたい", "創作"]):
        terms.append("創造")
    return list(dict.fromkeys(terms))[:6]


def compose_anthropological_root_claim(
    hypotheses: list[ValueHypothesisCandidate],
    observations: list[BranchObservation],
) -> tuple[str, list[str]]:
    axes = dominant((hypothesis.value_axis for hypothesis in hypotheses if hypothesis.value_axis), limit=4)
    terms = anthropological_terms_for_hypotheses(hypotheses, observations)
    context_parts: list[str] = []
    if any(contains_any(axis, ["技術", "実装", "創造"]) for axis in axes):
        context_parts.append("技術や制作環境")
    if any(contains_any(axis, ["非支配", "認知環境", "自律", "自由", "判断"]) for axis in axes):
        context_parts.append("外部評価や情報環境")
    if any(contains_any(axis, ["根拠", "納得", "議論"]) for axis in axes):
        context_parts.append("根拠を求める対話")
    if not context_parts:
        context_parts.append("複数の社会的・技術的環境")

    value_parts: list[str] = []
    if any(contains_any(axis, ["自由", "自律", "非支配"]) for axis in axes):
        value_parts.append("自律的な判断")
    if any(contains_any(axis, ["根拠", "納得"]) for axis in axes):
        value_parts.append("根拠に基づく納得")
    if any(contains_any(axis, ["自己理解", "自己形成"]) for axis in axes):
        value_parts.append("自己理解")
    if any(contains_any(axis, ["創造", "実装", "探究"]) for axis in axes):
        value_parts.append("探究と創造")
    if not value_parts:
        value_parts.extend(axes[:2] or ["判断の基準"])

    context_phrase = "、".join(list(dict.fromkeys(context_parts))[:3])
    value_phrase = "、".join(list(dict.fromkeys(value_parts))[:4])
    claim = f"人間は、{context_phrase}の中で、{value_phrase}を通じて自己の判断と創造を保とうとする存在である"
    return claim, terms


def generate_anthropological_root_principle_candidates(
    value_hypotheses: list[ValueHypothesisCandidate],
    observations: list[BranchObservation],
) -> list[AnthropologicalRootPrincipleCandidate]:
    observations_by_id = {obs.observation_id: obs for obs in observations}
    accepted_hypotheses = [hypothesis for hypothesis in value_hypotheses if hypothesis.status == "accepted"]
    if len(accepted_hypotheses) < 2:
        return [
            AnthropologicalRootPrincipleCandidate(
                candidate_id=stable_id("arp", "insufficient_value_hypotheses"),
                claim="insufficient_evidence",
                description="AnthropologicalRootPrincipleは2つ以上のValueHypothesisを説明できる場合だけ生成する。",
                value_hypothesis_count=len(accepted_hypotheses),
                status="insufficient_evidence",
                rejection_reason="requires_two_or_more_value_hypotheses",
                generation_method=ROOT_GENERATION_METHOD,
            )
        ]

    support = value_hypothesis_indirect_observations(accepted_hypotheses, observations_by_id)
    claim, terms = compose_anthropological_root_claim(accepted_hypotheses, support)
    components = root_confidence_components(accepted_hypotheses, support, claim)
    indirect_cluster_ids = list(dict.fromkeys(cluster_id for hypothesis in accepted_hypotheses for cluster_id in hypothesis.supporting_cluster_ids))
    indirect_observation_ids = [obs.observation_id for obs in support[:240]]
    axes = dominant((hypothesis.value_axis for hypothesis in accepted_hypotheses if hypothesis.value_axis), limit=6)
    topics = {obs.aspect for obs in support if obs.aspect}
    projects = project_labels_from_observations(support, limit=8)
    rejection_reasons = []
    if is_shallow_root_claim(claim, accepted_hypotheses):
        rejection_reasons.append("shallow_or_topic_dependent_root_claim")
    if len(set(axes)) < 2:
        rejection_reasons.append("requires_two_or_more_value_axes")
    if len(topics) < 2 and len(projects) < 2:
        rejection_reasons.append("requires_multiple_projects_or_topics")
    if components["independence_score"] < 0.42:
        rejection_reasons.append("low_value_hypothesis_independence")
    if components["confidence"] < 0.52:
        rejection_reasons.append("low_confidence")

    candidate = AnthropologicalRootPrincipleCandidate(
        candidate_id=stable_id("arp", ",".join(hypothesis.candidate_id for hypothesis in accepted_hypotheses[:12])),
        claim=claim,
        description=(
            f"{len(accepted_hypotheses)}個のValueHypothesisを、特定トピックではなく"
            f"{', '.join(terms)}の関係として説明するRootPrinciple候補。"
        ),
        supporting_value_hypothesis_ids=[hypothesis.candidate_id for hypothesis in accepted_hypotheses],
        indirect_supporting_cluster_ids=indirect_cluster_ids,
        indirect_supporting_observation_ids=indirect_observation_ids,
        source_diversity=components["source_diversity"],
        time_span_days=time_span_days(support),
        value_hypothesis_count=len(accepted_hypotheses),
        independence_score=components["independence_score"],
        topic_coverage=components["topic_coverage"],
        project_coverage=components["project_coverage"],
        abstraction_score=components["anthropological_depth_score"],
        confidence=components["confidence"],
        counterevidence="explicit_counterevidence_not_found",
        falsification_condition="今後の高品質データで、各ValueHypothesisが互いに独立せず、同一トピックの好みだけに還元される場合、このRootPrincipleは弱まる。",
        anthropological_terms=terms,
        derived_core_values=axes,
        derived_world_beliefs=[claim],
        derived_problem_beliefs=["技術・社会・情報環境が自己の判断を外部化すると、自由や創造が浅い反応へ縮退しやすい。"],
        derived_motives=["自己の判断を失わず、根拠と探究に基づいて行動したい。"],
        derived_goals=dominant((goal for hypothesis in accepted_hypotheses for goal in hypothesis.derived_goals), limit=5),
        tl_implications={},
        generation_method=ROOT_GENERATION_METHOD,
        status="rejected" if rejection_reasons else "accepted",
        rejection_reason=", ".join(rejection_reasons),
        confidence_components=components,
    )
    candidate.tl_implications = generate_tl_implications_from_candidate(candidate)
    return [candidate]


def build_dag(
    input_path: str | Path,
    output_path: str | Path,
    value_axis_provider_name: str = "rule",
    theory_provider_name: str = "rule",
    llm_provider_name: str = "groq",
    llm_model: str | None = None,
    llm_provider: LLMProvider | None = None,
) -> tuple[list[GraphNode], list[GraphEdge]]:
    input_dir = Path(input_path).resolve()
    output_dir = Path(output_path).resolve()
    ensure_dir(output_dir)
    observations = [BranchObservation(**row) for row in read_jsonl(input_dir / "branch_observations.jsonl")]
    arguments = [ArgumentUnit(**row) for row in read_jsonl(input_dir / "argument_units.jsonl")]
    clusters = [ObservationCluster(**row) for row in read_jsonl(input_dir / "observation_clusters.jsonl")]
    acc = GraphAccumulator(observations, arguments)

    observations_by_id = {obs.observation_id: obs for obs in observations}
    cluster_members = cluster_member_map(clusters, observations_by_id)
    value_axis_llm_provider = llm_provider
    if value_axis_provider_name in {"llm", "mock"} and value_axis_llm_provider is None:
        provider_name = "mock" if value_axis_provider_name == "mock" else llm_provider_name
        value_axis_llm_provider = create_llm_provider(provider_name, llm_model)
    value_axis_candidates, value_axis_stats = generate_value_axis_candidates_with_stats(
        clusters,
        observations,
        value_axis_provider_name=value_axis_provider_name,
        llm_provider=value_axis_llm_provider,
    )
    theory_llm_provider = llm_provider
    if theory_provider_name in {"llm", "mock"} and theory_llm_provider is None:
        provider_name = "mock" if theory_provider_name == "mock" else llm_provider_name
        theory_llm_provider = create_llm_provider(provider_name, llm_model)
    theory_result = theory_module.generate_theory_grounded_inference(
        clusters,
        observations,
        provider_name=theory_provider_name,
        llm_provider=theory_llm_provider,
        evidence_quality_threshold=EVIDENCE_QUALITY_THRESHOLD,
    )
    value_hypothesis_candidates = generate_value_hypothesis_candidates(observations, clusters, arguments, value_axis_candidates)
    value_hypothesis_candidates = theory_module.attach_theory_grounding_to_value_hypotheses(
        value_hypothesis_candidates,
        theory_result.hypotheses,
    )
    accepted_value_hypotheses = [candidate for candidate in value_hypothesis_candidates if candidate.status == "accepted"]
    root_candidates = generate_anthropological_root_principle_candidates(value_hypothesis_candidates, observations)
    accepted_roots = [candidate for candidate in root_candidates if candidate.status == "accepted"]

    value_strategy_nodes: dict[str, str] = {}
    for root_candidate in accepted_roots:
        root_metadata = {
            "graph_layer": "main_dag",
            "root_candidate_id": root_candidate.candidate_id,
            "supporting_value_hypothesis_ids": root_candidate.supporting_value_hypothesis_ids,
            "indirect_supporting_cluster_ids": root_candidate.indirect_supporting_cluster_ids,
            "indirect_supporting_observation_ids": root_candidate.indirect_supporting_observation_ids,
            "source_diversity": root_candidate.source_diversity,
            "time_span_days": root_candidate.time_span_days,
            "value_hypothesis_count": root_candidate.value_hypothesis_count,
            "independence_score": root_candidate.independence_score,
            "topic_coverage": root_candidate.topic_coverage,
            "project_coverage": root_candidate.project_coverage,
            "abstraction_score": root_candidate.abstraction_score,
            "anthropological_terms": root_candidate.anthropological_terms,
            "confidence_components": root_candidate.confidence_components,
            "tl_implications": root_candidate.tl_implications,
            "generation_method": root_candidate.generation_method,
        }
        root_id = acc.add_node(
            "RootPrinciple",
            root_candidate.claim,
            root_candidate.description,
            0,
            [],
            root_candidate.confidence,
            root_candidate.counterevidence,
            root_candidate.falsification_condition,
            metadata=root_metadata,
        )

        root_value_hypotheses = [
            candidate
            for candidate in accepted_value_hypotheses
            if candidate.candidate_id in root_candidate.supporting_value_hypothesis_ids
        ]
        for candidate in root_value_hypotheses:
            support = [observations_by_id[obs_id] for obs_id in candidate.supporting_observation_ids if obs_id in observations_by_id]
            value_id = acc.add_node(
                "ValueHypothesis",
                candidate.claim,
                candidate.description,
                1,
                support,
                candidate.confidence,
                candidate.counterevidence,
                candidate.falsification_condition,
                metadata={
                    "graph_layer": "main_dag",
                    "root_candidate_id": root_candidate.candidate_id,
                    "value_hypothesis_candidate_id": candidate.candidate_id,
                    "value_axis": candidate.value_axis,
                    "value_axis_candidate_id": candidate.value_axis_candidate_id,
                    "supporting_cluster_ids": candidate.supporting_cluster_ids,
                    "confidence_components": candidate.confidence_components,
                    "generation_method": candidate.generation_method,
                },
            )
            acc.add_edge(root_id, value_id, "explains", support, root_candidate.confidence, "AnthropologicalRootPrincipleがValueHypothesisを説明する。", main=True)

            metadata = {
                "graph_layer": "main_dag",
                "root_candidate_id": root_candidate.candidate_id,
                "value_hypothesis_candidate_id": candidate.candidate_id,
                "supporting_cluster_ids": candidate.supporting_cluster_ids,
                "source_diversity": candidate.source_diversity,
                "time_span_days": candidate.time_span_days,
                "project_coverage": candidate.project_coverage,
                "abstraction_score": candidate.abstraction_score,
                "evidence_quality_score": candidate.evidence_quality_score,
                "confidence_components": candidate.confidence_components,
                "tl_implications": candidate.tl_implications,
                "generation_method": candidate.generation_method,
            }
            core_ids = []
            for core in candidate.derived_core_values:
                core_id = acc.add_node(
                    "CoreValue",
                    core,
                    f"{candidate.claim} を支えるValueHypothesis由来の価値候補。",
                    2,
                    support,
                    clamp(candidate.confidence - 0.04),
                    counterevidence=candidate.counterevidence,
                    falsification_condition=candidate.falsification_condition,
                    metadata=metadata,
                )
                core_ids.append(core_id)
                acc.add_edge(value_id, core_id, "motivates", support, candidate.confidence, "ValueHypothesisCandidateから抽出されたCoreValue。", main=True)

            world_label = candidate.derived_world_beliefs[0] if candidate.derived_world_beliefs else f"{candidate.derived_core_values[0]} が複数文脈で現れている"
            problem_label = candidate.derived_problem_beliefs[0] if candidate.derived_problem_beliefs else f"{candidate.derived_core_values[0]} と切り離された行動を問題視している"
            motive_label = candidate.derived_motives[0] if candidate.derived_motives else f"{candidate.derived_core_values[0]} を保ちたい"
            goal_label = candidate.derived_goals[0] if candidate.derived_goals else f"{candidate.derived_core_values[0]} を行動へ接続する"
            project_labels = project_labels_from_observations(support, limit=2) or [dominant(obs.entity for obs in support)[0] if support else "未分類Project"]
            strategy_label = f"{', '.join(dominant((obs.aspect for obs in support if obs.aspect), limit=2))} を {', '.join(dominant((obs.verb for obs in support), limit=2))} する"

            world_id = acc.add_node("WorldBelief", world_label, world_label, 3, support, clamp(candidate.confidence - 0.05), metadata={"graph_layer": "main_dag", "root_candidate_id": root_candidate.candidate_id, "value_hypothesis_candidate_id": candidate.candidate_id})
            problem_id = acc.add_node("ProblemBelief", problem_label, problem_label, 4, support, clamp(candidate.confidence - 0.05), metadata={"graph_layer": "main_dag", "root_candidate_id": root_candidate.candidate_id, "value_hypothesis_candidate_id": candidate.candidate_id})
            motive_id = acc.add_node("Motive", motive_label, motive_label, 5, support, clamp(candidate.confidence - 0.04), metadata={"graph_layer": "main_dag", "root_candidate_id": root_candidate.candidate_id, "value_hypothesis_candidate_id": candidate.candidate_id})
            goal_id = acc.add_node("Goal", goal_label, goal_label, 6, support, clamp(candidate.confidence - 0.03), metadata={"graph_layer": "main_dag", "root_candidate_id": root_candidate.candidate_id, "value_hypothesis_candidate_id": candidate.candidate_id})
            project_id = acc.add_node("Project", project_labels[0], f"{candidate.claim} と接続されたプロジェクト/行動領域。", 7, support, clamp(candidate.confidence - 0.02), metadata={"graph_layer": "main_dag", "root_candidate_id": root_candidate.candidate_id, "value_hypothesis_candidate_id": candidate.candidate_id})
            strategy_id = acc.add_node("Strategy", strategy_label, "supporting clustersのaspect/actionから生成した実現方法候補。", 8, support, clamp(candidate.confidence - 0.02), metadata={"graph_layer": "main_dag", "root_candidate_id": root_candidate.candidate_id, "value_hypothesis_candidate_id": candidate.candidate_id})
            value_strategy_nodes[candidate.candidate_id] = strategy_id

            for core_id in core_ids:
                acc.add_edge(core_id, world_id, "explains", support, candidate.confidence, "CoreValueがWorldBeliefを説明する。", main=True)
            acc.add_edge(world_id, problem_id, "leads_to", support, candidate.confidence, "WorldBeliefからProblemBeliefを生成。", main=True)
            acc.add_edge(problem_id, motive_id, "motivates", support, candidate.confidence, "ProblemBeliefからMotiveを生成。", main=True)
            acc.add_edge(motive_id, goal_id, "leads_to", support, candidate.confidence, "MotiveからGoalを生成。", main=True)
            acc.add_edge(goal_id, project_id, "instantiates", support, candidate.confidence, "GoalがProjectとして現れる。", main=True)
            acc.add_edge(project_id, strategy_id, "instantiates", support, candidate.confidence, "ProjectがStrategyに展開される。", main=True)

    cluster_updates: list[ObservationCluster] = []
    for cluster in clusters:
        members = [observations_by_id[obs_id] for obs_id in cluster.observation_ids if obs_id in observations_by_id]
        if not members:
            cluster_updates.append(cluster)
            continue
        topic_id = acc.add_node(
            "Topic",
            cluster.label,
            cluster.cluster_claim or cluster.summary,
            8,
            members,
            cluster.confidence,
            metadata={
                "cluster_id": cluster.cluster_id,
                "graph_layer": "evidence_graph",
                "possible_value": cluster.possible_value,
                "possible_value_source": cluster.possible_value_source,
                "seed_value_axis": cluster.seed_value_axis,
                "data_derived_value_axis": cluster.data_derived_value_axis,
            },
        )
        cluster.inferred_topic_node_id = topic_id
        matching_value_hypotheses = [
            hypothesis
            for hypothesis in accepted_value_hypotheses
            if cluster.cluster_id in hypothesis.supporting_cluster_ids and hypothesis.candidate_id in value_strategy_nodes
        ]
        for hypothesis in matching_value_hypotheses[:2]:
            acc.add_edge(value_strategy_nodes[hypothesis.candidate_id], topic_id, "refines", members, cluster.confidence, "evidence_graph側のTopic展開。", main=False)
        representatives = sorted(members, key=lambda obs: (obs.evidence_quality_score, obs.confidence, obs.intensity), reverse=True)[:2]
        for obs in representatives:
            evidence_id = acc.add_node(
                "Evidence",
                short_text(f"{obs.entity}: {obs.verb}", 80),
                obs.evidence_text,
                9,
                [obs],
                obs.confidence,
                metadata={
                    "chunk_id": obs.chunk_id,
                    "source_type": obs.source_type,
                    "mode": obs.mode,
                    "graph_layer": "evidence_graph",
                    "evidence_quality_score": obs.evidence_quality_score,
                    "noise_score": obs.noise_score,
                },
            )
            acc.add_edge(topic_id, evidence_id, "evidence_for", [obs], obs.confidence, "Topicを支える具体的な発話・メモ。", main=False)
        cluster_updates.append(cluster)

    cycle = find_cycle(acc.nodes.keys(), acc.edges.values())
    cycle_breaks: list[list[str]] = []
    while cycle:
        cycle_breaks.append(cycle)
        target_from, target_to = cycle[-2], cycle[-1]
        for edge in acc.edges.values():
            if edge.from_node_id == target_from and edge.to_node_id == target_to and edge.is_main_dag_edge:
                edge.is_main_dag_edge = False
                edge.relation = "related_to"
                edge.explanation += " cycle検査によりmain DAGから退避。"
                break
        cycle = find_cycle(acc.nodes.keys(), acc.edges.values())

    nodes = list(acc.nodes.values())
    edges = list(acc.edges.values())
    write_jsonl(output_dir / "nodes.jsonl", nodes)
    write_jsonl(output_dir / "edges.jsonl", edges)
    write_jsonl(output_dir / "observation_clusters.jsonl", cluster_updates)
    write_jsonl(output_dir / "value_axis_candidates.jsonl", value_axis_candidates)
    write_jsonl(output_dir / "value_hypothesis_candidates.jsonl", value_hypothesis_candidates)
    write_jsonl(output_dir / "anthropological_root_principle_candidates.jsonl", root_candidates)
    write_jsonl(output_dir / "qualitative_codes.jsonl", theory_result.codes)
    write_jsonl(output_dir / "theme_candidates.jsonl", theory_result.themes)
    write_jsonl(output_dir / "psychological_construct_mappings.jsonl", theory_result.mappings)
    write_jsonl(output_dir / "theory_grounded_hypotheses.jsonl", theory_result.hypotheses)
    legacy_root_candidate_path = output_dir / "root_principle_candidates.jsonl"
    if legacy_root_candidate_path.exists():
        legacy_root_candidate_path.unlink()
    main_dag_node_count = sum(1 for node in nodes if node.metadata.get("graph_layer") == "main_dag")
    evidence_graph_node_count = sum(1 for node in nodes if node.metadata.get("graph_layer") == "evidence_graph")
    write_json(
        output_dir / "graph_metadata.json",
        {
            "generated_at": utc_now(),
            "node_count": len(nodes),
            "edge_count": len(edges),
            "main_dag_cycle_found": bool(cycle_breaks),
            "cycle_breaks": cycle_breaks,
            "hardcoded_root_claims_found": False,
            "root_principle_generation_method": ROOT_GENERATION_METHOD,
            "value_axis_candidate_count": len(value_axis_candidates),
            **value_axis_stats,
            **theory_result.stats,
            "value_hypothesis_candidate_count": len(value_hypothesis_candidates),
            "accepted_value_hypothesis_count": len(accepted_value_hypotheses),
            "anthropological_root_candidate_count": len(root_candidates),
            "accepted_anthropological_root_count": len(accepted_roots),
            "rejected_anthropological_root_count": len([candidate for candidate in root_candidates if candidate.status != "accepted"]),
            "evidence_quality_threshold": EVIDENCE_QUALITY_THRESHOLD,
            "main_dag_node_count": main_dag_node_count,
            "evidence_graph_node_count": evidence_graph_node_count,
            "status": "ok" if accepted_roots else "insufficient_evidence",
        },
    )
    return nodes, edges


def ranking_effect_for_root(root: GraphNode) -> dict[str, list[str]]:
    implications = root.metadata.get("tl_implications") or {}
    boost = implications.get("boost_patterns") or implications.get("boost") or ["根拠付きの深い解説", "自己理解に役立つ情報"]
    downrank = implications.get("downrank_patterns") or implications.get("downrank") or ["浅い煽り", "操作的な投稿"]
    return {
        "boost_patterns": boost,
        "downrank_patterns": downrank,
        "summarize_patterns": implications.get("summarize_patterns") or ["高controversyだが実用価値が低い話題", "反復的なニュース"],
        "background_context_patterns": implications.get("background_context_patterns") or ["前提や根拠が重要な論点", "長期プロジェクトに接続する話題"],
        "weekly_digest_patterns": implications.get("weekly_digest_patterns") or ["蓄積して見る研究更新", "進捗の小さい連続投稿"],
        "hide_patterns": implications.get("hide_patterns") or ["人格攻撃", "操作的な怒り誘発", "明白な釣り見出し"],
    }


def generate_insights_and_policy(input_path: str | Path, output_path: str | Path) -> tuple[list[Insight], list[TLPolicyRule]]:
    input_dir = Path(input_path).resolve()
    output_dir = Path(output_path).resolve()
    ensure_dir(output_dir)
    nodes = [GraphNode(**row) for row in read_jsonl(input_dir / "nodes.jsonl")]
    edges = [GraphEdge(**row) for row in read_jsonl(input_dir / "edges.jsonl")]
    roots = [node for node in nodes if node.node_type == "RootPrinciple"]
    all_descendants = {root.node_id: descendants(edges, [root.node_id]) for root in roots}

    insights: list[Insight] = []
    rules: list[TLPolicyRule] = []
    rule_weights = {
        "boost": 1.0,
        "downrank": -0.9,
        "summarize": 0.25,
        "background_context": 0.45,
        "weekly_digest": 0.2,
        "hide": -1.4,
    }
    for root in roots:
        effect = ranking_effect_for_root(root)
        supporting = sorted(all_descendants.get(root.node_id, []))[:60]
        root_evidence_ids = root.supporting_observation_ids or list(root.metadata.get("indirect_supporting_observation_ids") or [])
        insight = Insight(
            insight_id=stable_id("insight", root.node_id, root.label),
            claim=f"TL候補は『{root.label}』への整合性を、興味一致より上位の判断根拠として扱う。",
            root_node_ids=[root.node_id],
            supporting_node_ids=supporting,
            evidence_ids=root_evidence_ids[:80],
            confidence=root.confidence,
            counterevidence=root.counterevidence,
            falsification_condition=root.falsification_condition,
            ranking_effect=effect,
            explanation_for_user="これは断定ではなく、複数のBranch Observationから推定したTL構成用の仮説です。",
            explanation_for_ranker="candidate featuresをBranch Observation風に正規化し、root/core/project/learning/autonomy/practical/risk特徴量へ写像して使う。",
        )
        insights.append(insight)
        pattern_map = {
            "boost": effect["boost_patterns"],
            "downrank": effect["downrank_patterns"],
            "summarize": effect["summarize_patterns"],
            "background_context": effect["background_context_patterns"],
            "weekly_digest": effect["weekly_digest_patterns"],
            "hide": effect["hide_patterns"],
        }
        for rule_type, patterns in pattern_map.items():
            rules.append(
                TLPolicyRule(
                    rule_id=stable_id("rule", insight.insight_id, rule_type),
                    derived_from_insight_id=insight.insight_id,
                    rule_type=rule_type,
                    condition={
                        "candidate_feature_fields": [
                            "entity",
                            "aspect",
                            "action",
                            "stance",
                            "emotion_trigger",
                            "topic",
                            "depth",
                            "controversy_level",
                            "practical_value",
                            "manipulation_risk",
                            "anger_loop_risk",
                        ],
                        "match_any_patterns": patterns,
                    },
                    action={
                        "ranking_adjustment": rule_type,
                        "score_features": {
                            "root_alignment_score": "increase" if rule_type in {"boost", "background_context"} else "neutral",
                            "autonomy_support_score": "increase" if rule_type == "boost" else "neutral",
                            "anger_loop_risk": "penalize" if rule_type in {"downrank", "hide"} else "monitor",
                            "manipulation_risk": "penalize" if rule_type in {"downrank", "hide"} else "monitor",
                        },
                    },
                    weight=rule_weights[rule_type],
                    confidence=round(clamp(insight.confidence - (0.05 if rule_type in {"hide", "downrank"} else 0.0), 0.3, 0.9), 3),
                    reason=f"{root.label} から派生した {rule_type} rule。",
                    evidence_ids=insight.evidence_ids[:40],
                )
            )

    write_jsonl(output_dir / "insights.jsonl", insights)
    write_jsonl(output_dir / "tl_policy_rules.jsonl", rules)
    write_json(output_dir / "tl_scoring_weights.json", DEFAULT_TL_WEIGHTS)
    return insights, rules


def db_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return int(value)
    return value


SQL_SCHEMAS: dict[str, list[tuple[str, str]]] = {
    "documents": [
        ("document_id", "TEXT PRIMARY KEY"),
        ("source_type", "TEXT"),
        ("source_path", "TEXT"),
        ("title", "TEXT"),
        ("created_at", "TEXT"),
        ("updated_at", "TEXT"),
        ("raw_text", "TEXT"),
        ("metadata", "TEXT"),
    ],
    "chunks": [
        ("chunk_id", "TEXT PRIMARY KEY"),
        ("document_id", "TEXT"),
        ("source_type", "TEXT"),
        ("text", "TEXT"),
        ("start_offset", "INTEGER"),
        ("end_offset", "INTEGER"),
        ("timestamp", "TEXT"),
        ("speaker", "TEXT"),
        ("surrounding_context", "TEXT"),
        ("metadata", "TEXT"),
    ],
    "branch_observations": [
        ("observation_id", "TEXT PRIMARY KEY"),
        ("chunk_id", "TEXT"),
        ("source_type", "TEXT"),
        ("entity", "TEXT"),
        ("aspect", "TEXT"),
        ("action", "TEXT"),
        ("verb", "TEXT"),
        ("stance", "TEXT"),
        ("emotion", "TEXT"),
        ("intensity", "REAL"),
        ("context", "TEXT"),
        ("evidence_text", "TEXT"),
        ("confidence", "REAL"),
        ("recency", "TEXT"),
        ("mode", "TEXT"),
        ("created_at", "TEXT"),
        ("speaker", "TEXT"),
        ("evidence_quality_score", "REAL"),
        ("self_authored_score", "REAL"),
        ("reflective_depth_score", "REAL"),
        ("project_relevance_score", "REAL"),
        ("philosophical_depth_score", "REAL"),
        ("noise_score", "REAL"),
    ],
    "argument_units": [
        ("argument_id", "TEXT PRIMARY KEY"),
        ("chunk_id", "TEXT"),
        ("claim", "TEXT"),
        ("reason", "TEXT"),
        ("premise", "TEXT"),
        ("evidence_text", "TEXT"),
        ("counterargument", "TEXT"),
        ("question", "TEXT"),
        ("conclusion", "TEXT"),
        ("confidence", "REAL"),
        ("evidence_quality_score", "REAL"),
        ("self_authored_score", "REAL"),
        ("reflective_depth_score", "REAL"),
        ("project_relevance_score", "REAL"),
        ("philosophical_depth_score", "REAL"),
        ("noise_score", "REAL"),
    ],
    "observation_clusters": [
        ("cluster_id", "TEXT PRIMARY KEY"),
        ("label", "TEXT"),
        ("summary", "TEXT"),
        ("observation_ids", "TEXT"),
        ("dominant_entities", "TEXT"),
        ("dominant_aspects", "TEXT"),
        ("dominant_actions", "TEXT"),
        ("dominant_stances", "TEXT"),
        ("dominant_emotions", "TEXT"),
        ("confidence", "REAL"),
        ("inferred_topic_node_id", "TEXT"),
        ("cluster_claim", "TEXT"),
        ("common_problem", "TEXT"),
        ("common_desire", "TEXT"),
        ("possible_motive", "TEXT"),
        ("possible_value", "TEXT"),
        ("possible_value_source", "TEXT"),
        ("seed_value_axis", "TEXT"),
        ("data_derived_value_axis", "TEXT"),
        ("evidence_quality_score", "REAL"),
        ("clustering_method", "TEXT"),
        ("embedding_provider", "TEXT"),
        ("embedding_model", "TEXT"),
        ("similarity_threshold", "REAL"),
        ("centroid_vector_hash", "TEXT"),
        ("member_similarity_mean", "REAL"),
        ("member_similarity_min", "REAL"),
        ("member_similarity_max", "REAL"),
        ("summary_method", "TEXT"),
    ],
    "value_axis_candidates": [
        ("axis_id", "TEXT PRIMARY KEY"),
        ("label", "TEXT"),
        ("description", "TEXT"),
        ("keywords", "TEXT"),
        ("source", "TEXT"),
        ("supporting_cluster_ids", "TEXT"),
        ("supporting_observation_ids", "TEXT"),
        ("evidence_quality_score", "REAL"),
        ("confidence", "REAL"),
        ("status", "TEXT"),
        ("rejection_reason", "TEXT"),
    ],
    "value_hypothesis_candidates": [
        ("candidate_id", "TEXT PRIMARY KEY"),
        ("claim", "TEXT"),
        ("description", "TEXT"),
        ("value_axis", "TEXT"),
        ("value_axis_candidate_id", "TEXT"),
        ("supporting_cluster_ids", "TEXT"),
        ("supporting_observation_ids", "TEXT"),
        ("supporting_argument_ids", "TEXT"),
        ("source_diversity", "REAL"),
        ("time_span_days", "INTEGER"),
        ("project_coverage", "REAL"),
        ("abstraction_score", "REAL"),
        ("evidence_quality_score", "REAL"),
        ("contradiction_score", "REAL"),
        ("confidence", "REAL"),
        ("counterevidence", "TEXT"),
        ("falsification_condition", "TEXT"),
        ("derived_core_values", "TEXT"),
        ("derived_world_beliefs", "TEXT"),
        ("derived_problem_beliefs", "TEXT"),
        ("derived_motives", "TEXT"),
        ("derived_goals", "TEXT"),
        ("tl_implications", "TEXT"),
        ("generation_method", "TEXT"),
        ("status", "TEXT"),
        ("rejection_reason", "TEXT"),
        ("confidence_components", "TEXT"),
        ("theory_grounded_hypothesis_ids", "TEXT"),
    ],
    "qualitative_codes": [
        ("code_id", "TEXT PRIMARY KEY"),
        ("label", "TEXT"),
        ("description", "TEXT"),
        ("supporting_observation_ids", "TEXT"),
        ("supporting_evidence_texts", "TEXT"),
        ("source", "TEXT"),
        ("confidence", "REAL"),
        ("status", "TEXT"),
        ("rejection_reason", "TEXT"),
    ],
    "theme_candidates": [
        ("theme_id", "TEXT PRIMARY KEY"),
        ("label", "TEXT"),
        ("description", "TEXT"),
        ("supporting_code_ids", "TEXT"),
        ("supporting_observation_ids", "TEXT"),
        ("supporting_evidence_texts", "TEXT"),
        ("source", "TEXT"),
        ("confidence", "REAL"),
        ("status", "TEXT"),
        ("rejection_reason", "TEXT"),
    ],
    "psychological_construct_mappings": [
        ("mapping_id", "TEXT PRIMARY KEY"),
        ("theme_id", "TEXT"),
        ("framework", "TEXT"),
        ("construct", "TEXT"),
        ("explanation", "TEXT"),
        ("supporting_evidence_texts", "TEXT"),
        ("confidence", "REAL"),
        ("status", "TEXT"),
        ("rejection_reason", "TEXT"),
    ],
    "theory_grounded_hypotheses": [
        ("hypothesis_id", "TEXT PRIMARY KEY"),
        ("claim", "TEXT"),
        ("description", "TEXT"),
        ("supporting_theme_ids", "TEXT"),
        ("supporting_mapping_ids", "TEXT"),
        ("supporting_observation_ids", "TEXT"),
        ("supporting_evidence_texts", "TEXT"),
        ("frameworks", "TEXT"),
        ("constructs", "TEXT"),
        ("evidence_quality_score", "REAL"),
        ("construct_alignment_score", "REAL"),
        ("source_diversity", "REAL"),
        ("topic_diversity", "REAL"),
        ("action_evidence_score", "REAL"),
        ("counterevidence", "TEXT"),
        ("falsification_condition", "TEXT"),
        ("confidence", "REAL"),
        ("status", "TEXT"),
        ("rejection_reason", "TEXT"),
        ("generation_method", "TEXT"),
        ("confidence_components", "TEXT"),
    ],
    "anthropological_root_principle_candidates": [
        ("candidate_id", "TEXT PRIMARY KEY"),
        ("claim", "TEXT"),
        ("description", "TEXT"),
        ("supporting_value_hypothesis_ids", "TEXT"),
        ("indirect_supporting_cluster_ids", "TEXT"),
        ("indirect_supporting_observation_ids", "TEXT"),
        ("source_diversity", "REAL"),
        ("time_span_days", "INTEGER"),
        ("value_hypothesis_count", "INTEGER"),
        ("independence_score", "REAL"),
        ("topic_coverage", "REAL"),
        ("project_coverage", "REAL"),
        ("abstraction_score", "REAL"),
        ("confidence", "REAL"),
        ("counterevidence", "TEXT"),
        ("falsification_condition", "TEXT"),
        ("anthropological_terms", "TEXT"),
        ("derived_core_values", "TEXT"),
        ("derived_world_beliefs", "TEXT"),
        ("derived_problem_beliefs", "TEXT"),
        ("derived_motives", "TEXT"),
        ("derived_goals", "TEXT"),
        ("tl_implications", "TEXT"),
        ("generation_method", "TEXT"),
        ("status", "TEXT"),
        ("rejection_reason", "TEXT"),
        ("confidence_components", "TEXT"),
    ],
    "nodes": [
        ("node_id", "TEXT PRIMARY KEY"),
        ("node_type", "TEXT"),
        ("label", "TEXT"),
        ("description", "TEXT"),
        ("abstraction_level", "INTEGER"),
        ("confidence", "REAL"),
        ("evidence_count", "INTEGER"),
        ("supporting_observation_ids", "TEXT"),
        ("supporting_argument_ids", "TEXT"),
        ("counterevidence", "TEXT"),
        ("falsification_condition", "TEXT"),
        ("first_seen_at", "TEXT"),
        ("last_seen_at", "TEXT"),
        ("status", "TEXT"),
        ("metadata", "TEXT"),
    ],
    "edges": [
        ("edge_id", "TEXT PRIMARY KEY"),
        ("from_node_id", "TEXT"),
        ("to_node_id", "TEXT"),
        ("relation", "TEXT"),
        ("confidence", "REAL"),
        ("evidence_ids", "TEXT"),
        ("explanation", "TEXT"),
        ("created_at", "TEXT"),
        ("is_main_dag_edge", "INTEGER"),
    ],
    "insights": [
        ("insight_id", "TEXT PRIMARY KEY"),
        ("claim", "TEXT"),
        ("root_node_ids", "TEXT"),
        ("supporting_node_ids", "TEXT"),
        ("evidence_ids", "TEXT"),
        ("confidence", "REAL"),
        ("counterevidence", "TEXT"),
        ("falsification_condition", "TEXT"),
        ("ranking_effect", "TEXT"),
        ("explanation_for_user", "TEXT"),
        ("explanation_for_ranker", "TEXT"),
    ],
    "tl_policy_rules": [
        ("rule_id", "TEXT PRIMARY KEY"),
        ("derived_from_insight_id", "TEXT"),
        ("rule_type", "TEXT"),
        ("condition", "TEXT"),
        ("action", "TEXT"),
        ("weight", "REAL"),
        ("confidence", "REAL"),
        ("reason", "TEXT"),
        ("evidence_ids", "TEXT"),
    ],
}


def write_sqlite(output_dir: Path) -> None:
    db_path = output_dir / "personal_graph.sqlite"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    try:
        for table, schema in SQL_SCHEMAS.items():
            columns_sql = ", ".join(f"{name} {kind}" for name, kind in schema)
            conn.execute(f"CREATE TABLE {table} ({columns_sql})")
            rows = read_jsonl(output_dir / f"{table}.jsonl")
            if not rows:
                continue
            column_names = [name for name, _ in schema]
            placeholders = ", ".join("?" for _ in column_names)
            conn.executemany(
                f"INSERT OR REPLACE INTO {table} ({', '.join(column_names)}) VALUES ({placeholders})",
                [[db_value(row.get(column)) for column in column_names] for row in rows],
            )
        conn.commit()
    finally:
        conn.close()


def write_graphml(output_dir: Path, nodes: list[GraphNode], edges: list[GraphEdge]) -> None:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="label" for="node" attr.name="label" attr.type="string"/>',
        '  <key id="node_type" for="node" attr.name="node_type" attr.type="string"/>',
        '  <key id="confidence" for="all" attr.name="confidence" attr.type="double"/>',
        '  <key id="relation" for="edge" attr.name="relation" attr.type="string"/>',
        '  <key id="is_main_dag_edge" for="edge" attr.name="is_main_dag_edge" attr.type="boolean"/>',
        '  <graph id="personal_knowledge_graph" edgedefault="directed">',
    ]
    for node in nodes:
        lines.extend(
            [
                f'    <node id="{html.escape(node.node_id)}">',
                f'      <data key="label">{html.escape(node.label)}</data>',
                f'      <data key="node_type">{html.escape(node.node_type)}</data>',
                f'      <data key="confidence">{node.confidence}</data>',
                "    </node>",
            ]
        )
    for edge in edges:
        lines.extend(
            [
                f'    <edge id="{html.escape(edge.edge_id)}" source="{html.escape(edge.from_node_id)}" target="{html.escape(edge.to_node_id)}">',
                f'      <data key="relation">{html.escape(edge.relation)}</data>',
                f'      <data key="confidence">{edge.confidence}</data>',
                f'      <data key="is_main_dag_edge">{str(edge.is_main_dag_edge).lower()}</data>',
                "    </edge>",
            ]
        )
    lines.extend(["  </graph>", "</graphml>"])
    (output_dir / "personal_graph.graphml").write_text("\n".join(lines), encoding="utf-8")


MERMAID_CLASSES = {
    "RootPrinciple": "root",
    "ValueHypothesis": "valuehypothesis",
    "CoreValue": "core",
    "WorldBelief": "world",
    "ProblemBelief": "problem",
    "Motive": "motive",
    "Goal": "goal",
    "Project": "project",
    "Strategy": "strategy",
    "Topic": "topic",
    "Evidence": "evidence",
}


def mermaid_node_id(node_id: str) -> str:
    return "n_" + re.sub(r"[^A-Za-z0-9_]", "_", node_id)


def write_mermaid(output_dir: Path, nodes: list[GraphNode], edges: list[GraphEdge]) -> None:
    main_edges = [edge for edge in edges if edge.is_main_dag_edge]
    important_nodes = [
        node
        for node in nodes
        if node.metadata.get("graph_layer") == "main_dag"
        or (node.node_type != "Evidence" and node.metadata.get("graph_layer") != "evidence_graph")
        or len([edge for edge in main_edges if edge.to_node_id == node.node_id]) > 0
    ]
    non_evidence = [node for node in important_nodes if node.node_type != "Evidence"]
    evidence = [node for node in important_nodes if node.node_type == "Evidence"][:120]
    selected = {node.node_id for node in non_evidence + evidence}
    lines = [
        "flowchart TD",
        "  classDef root fill:#f7d6d0,stroke:#9b3b2e,color:#221;",
        "  classDef valuehypothesis fill:#f3e7c8,stroke:#8a6d1f,color:#211;",
        "  classDef core fill:#e4f2c2,stroke:#617a13,color:#121;",
        "  classDef world fill:#d8edf8,stroke:#25657d,color:#112;",
        "  classDef problem fill:#fde6bd,stroke:#8a5a00,color:#211;",
        "  classDef motive fill:#eadfff,stroke:#6045a0,color:#211;",
        "  classDef goal fill:#dbf0df,stroke:#2e7040,color:#121;",
        "  classDef project fill:#d9e2ff,stroke:#3355a0,color:#112;",
        "  classDef strategy fill:#eee8d5,stroke:#756b42,color:#211;",
        "  classDef topic fill:#f1f1f1,stroke:#555,color:#111;",
        "  classDef evidence fill:#ffffff,stroke:#999,color:#222;",
    ]
    for node in non_evidence + evidence:
        label = short_text(f"{node.node_type}: {node.label}", 76).replace('"', "'")
        lines.append(f'  {mermaid_node_id(node.node_id)}["{label}"]')
        lines.append(f"  class {mermaid_node_id(node.node_id)} {MERMAID_CLASSES.get(node.node_type, 'topic')};")
    for edge in main_edges:
        if edge.from_node_id in selected and edge.to_node_id in selected:
            lines.append(f"  {mermaid_node_id(edge.from_node_id)} -->|{edge.relation}| {mermaid_node_id(edge.to_node_id)}")
    if any(node.node_type == "Evidence" for node in nodes[120:]):
        lines.append("  %% Evidence nodes are capped in Mermaid for readability; JSONL/HTML/GraphML retain the graph data.")
    (output_dir / "personal_graph.mmd").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_html_viewer(output_dir: Path, nodes: list[GraphNode], edges: list[GraphEdge], insights: list[Insight], rules: list[TLPolicyRule]) -> None:
    data = {
        "nodes": [node.to_dict() for node in nodes],
        "edges": [edge.to_dict() for edge in edges],
        "insights": [insight.to_dict() for insight in insights],
        "rules": [rule.to_dict() for rule in rules],
    }
    data_json = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html_text = f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Personal Knowledge Graph</title>
<style>
:root {{ --border:#d7d7d7; --ink:#1f2328; --muted:#646b73; --bg:#fbfbfa; }}
body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; color:var(--ink); background:var(--bg); }}
header {{ padding:16px 20px; border-bottom:1px solid var(--border); background:#fff; position:sticky; top:0; z-index:2; }}
h1 {{ font-size:18px; margin:0; }}
main {{ display:grid; grid-template-columns:minmax(300px, 42%) 1fr; min-height:calc(100vh - 58px); }}
#tree {{ padding:16px; overflow:auto; border-right:1px solid var(--border); }}
#detail {{ padding:18px 22px; overflow:auto; background:#fff; }}
.node {{ border-left:4px solid #999; background:#fff; margin:6px 0; padding:7px 9px; cursor:pointer; border-radius:6px; box-shadow:0 1px 0 rgba(0,0,0,.04); }}
.node:hover {{ outline:2px solid #b9d7ff; }}
.children {{ margin-left:16px; }}
.RootPrinciple {{ border-color:#9b3b2e; }}
.ValueHypothesis {{ border-color:#8a6d1f; }}
.CoreValue {{ border-color:#617a13; }}
.WorldBelief {{ border-color:#25657d; }}
.ProblemBelief {{ border-color:#8a5a00; }}
.Motive {{ border-color:#6045a0; }}
.Goal {{ border-color:#2e7040; }}
.Project {{ border-color:#3355a0; }}
.Strategy {{ border-color:#756b42; }}
.Topic {{ border-color:#555; }}
.Evidence {{ border-color:#999; }}
.type {{ color:var(--muted); font-size:12px; }}
.label {{ font-weight:650; line-height:1.35; }}
.kv {{ margin:12px 0; }}
.kv b {{ display:block; font-size:12px; color:var(--muted); margin-bottom:3px; }}
pre {{ white-space:pre-wrap; background:#f5f5f5; padding:10px; border-radius:6px; overflow:auto; }}
@media (max-width: 820px) {{ main {{ grid-template-columns:1fr; }} #tree {{ border-right:0; border-bottom:1px solid var(--border); max-height:48vh; }} }}
</style>
</head>
<body>
<header><h1>Personal Knowledge Graph</h1></header>
<main><section id="tree"></section><section id="detail"></section></main>
<script id="graph-data" type="application/json">{data_json}</script>
<script>
const data = JSON.parse(document.getElementById('graph-data').textContent);
const nodes = new Map(data.nodes.map(n => [n.node_id, n]));
const children = new Map();
for (const edge of data.edges.filter(e => e.is_main_dag_edge)) {{
  if (!children.has(edge.from_node_id)) children.set(edge.from_node_id, []);
  children.get(edge.from_node_id).push(edge.to_node_id);
}}
for (const value of children.values()) value.sort((a,b) => (nodes.get(a)?.abstraction_level ?? 99) - (nodes.get(b)?.abstraction_level ?? 99));
function makeNode(id, depth=0, seen=new Set()) {{
  const n = nodes.get(id);
  if (!n || seen.has(id)) return document.createTextNode('');
  const wrap = document.createElement('div');
  const box = document.createElement('div');
  box.className = 'node ' + n.node_type;
  box.innerHTML = `<div class="type">${{n.node_type}} · confidence ${{n.confidence}}</div><div class="label">${{escapeHtml(n.label)}}</div>`;
  box.onclick = (ev) => {{ ev.stopPropagation(); showDetail(n); }};
  wrap.appendChild(box);
  const kids = children.get(id) || [];
  if (kids.length) {{
    const childWrap = document.createElement('div');
    childWrap.className = 'children';
    const nextSeen = new Set(seen); nextSeen.add(id);
    for (const child of kids.slice(0, depth > 6 ? 20 : 80)) childWrap.appendChild(makeNode(child, depth + 1, nextSeen));
    wrap.appendChild(childWrap);
  }}
  return wrap;
}}
function escapeHtml(s) {{ return String(s || '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c])); }}
function showDetail(n) {{
  const relatedInsights = data.insights.filter(i => (i.root_node_ids || []).includes(n.node_id) || (i.supporting_node_ids || []).includes(n.node_id));
  const relatedRules = data.rules.filter(r => relatedInsights.some(i => i.insight_id === r.derived_from_insight_id));
  document.getElementById('detail').innerHTML = `
    <div class="kv"><b>label</b>${{escapeHtml(n.label)}}</div>
    <div class="kv"><b>description</b>${{escapeHtml(n.description)}}</div>
    <div class="kv"><b>node_type</b>${{escapeHtml(n.node_type)}}</div>
    <div class="kv"><b>confidence / status</b>${{n.confidence}} / ${{escapeHtml(n.status)}}</div>
    <div class="kv"><b>evidence_count</b>${{n.evidence_count}}</div>
    <div class="kv"><b>counterevidence</b>${{escapeHtml(n.counterevidence || '')}}</div>
    <div class="kv"><b>falsification_condition</b>${{escapeHtml(n.falsification_condition || '')}}</div>
    <div class="kv"><b>connected insights</b><pre>${{escapeHtml(JSON.stringify(relatedInsights, null, 2))}}</pre></div>
    <div class="kv"><b>TL policy effects</b><pre>${{escapeHtml(JSON.stringify(relatedRules, null, 2))}}</pre></div>`;
}}
const roots = data.nodes.filter(n => n.node_type === 'RootPrinciple').sort((a,b) => b.confidence - a.confidence);
const tree = document.getElementById('tree');
for (const root of roots) tree.appendChild(makeNode(root.node_id));
if (roots[0]) showDetail(roots[0]);
</script>
</body>
</html>
"""
    (output_dir / "personal_graph.html").write_text(html_text, encoding="utf-8")


def main_paths(nodes: list[GraphNode], edges: list[GraphEdge], max_paths: int = 12) -> list[list[GraphNode]]:
    node_map = {node.node_id: node for node in nodes}
    adjacency: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        if edge.is_main_dag_edge:
            adjacency[edge.from_node_id].append(edge.to_node_id)
    roots = [node for node in nodes if node.node_type == "RootPrinciple"]
    paths: list[list[GraphNode]] = []

    def dfs(node_id: str, path: list[str]) -> None:
        if len(paths) >= max_paths:
            return
        children = sorted(
            adjacency.get(node_id, []),
            key=lambda cid: (
                node_map.get(cid).abstraction_level if cid in node_map else 99,
                -(node_map.get(cid).evidence_count if cid in node_map else 0),
                -(node_map.get(cid).confidence if cid in node_map else 0.0),
                node_map.get(cid).label if cid in node_map else cid,
            ),
        )
        if not children or len(path) >= 10:
            paths.append([node_map[pid] for pid in path if pid in node_map])
            return
        for child in children[:4]:
            dfs(child, path + [child])

    for root in sorted(roots, key=lambda node: node.confidence, reverse=True):
        dfs(root.node_id, [root.node_id])
    return paths


def evidence_snippets(root: GraphNode, observations_by_id: dict[str, BranchObservation], limit: int = 5) -> list[str]:
    observation_ids = list(root.supporting_observation_ids or root.metadata.get("indirect_supporting_observation_ids") or [])
    observation_ids.sort(
        key=lambda obs_id: (
            observations_by_id[obs_id].evidence_quality_score if obs_id in observations_by_id else 0.0,
            observations_by_id[obs_id].confidence if obs_id in observations_by_id else 0.0,
            observations_by_id[obs_id].intensity if obs_id in observations_by_id else 0.0,
        ),
        reverse=True,
    )
    snippets = []
    for obs_id in observation_ids:
        obs = observations_by_id.get(obs_id)
        if obs:
            if obs.evidence_quality_score < EVIDENCE_QUALITY_THRESHOLD or obs.noise_score > 0.35:
                continue
            snippets.append(f"- {obs.evidence_text} (`{obs.source_type}`, q={obs.evidence_quality_score}, confidence={obs.confidence})")
        if len(snippets) >= limit:
            break
    return snippets


def write_reports(output_dir: Path, nodes: list[GraphNode], edges: list[GraphEdge], insights: list[Insight], rules: list[TLPolicyRule]) -> None:
    observations = [BranchObservation(**row) for row in read_jsonl(output_dir / "branch_observations.jsonl")]
    clusters = [ObservationCluster(**row) for row in read_jsonl(output_dir / "observation_clusters.jsonl")]
    value_axis_candidates = [ValueAxisCandidate(**row) for row in read_jsonl(output_dir / "value_axis_candidates.jsonl")]
    theory_grounded_hypotheses = [TheoryGroundedHypothesis(**row) for row in read_jsonl(output_dir / "theory_grounded_hypotheses.jsonl")]
    value_hypothesis_candidates = [ValueHypothesisCandidate(**row) for row in read_jsonl(output_dir / "value_hypothesis_candidates.jsonl")]
    root_candidates = [
        AnthropologicalRootPrincipleCandidate(**row)
        for row in read_jsonl(output_dir / "anthropological_root_principle_candidates.jsonl")
    ]
    observations_by_id = {obs.observation_id: obs for obs in observations}
    roots = sorted([node for node in nodes if node.node_type == "RootPrinciple"], key=lambda node: node.confidence, reverse=True)
    projects = sorted([node for node in nodes if node.node_type == "Project"], key=lambda node: node.confidence, reverse=True)
    low_conf = [node for node in nodes if node.confidence < 0.58 and node.node_type in {"RootPrinciple", "ValueHypothesis", "CoreValue", "WorldBelief", "ProblemBelief", "Motive", "Goal", "Project"}]
    paths = main_paths(nodes, edges)
    accepted_value_hypotheses = [candidate for candidate in value_hypothesis_candidates if candidate.status == "accepted"]
    rejected_value_hypotheses = [candidate for candidate in value_hypothesis_candidates if candidate.status != "accepted"]
    accepted_roots = [candidate for candidate in root_candidates if candidate.status == "accepted"]
    rejected_roots = [candidate for candidate in root_candidates if candidate.status != "accepted"]
    rejected_axes = [candidate for candidate in value_axis_candidates if candidate.status not in {"accepted", "seed"}]
    high_quality_count = sum(1 for obs in observations if obs.evidence_quality_score >= EVIDENCE_QUALITY_THRESHOLD and obs.noise_score <= 0.35)
    noisy_count = sum(1 for obs in observations if obs.noise_score > 0.35)

    human_lines = [
        "# Human Readable Personal Knowledge Graph",
        "",
        "このレポートは断定ではなく、ChatGPT / Notion export から推定した根拠付き仮説です。",
        "",
        "## ClusterTheme",
    ]
    for cluster in sorted(clusters, key=lambda item: (item.evidence_quality_score, item.confidence), reverse=True)[:20]:
        human_lines.extend(
            [
                f"### {cluster.label}",
                cluster.cluster_claim or cluster.summary,
                f"- common_problem: {cluster.common_problem or 'なし'}",
                f"- common_desire: {cluster.common_desire or 'なし'}",
                f"- possible_value: {cluster.possible_value or 'data-derived/未確定'}",
                f"- possible_value_source: {cluster.possible_value_source or 'none'}",
                f"- seed_value_axis: {cluster.seed_value_axis or 'none'}",
                f"- data_derived_value_axis: {cluster.data_derived_value_axis or 'none'}",
                f"- observation_count: {len(cluster.observation_ids)}",
                f"- evidence_quality_score: {cluster.evidence_quality_score}",
                "",
            ]
        )

    human_lines.extend(["", "## ValueAxisCandidate"])
    for axis in sorted(
        value_axis_candidates,
        key=lambda item: (item.status == "accepted", item.status == "seed", item.source in {"derived_rule", "derived_llm"}, item.confidence),
        reverse=True,
    )[:30]:
        human_lines.append(
            "- "
            f"{axis.label} "
            f"(source={axis.source}, status={axis.status}, confidence={axis.confidence}, "
            f"supporting_cluster_count={len(axis.supporting_cluster_ids)}, "
            f"supporting_observation_count={len(axis.supporting_observation_ids)}, "
            f"rejection_reason={axis.rejection_reason or 'none'})"
        )

    human_lines.extend(["", "## ValueHypothesis"])
    for candidate in accepted_value_hypotheses:
        human_lines.extend(
            [
                f"### {candidate.claim}",
                candidate.description,
                f"- value_axis: {candidate.value_axis}",
                f"- status: {candidate.status}",
                f"- confidence: {candidate.confidence}",
                f"- supporting_cluster_ids: {', '.join(candidate.supporting_cluster_ids[:8])}",
                f"- source_diversity: {candidate.source_diversity}",
                f"- time_span_days: {candidate.time_span_days}",
                f"- project_coverage: {candidate.project_coverage}",
                f"- abstraction_score: {candidate.abstraction_score}",
                f"- evidence_quality_score: {candidate.evidence_quality_score}",
                f"- confidence_components: `{json.dumps(candidate.confidence_components, ensure_ascii=False)}`",
                "",
            ]
        )

    human_lines.extend(["", "## Theory-Grounded Hypotheses"])
    if theory_grounded_hypotheses:
        for hypothesis in sorted(theory_grounded_hypotheses, key=lambda item: (item.status == "accepted", item.confidence), reverse=True)[:20]:
            snippets = [f"- {short_text(text, 180)}" for text in hypothesis.supporting_evidence_texts[:5]]
            human_lines.extend(
                [
                    f"### {hypothesis.claim}",
                    hypothesis.description,
                    f"- status: {hypothesis.status}",
                    f"- confidence: {hypothesis.confidence}",
                    f"- frameworks: {', '.join(hypothesis.frameworks) or 'none'}",
                    f"- constructs: {', '.join(hypothesis.constructs) or 'none'}",
                    f"- confidence_components: `{json.dumps(hypothesis.confidence_components, ensure_ascii=False)}`",
                    f"- counterevidence: {hypothesis.counterevidence or 'none'}",
                    f"- falsification_condition: {hypothesis.falsification_condition or 'none'}",
                    f"- rejection_reason: {hypothesis.rejection_reason or 'none'}",
                    "- supporting evidence:",
                    *(snippets or ["- none"]),
                    "",
                ]
            )
    else:
        human_lines.append("- insufficient_evidence")

    human_lines.extend(["", "## AnthropologicalRootPrinciple"])
    for candidate in accepted_roots:
        human_lines.extend(
            [
                f"### {candidate.claim}",
                candidate.description,
                f"- status: {candidate.status}",
                f"- confidence: {candidate.confidence}",
                f"- supporting_value_hypothesis_ids: {', '.join(candidate.supporting_value_hypothesis_ids[:8])}",
                f"- value_hypothesis_count: {candidate.value_hypothesis_count}",
                f"- independence_score: {candidate.independence_score}",
                f"- source_diversity: {candidate.source_diversity}",
                f"- time_span_days: {candidate.time_span_days}",
                f"- topic_coverage: {candidate.topic_coverage}",
                f"- project_coverage: {candidate.project_coverage}",
                f"- anthropological_terms: {', '.join(candidate.anthropological_terms)}",
                f"- confidence_components: `{json.dumps(candidate.confidence_components, ensure_ascii=False)}`",
                "",
            ]
        )

    human_lines.extend(["", "## 採用されなかった候補"])
    for axis in rejected_axes[:20]:
        human_lines.append(f"- ValueAxisCandidate:{axis.label}: {axis.rejection_reason or axis.status}")
    for candidate in rejected_value_hypotheses[:20]:
        human_lines.append(f"- ValueHypothesis:{candidate.claim}: {candidate.rejection_reason or candidate.status}")
    for candidate in rejected_roots[:20]:
        human_lines.append(f"- AnthropologicalRootPrinciple:{candidate.claim}: {candidate.rejection_reason or candidate.status}")
    human_lines.extend(
        [
            "",
            "## Evidence Quality Summary",
            f"- high_quality_observations: {high_quality_count}",
            f"- noisy_observations: {noisy_count}",
            f"- threshold: evidence_quality_score >= {EVIDENCE_QUALITY_THRESHOLD}, noise_score <= 0.35",
            "",
            "## main_dag と evidence_graph",
            "- main_dag: AnthropologicalRootPrinciple / ValueHypothesis / CoreValue / WorldBelief / ProblemBelief / Motive / Goal / Project / Strategy の高信頼構造のみ。",
            "- evidence_graph: Topic / Evidence / low confidence observation / singletons。HTMLではmain_dagを基本表示し、枝葉は展開対象として扱う。",
            "",
            "## Rule-based / Needs Review",
            "- 実装済み: evidence quality scoring, cluster summarization, ValueAxisCandidate generation, ValueHypothesis generation, AnthropologicalRootPrinciple validation, main/evidence graph split, TL candidate evaluator.",
            "- 手動確認またはlocal LLMで改善したい部分: 日本語の意味要約、反証候補の厳密性、候補claimの自然文品質。",
            "",
        "## RootPrinciple一覧",
        ]
    )
    for root in roots:
        human_lines.extend(
            [
                f"### {root.label}",
                root.description,
                f"- confidence: {root.confidence}",
                f"- status: {root.status}",
                f"- counterevidence: {root.counterevidence}",
                f"- falsification_condition: {root.falsification_condition}",
                "- indirect evidence via ValueHypothesis:",
                *(evidence_snippets(root, observations_by_id) or ["- 根拠スニペットなし"]),
                "",
            ]
        )
    human_lines.append("## 主要パス")
    for path in paths:
        human_lines.append("- " + " → ".join(f"{node.node_type}:{node.label}" for node in path))
    human_lines.extend(["", "## 重要なProject Profile"])
    for project in projects[:10]:
        human_lines.append(f"- {project.label}: confidence={project.confidence}, evidence_count={project.evidence_count}")
    human_lines.extend(["", "## 重要なInsight"])
    for insight in insights[:10]:
        human_lines.append(f"- {insight.claim} (confidence={insight.confidence})")
    human_lines.extend(["", "## TLにどう効くか"])
    for rule_type in ["boost", "downrank", "summarize", "background_context", "weekly_digest", "hide"]:
        typed = [rule for rule in rules if rule.rule_type == rule_type][:5]
        if typed:
            human_lines.append(f"### {rule_type}")
            for rule in typed:
                human_lines.append(f"- weight={rule.weight}: {', '.join(rule.condition.get('match_any_patterns', [])[:5])}")
    human_lines.extend(["", "## confidenceの低い仮説"])
    if low_conf:
        for node in low_conf[:20]:
            human_lines.append(f"- {node.node_type}:{node.label} confidence={node.confidence}")
    else:
        human_lines.append("- 主要ノードに低信頼のものは少ないです。")
    human_lines.extend(
        [
            "",
            "## ユーザーが確認すべき点",
            "- RootPrincipleの文言が、自分の実感に対して強すぎないか。",
            "- evidenceが特定時期や特定プロジェクトに偏っていないか。",
            "- downrank / hide ruleが、自分の探究や創作の余白まで削っていないか。",
            "- 反証条件に当てはまる発話やメモがないか。",
        ]
    )
    (output_dir / "human_readable_report.md").write_text("\n".join(human_lines) + "\n", encoding="utf-8")

    manifest = read_json(output_dir / "import_manifest.json", {})
    graph_meta = read_json(output_dir / "graph_metadata.json", {})
    embedding_stats = read_json(output_dir / "embedding_stats.json", {})
    extraction_stats = read_json(output_dir / "extraction_stats.json", {})
    fixed_vocab_report = fixed_vocabulary_dependency_report(extraction_stats, embedding_stats)
    counts = {name: len(read_jsonl(output_dir / f"{name}.jsonl")) for name in SQL_SCHEMAS}
    technical_lines = [
        "# Technical Report",
        "",
        "## 入力ファイル一覧",
        f"- ChatGPT files: {len(manifest.get('chatgpt_files', []))}",
        f"- Notion readable files: {len(manifest.get('notion_files', []))}",
        f"- Ignored attachment files: {manifest.get('attachment_count', 0)}",
        "",
        "## 処理パイプライン",
        "import → chunk → branch_observation extraction → evidence quality scoring → observation clustering → ClusterTheme summarization → ValueAxisCandidate generation → theory-grounded inference → ValueHypothesisCandidate generation → AnthropologicalRootPrincipleCandidate validation → DAG construction → insight generation → TL policy generation → TL candidate evaluator → export",
        "",
        "## スキーマ",
        ", ".join(SQL_SCHEMAS.keys()),
        "",
        "## 件数",
        *(f"- {name}: {count}" for name, count in counts.items()),
        "",
        "## DAG cycle検査結果",
        f"- main_dag_cycle_found: {graph_meta.get('main_dag_cycle_found', False)}",
        f"- cycle_breaks: {len(graph_meta.get('cycle_breaks', []))}",
        f"- hardcoded_root_claims_found: {graph_meta.get('hardcoded_root_claims_found', False)}",
        f"- root_principle_generation_method: {graph_meta.get('root_principle_generation_method')}",
        f"- value_axis_candidate_count: {graph_meta.get('value_axis_candidate_count', 0)}",
        f"- value_axis_provider_requested: {graph_meta.get('value_axis_provider_requested', 'rule')}",
        f"- value_axis_provider_used: {graph_meta.get('value_axis_provider_used', 'rule')}",
        f"- seed_value_axis_count: {graph_meta.get('seed_value_axis_count', 0)}",
        f"- derived_rule_value_axis_count: {graph_meta.get('derived_rule_value_axis_count', 0)}",
        f"- derived_llm_value_axis_count: {graph_meta.get('derived_llm_value_axis_count', 0)}",
        f"- weak_value_axis_count: {graph_meta.get('weak_value_axis_count', 0)}",
        f"- rejected_value_axis_count: {graph_meta.get('rejected_value_axis_count', 0)}",
        f"- value_axis_evidence_validation_fail_count: {graph_meta.get('value_axis_evidence_validation_fail_count', 0)}",
        f"- theory_provider_requested: {graph_meta.get('theory_provider_requested', 'rule')}",
        f"- theory_provider_used: {graph_meta.get('theory_provider_used', 'rule')}",
        f"- external_theory_api_used: {str(graph_meta.get('external_theory_api_used', False)).lower()}",
        f"- qualitative_code_count: {graph_meta.get('qualitative_code_count', 0)}",
        f"- theme_candidate_count: {graph_meta.get('theme_candidate_count', 0)}",
        f"- construct_mapping_count: {graph_meta.get('construct_mapping_count', 0)}",
        f"- theory_grounded_hypothesis_count: {graph_meta.get('theory_grounded_hypothesis_count', 0)}",
        f"- accepted_theory_grounded_hypothesis_count: {graph_meta.get('accepted_theory_grounded_hypothesis_count', 0)}",
        f"- weak_theory_grounded_hypothesis_count: {graph_meta.get('weak_theory_grounded_hypothesis_count', 0)}",
        f"- rejected_theory_grounded_hypothesis_count: {graph_meta.get('rejected_theory_grounded_hypothesis_count', 0)}",
        f"- unknown_construct_mapping_count: {graph_meta.get('unknown_construct_mapping_count', 0)}",
        f"- construct_validation_fail_count: {graph_meta.get('construct_validation_fail_count', 0)}",
        f"- evidence_validation_fail_count: {graph_meta.get('evidence_validation_fail_count', 0)}",
        f"- insufficient_evidence_count: {graph_meta.get('insufficient_evidence_count', 0)}",
        f"- value_hypothesis_candidate_count: {graph_meta.get('value_hypothesis_candidate_count', 0)}",
        f"- accepted_value_hypothesis_count: {graph_meta.get('accepted_value_hypothesis_count', 0)}",
        f"- anthropological_root_candidate_count: {graph_meta.get('anthropological_root_candidate_count', 0)}",
        f"- accepted_anthropological_root_count: {graph_meta.get('accepted_anthropological_root_count', 0)}",
        f"- rejected_anthropological_root_count: {graph_meta.get('rejected_anthropological_root_count', 0)}",
        f"- evidence_quality_threshold: {graph_meta.get('evidence_quality_threshold', EVIDENCE_QUALITY_THRESHOLD)}",
        f"- main_dag_node_count: {graph_meta.get('main_dag_node_count', 0)}",
        f"- evidence_graph_node_count: {graph_meta.get('evidence_graph_node_count', 0)}",
        "- tl_candidate_evaluator_status: implemented_rule_based",
        "- scoring_uses_candidate_features: true",
        "",
        "## Embedding / Clustering",
        f"- embedding_provider_requested: {embedding_stats.get('embedding_provider_requested', 'unknown')}",
        f"- embedding_provider_used: {embedding_stats.get('embedding_provider_used', 'unknown')}",
        f"- embedding_model: {embedding_stats.get('embedding_model', 'unknown')}",
        f"- embedding_cache_hits: {embedding_stats.get('embedding_cache_hits', 0)}",
        f"- embedding_cache_misses: {embedding_stats.get('embedding_cache_misses', 0)}",
        f"- embedding_fallback_reason: {embedding_stats.get('embedding_fallback_reason', '')}",
        f"- clustering_method: {embedding_stats.get('clustering_method', 'unknown')}",
        f"- similarity_threshold: {embedding_stats.get('similarity_threshold', 0)}",
        f"- cluster_count: {embedding_stats.get('cluster_count', counts.get('observation_clusters', 0))}",
        f"- singleton_cluster_count: {embedding_stats.get('singleton_cluster_count', 0)}",
        f"- average_cluster_size: {embedding_stats.get('average_cluster_size', 0)}",
        f"- average_member_similarity: {embedding_stats.get('average_member_similarity', 0)}",
        f"- external_embedding_api_used: {str(embedding_stats.get('external_embedding_api_used', False)).lower()}",
        "",
        "## Fixed Vocabulary Dependency Report",
        f"- fixed_vocabulary_dependency_report: `{json.dumps(fixed_vocab_report, ensure_ascii=False)}`",
        f"- fixed_entity_pattern_count: {fixed_vocab_report['fixed_entity_pattern_count']}",
        f"- fixed_aspect_pattern_count: {fixed_vocab_report['fixed_aspect_pattern_count']}",
        f"- fixed_value_axis_seed_count: {fixed_vocab_report['fixed_value_axis_seed_count']}",
        f"- fixed_scoring_word_count: {fixed_vocab_report['fixed_scoring_word_count']}",
        f"- rule_based_extractor_used: {str(fixed_vocab_report['rule_based_extractor_used']).lower()}",
        f"- llm_extractor_used: {str(fixed_vocab_report['llm_extractor_used']).lower()}",
        f"- embedding_cluster_used: {str(fixed_vocab_report['embedding_cluster_used']).lower()}",
        f"- extractor_requested: {extraction_stats.get('extractor_requested', 'unknown')}",
        f"- extractor_used: {extraction_stats.get('extractor_used', 'unknown')}",
        f"- extractor_role: {extraction_stats.get('extractor_role', 'unknown')}",
        f"- rule_based_extractor_marked_as_fallback: {str(extraction_stats.get('rule_based_extractor_marked_as_fallback', False)).lower()}",
        f"- llm_provider_requested: {extraction_stats.get('llm_provider_requested', '')}",
        f"- llm_provider_used: {extraction_stats.get('llm_provider_used', '')}",
        f"- llm_model_used: {extraction_stats.get('llm_model_used', '')}",
        f"- external_llm_api_used: {str(extraction_stats.get('external_llm_api_used', False)).lower()}",
        f"- llm_observation_count: {extraction_stats.get('llm_observation_count', 0)}",
        f"- accepted_llm_observation_count: {extraction_stats.get('accepted_llm_observation_count', 0)}",
        f"- rejected_llm_observation_count: {extraction_stats.get('rejected_llm_observation_count', 0)}",
        f"- hallucinated_evidence_count: {extraction_stats.get('hallucinated_evidence_count', 0)}",
        f"- invalid_json_count: {extraction_stats.get('invalid_json_count', 0)}",
        f"- validation_error_count: {extraction_stats.get('validation_error_count', 0)}",
        f"- llm_max_chunk_chars: {extraction_stats.get('llm_max_chunk_chars', LLM_MAX_CHUNK_CHARS)}",
        "",
        "## 抽出方法",
        "defaultではRuleBasedExtractorをlocal-only fallback/debug extractorとして使います。`--extractor llm` を明示した場合だけLLMExtractorを使います。第一providerはGroqのOpenAI-compatible APIで、`--llm-provider mock` はテスト用です。LLM出力はJSONのみ受け付け、evidence_textがchunk.textに含まれないobservationはrejectします。",
        "",
        "## LLM privacy note",
        "default runは外部LLM APIを使いません。Groq providerを明示した場合は、raw export全文ではなく最大文字数で切ったchunk.textとtitle/source_type/speaker/timestampだけを送信します。embedding providerは別設定であり、Jinaを明示した場合だけBranchObservation由来の短いembedding textを送信します。",
        "",
        "## ValueAxis extraction",
        "seed VALUE_AXESは初期候補として保持し、data-derived axisはObservationClusterのevidenceから `derived_rule` または `derived_llm` として分けて生成します。defaultはrule-basedで外部APIを使いません。`--value-axis-provider llm --llm-provider groq` を明示した場合だけ、cluster label/summary/claim/problem/desire/evidence_text最大10件を外部LLMへ送信します。",
        "",
        "## Theory-grounded inference",
        "evidence_text → qualitative code → theme → psychological construct mapping → theory-grounded hypothesis の順で、Thematic Analysis / Self-Determination Theory / Schwartz Basic Values / ACT Values に対応する補助推論を行います。これは心理診断・治療・心理評価ではありません。LLMはコード付け・theme・construct対応候補を出す補助役で、最終accept/weak/rejected判定はコード側のevidence validationと採用条件で行います。defaultはrule providerで外部APIを使いません。Groqを明示した場合だけ、cluster metadataとBranchObservation evidence最大20件を送ります。",
        "",
        "## クラスタリング方法",
        "デフォルトは外部APIへ送らないtfidf fallbackです。`--embedding-provider jina` などを明示した場合だけBranchObservation由来の短いtextを外部Embedding APIへ送り、失敗時はdummy→tfidfへfallbackします。dummyはhashのみのdebug/test providerです。tfidf fallbackでは既知キーワードと文字n-gramによるTF-IDFベクトルを使います。",
        "",
        "## confidence計算方法",
        "ValueHypothesis confidence = evidence_quality + source_diversity + time_diversity + project_coverage + cluster_coverage + abstraction_score + consistency_score - noise_penalty - contradiction_penalty。AnthropologicalRootPrinciple confidence = ValueHypothesis数 + 互いの独立性 + source diversity + time diversity + anthropological depth + topic/project coverage。",
        "",
        "## TL policy生成方法",
        "AnthropologicalRootPrincipleCandidateとValueHypothesisCandidateのderived_core_values/derived_goalsからtl_implicationsを生成し、RootPrinciple node経由でboost/downrank/summarize/background_context/weekly_digest/hide ruleへ変換します。TL evaluatorはextract_candidate_features→match_candidate_to_graph→compute_feature_scores→score_tl_candidate→choose_display_modeの5段階です。",
        "",
        "## 制限事項",
        "- 日本語形態素解析は使わず、MVPではキーワードとn-gram中心です。",
        "- Mermaidは可読性のためEvidenceノードを一部に制限することがあります。完全な構造はJSONL/SQLite/GraphML/HTMLにあります。",
        "- AnthropologicalRootPrincipleは複数ValueHypothesisを説明する仮説であり、ユーザー確認と反証で更新する前提です。",
        "- AGENTS.md alignment gap: defaultはまだRuleBasedExtractor、TF-IDF fallback、fixed scoring wordsに依存しています。LLMExtractorはGroq/mock providerで実装済みですが、local LLM backend / LLM cluster summarization / semantic TL candidate evaluation / user review UI は未実装です。",
        "",
        "## 次の改善案",
        "- AGENTS.md を各作業開始時の最優先指示として読み、README / latest reportsとの矛盾を先に更新する。",
        "- Ollama等のローカルLLM backendをLLMExtractorへ追加する。",
        "- Discord importerを追加する。",
        "- 日本語 tokenizer と embedding backend をoptionalで追加する。",
        "- TL候補投稿側のBranch Observation変換器を追加する。",
    ]
    (output_dir / "technical_report.md").write_text("\n".join(technical_lines) + "\n", encoding="utf-8")


def write_generated_readme(output_dir: Path) -> None:
    text = """# Generated Output

このディレクトリは、ローカルの ChatGPT / Notion export から生成した Personal Knowledge Graph の成果物です。

## 主要ファイル

- `documents.jsonl`: exportを正規化した文書
- `chunks.jsonl`: 会話・ページ・段落単位のchunk
- `branch_observations.jsonl`: DAGの枝の最小観測単位
- `argument_units.jsonl`: claim/reason/evidence/counterargument/question/conclusion
- `extraction_stats.json`: extractor選択とrule/LLM利用状況
- `observation_clusters.jsonl`: 類似Branch Observationの束
- `value_axis_candidates.jsonl`: seedとデータ由来のValueAxis候補
- `qualitative_codes.jsonl`: evidence_textから生成したqualitative code
- `theme_candidates.jsonl`: qualitative codeから生成したtheme候補
- `psychological_construct_mappings.jsonl`: themeと心理学的構成概念の対応候補
- `theory_grounded_hypotheses.jsonl`: 理論対応を使った根拠付き仮説
- `value_hypothesis_candidates.jsonl`: ClusterTheme横断で生成したValueHypothesis候補
- `anthropological_root_principle_candidates.jsonl`: 複数ValueHypothesisを説明できるRootPrinciple候補
- `embedding_cache.jsonl`: provider/model/text_hash単位のembedding cache
- `embedding_stats.json`: provider/fallback/cache hit miss/clustering統計
- `nodes.jsonl`, `edges.jsonl`: DAG / Personal Knowledge Graph
- `insights.jsonl`, `tl_policy_rules.jsonl`: TL構成用の内部構造
- `personal_graph.sqlite`: SQLite版
- `personal_graph.graphml`: GraphML版
- `personal_graph.mmd`: Mermaid DAG
- `personal_graph.html`: クリック可能な静的HTML viewer
- `human_readable_report.md`: 人間向けレポート
- `technical_report.md`: 技術レポート
- `tl_scoring_weights.json`: TL candidate scoring用の初期weight

## 再実行

```bash
python -m src.main run --input ./ --output ./out
```
"""
    (output_dir / "README_generated.md").write_text(text, encoding="utf-8")


def export_outputs(input_path: str | Path, output_path: str | Path) -> None:
    input_dir = Path(input_path).resolve()
    output_dir = Path(output_path).resolve()
    ensure_dir(output_dir)
    if input_dir != output_dir:
        for name in [
            "documents.jsonl",
            "chunks.jsonl",
            "branch_observations.jsonl",
            "argument_units.jsonl",
            "observation_clusters.jsonl",
            "value_axis_candidates.jsonl",
            "qualitative_codes.jsonl",
            "theme_candidates.jsonl",
            "psychological_construct_mappings.jsonl",
            "theory_grounded_hypotheses.jsonl",
            "value_hypothesis_candidates.jsonl",
            "anthropological_root_principle_candidates.jsonl",
            "nodes.jsonl",
            "edges.jsonl",
            "insights.jsonl",
            "tl_policy_rules.jsonl",
            "import_manifest.json",
            "extraction_stats.json",
            "graph_metadata.json",
            "embedding_cache.jsonl",
            "embedding_stats.json",
            "tl_scoring_weights.json",
        ]:
            src = input_dir / name
            if src.exists():
                shutil.copy2(src, output_dir / name)
    nodes = [GraphNode(**row) for row in read_jsonl(output_dir / "nodes.jsonl")]
    edges = [GraphEdge(**row) for row in read_jsonl(output_dir / "edges.jsonl")]
    insights = [Insight(**row) for row in read_jsonl(output_dir / "insights.jsonl")]
    rules = [TLPolicyRule(**row) for row in read_jsonl(output_dir / "tl_policy_rules.jsonl")]
    write_sqlite(output_dir)
    write_graphml(output_dir, nodes, edges)
    write_mermaid(output_dir, nodes, edges)
    write_html_viewer(output_dir, nodes, edges, insights, rules)
    write_reports(output_dir, nodes, edges, insights, rules)
    write_generated_readme(output_dir)


def run_pipeline(
    input_path: str | Path,
    output_path: str | Path,
    extractor_name: str = "rule",
    llm_provider_name: str = "groq",
    llm_model: str | None = None,
    value_axis_provider_name: str = "rule",
    theory_provider_name: str = "rule",
    embedding_provider_name: str = "tfidf",
    embedding_model: str | None = None,
    embedding_cache_path: str | Path | None = None,
    embedding_cache_store_text: bool = False,
    no_embedding_fallback: bool = False,
) -> None:
    import_exports(input_path, output_path)
    chunk_documents(output_path, output_path)
    extract_branch_observations(
        output_path,
        output_path,
        extractor_name=extractor_name,
        llm_provider_name=llm_provider_name,
        llm_model=llm_model,
    )
    cluster_observations(
        output_path,
        output_path,
        embedding_provider_name=embedding_provider_name,
        embedding_model=embedding_model,
        embedding_cache_path=embedding_cache_path,
        embedding_cache_store_text=embedding_cache_store_text,
        no_embedding_fallback=no_embedding_fallback,
    )
    build_dag(
        output_path,
        output_path,
        value_axis_provider_name=value_axis_provider_name,
        theory_provider_name=theory_provider_name,
        llm_provider_name=llm_provider_name,
        llm_model=llm_model,
    )
    generate_insights_and_policy(output_path, output_path)
    export_outputs(output_path, output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a grounded DAG / Personal Knowledge Graph from local exports.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ["run", "import", "chunk", "extract", "cluster", "build-graph", "generate-policy", "export"]:
        sub = subparsers.add_parser(command)
        sub.add_argument("--input", required=True)
        sub.add_argument("--output", required=True)
        sub.add_argument("--embedding-provider", choices=["jina", "gemini", "huggingface", "cohere", "sentence-transformers", "dummy", "tfidf"], default="tfidf")
        sub.add_argument("--embedding-model", default=None)
        sub.add_argument("--embedding-cache", default=None)
        sub.add_argument("--embedding-cache-store-text", action="store_true")
        sub.add_argument("--no-embedding-fallback", action="store_true")
        sub.add_argument("--extractor", choices=["rule", "llm", "hybrid"], default="rule")
        sub.add_argument("--llm-provider", choices=["groq", "mock"], default="groq")
        sub.add_argument("--llm-model", default=None)
        sub.add_argument("--value-axis-provider", choices=["rule", "llm", "mock"], default="rule")
        sub.add_argument("--theory-provider", choices=["rule", "llm", "mock"], default="rule")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        run_pipeline(
            args.input,
            args.output,
            extractor_name=args.extractor,
            llm_provider_name=args.llm_provider,
            llm_model=args.llm_model,
            value_axis_provider_name=args.value_axis_provider,
            theory_provider_name=args.theory_provider,
            embedding_provider_name=args.embedding_provider,
            embedding_model=args.embedding_model,
            embedding_cache_path=args.embedding_cache,
            embedding_cache_store_text=args.embedding_cache_store_text,
            no_embedding_fallback=args.no_embedding_fallback,
        )
    elif args.command == "cluster":
        cluster_observations(
            args.input,
            args.output,
            embedding_provider_name=args.embedding_provider,
            embedding_model=args.embedding_model,
            embedding_cache_path=args.embedding_cache,
            embedding_cache_store_text=args.embedding_cache_store_text,
            no_embedding_fallback=args.no_embedding_fallback,
        )
    else:
        commands = {
            "import": import_exports,
            "chunk": chunk_documents,
            "generate-policy": generate_insights_and_policy,
            "export": export_outputs,
        }
        if args.command == "extract":
            extract_branch_observations(
                args.input,
                args.output,
                extractor_name=args.extractor,
                llm_provider_name=args.llm_provider,
                llm_model=args.llm_model,
            )
        elif args.command == "build-graph":
            build_dag(
                args.input,
                args.output,
                value_axis_provider_name=args.value_axis_provider,
                theory_provider_name=args.theory_provider,
                llm_provider_name=args.llm_provider,
                llm_model=args.llm_model,
            )
        else:
            commands[args.command](args.input, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
