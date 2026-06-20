#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


SIGNAL_TYPES = {
    "interest",
    "long_term_interest",
    "active_question",
    "value",
    "thinking_style",
    "discussion_style",
    "content_preference",
    "avoidance",
    "project_intent",
    "emotional_trigger",
    "learning_style",
}

CONFIDENCE_NOTE = "この分析はエクスポートデータに基づく仮説であり、本人確認が必要"


@dataclass
class RunStats:
    files_read: Counter = field(default_factory=Counter)
    files_failed: list[dict[str, str]] = field(default_factory=list)
    item_counts: Counter = field(default_factory=Counter)
    chunk_counts: Counter = field(default_factory=Counter)
    signal_counts: Counter = field(default_factory=Counter)
    pii_counts: Counter = field(default_factory=Counter)
    total_chunks: int = 0
    total_signals: int = 0
    llm_used: bool = False
    llm_errors: list[str] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)


class PIIMasker:
    def __init__(self) -> None:
        prefectures = (
            "北海道|青森県|岩手県|宮城県|秋田県|山形県|福島県|茨城県|栃木県|群馬県|"
            "埼玉県|千葉県|東京都|神奈川県|新潟県|富山県|石川県|福井県|山梨県|"
            "長野県|岐阜県|静岡県|愛知県|三重県|滋賀県|京都府|大阪府|兵庫県|"
            "奈良県|和歌山県|鳥取県|島根県|岡山県|広島県|山口県|徳島県|香川県|"
            "愛媛県|高知県|福岡県|佐賀県|長崎県|熊本県|大分県|宮崎県|鹿児島県|沖縄県"
        )
        self.patterns: list[tuple[str, re.Pattern[str], str | Any]] = [
            (
                "api_key",
                re.compile(r"\b(?:sk|rk|pk|org|proj)-[A-Za-z0-9_\-]{18,}\b"),
                "[API_KEY]",
            ),
            (
                "api_key",
                re.compile(
                    r"(?i)\b((?:api[_-]?key|secret|token|access[_-]?token|bearer|password|passwd)"
                    r"\s*[:=]\s*[\"']?)([A-Za-z0-9_\-./+=]{10,})"
                ),
                lambda m: f"{m.group(1)}[API_KEY]",
            ),
            ("api_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[API_KEY]"),
            (
                "url",
                re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>)\]\}、。]+"),
                "[URL]",
            ),
            (
                "email",
                re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
                "[EMAIL]",
            ),
            ("address", re.compile(r"〒?\s*\d{3}-\d{4}"), "[ADDRESS]"),
            (
                "address",
                re.compile(rf"(?:{prefectures}).{{0,24}}?(?:市|区|町|村).{{0,24}}?\d[\d\-−ー丁目番地号]*"),
                "[ADDRESS]",
            ),
            (
                "phone",
                re.compile(
                    r"(?<!\d)(?:\+?\d{1,3}[-\s]?)?(?:\(?\d{2,4}\)?[-\s]?){2,4}\d{3,4}(?!\d)"
                ),
                "[PHONE]",
            ),
            (
                "org",
                re.compile(
                    r"[一-龥ぁ-んァ-ンA-Za-z0-9&・ー]{2,}"
                    r"(?:株式会社|有限会社|合同会社|大学|高校|高等学校|中学校|小学校|学校|学院|塾|"
                    r"研究所|病院|省|庁|役所|会社|団体|NPO|Inc\.|LLC|Ltd\.)"
                ),
                "[ORG]",
            ),
            (
                "person",
                re.compile(r"(?:[一-龥々]{1,4}|[ぁ-ゖァ-ヺー]{2,10}|[A-Z][a-z]{1,20})(?:さん|くん|ちゃん|氏|先生|先輩)"),
                "[PERSON]",
            ),
            (
                "person",
                re.compile(
                    r"(?<![一-龥ぁ-ゖァ-ヺー])([一-龥々]{1,3}|[ぁ-ゖァ-ヺー]{2,10}|[A-Z][a-z]{1,20})"
                    r"([\s_＿・\-]*(?:相談|ミーティング|通話|meeting|mtg|MTG))"
                ),
                lambda m: f"[PERSON]{m.group(2)}",
            ),
        ]

    def mask(self, text: str | None, stats: RunStats | None = None) -> str:
        if not text:
            return ""
        masked = str(text)
        for name, pattern, replacement in self.patterns:
            count = 0

            def repl(match: re.Match[str]) -> str:
                nonlocal count
                count += 1
                if callable(replacement):
                    return replacement(match)
                return replacement

            masked = pattern.sub(repl, masked)
            if stats is not None and count:
                stats.pii_counts[name] += count
        return masked


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def stable_id(*parts: Any) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8", errors="ignore"))
        h.update(b"\0")
    return h.hexdigest()[:24]


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def to_iso_time(value: Any) -> str:
    if value in (None, ""):
        return ""
    if isinstance(value, (int, float)):
        seconds = float(value)
        if seconds > 10_000_000_000:
            seconds /= 1000.0
        try:
            return dt.datetime.fromtimestamp(seconds, dt.timezone.utc).replace(microsecond=0).isoformat()
        except (ValueError, OSError, OverflowError):
            return ""
    text = str(value).strip()
    if not text:
        return ""
    return text


def safe_read_text(path: Path) -> str:
    encodings = ["utf-8-sig", "utf-8", "cp932", "shift_jis", "latin-1"]
    last_error: Exception | None = None
    for encoding in encodings:
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error:
        raise last_error
    return path.read_text(encoding="utf-8", errors="ignore")


def clean_notion_title(stem: str) -> str:
    title = re.sub(r"\s+[0-9a-f]{32}$", "", stem, flags=re.I)
    title = re.sub(r"\s+[0-9a-f]{4}-[0-9a-f]{4}$", "", title, flags=re.I)
    title = re.sub(r"\s+", " ", title).strip()
    return title or stem


def extract_content_text(content: dict[str, Any]) -> str:
    if not isinstance(content, dict):
        return ""
    content_type = content.get("content_type") or content.get("type")
    if content_type in {"thoughts", "tool_result", "code", "system_error"}:
        return ""

    texts: list[str] = []

    def add_part(part: Any) -> None:
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, dict):
            for key in ("text", "transcript", "name"):
                value = part.get(key)
                if isinstance(value, str):
                    texts.append(value)
                    break
            if "parts" in part and isinstance(part["parts"], list):
                for subpart in part["parts"]:
                    add_part(subpart)

    if isinstance(content.get("parts"), list):
        for part in content["parts"]:
            add_part(part)
    if isinstance(content.get("text"), str):
        texts.append(content["text"])
    if isinstance(content.get("result"), str):
        texts.append(content["result"])

    return "\n".join(t.strip() for t in texts if t and t.strip()).strip()


def chatgpt_export_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    files = sorted(root.glob("conversations*.json"))
    plain = root / "conversations.json"
    if plain.exists() and plain not in files:
        files.insert(0, plain)
    return files


def iter_chatgpt_items(root: Path, masker: PIIMasker, stats: RunStats) -> Iterable[dict[str, Any]]:
    for path in chatgpt_export_files(root):
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            stats.files_read["chatgpt"] += 1
        except Exception as exc:  # noqa: BLE001
            stats.files_failed.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
            continue

        conversations = data if isinstance(data, list) else data.get("conversations", [])
        if not isinstance(conversations, list):
            stats.files_failed.append({"path": str(path), "error": "ChatGPT JSON root was not a conversation list"})
            continue

        for conv_index, conv in enumerate(conversations):
            if not isinstance(conv, dict):
                continue
            conv_id = conv.get("conversation_id") or conv.get("id") or f"{path.name}:{conv_index}"
            title = masker.mask(conv.get("title") or "Untitled conversation", stats)
            conv_created = to_iso_time(conv.get("create_time"))
            conv_updated = to_iso_time(conv.get("update_time"))
            mapping = conv.get("mapping") or {}
            messages: list[tuple[float, int, dict[str, Any]]] = []
            if isinstance(mapping, dict):
                for idx, (node_id, node) in enumerate(mapping.items()):
                    if not isinstance(node, dict):
                        continue
                    msg = node.get("message")
                    if not isinstance(msg, dict):
                        continue
                    role = (msg.get("author") or {}).get("role")
                    if role not in {"user", "assistant"}:
                        continue
                    text = extract_content_text(msg.get("content") or {})
                    if not text:
                        continue
                    create_time = msg.get("create_time") or conv.get("create_time") or 0
                    try:
                        sort_time = float(create_time or 0)
                    except (TypeError, ValueError):
                        sort_time = 0.0
                    msg["_node_id"] = node_id
                    msg["_role"] = role
                    msg["_text"] = text
                    messages.append((sort_time, idx, msg))
            messages.sort(key=lambda item: (item[0], item[1]))

            for order, (_, _, msg) in enumerate(messages):
                role = msg["_role"]
                author_scope = "self" if role == "user" else "assistant"
                masked_text = masker.mask(msg["_text"], stats)
                msg_id = msg.get("id") or msg.get("_node_id") or f"{conv_id}:{order}"
                item = {
                    "id": stable_id("chatgpt", conv_id, msg_id, order),
                    "source": "chatgpt",
                    "item_type": "message",
                    "title": title,
                    "text": masked_text,
                    "created_at": to_iso_time(msg.get("create_time")) or conv_created,
                    "updated_at": to_iso_time(msg.get("update_time")) or conv_updated,
                    "author_scope": author_scope,
                    "path": masker.mask(f"{path.name}#{conv_id}", stats),
                    "weight_hint": 1.0 if author_scope == "self" else 0.15,
                    "_group_key": f"chatgpt:{path.name}:{conv_id}",
                    "_role": role,
                }
                stats.item_counts["chatgpt"] += 1
                yield item


def markdown_structure(text: str) -> dict[str, list[str]]:
    headings: list[str] = []
    todos: list[str] = []
    bullets: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if heading:
            headings.append(heading.group(2).strip())
            continue
        if re.match(r"^[-*+]\s+\[[ xX]\]\s+", stripped):
            todos.append(stripped)
            continue
        if re.match(r"^[-*+]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
            bullets.append(stripped)
    return {"headings": headings[:40], "todos": todos[:40], "bullets": bullets[:40]}


def iter_notion_items(root: Path, masker: PIIMasker, stats: RunStats) -> Iterable[dict[str, Any]]:
    if not root.exists():
        return

    for path in sorted(root.rglob("*")):
        if path.is_dir() or path.name == ".DS_Store":
            continue
        suffix = path.suffix.lower()
        if suffix not in {".md", ".csv"}:
            continue
        rel_path = path.relative_to(root)
        try:
            stat = path.stat()
            updated_at = dt.datetime.fromtimestamp(stat.st_mtime, dt.timezone.utc).replace(microsecond=0).isoformat()
            if suffix == ".md":
                raw_text = safe_read_text(path)
                stats.files_read["notion_md"] += 1
                structure = markdown_structure(raw_text)
                first_heading = structure["headings"][0] if structure["headings"] else ""
                title = clean_notion_title(first_heading or path.stem)
                hierarchy = [clean_notion_title(part) for part in rel_path.parent.parts]
                structural_notes = []
                if hierarchy:
                    structural_notes.append("階層: " + " / ".join(hierarchy))
                if structure["headings"]:
                    structural_notes.append("見出し: " + " / ".join(structure["headings"][:12]))
                if structure["todos"]:
                    structural_notes.append("TODO数: " + str(len(structure["todos"])))
                if structure["bullets"]:
                    structural_notes.append("箇条書き数: " + str(len(structure["bullets"])))
                text = "\n".join(structural_notes + [raw_text]).strip()
                item = {
                    "id": stable_id("notion-md", str(rel_path)),
                    "source": "notion",
                    "item_type": "page",
                    "title": masker.mask(title, stats),
                    "text": masker.mask(text, stats),
                    "created_at": "",
                    "updated_at": updated_at,
                    "author_scope": "self",
                    "path": masker.mask(str(rel_path), stats),
                    "weight_hint": 0.9,
                    "_group_key": f"notion:{rel_path}",
                }
                stats.item_counts["notion"] += 1
                yield item
            elif suffix == ".csv":
                text = safe_read_text(path)
                stats.files_read["notion_csv"] += 1
                rows = list(csv.DictReader(text.splitlines()))
                for row_index, row in enumerate(rows):
                    title = row_title(row) or clean_notion_title(path.stem)
                    created_at = row_time(row, ["Created time", "作成日時", "作成日", "Created", "作成"])
                    row_updated_at = row_time(row, ["Last edited time", "Updated", "更新日時", "更新日", "最終更新日時"]) or updated_at
                    body_parts = []
                    for key, value in row.items():
                        if value is None:
                            continue
                        value = str(value).strip()
                        if not value:
                            continue
                        body_parts.append(f"{key}: {value}")
                    item = {
                        "id": stable_id("notion-csv", str(rel_path), row_index),
                        "source": "notion",
                        "item_type": "database_row",
                        "title": masker.mask(title, stats),
                        "text": masker.mask("\n".join(body_parts), stats),
                        "created_at": created_at,
                        "updated_at": row_updated_at,
                        "author_scope": "self",
                        "path": masker.mask(f"{rel_path}#row={row_index + 1}", stats),
                        "weight_hint": 0.85,
                        "_group_key": f"notion:{rel_path}:row:{row_index}",
                    }
                    stats.item_counts["notion"] += 1
                    yield item
        except Exception as exc:  # noqa: BLE001
            stats.files_failed.append(
                {
                    "path": str(path),
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=2),
                }
            )


def row_title(row: dict[str, Any]) -> str:
    preferred = ["Name", "名前", "Title", "タイトル", "件名", "Page", "ページ"]
    for key in preferred:
        value = row.get(key)
        if value:
            return str(value).strip()
    for key, value in row.items():
        if value:
            text = str(value).strip()
            if text:
                return text[:80]
    return ""


def row_time(row: dict[str, Any], names: list[str]) -> str:
    for name in names:
        value = row.get(name)
        if value:
            return str(value).strip()
    return ""


def split_long_text(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    units = re.split(r"(\n{2,}|(?<=[。！？!?])\s*)", text)
    merged: list[str] = []
    buffer = ""
    for unit in units:
        if not unit:
            continue
        if len(buffer) + len(unit) <= max_chars:
            buffer += unit
        else:
            if buffer.strip():
                merged.append(buffer.strip())
            buffer = unit
            while len(buffer) > max_chars:
                merged.append(buffer[:max_chars].strip())
                buffer = buffer[max_chars:]
    if buffer.strip():
        merged.append(buffer.strip())
    return merged


def write_chunks(items: Iterable[dict[str, Any]], out_dir: Path, stats: RunStats, min_chars: int, max_chars: int) -> list[dict[str, Any]]:
    chunks_path = out_dir / "chunks.jsonl"
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        grouped[item.get("_group_key") or item["id"]].append(item)

    written: list[dict[str, Any]] = []
    with chunks_path.open("w", encoding="utf-8") as f:
        for group_key, group_items in grouped.items():
            group_items.sort(key=lambda x: x.get("created_at") or x.get("updated_at") or "")
            current_parts: list[str] = []
            current_item_ids: list[str] = []
            total_chars = 0
            weighted_chars = 0.0
            author_counts: Counter = Counter()
            source = group_items[0]["source"]
            title = group_items[0]["title"]
            path = group_items[0]["path"]
            created_at = next((x.get("created_at") for x in group_items if x.get("created_at")), "")
            updated_at = next((x.get("updated_at") for x in reversed(group_items) if x.get("updated_at")), "")

            def flush() -> None:
                nonlocal current_parts, current_item_ids, total_chars, weighted_chars, author_counts
                text = "\n\n".join(part for part in current_parts if part.strip()).strip()
                if not text:
                    current_parts = []
                    current_item_ids = []
                    total_chars = 0
                    weighted_chars = 0.0
                    author_counts = Counter()
                    return
                chunk_index = len([c for c in written if c.get("_group_key") == group_key])
                weight_hint = round(min(1.0, weighted_chars / max(total_chars, 1)), 3)
                chunk = {
                    "id": stable_id("chunk", group_key, chunk_index, text[:80]),
                    "source": source,
                    "title": title,
                    "path": path,
                    "created_at": created_at,
                    "updated_at": updated_at,
                    "text": text,
                    "weight_hint": weight_hint,
                    "author_scope_counts": dict(author_counts),
                    "source_item_ids": current_item_ids[:],
                    "_group_key": group_key,
                }
                f.write(json_dumps(without_private_keys(chunk)) + "\n")
                written.append(chunk)
                stats.total_chunks += 1
                stats.chunk_counts[source] += 1
                current_parts = []
                current_item_ids = []
                total_chars = 0
                weighted_chars = 0.0
                author_counts = Counter()

            for item in group_items:
                prefix = ""
                if item["source"] == "chatgpt":
                    prefix = "[self]\n" if item["author_scope"] == "self" else "[assistant-context]\n"
                text_units = split_long_text(item["text"], max_chars=max_chars - len(prefix) - 10)
                for unit in text_units:
                    piece = (prefix + unit).strip()
                    piece_len = len(piece)
                    if current_parts and total_chars + piece_len > max_chars:
                        flush()
                    current_parts.append(piece)
                    current_item_ids.append(item["id"])
                    total_chars += piece_len
                    weighted_chars += piece_len * float(item.get("weight_hint") or 0.0)
                    author_counts[item.get("author_scope") or "unknown"] += 1
                    if total_chars >= max_chars:
                        flush()
                    elif total_chars >= min_chars and item["source"] == "notion" and len(text_units) > 1:
                        flush()
            flush()
    return written


def without_private_keys(obj: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in obj.items() if not k.startswith("_")}


TOPIC_RULES: list[tuple[str, list[str], str]] = [
    ("AI/LLM", ["AI", "人工知能", "LLM", "ChatGPT", "Claude", "Codex", "プロンプト", "モデル"], "AIやLLMの活用・設計への関心"),
    ("SNS/TL推薦", ["SNS", "TL", "タイムライン", "推薦", "レコメンド", "フィード", "ランキング"], "SNSやタイムライン推薦の設計への関心"),
    ("プロダクト設計", ["プロダクト", "サービス", "UX", "UI", "ユーザー", "設計", "体験", "機能"], "ユーザー体験やサービス設計への関心"),
    ("Python/開発", ["Python", "コード", "実装", "CLI", "API", "JSON", "CSV", "データ", "開発"], "実装やデータ処理への関心"),
    ("自動化/bot", ["bot", "Bot", "自動化", "ワークフロー", "スクリプト", "ツール"], "自動化や小さなツール作りへの関心"),
    ("Notion/知識管理", ["Notion", "メモ", "日記", "ノート", "知識管理", "整理", "データベース"], "記録や知識管理への関心"),
    ("議論/合意形成", ["議論", "対話", "合意", "反論", "論点", "批判", "納得", "意見"], "議論や合意形成への関心"),
    ("学習/説明", ["勉強", "学習", "理解", "説明", "なぜ", "どうして", "仕組み", "理由", "原理"], "仕組みを理解する学習への関心"),
    ("創作/物語", ["創作", "物語", "ストーリー", "小説", "脚本", "キャラ", "世界観", "漫画"], "創作や物語構造への関心"),
    ("映画/アニメ/漫画", ["映画", "アニメ", "漫画", "作品", "キャラクター", "演出", "批評"], "映像作品や漫画への関心"),
    ("音楽", ["音楽", "曲", "歌", "アルバム", "ライブ", "バンド"], "音楽体験への関心"),
    ("キャリア/進路", ["進路", "キャリア", "仕事", "就職", "面接", "研修", "バイト", "大学", "専門学校"], "進路や仕事の選択への関心"),
    ("データ分析/可視化", ["分析", "可視化", "グラフ", "統計", "集計", "ランキング", "CSV", "指標"], "データを集計して傾向を見る関心"),
    ("倫理/安全性", ["倫理", "安全", "リスク", "プライバシー", "個人情報", "透明性", "公正"], "安全性・透明性・倫理への関心"),
]

VALUE_RULES: list[tuple[str, list[str], str]] = [
    ("根拠を重視する", ["根拠", "evidence", "証拠", "出典", "引用", "確認", "検証"], "主張を根拠と一緒に扱いたい傾向"),
    ("断定を避ける", ["断定", "仮説", "可能性", "confidence", "確信度", "不確実", "まだ断定できない"], "不確実性を明示したい傾向"),
    ("構造化を好む", ["構造", "整理", "分類", "フォーマット", "JSON", "Markdown", "項目", "チェックリスト"], "情報を構造化して扱いたい傾向"),
    ("安全とプライバシーを重視する", ["個人情報", "プライバシー", "マスク", "匿名", "安全", "保存しない", "ローカル"], "安全とプライバシーを守りたい傾向"),
    ("建設的な反論を好む", ["反論", "批判", "議論", "対話", "合意", "論点", "建設的"], "対立を思考の材料として扱いたい傾向"),
    ("ユーザー体験を重視する", ["ユーザー", "使いやすい", "体験", "UX", "読みやすい", "分かりやすい"], "使う人の体験を大事にする傾向"),
]

STYLE_RULES: dict[str, list[tuple[str, list[str], str]]] = {
    "thinking_style": [
        ("構造化・分類型", ["構造", "分類", "整理", "フォーマット", "スキーマ", "JSON", "項目"], "複雑な情報を枠組みに分けて扱う"),
        ("仮説検証型", ["仮説", "検証", "confidence", "確信度", "根拠", "反証", "確認"], "仮説と根拠を分けて検討する"),
        ("因果・仕組み志向", ["なぜ", "どうして", "理由", "仕組み", "原理", "因果", "メカニズム"], "理由や仕組みから理解しようとする"),
        ("比較・批評型", ["比較", "違い", "批評", "評価", "良い点", "問題点", "メリット", "デメリット"], "対象を比較しながら判断する"),
        ("メタ認知型", ["メタ", "自己理解", "思考スタイル", "傾向", "内面", "価値観"], "自分の思考や傾向も分析対象にする"),
    ],
    "discussion_style": [
        ("根拠付きの対話", ["根拠", "論点", "反論", "対話", "議論", "納得"], "論点と根拠を出し合う議論を好む"),
        ("合意形成志向", ["合意", "橋渡し", "落とし所", "調整", "共通点"], "対立を整理して合意可能性を探る"),
        ("人格攻撃を避けたい", ["人格否定", "攻撃", "煽り", "炎上", "罵倒"], "攻撃的な議論環境を避けたい"),
    ],
    "content_preference": [
        ("構造化された説明", ["箇条書き", "Markdown", "JSON", "表", "構成", "項目", "フォーマット"], "構造化された説明形式を好む"),
        ("具体例と実装詳細", ["具体例", "コード", "実装", "手順", "CLI", "README", "サンプル"], "抽象論だけでなく実装可能な形を好む"),
        ("根拠付きの分析", ["根拠", "evidence", "confidence", "出典", "検証"], "根拠と確信度が付いた分析を好む"),
        ("短く要点化", ["短く", "要約", "簡潔", "最低限"], "長文より要点が見える形式を求める場面がある"),
        ("深掘り", ["詳しく", "深掘り", "長期", "詳細", "分析"], "必要なときは詳細な分解を求める"),
    ],
    "avoidance": [
        ("人格攻撃・煽り", ["人格否定", "攻撃", "煽り", "炎上", "罵倒", "悪口"], "攻撃的な情報環境を避けたい"),
        ("根拠のない断定", ["根拠なし", "断定", "決めつけ", "レッテル", "雑"], "根拠の薄い断定に疲れやすい"),
        ("ノイズの多い情報", ["ノイズ", "疲れる", "しんどい", "うるさい", "情報量", "TL疲れ"], "過剰な情報量やノイズに疲れやすい"),
        ("曖昧な説明", ["曖昧", "ふわっと", "分からない", "抽象的すぎ"], "使い道が見えない曖昧さを避けたい"),
    ],
    "project_intent": [
        ("ローカル解析ツールを作る", ["ローカル", "解析", "ツール", "CLI", "Python", "outputs"], "ローカルで解析できるツールを作りたい"),
        ("SNS推薦を設計する", ["SNS", "TL", "推薦", "ランキング", "feed", "フィード"], "タイムライン推薦に使うプロファイルを作りたい"),
        ("bot/自動化を作る", ["bot", "自動化", "スクリプト", "API"], "自動化やbotを作りたい"),
        ("プロダクト改善", ["サービス", "プロダクト", "問題点", "改善", "UX"], "サービスや体験の問題を改善したい"),
    ],
    "emotional_trigger": [
        ("納得できる説明で動く", ["納得", "腑に落ちる", "理解", "分かる"], "納得感のある説明に反応しやすい"),
        ("理不尽・攻撃性に反応しやすい", ["理不尽", "怒", "攻撃", "人格否定", "嫌"], "理不尽さや攻撃性が感情を動かしやすい"),
        ("違和感を掘る", ["違和感", "モヤモヤ", "気になる", "引っかかる"], "違和感を思考の入口にする"),
        ("創作・作品で動く", ["好き", "刺さる", "映画", "アニメ", "音楽", "漫画"], "作品や表現が感情の入口になりやすい"),
    ],
    "learning_style": [
        ("原理から理解する", ["なぜ", "どうして", "理由", "原理", "仕組み"], "原理や理由から学ぶ"),
        ("作りながら学ぶ", ["作る", "実装", "コード", "ツール", "試す", "CLI"], "実装や制作を通して学ぶ"),
        ("対話で整理する", ["質問", "対話", "相談", "説明して", "教えて"], "対話を通じて理解を整理する"),
        ("比較で理解する", ["比較", "違い", "例", "具体例", "たとえ"], "比較や例で理解を深める"),
    ],
}

STOPWORDS = {
    "これ",
    "それ",
    "ため",
    "こと",
    "もの",
    "よう",
    "ここ",
    "そこ",
    "どこ",
    "さん",
    "する",
    "なる",
    "ある",
    "いる",
    "思ったこと",
    "無題",
    "日記",
    "self",
    "assistant",
    "context",
}


def count_patterns(text: str, patterns: list[str]) -> int:
    total = 0
    lower = text.lower()
    for pattern in patterns:
        if re.search(r"[A-Za-z0-9]", pattern):
            total += lower.count(pattern.lower())
        else:
            total += text.count(pattern)
    return total


def make_evidence_ref(chunk: dict[str, Any], summary: str) -> dict[str, str]:
    return {
        "source": chunk.get("source", ""),
        "title": chunk.get("title", ""),
        "path": chunk.get("path", ""),
        "quote_or_summary": summary[:160],
    }


def make_signal(
    signal_type: str,
    label: str,
    description: str,
    chunk: dict[str, Any],
    confidence: float,
    strength: float,
    evidence_summary: str,
    method: str,
) -> dict[str, Any]:
    confidence = max(0.0, min(1.0, round(confidence, 3)))
    strength = max(0.0, min(1.0, round(strength, 3)))
    return {
        "signal_type": signal_type,
        "label": label,
        "description": description,
        "source": chunk.get("source", ""),
        "confidence": confidence,
        "strength": strength,
        "evidence_summary": evidence_summary,
        "evidence_refs": [make_evidence_ref(chunk, evidence_summary)],
        "chunk_id": chunk.get("id", ""),
        "extraction_method": method,
    }


def local_extract_signals(chunk: dict[str, Any]) -> list[dict[str, Any]]:
    text = f"{chunk.get('title', '')}\n{chunk.get('text', '')}"
    source = chunk.get("source", "")
    weight = float(chunk.get("weight_hint") or 0.0)
    if source == "chatgpt" and weight < 0.35:
        return []

    signals: list[dict[str, Any]] = []
    base_conf = 0.34 + min(0.28, weight * 0.28)
    if source == "notion":
        base_conf += 0.08

    topic_hits: list[tuple[str, int, str]] = []
    for label, patterns, description in TOPIC_RULES:
        count = count_patterns(text, patterns)
        if count:
            topic_hits.append((label, count, description))
    topic_hits.sort(key=lambda item: item[1], reverse=True)
    for label, count, description in topic_hits[:4]:
        evidence = f"{label}に関連する語や見出しがこのチャンクで複数確認された"
        signals.append(
            make_signal(
                "interest",
                label,
                description,
                chunk,
                base_conf + min(0.22, count * 0.035),
                0.28 + min(0.55, count * 0.06),
                evidence,
                "local_keyword",
            )
        )
        if source == "notion" and count >= 2:
            signals.append(
                make_signal(
                    "long_term_interest",
                    label,
                    f"{description}がNotionの記録にも表れている",
                    chunk,
                    base_conf + min(0.18, count * 0.025),
                    0.24 + min(0.5, count * 0.05),
                    f"Notion内で{label}に関連する記録が確認された",
                    "local_keyword",
                )
            )

    for label, patterns, description in VALUE_RULES:
        count = count_patterns(text, patterns)
        if count:
            signals.append(
                make_signal(
                    "value",
                    label,
                    description,
                    chunk,
                    base_conf + min(0.2, count * 0.04),
                    0.25 + min(0.5, count * 0.06),
                    f"{label}を示す語彙が確認された",
                    "local_keyword",
                )
            )

    for signal_type, rules in STYLE_RULES.items():
        hits: list[tuple[str, int, str]] = []
        for label, patterns, description in rules:
            count = count_patterns(text, patterns)
            if count:
                hits.append((label, count, description))
        hits.sort(key=lambda item: item[1], reverse=True)
        limit = 3 if signal_type in {"thinking_style", "content_preference"} else 2
        for label, count, description in hits[:limit]:
            signals.append(
                make_signal(
                    signal_type,
                    label,
                    description,
                    chunk,
                    base_conf + min(0.2, count * 0.035),
                    0.22 + min(0.5, count * 0.055),
                    f"{label}に対応する表現が確認された",
                    "local_keyword",
                )
            )

    question_label = classify_question(text)
    if question_label:
        signals.append(
            make_signal(
                "active_question",
                question_label,
                "問いを立てて理解や設計を進める傾向",
                chunk,
                base_conf + 0.1,
                0.42,
                "疑問形または理由・定義・方法を問う表現が確認された",
                "local_question_pattern",
            )
        )

    for label in extract_candidate_terms(chunk.get("title", ""), text)[:2]:
        if label not in {s["label"] for s in signals if s["signal_type"] == "interest"}:
            signals.append(
                make_signal(
                    "interest",
                    label,
                    "タイトルや見出しに繰り返し現れる具体トピック",
                    chunk,
                    max(0.28, base_conf - 0.05),
                    0.22,
                    "タイトルまたは見出し由来の具体トピックとして抽出された",
                    "local_term",
                )
            )

    return signals[:16]


def classify_question(text: str) -> str:
    if any(token in text for token in ["なぜ", "どうして", "理由", "仕組み", "原理", "メカニズム"]):
        return "理由・仕組みを理解したい問い"
    if any(token in text for token in ["どうすれば", "方法", "作り方", "実装", "設計", "改善"]):
        return "実装方法や設計手順への問い"
    if any(token in text for token in ["とは", "定義", "意味", "概念"]):
        return "定義や概念整理への問い"
    if any(token in text for token in ["問題", "課題", "矛盾", "論点"]):
        return "問題発見と改善への問い"
    if "?" in text or "？" in text:
        return "未整理の問いを対話で掘る傾向"
    return ""


def extract_candidate_terms(title: str, text: str) -> list[str]:
    candidates: Counter = Counter()
    surfaces = [title]
    headings = re.findall(r"^#{1,6}\s+(.+)$", text, flags=re.M)
    surfaces.extend(headings[:20])
    for surface in surfaces:
        cleaned = re.sub(r"\[[A-Z_]+\]", " ", surface)
        for token in re.findall(r"[A-Za-z][A-Za-z0-9_+\-]{1,30}|[一-龥ァ-ンぁ-んー]{2,16}", cleaned):
            token = token.strip(" _-・")
            if len(token) < 2 or token in STOPWORDS:
                continue
            if re.fullmatch(r"[0-9a-f]{8,}", token, flags=re.I):
                continue
            candidates[token] += 1
    return [token for token, _ in candidates.most_common(6)]


class OpenAIResponsesClient:
    def __init__(self, api_key: str, model: str, timeout: int = 90) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.url = "https://api.openai.com/v1/responses"

    def extract_signals(self, chunk: dict[str, Any]) -> list[dict[str, Any]]:
        developer_prompt = (
            "You extract abstract user-interest signals from masked local exports. "
            "Do not diagnose personality or mental health. Do not infer sensitive attributes such as political ideology, "
            "religion, sexuality, ethnicity, or health status. Do not treat assistant messages as the user's beliefs. "
            "Only return grounded, non-diagnostic tendencies useful for self-understanding and feed recommendation. "
            "Use short paraphrased evidence summaries, not raw quotes. Return only JSON."
        )
        user_prompt = {
            "task": "Extract up to 6 UserSignal objects from this masked chunk.",
            "allowed_signal_types": sorted(SIGNAL_TYPES),
            "schema": {
                "signal_type": "one allowed type",
                "label": "short Japanese label",
                "description": "non-diagnostic description",
                "confidence": "0.0-1.0",
                "strength": "0.0-1.0",
                "evidence_summary": "short paraphrased evidence summary",
            },
            "chunk": {
                "source": chunk.get("source"),
                "title": chunk.get("title"),
                "path": chunk.get("path"),
                "weight_hint": chunk.get("weight_hint"),
                "author_scope_counts": chunk.get("author_scope_counts"),
                "text": chunk.get("text", "")[:4500],
            },
            "output": "JSON array only",
        }
        payload = {
            "model": self.model,
            "input": [
                {"role": "developer", "content": developer_prompt},
                {"role": "user", "content": json.dumps(user_prompt, ensure_ascii=False)},
            ],
            "store": False,
            "temperature": 0.2,
            "max_output_tokens": 1400,
            "text": {"format": {"type": "text"}},
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310
            raw = response.read().decode("utf-8")
        data = json.loads(raw)
        text = response_output_text(data)
        parsed = parse_json_array(text)
        signals: list[dict[str, Any]] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            signal_type = item.get("signal_type")
            if signal_type not in SIGNAL_TYPES:
                continue
            label = str(item.get("label") or "").strip()
            if not label:
                continue
            evidence_summary = str(item.get("evidence_summary") or "LLMが根拠要約を抽出").strip()
            signals.append(
                make_signal(
                    signal_type,
                    label[:80],
                    str(item.get("description") or "").strip()[:240],
                    chunk,
                    float_or_default(item.get("confidence"), 0.45),
                    float_or_default(item.get("strength"), 0.35),
                    evidence_summary,
                    "llm",
                )
            )
        return signals[:8]


def response_output_text(data: dict[str, Any]) -> str:
    texts: list[str] = []
    for output in data.get("output", []) or []:
        for content in output.get("content", []) or []:
            if isinstance(content, dict) and content.get("type") in {"output_text", "text"}:
                value = content.get("text")
                if isinstance(value, str):
                    texts.append(value)
    if not texts and isinstance(data.get("output_text"), str):
        texts.append(data["output_text"])
    return "\n".join(texts)


def parse_json_array(text: str) -> list[Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\[[\s\S]*\]", stripped)
        if not match:
            return []
        data = json.loads(match.group(0))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("signals", "items", "data"):
            if isinstance(data.get(key), list):
                return data[key]
    return []


def float_or_default(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def extract_all_signals(
    chunks: list[dict[str, Any]],
    out_dir: Path,
    stats: RunStats,
    use_llm: bool,
    max_llm_chunks: int,
) -> list[dict[str, Any]]:
    signals_path = out_dir / "signals.jsonl"
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    model = os.environ.get("MODEL", "").strip() or "gpt-4.1-mini"
    client: OpenAIResponsesClient | None = None
    if use_llm and api_key:
        client = OpenAIResponsesClient(api_key=api_key, model=model)
        stats.llm_used = True
    elif use_llm and not api_key:
        stats.llm_errors.append("--use-llm was set but OPENAI_API_KEY was not available; used local extraction only.")

    llm_chunk_ids: set[str] = set()
    if client is not None:
        ranked = sorted(
            chunks,
            key=lambda c: (float(c.get("weight_hint") or 0.0), len(c.get("text", ""))),
            reverse=True,
        )
        selected = ranked if max_llm_chunks <= 0 else ranked[:max_llm_chunks]
        llm_chunk_ids = {c["id"] for c in selected}

    all_signals: list[dict[str, Any]] = []
    with signals_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            chunk_signals = local_extract_signals(chunk)
            if client is not None and chunk["id"] in llm_chunk_ids:
                try:
                    llm_signals = client.extract_signals(chunk)
                    chunk_signals.extend(llm_signals)
                except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
                    stats.llm_errors.append(f"{chunk['id']}: {type(exc).__name__}: {exc}")
            for signal in dedupe_chunk_signals(chunk_signals):
                f.write(json_dumps(signal) + "\n")
                all_signals.append(signal)
                stats.total_signals += 1
                stats.signal_counts[signal["source"]] += 1
    return all_signals


def dedupe_chunk_signals(signals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    result: list[dict[str, Any]] = []
    for signal in sorted(signals, key=lambda s: (s.get("confidence", 0), s.get("strength", 0)), reverse=True):
        key = (signal.get("signal_type", ""), normalize_label(signal.get("label", "")))
        if key in seen:
            continue
        seen.add(key)
        result.append(signal)
    return result


def normalize_label(label: str) -> str:
    return re.sub(r"\s+", "", str(label).strip().lower())


def aggregate_signals(signals: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    display_labels: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for signal in signals:
        signal_type = signal.get("signal_type")
        label = signal.get("label")
        if signal_type not in SIGNAL_TYPES or not label:
            continue
        key = (signal_type, normalize_label(label))
        buckets[key].append(signal)
        display_labels[key][label] += 1

    aggregated: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (signal_type, _), group in buckets.items():
        label = display_labels[(signal_type, normalize_label(group[0]["label"]))].most_common(1)[0][0]
        sources = sorted({s.get("source", "") for s in group if s.get("source")})
        avg_conf = sum(float(s.get("confidence") or 0.0) for s in group) / max(len(group), 1)
        methods = {s.get("extraction_method", "") for s in group}
        strength_sum = sum(float(s.get("strength") or 0.0) * float(s.get("confidence") or 0.0) for s in group)
        method_cap = 0.84 if "llm" not in methods else 0.91
        if len(sources) > 1:
            method_cap += 0.04
        if len(group) >= 20:
            method_cap += 0.02
        method_cap = min(0.92, method_cap)
        confidence = min(method_cap, 0.22 + avg_conf * 0.52 + math.log1p(len(group)) * 0.08 + (0.08 if len(sources) > 1 else 0.0))
        strength = min(0.98, math.log1p(strength_sum) / math.log(120))
        refs: list[dict[str, str]] = []
        seen_refs: set[tuple[str, str, str]] = set()
        for signal in sorted(group, key=lambda s: (s.get("confidence", 0), s.get("strength", 0)), reverse=True):
            for ref in signal.get("evidence_refs", []) or []:
                ref_key = (ref.get("source", ""), ref.get("title", ""), ref.get("quote_or_summary", ""))
                if ref_key in seen_refs:
                    continue
                seen_refs.add(ref_key)
                refs.append(ref)
                if len(refs) >= 4:
                    break
            if len(refs) >= 4:
                break
        aggregated[signal_type].append(
            {
                "label": label,
                "description": most_common_text([s.get("description", "") for s in group]),
                "confidence": round(confidence, 3),
                "strength": round(strength, 3),
                "signal_count": len(group),
                "sources": sources,
                "evidence_summary": most_common_text([s.get("evidence_summary", "") for s in group]),
                "evidence_refs": refs,
            }
        )

    for signal_type in aggregated:
        aggregated[signal_type].sort(key=lambda x: (x["strength"] * x["confidence"], x["signal_count"]), reverse=True)
    return dict(aggregated)


def most_common_text(values: list[str]) -> str:
    values = [v for v in values if v]
    if not values:
        return ""
    return Counter(values).most_common(1)[0][0]


def build_profile(aggregated: dict[str, list[dict[str, Any]]], stats: RunStats) -> dict[str, Any]:
    interests = aggregated.get("interest", [])[:20]
    long_term = merge_long_term(aggregated)[:16]
    active_questions = aggregated.get("active_question", [])[:14]
    values = aggregated.get("value", [])[:14]
    thinking = aggregated.get("thinking_style", [])[:10]
    discussion = aggregated.get("discussion_style", [])[:10]
    content_pref = aggregated.get("content_preference", [])[:10]
    avoidance = aggregated.get("avoidance", [])[:10]
    project_intents = aggregated.get("project_intent", [])[:10]
    emotional = aggregated.get("emotional_trigger", [])[:10]
    learning = aggregated.get("learning_style", [])[:10]

    top_interest_labels = [item["label"] for item in (long_term or interests)[:3]]
    value_labels = [item["label"] for item in values[:2]]
    one_sentence = " / ".join(top_interest_labels) if top_interest_labels else "十分な関心トピックはまだ抽出できていません"
    if value_labels:
        one_sentence += "を、" + "・".join(value_labels) + "姿勢で扱う傾向が見えます"
    else:
        one_sentence += "への関心が相対的に目立ちます"

    tl_profile = build_tl_recommendation_profile(interests, long_term, values, thinking, discussion, content_pref, avoidance)
    unknowns = []
    if not stats.llm_used:
        unknowns.append("OPENAI_API_KEYまたは--use-llmがないため、LLM抽出は使わずローカルのキーワード/構造ルールで推定した")
    if stats.files_failed:
        unknowns.append("一部ファイルは読み込みに失敗したため、分析対象から外れている")
    if not aggregated:
        unknowns.append("抽出できたシグナルが少ないため、十分な傾向判断ができない")

    profile = {
        "summary": {
            "one_sentence": one_sentence,
            "short_profile": build_short_profile(top_interest_labels, value_labels, thinking, content_pref),
            "confidence_note": CONFIDENCE_NOTE,
        },
        "interests": interests,
        "long_term_interests": long_term,
        "active_questions": active_questions,
        "values": values,
        "thinking_style": {
            "summary": summarize_labels(thinking, "思考スタイル"),
            "signals": thinking,
        },
        "discussion_style": {
            "summary": summarize_labels(discussion, "対話・議論スタイル"),
            "signals": discussion,
        },
        "content_preference": {
            "summary": summarize_labels(content_pref, "好む説明形式"),
            "signals": content_pref,
        },
        "avoidance": avoidance,
        "project_intents": project_intents,
        "emotional_triggers": emotional,
        "learning_style": {
            "summary": summarize_labels(learning, "学習・制作スタイル"),
            "signals": learning,
        },
        "tl_recommendation_profile": tl_profile,
        "contradictions_or_tensions": infer_tensions(content_pref, discussion, avoidance, thinking),
        "unknowns": unknowns,
    }
    return profile


def merge_long_term(aggregated: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    explicit = {normalize_label(item["label"]): item for item in aggregated.get("long_term_interest", [])}
    for item in aggregated.get("interest", []):
        key = normalize_label(item["label"])
        repeated = item.get("signal_count", 0) >= 4 or len(item.get("sources", [])) > 1
        notion_seen = "notion" in item.get("sources", [])
        if repeated or notion_seen:
            if key in explicit:
                explicit[key]["signal_count"] += item.get("signal_count", 0)
                explicit[key]["strength"] = max(explicit[key]["strength"], item.get("strength", 0))
                explicit[key]["confidence"] = max(explicit[key]["confidence"], item.get("confidence", 0))
                explicit[key]["sources"] = sorted(set(explicit[key].get("sources", []) + item.get("sources", [])))
                existing_refs = explicit[key].get("evidence_refs", [])
                for ref in item.get("evidence_refs", []):
                    if len(existing_refs) >= 4:
                        break
                    if ref not in existing_refs:
                        existing_refs.append(ref)
                explicit[key]["evidence_refs"] = existing_refs
            else:
                copied = dict(item)
                copied["description"] = (item.get("description") or "") + "。複数箇所またはNotion記録にも表れているため長期関心候補。"
                explicit[key] = copied
    result = list(explicit.values())
    result.sort(key=lambda x: (x.get("strength", 0) * x.get("confidence", 0), x.get("signal_count", 0)), reverse=True)
    return result


def build_short_profile(top_interests: list[str], values: list[str], thinking: list[dict[str, Any]], prefs: list[dict[str, Any]]) -> str:
    parts = []
    if top_interests:
        parts.append("関心は" + "、".join(top_interests[:3]) + "に寄っている")
    if thinking:
        parts.append("思考面では" + "、".join(item["label"] for item in thinking[:2]) + "が目立つ")
    if values:
        parts.append("価値観として" + "、".join(values[:2]) + "が出ている")
    if prefs:
        parts.append("説明形式は" + "、".join(item["label"] for item in prefs[:2]) + "と相性がよい")
    return "。".join(parts) + "。" if parts else "十分な材料がまだ少ないため、強い要約は避けます。"


def summarize_labels(items: list[dict[str, Any]], fallback: str) -> str:
    if not items:
        return f"{fallback}はまだ十分に抽出できていません。"
    return "、".join(item["label"] for item in items[:3]) + "が相対的に目立ちます。"


def build_tl_recommendation_profile(
    interests: list[dict[str, Any]],
    long_term: list[dict[str, Any]],
    values: list[dict[str, Any]],
    thinking: list[dict[str, Any]],
    discussion: list[dict[str, Any]],
    prefs: list[dict[str, Any]],
    avoidance: list[dict[str, Any]],
) -> dict[str, Any]:
    topic_items = long_term or interests
    recommended_topics = [
        {"label": item["label"], "weight": round(item["strength"] * item["confidence"], 3)}
        for item in topic_items[:12]
    ]
    style_candidates = Counter()
    for item in prefs + thinking + values:
        label = item["label"]
        score = item.get("strength", 0) * item.get("confidence", 0)
        if any(token in label for token in ["構造", "分類"]):
            style_candidates["structured_analysis"] += score
        if any(token in label for token in ["具体", "実装", "詳細"]):
            style_candidates["technical_detail"] += score
        if any(token in label for token in ["根拠", "検証"]):
            style_candidates["evidence_based"] += score
        if any(token in label for token in ["反論", "議論", "合意"]):
            style_candidates["constructive_counterargument"] += score
        if any(token in label for token in ["短く", "要点"]):
            style_candidates["concise_summary"] += score
        if any(token in label for token in ["深掘り"]):
            style_candidates["deep_dive"] += score
    recommended_post_styles = [
        {"style": style, "weight": round(min(1.0, score), 3)}
        for style, score in style_candidates.most_common()
    ]
    avoid_post_styles = []
    for item in avoidance[:8]:
        avoid_post_styles.append({"style": item["label"], "weight": round(-max(0.2, item["strength"]), 3)})

    disagreement_score = 0.25
    if any("反論" in item["label"] or "議論" in item["label"] for item in discussion + values):
        disagreement_score += 0.25
    if any("人格攻撃" in item["label"] or "煽り" in item["label"] for item in avoidance):
        disagreement_score -= 0.08
    disagreement_score = round(max(0.0, min(1.0, disagreement_score)), 3)

    explanation_style = [item["label"] for item in prefs[:5]] or [item["label"] for item in thinking[:3]]
    ranking_weights = {item["label"]: round(item["strength"] * item["confidence"], 3) for item in topic_items[:12]}

    return {
        "recommended_topics": recommended_topics,
        "recommended_post_styles": recommended_post_styles,
        "productive_disagreement_level": disagreement_score,
        "avoid_post_styles": avoid_post_styles,
        "explanation_style": explanation_style,
        "ranking_weights": ranking_weights,
    }


def infer_tensions(
    prefs: list[dict[str, Any]],
    discussion: list[dict[str, Any]],
    avoidance: list[dict[str, Any]],
    thinking: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    labels = " ".join(item["label"] for item in prefs + discussion + avoidance + thinking)
    tensions: list[dict[str, Any]] = []
    if "短く" in labels and ("深掘り" in labels or "詳細" in labels):
        tensions.append(
            {
                "label": "短い要約と深掘りの両方を求める",
                "description": "入口は要点化し、必要な箇所だけ詳細化するTLや説明が合いそうです。",
                "confidence": 0.62,
            }
        )
    if ("反論" in labels or "議論" in labels) and ("人格攻撃" in labels or "煽り" in labels):
        tensions.append(
            {
                "label": "反論は欲しいが攻撃性は避けたい",
                "description": "対立意見は歓迎しつつ、人格攻撃や煽りはランキングで下げるのがよさそうです。",
                "confidence": 0.7,
            }
        )
    if "構造" in labels and "違和感" in labels:
        tensions.append(
            {
                "label": "違和感を構造化して扱う",
                "description": "感覚的な引っかかりを、論点や仮説へ変換する傾向があります。",
                "confidence": 0.58,
            }
        )
    return tensions


def build_tl_profile_json(profile: dict[str, Any]) -> dict[str, Any]:
    rec = profile.get("tl_recommendation_profile", {})
    topic_weights = {
        item["label"]: item["weight"]
        for item in rec.get("recommended_topics", [])
    }
    style_weights = {
        "structured_analysis": 0.0,
        "technical_detail": 0.0,
        "evidence_based": 0.0,
        "counterargument": 0.0,
        "concise_summary": 0.0,
        "deep_dive": 0.0,
        "emotional_hot_take": -0.45,
        "personal_attack": -1.0,
        "unsupported_assertion": -0.75,
    }
    for item in rec.get("recommended_post_styles", []):
        style = item["style"]
        if style == "constructive_counterargument":
            style_weights["counterargument"] = max(style_weights["counterargument"], item["weight"])
        elif style in style_weights:
            style_weights[style] = max(style_weights[style], item["weight"])
    for item in rec.get("avoid_post_styles", []):
        label = item["style"]
        if "人格攻撃" in label or "煽り" in label:
            style_weights["personal_attack"] = min(style_weights["personal_attack"], item["weight"])
        if "断定" in label:
            style_weights["unsupported_assertion"] = min(style_weights["unsupported_assertion"], item["weight"])
        if "ノイズ" in label:
            style_weights["emotional_hot_take"] = min(style_weights["emotional_hot_take"], item["weight"])

    disagreement = rec.get("productive_disagreement_level", 0.25)
    feed_mix = {
        "deep_match": round(0.52 + min(0.1, len(topic_weights) * 0.01), 2),
        "productive_disagreement": round(0.12 + disagreement * 0.18, 2),
        "bridge_consensus": 0.15,
        "exploration": 0.1,
    }
    total = sum(feed_mix.values())
    if total > 1.0:
        feed_mix["deep_match"] = round(feed_mix["deep_match"] - (total - 1.0), 2)

    return {
        "topic_weights": topic_weights,
        "style_weights": {k: round(v, 3) for k, v in style_weights.items()},
        "feed_mix": feed_mix,
    }


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv_outputs(out_dir: Path, signals: list[dict[str, Any]], profile: dict[str, Any], chunks: list[dict[str, Any]], stats: RunStats) -> None:
    with (out_dir / "signals.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["signal_type", "label", "source", "confidence", "strength", "evidence_count", "extraction_method"],
        )
        writer.writeheader()
        for signal in signals:
            writer.writerow(
                {
                    "signal_type": signal.get("signal_type"),
                    "label": signal.get("label"),
                    "source": signal.get("source"),
                    "confidence": signal.get("confidence"),
                    "strength": signal.get("strength"),
                    "evidence_count": len(signal.get("evidence_refs", []) or []),
                    "extraction_method": signal.get("extraction_method"),
                }
            )

    top_topics = profile.get("long_term_interests") or profile.get("interests", [])
    with (out_dir / "top_topics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "weight", "confidence", "strength", "signal_count", "sources"])
        writer.writeheader()
        for item in top_topics:
            writer.writerow(
                {
                    "label": item.get("label"),
                    "weight": round(item.get("confidence", 0) * item.get("strength", 0), 3),
                    "confidence": item.get("confidence"),
                    "strength": item.get("strength"),
                    "signal_count": item.get("signal_count"),
                    "sources": ";".join(item.get("sources", [])),
                }
            )

    chunk_source_counts = Counter(chunk.get("source") for chunk in chunks)
    weighted_chars = Counter()
    for chunk in chunks:
        weighted_chars[chunk.get("source")] += int(len(chunk.get("text", "")) * float(chunk.get("weight_hint") or 0.0))
    with (out_dir / "source_stats.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source", "item_count", "chunk_count", "signal_count", "weighted_chars"])
        writer.writeheader()
        for source in sorted(set(list(stats.item_counts.keys()) + list(chunk_source_counts.keys()) + list(stats.signal_counts.keys()))):
            writer.writerow(
                {
                    "source": source,
                    "item_count": stats.item_counts.get(source, 0),
                    "chunk_count": chunk_source_counts.get(source, 0),
                    "signal_count": stats.signal_counts.get(source, 0),
                    "weighted_chars": weighted_chars.get(source, 0),
                }
            )


def write_report(out_dir: Path, profile: dict[str, Any]) -> None:
    lines = ["# 自己分析レポート", "", f"> {CONFIDENCE_NOTE}", ""]
    sections = [
        ("1. 全体像", [profile.get("summary", {})]),
        ("2. 強く出ている関心", profile.get("long_term_interests") or profile.get("interests", [])),
        ("3. 繰り返し出てくる問い", profile.get("active_questions", [])),
        ("4. 価値観", profile.get("values", [])),
        ("5. 思考スタイル", profile.get("thinking_style", {}).get("signals", [])),
        ("6. 学習・制作スタイル", profile.get("learning_style", {}).get("signals", []) + profile.get("project_intents", [])),
        ("7. 対話・議論スタイル", profile.get("discussion_style", {}).get("signals", [])),
        ("8. 感情が動きやすいテーマ", profile.get("emotional_triggers", [])),
        ("9. 避けたい情報環境", profile.get("avoidance", [])),
        ("10. SNSのTL推薦に使える特徴", profile.get("tl_recommendation_profile", {}).get("recommended_topics", [])),
        ("11. 矛盾・揺れ・まだ断定できない点", profile.get("contradictions_or_tensions", []) + [{"label": x, "confidence": ""} for x in profile.get("unknowns", [])]),
        ("12. 本人が確認すべき質問", confirmation_questions(profile)),
    ]
    for heading, items in sections:
        lines.append(f"## {heading}")
        if heading.startswith("1."):
            summary = profile.get("summary", {})
            lines.append(f"- 分析結果: {summary.get('short_profile') or summary.get('one_sentence')}")
            lines.append("- 根拠: 複数のマスク済みチャンクから抽出されたシグナルを統合")
            lines.append("- confidence: 中程度。データ由来の仮説であり、本人確認が必要")
            lines.append("- TL推薦への使い方: 上位関心と説明形式を初期ランキング重みに使う")
            lines.append("")
            continue
        if not items:
            lines.append("- 分析結果: 十分なシグナルはまだありません")
            lines.append("- 根拠: 該当カテゴリの抽出数が少ない")
            lines.append("- confidence: 低")
            lines.append("- TL推薦への使い方: 明示的な本人フィードバックが入るまで弱く扱う")
            lines.append("")
            continue
        for item in items[:8]:
            lines.extend(report_item_lines(item, heading))
        lines.append("")
    (out_dir / "self_profile_report.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def report_item_lines(item: dict[str, Any], heading: str) -> list[str]:
    label = item.get("label") or item.get("style") or item.get("one_sentence") or "未分類"
    confidence = item.get("confidence", item.get("weight", ""))
    refs = item.get("evidence_refs", []) or []
    if refs:
        evidence_parts = []
        for ref in refs[:2]:
            summary = ref.get("quote_or_summary", "")
            source = ref.get("source", "")
            title = ref.get("title", "")
            if summary:
                evidence_parts.append(f"{summary}（{source}: {title}）")
        evidence = " / ".join(evidence_parts)
    else:
        evidence = item.get("description") or item.get("summary") or "統合プロファイル内の関連シグナル"
    tl_use = tl_use_for_heading(heading)
    return [
        f"### {label}",
        f"- 分析結果: {item.get('description') or item.get('summary') or label}",
        f"- 根拠: {evidence}",
        f"- confidence: {confidence}",
        f"- TL推薦への使い方: {tl_use}",
    ]


def tl_use_for_heading(heading: str) -> str:
    if "関心" in heading:
        return "トピック重みを上げ、深掘り枠に入れる"
    if "問い" in heading:
        return "問いに答える解説・反例・設計論を探索枠で混ぜる"
    if "価値観" in heading:
        return "投稿の根拠、断定度、倫理面のランキング特徴に使う"
    if "思考" in heading or "学習" in heading:
        return "説明スタイルと粒度の調整に使う"
    if "議論" in heading:
        return "建設的な反論は残し、攻撃的な投稿は下げる"
    if "感情" in heading:
        return "過剰刺激ではなく、意味のある共感・作品・違和感の投稿を選ぶ"
    if "避けたい" in heading:
        return "ネガティブ重みとしてランキングから減点する"
    return "ランキング初期値として弱めに使い、本人フィードバックで更新する"


def confirmation_questions(profile: dict[str, Any]) -> list[dict[str, Any]]:
    topics = [item["label"] for item in (profile.get("long_term_interests") or profile.get("interests", []))[:3]]
    prefs = [item["label"] for item in profile.get("content_preference", {}).get("signals", [])[:2]]
    avoid = [item["label"] for item in profile.get("avoidance", [])[:2]]
    questions = []
    if topics:
        questions.append({"label": "関心の優先度", "description": "上位トピックは今も本当に優先度が高いですか: " + "、".join(topics), "confidence": ""})
    if prefs:
        questions.append({"label": "説明形式", "description": "普段のTLでもこの説明形式を増やしたいですか: " + "、".join(prefs), "confidence": ""})
    if avoid:
        questions.append({"label": "避けたい刺激", "description": "減点すべき投稿スタイルとして強すぎ/弱すぎはありますか: " + "、".join(avoid), "confidence": ""})
    questions.append({"label": "反論の量", "description": "建設的な反論や異論はTLの何割くらいがちょうどよいですか", "confidence": ""})
    return questions


def write_run_summary(out_dir: Path, stats: RunStats, args: argparse.Namespace) -> None:
    elapsed = time.time() - stats.started_at
    lines = [
        "# 実行ログ",
        "",
        f"- 実行日時: {now_iso()}",
        f"- 実行時間: {elapsed:.1f}秒",
        f"- ChatGPT入力: `{args.chatgpt}`",
        f"- Notion入力: `{args.notion}`",
        f"- 出力先: `{args.out}`",
        "",
        "## 読み込んだファイル数",
    ]
    for key, count in sorted(stats.files_read.items()):
        lines.append(f"- {key}: {count}")
    lines.extend(
        [
            "",
            "## 件数",
            f"- 正規化アイテム数: {sum(stats.item_counts.values())}",
            f"- チャンク数: {stats.total_chunks}",
            f"- 抽出シグナル数: {stats.total_signals}",
            "",
            "## 個人情報マスク件数",
        ]
    )
    if stats.pii_counts:
        for key, count in sorted(stats.pii_counts.items()):
            lines.append(f"- {key}: {count}")
    else:
        lines.append("- 0")
    lines.extend(
        [
            "",
            "## LLM利用",
            f"- LLMを使ったかどうか: {'yes' if stats.llm_used else 'no'}",
            f"- MODEL: `{os.environ.get('MODEL', '') or 'gpt-4.1-mini (default if LLM used)'}`",
        ]
    )
    if stats.llm_errors:
        lines.append("- LLM関連メモ:")
        for error in stats.llm_errors[:20]:
            lines.append(f"  - {error}")
    lines.extend(["", "## エラーがあったファイル"])
    if not stats.files_failed:
        lines.append("- なし")
    else:
        for failed in stats.files_failed[:80]:
            lines.append(f"- `{failed.get('path')}`: {failed.get('error')}")
        if len(stats.files_failed) > 80:
            lines.append(f"- ほか {len(stats.files_failed) - 80} 件")
    (out_dir / "run_summary.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze masked Notion and ChatGPT exports into evidence-backed user signals.")
    parser.add_argument("--chatgpt", type=Path, required=True, help="ChatGPT export directory or conversations JSON file")
    parser.add_argument("--notion", type=Path, required=True, help="Notion export directory")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--use-llm", action="store_true", help="Use OpenAI API in addition to local extraction when OPENAI_API_KEY is set")
    parser.add_argument("--max-llm-chunks", type=int, default=50, help="Maximum chunks sent to LLM; <=0 means all chunks")
    parser.add_argument("--chunk-min", type=int, default=1500, help="Preferred minimum chunk characters")
    parser.add_argument("--chunk-max", type=int, default=3000, help="Preferred maximum chunk characters")
    parser.add_argument("--env", type=Path, default=Path(".env"), help=".env path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    if args.chunk_min <= 0 or args.chunk_max <= args.chunk_min:
        print("chunk sizes must satisfy 0 < --chunk-min < --chunk-max", file=sys.stderr)
        return 2

    load_dotenv(args.env)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = RunStats()
    masker = PIIMasker()

    items: list[dict[str, Any]] = []
    if args.chatgpt.exists():
        items.extend(iter_chatgpt_items(args.chatgpt, masker, stats))
    else:
        stats.files_failed.append({"path": str(args.chatgpt), "error": "ChatGPT path does not exist"})
    if args.notion.exists():
        items.extend(iter_notion_items(args.notion, masker, stats))
    else:
        stats.files_failed.append({"path": str(args.notion), "error": "Notion path does not exist"})

    chunks = write_chunks(items, out_dir, stats, args.chunk_min, args.chunk_max)
    signals = extract_all_signals(chunks, out_dir, stats, args.use_llm, args.max_llm_chunks)
    aggregated = aggregate_signals(signals)
    profile = build_profile(aggregated, stats)
    tl_profile = build_tl_profile_json(profile)

    write_json(out_dir / "profile.json", profile)
    write_json(out_dir / "tl_profile.json", tl_profile)
    write_report(out_dir, profile)
    write_csv_outputs(out_dir, signals, profile, chunks, stats)
    write_run_summary(out_dir, stats, args)

    print(f"chunks: {stats.total_chunks}")
    print(f"signals: {stats.total_signals}")
    print(f"profile: {out_dir / 'profile.json'}")
    print(f"report: {out_dir / 'self_profile_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
