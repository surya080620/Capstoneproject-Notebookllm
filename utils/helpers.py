from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Dict, Any

from config import NOTES_DIR, MANIFEST_FILE, UPLOAD_DIR

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def safe_filename(name: str) -> str:
    stem = Path(name).stem.strip() or "document"
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem)
    return f"{stem}.pdf"

def slugify(text: str, fallback: str = "note") -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = re.sub(r"-+", "-", text).strip("-")
    return text[:60] or fallback

def load_manifest() -> List[Dict[str, Any]]:
    if not MANIFEST_FILE.exists():
        return []
    try:
        return json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []

def save_manifest(records: List[Dict[str, Any]]) -> None:
    MANIFEST_FILE.write_text(json.dumps(records, indent=2), encoding="utf-8")

def upsert_manifest(record: Dict[str, Any]) -> None:
    records = load_manifest()
    existing = [r for r in records if r.get("stored_name") == record.get("stored_name")]
    if existing:
        records = [r for r in records if r.get("stored_name") != record.get("stored_name")]
    records.append(record)
    records.sort(key=lambda r: r.get("upload_date", ""), reverse=True)
    save_manifest(records)

def list_uploaded_documents() -> List[Dict[str, Any]]:
    return load_manifest()

def note_path(title: str, timestamp: str) -> Path:
    filename = f"{timestamp}_{slugify(title)}.md"
    return NOTES_DIR / filename

def save_markdown_note(title: str, body: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = note_path(title, ts)
    content = f"# {title}\n\n{body.strip()}\n"
    path.write_text(content, encoding="utf-8")
    return path

def list_notes() -> List[Path]:
    return sorted(NOTES_DIR.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)

def bundle_notes_markdown() -> str:
    notes = list_notes()
    if not notes:
        return "# Notes\n\nNo notes saved yet.\n"
    parts = ["# All Saved Notes", ""]
    for note in notes:
        parts.append(f"## {note.stem}")
        parts.append("")
        parts.append(note.read_text(encoding="utf-8"))
        parts.append("")
        parts.append("---")
        parts.append("")
    return "\n".join(parts)

def format_sources(sources: Iterable[Dict[str, Any]]) -> str:
    items = []
    seen = set()
    for src in sources:
        filename = src.get("filename", "unknown")
        page = src.get("page_number", "?")
        key = (filename, page)
        if key in seen:
            continue
        seen.add(key)
        items.append(f"- {filename} (page {page})")
    return "\n".join(items) if items else "- No sources found"
