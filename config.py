from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"
UPLOAD_DIR = STORAGE_DIR / "uploads"
CHROMA_DIR = STORAGE_DIR / "chroma_db"
NOTES_DIR = STORAGE_DIR / "notes"
MANIFEST_FILE = STORAGE_DIR / "uploads_manifest.json"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "notebooklm_docs")
TOP_K = int(os.getenv("TOP_K", "4"))

def ensure_storage() -> None:
    for path in [UPLOAD_DIR, CHROMA_DIR, NOTES_DIR]:
        path.mkdir(parents=True, exist_ok=True)

ensure_storage()
