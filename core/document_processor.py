from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import UPLOAD_DIR
from utils.helpers import utc_now_iso, safe_filename, upsert_manifest


def save_uploaded_pdf(uploaded_file) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    stored_name = safe_filename(uploaded_file.name)
    save_path = UPLOAD_DIR / stored_name
    save_path.write_bytes(uploaded_file.getbuffer())

    upsert_manifest(
        {
            "original_name": uploaded_file.name,
            "stored_name": stored_name,
            "file_path": str(save_path),
            "upload_date": utc_now_iso(),
        }
    )
    return save_path


def process_pdf(path: Path) -> List[Document]:
    loader = PyPDFLoader(str(path))
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks: List[Document] = []

    for page_doc in pages:
        page_num = page_doc.metadata.get("page", 0) + 1
        split_docs = splitter.split_documents([page_doc])

        for chunk in split_docs:
            chunk.metadata.update(
                {
                    "filename": path.name,
                    "page_number": page_num,
                    "upload_date": utc_now_iso(),
                }
            )
            chunks.append(chunk)

    return chunks


def process_uploaded_files(uploaded_files) -> Tuple[List[Document], List[Path]]:
    all_docs: List[Document] = []
    stored_paths: List[Path] = []

    for f in uploaded_files or []:
        path = save_uploaded_pdf(f)
        stored_paths.append(path)
        all_docs.extend(process_pdf(path))

    return all_docs, stored_paths