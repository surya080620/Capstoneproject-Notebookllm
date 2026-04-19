from __future__ import annotations

from collections import OrderedDict
from typing import List, Optional, Sequence

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document

from config import CHROMA_DIR, CHROMA_COLLECTION, EMBEDDING_MODEL, OLLAMA_BASE_URL


def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=CHROMA_COLLECTION,
        persist_directory=str(CHROMA_DIR),
        embedding_function=get_embeddings(),
    )


def add_documents(docs: Sequence[Document]) -> int:
    if not docs:
        return 0
    vs = get_vectorstore()
    vs.add_documents(list(docs))
    return len(docs)


def retrieve_documents(
    query: str,
    selected_documents: Optional[List[str]] = None,
    k: int = 4,
) -> List[Document]:
    vs = get_vectorstore()

    if selected_documents:
        where = {"filename": {"$in": selected_documents}}
        try:
            docs = vs.similarity_search(query, k=k, filter=where)
        except TypeError:
            docs = vs.similarity_search(query, k=k, where=where)

        if docs:
            return docs

    try:
        return vs.similarity_search(query, k=k)
    except Exception:
        return []


def unique_filenames_from_store() -> List[str]:
    vs = get_vectorstore()
    try:
        data = vs._collection.get(include=["metadatas"])
        metas = data.get("metadatas") or []

        names = OrderedDict()
        for meta in metas:
            if not meta:
                continue
            filename = meta.get("filename")
            if filename:
                names[filename] = True

        return list(names.keys())
    except Exception:
        return []