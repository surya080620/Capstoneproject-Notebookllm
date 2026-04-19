from __future__ import annotations

from typing import List, Dict, Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from config import CHAT_MODEL, OLLAMA_BASE_URL
from core.prompts import CHAT_SYSTEM_PROMPT
from utils.helpers import format_sources


def build_context(docs: List[Document]) -> str:
    if not docs:
        return "No document context available."

    blocks = []
    for i, d in enumerate(docs, start=1):
        meta = d.metadata or {}
        filename = meta.get("filename", "unknown")
        page = meta.get("page_number", "?")
        blocks.append(f"[{i}] {filename} | page {page}\n{d.page_content}")

    return "\n\n".join(blocks)


def generate_answer(
    question: str,
    docs: List[Document],
    web_context: str = "",
    chat_history: str = "",
) -> Dict[str, Any]:
    has_web = bool(web_context and web_context.strip())

    # Strict fallback when neither document nor web context exists.
    if not docs and not has_web:
        return {
            "answer": "I couldn't find the answer in the selected documents.",
            "sources_text": "- No sources found",
            "sources": [],
        }

    llm = ChatOllama(model=CHAT_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.2)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", CHAT_SYSTEM_PROMPT),
            ("system", "Conversation history:\n{chat_history}"),
            ("system", "Document context:\n{document_context}"),
            ("system", "Web search context:\n{web_context}"),
            ("system", "Use only the provided context. If the context does not contain the answer, say that clearly."),
            ("human", "{question}"),
        ]
    )

    chain = prompt | llm
    response = chain.invoke(
        {
            "chat_history": chat_history or "None",
            "document_context": build_context(docs),
            "web_context": web_context or "None",
            "question": question,
        }
    )

    sources = [
        {
            "filename": d.metadata.get("filename", "unknown"),
            "page_number": d.metadata.get("page_number", "?"),
        }
        for d in docs
    ]

    sources_text = format_sources(sources) if sources else "- No sources found"

    return {
        "answer": getattr(response, "content", str(response)),
        "sources_text": sources_text,
        "sources": sources,
    }