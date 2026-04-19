from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults

from config import TAVILY_API_KEY
from core.rag_chain import generate_answer
from core.vector_store import retrieve_documents
from utils.helpers import save_markdown_note


def make_web_search_tool() -> Optional[TavilySearchResults]:
    if not TAVILY_API_KEY:
        return None
    return TavilySearchResults(max_results=5)


@tool("document_search")
def document_search_tool(question: str, selected_documents: list[str] | None = None) -> str:
    """Search the uploaded documents and answer with citations."""
    docs = retrieve_documents(question, selected_documents=selected_documents or [])
    result = generate_answer(question=question, docs=docs)
    return f"{result['answer']}\n\nSources:\n{result['sources_text']}"


@tool("web_search")
def web_search_tool(query: str) -> str:
    """Search the web using Tavily."""
    tavily = make_web_search_tool()
    if tavily is None:
        return "Web search not available because TAVILY_API_KEY is missing."

    try:
        results = tavily.invoke(query)
    except Exception as e:
        return f"Web search failed: {e}"

    if isinstance(results, dict) and "results" in results:
        results = results["results"]

    if not isinstance(results, list):
        return str(results)

    lines = []
    for i, r in enumerate(results, start=1):
        if isinstance(r, dict):
            title = r.get("title", "Result")
            url = r.get("url", "")
            content = r.get("content", "")
            lines.append(f"{i}. {title}\n{url}\n{content}")
        else:
            lines.append(f"{i}. {r}")
    return "\n\n".join(lines)


@tool("save_note")
def save_note_tool(title: str, content: str) -> str:
    """Save a markdown note into storage/notes."""
    path = save_markdown_note(title=title, body=content)
    return f"Saved note to {path.name}"