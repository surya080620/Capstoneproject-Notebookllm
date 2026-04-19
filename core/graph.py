from __future__ import annotations

import json
from typing import TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END

from config import CHAT_MODEL, OLLAMA_BASE_URL
from core.rag_chain import generate_answer
from core.vector_store import retrieve_documents
from core.agents import make_web_search_tool
from core.prompts import INTENT_CLASSIFIER_PROMPT
from utils.helpers import save_markdown_note


class GraphState(TypedDict, total=False):
    messages: list
    question: str
    selected_documents: list[str]
    web_search_enabled: bool
    intent: str
    needs_sources: bool
    documents: list
    web_context: str
    web_sources_text: str
    answer: str
    sources_text: str
    save_note: bool
    note_title: str
    note_saved_path: str


def _llm():
    return ChatOllama(model=CHAT_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.0)


def classify_intent(state: GraphState) -> GraphState:
    question = state["question"]
    llm = _llm()
    prompt = f"""{INTENT_CLASSIFIER_PROMPT}

User message: {question}"""
    raw = llm.invoke(prompt)
    text = getattr(raw, "content", str(raw))

    intent = "document"
    needs_sources = True

    try:
        data = json.loads(text)
        intent = data.get("intent", intent)
        needs_sources = bool(data.get("needs_sources", True))
    except Exception:
        lower = question.lower()
        if any(k in lower for k in ["web", "internet", "latest", "news", "search online"]):
            intent = "web"
        elif any(k in lower for k in ["pdf", "document", "upload", "uploaded", "notes", "source"]):
            intent = "document"
        else:
            intent = "general"

    return {"intent": intent, "needs_sources": needs_sources}


def retrieve_documents_node(state: GraphState) -> GraphState:
    docs = retrieve_documents(
        query=state["question"],
        selected_documents=state.get("selected_documents") or [],
        k=4,
    )
    return {"documents": docs}


def _format_web_results(results) -> tuple[str, str]:
    if isinstance(results, dict) and "results" in results:
        results = results["results"]

    if not isinstance(results, list):
        text = str(results)
        return text, text

    context_blocks = []
    source_lines = []

    for i, r in enumerate(results, start=1):
        if isinstance(r, dict):
            title = r.get("title", "Result")
            url = r.get("url", "")
            content = r.get("content", "")
            context_blocks.append(f"[{i}] {title}\n{content}\nURL: {url}")
            source_lines.append(f"- {title} ({url})")
        else:
            context_blocks.append(f"[{i}] {r}")
            source_lines.append(f"- {r}")

    return "\n\n".join(context_blocks), "\n".join(source_lines)


def web_search_node(state: GraphState) -> GraphState:
    if not state.get("web_search_enabled", False):
        return {"web_context": "", "web_sources_text": ""}

    tavily = make_web_search_tool()
    if tavily is None:
        return {
            "web_context": "Web search is disabled because TAVILY_API_KEY is missing.",
            "web_sources_text": "- Web search not available",
        }

    try:
        raw_results = tavily.invoke(state["question"])
    except Exception as e:
        return {
            "web_context": f"Web search failed: {e}",
            "web_sources_text": "- Web search failed",
        }

    web_context, web_sources_text = _format_web_results(raw_results)
    return {"web_context": web_context, "web_sources_text": web_sources_text}


def generate_response_node(state: GraphState) -> GraphState:
    docs = state.get("documents") or []
    web_context = state.get("web_context") or ""
    chat_history_messages = state.get("messages") or []

    def _line(m):
        if isinstance(m, dict):
            role = m.get("role", "message").upper()
            content = m.get("content", "")
            return f"{role}: {content}"
        role = getattr(m, "type", "message").upper()
        content = getattr(m, "content", "")
        return f"{role}: {content}"

    chat_history = "\n".join(_line(m) for m in chat_history_messages[-8:])

    result = generate_answer(
        question=state["question"],
        docs=docs,
        web_context=web_context,
        chat_history=chat_history,
    )

    if docs:
        sources_text = result["sources_text"]
    elif state.get("web_sources_text"):
        sources_text = state["web_sources_text"]
    else:
        sources_text = "- No sources found"

    return {"answer": result["answer"], "sources_text": sources_text}


def save_note_node(state: GraphState) -> GraphState:
    if not state.get("save_note", False):
        return {}

    title = state.get("note_title") or state.get("question")[:40]
    body = (
        f"## Question\n{state['question']}\n\n"
        f"## Answer\n{state.get('answer', '')}\n\n"
        f"## Sources\n{state.get('sources_text', '')}"
    )
    path = save_markdown_note(title=title, body=body)
    return {"note_saved_path": str(path)}


def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("classify_intent", classify_intent)
    graph.add_node("retrieve_documents", retrieve_documents_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("generate_response", generate_response_node)
    graph.add_node("save_note", save_note_node)

    graph.add_edge(START, "classify_intent")

    def route_from_intent(state: GraphState) -> str:
        if state.get("intent") == "web" and state.get("web_search_enabled"):
            return "web_search"
        return "retrieve_documents"

    graph.add_conditional_edges(
        "classify_intent",
        route_from_intent,
        {
            "retrieve_documents": "retrieve_documents",
            "web_search": "web_search",
        },
    )

    def route_after_retrieval(state: GraphState) -> str:
        docs = state.get("documents") or []
        if docs:
            return "generate_response"
        if state.get("web_search_enabled"):
            return "web_search"
        return "generate_response"

    graph.add_conditional_edges(
        "retrieve_documents",
        route_after_retrieval,
        {
            "generate_response": "generate_response",
            "web_search": "web_search",
        },
    )

    graph.add_edge("web_search", "generate_response")
    graph.add_edge("generate_response", "save_note")
    graph.add_edge("save_note", END)

    return graph.compile()