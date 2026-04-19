from __future__ import annotations

import streamlit as st

from components.sidebar import render_sidebar
from components.chat import render_chat, render_chat_input
from components.notes import render_notes_panel
from core.document_processor import process_uploaded_files
from core.vector_store import add_documents
from core.graph import build_graph
from utils.helpers import save_markdown_note, bundle_notes_markdown

st.set_page_config(page_title="NotebookLM Replica", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_answer" not in st.session_state:
    st.session_state.last_answer = ""
if "last_sources" not in st.session_state:
    st.session_state.last_sources = ""
if "notes_bundle" not in st.session_state:
    st.session_state.notes_bundle = bundle_notes_markdown()
if "processed_uploads" not in st.session_state:
    st.session_state.processed_uploads = set()

graph = build_graph()
sidebar_state = render_sidebar()

if sidebar_state["clear_chat"]:
    st.session_state.messages = []
    st.session_state.last_answer = ""
    st.session_state.last_sources = ""
    st.rerun()

uploaded_files = sidebar_state["uploaded_files"]
if uploaded_files:
    new_files = [f for f in uploaded_files if f.name not in st.session_state.processed_uploads]
    if new_files:
        with st.spinner("Processing PDFs and updating the vector store..."):
            docs, paths = process_uploaded_files(new_files)
            count = add_documents(docs)

        st.session_state.processed_uploads.update(f.name for f in new_files)
        st.success(f"Processed {len(paths)} file(s) and stored {count} chunks.")
        st.rerun()

left, right = st.columns([1.6, 1.0], gap="large")

with left:
    st.header("Chat")
    render_chat(st.session_state.messages)
    question = render_chat_input()

    if question:
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = graph.invoke(
                    {
                        "question": question,
                        "selected_documents": sidebar_state["selected_docs"],
                        "web_search_enabled": sidebar_state["web_search_enabled"],
                        "messages": st.session_state.messages,
                        "save_note": sidebar_state["save_last_answer"],
                        "note_title": question[:40],
                    }
                )

                answer = result.get("answer", "No answer generated.")
                sources_text = result.get("sources_text", "")
                final_text = answer
                if sources_text:
                    final_text += f"\n\n**Sources**\n{sources_text}"

                st.markdown(final_text)

        st.session_state.messages.append({"role": "assistant", "content": final_text})
        st.session_state.last_answer = answer
        st.session_state.last_sources = sources_text
        st.session_state.notes_bundle = bundle_notes_markdown()
        st.rerun()

    st.divider()
    if st.button("Save last assistant answer as note"):
        if st.session_state.last_answer:
            note = save_markdown_note(
                title="Saved Answer",
                body=f"## Answer\n{st.session_state.last_answer}\n\n## Sources\n{st.session_state.last_sources}",
            )
            st.success(f"Saved {note.name}")
            st.session_state.notes_bundle = bundle_notes_markdown()
        else:
            st.warning("There is no assistant answer to save yet.")

with right:
    st.header("Notes")
    notes_bundle = render_notes_panel()
    st.download_button(
        "Download All Notes",
        data=notes_bundle,
        file_name="all_notes.md",
        mime="text/markdown",
    )

st.sidebar.markdown("---")
st.sidebar.subheader("LangGraph")
try:
    mermaid = graph.get_graph().draw_mermaid()
    st.sidebar.code(mermaid, language="mermaid")
except Exception as e:
    st.sidebar.caption(f"Graph preview unavailable: {e}")