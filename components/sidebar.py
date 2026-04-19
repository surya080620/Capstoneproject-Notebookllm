from __future__ import annotations

import streamlit as st

from core.vector_store import unique_filenames_from_store
from utils.helpers import list_uploaded_documents


def render_sidebar():
    with st.sidebar:
        st.title("NotebookLM Replica")
        st.caption("Upload PDFs, chat with them, search the web, and save notes.")

        uploaded_files = st.file_uploader(
            "Upload one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )

        st.divider()
        st.subheader("Documents")

        records = list_uploaded_documents()
        available_docs = unique_filenames_from_store()

        docs_to_show = []
        if records:
            docs_to_show = [
                {
                    "label": rec.get("original_name", rec.get("stored_name", "document")),
                    "key": rec.get("stored_name", rec.get("original_name", "document")),
                }
                for rec in records
            ]
        elif available_docs:
            docs_to_show = [{"label": name, "key": name} for name in available_docs]

        selected_docs = []
        for doc in docs_to_show:
            checked = st.checkbox(doc["label"], value=True, key=f"doc_{doc['key']}")
            if checked:
                selected_docs.append(doc["key"])

        if not docs_to_show:
            st.write("No documents uploaded yet.")

        st.divider()
        web_search_enabled = st.toggle("Enable web search", value=False)
        save_last_answer = st.toggle("Save assistant answer automatically", value=False)
        clear_chat = st.button("Clear chat")
        st.caption("Selected docs are used as the retrieval filter.")

    return {
        "uploaded_files": uploaded_files,
        "selected_docs": selected_docs,
        "web_search_enabled": web_search_enabled,
        "save_last_answer": save_last_answer,
        "clear_chat": clear_chat,
    }