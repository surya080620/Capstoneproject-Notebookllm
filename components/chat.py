from __future__ import annotations

import streamlit as st

def render_chat(messages):
    for msg in messages:
        role = msg.get("role", "assistant")
        content = msg.get("content", "")
        with st.chat_message(role):
            st.markdown(content)

def render_chat_input():
    return st.chat_input("Ask a question about your PDFs...")
