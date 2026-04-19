from __future__ import annotations

import streamlit as st

from utils.helpers import list_notes, bundle_notes_markdown

def render_notes_panel():
    st.subheader("Saved Notes")
    notes = list_notes()
    if not notes:
        st.info("No notes saved yet.")
    else:
        for note in notes:
            with st.expander(note.stem, expanded=False):
                st.markdown(note.read_text(encoding="utf-8"))
    return bundle_notes_markdown()
