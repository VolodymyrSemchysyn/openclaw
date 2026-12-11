import streamlit as st

from core.tools import get_todos, mark_done
from ui.state import add_proactive, handle_prompt


def render_chat_page(persona: dict, user: dict) -> None:
    st.header("Agent Interface")

    prompt = st.chat_input("Message the agent...")
    if prompt:
        with st.spinner("Thinking..."):
            handle_prompt(prompt, persona, user)

    col_chat, col_todo = st.columns([2, 1])

    with col_chat:
        for m in st.session_state.chat:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

    with col_todo:
        st.subheader("To-Do board")
        todos = get_todos()
        if not todos:
            st.caption("No tasks yet.")
        for t in todos:
            c1, c2 = st.columns([5, 1])
            if t["done"]:
                c1.markdown(f"✅ ~~{t['text']}~~")
            else:
                c1.markdown(f"⬜ {t['text']}")
                if c2.button("✓", key=f"done_{t['id']}", help="Mark done"):
                    mark_done(str(t["id"]))
                    add_proactive()
                    st.rerun()
