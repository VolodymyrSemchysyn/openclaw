import streamlit as st

from ui.state import reset_state


def render_sidebar() -> tuple[str, dict, dict]:
    """Draw settings and return (page, persona, user)."""
    with st.sidebar:
        st.title("OpenClaw")
        page = st.radio("Page", ["Agent Interface", "Under the Hood"])

        st.header("User profile")
        user_name = st.text_input("Name", " ")
        user_info = st.text_area("About you", " ")

        st.header("Agent persona")
        agent_name = st.text_input("Agent name", "Grimo")
        agent_role = st.text_input("Role", "grumpy but smart coding mentor")
        agent_instr = st.text_area("System instructions", "Answer briefly and with sarcasm.")

        if st.button("Clear chat"):
            reset_state()
            st.rerun()

    persona = {"name": agent_name, "role": agent_role, "instructions": agent_instr}
    user = {"name": user_name, "info": user_info}
    return page, persona, user