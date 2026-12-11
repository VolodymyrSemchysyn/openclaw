import streamlit as st

from ui.chat_page import render_chat_page
from ui.hood_page import render_hood_page
from ui.sidebar import render_sidebar
from ui.state import add_proactive, init_state

st.set_page_config(page_title="OpenClaw Agent", layout="wide")

init_state()
page, persona, user = render_sidebar()

if not st.session_state.spark_done:
    add_proactive()
    st.session_state.spark_done = True

if page == "Agent Interface":
    render_chat_page(persona, user)
else:
    render_hood_page()
