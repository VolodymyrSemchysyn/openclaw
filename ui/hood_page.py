import streamlit as st

from core.memory import get_all_memories, search_memory


def render_hood_page() -> None:
    st.header("Under the Hood")
    tab_wm, tab_ltm, tab_mono = st.tabs(
        ["Working memory", "Long-term storage", "Internal monologue"]
    )

    with tab_wm:
        st.caption("Raw messages sent to Ollama in the last call.")
        msgs = st.session_state.last_messages
        if not msgs:
            st.info("No model call yet. Send a message first.")
        for m in msgs:
            with st.expander(m["role"].upper(), expanded=m["role"] != "system"):
                st.code(m["content"], language=None, wrap_lines=True)

    with tab_ltm:
        memories = get_all_memories()
        st.caption(f"{len(memories)} stored chunks (vector store: data/memory.json)")
        if memories:
            st.dataframe(memories, use_container_width=True, hide_index=True)

        st.subheader("Relevance for a query")
        query = st.text_input("Query", placeholder="What is my favourite language?")
        if query:
            rows = search_memory(query, k=1000, min_score=-1.0)
            if rows:
                st.dataframe(rows, use_container_width=True, hide_index=True)
                st.bar_chart({r["text"][:40]: r["score"] for r in rows})
            else:
                st.info("Nothing stored yet.")

    with tab_mono:
        mono = st.session_state.monologue
        if not mono:
            st.info("No reasoning steps yet.")
        for turn in reversed(mono):
            with st.expander(f"User: {turn['user']}", expanded=False):
                if turn["memories"]:
                    st.markdown("**Recalled:** " + "; ".join(turn["memories"]))
                for s in turn["steps"]:
                    st.markdown(f"**Step {s['step']}** · {s['thought']}")
                    if "action" in s:
                        st.markdown(f"`{s['action']}({s['input']!r})`")
                        st.code(s["observation"], language=None, wrap_lines=True)
                    if "answer" in s:
                        st.markdown(f"{s['answer']}")
                    if "note" in s:
                        st.caption(s["note"])
