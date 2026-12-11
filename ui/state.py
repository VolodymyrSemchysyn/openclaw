import streamlit as st

from core.agent import proactive_message, recall, remember, run_agent
from core.tools import get_todos, mark_done

HISTORY_LIMIT = 10


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("chat", [])
    ss.setdefault("last_messages", [])
    ss.setdefault("monologue", [])
    ss.setdefault("spark_done", False)
    ss.setdefault("offered_task_id", None)


def reset_state() -> None:
    ss = st.session_state
    ss.chat = []
    ss.last_messages = []
    ss.monologue = []
    ss.spark_done = False
    ss.offered_task_id = None


def add_proactive() -> None:
    msg = proactive_message()
    if not msg:
        st.session_state.offered_task_id = None
        return
    pending = [t for t in get_todos() if not t["done"]]
    st.session_state.offered_task_id = pending[0]["id"]
    st.session_state.chat.append({"role": "assistant", "content": msg})


def handle_prompt(prompt: str, persona: dict, user: dict) -> None:
    ss = st.session_state
    history = ss.chat[-HISTORY_LIMIT:]
    ss.chat.append({"role": "user", "content": prompt})
    try:
        memories = recall(prompt)
        result = run_agent(prompt, history, persona, user, memories=memories)
    except Exception as e:
        ss.chat.append({"role": "assistant", "content": f" Error: {e}. Is Ollama running?"})
        return

    ss.chat.append({"role": "assistant", "content": result.answer})
    ss.last_messages = result.messages
    ss.monologue.append({"user": prompt, "memories": memories, "steps": result.steps})

    actions = [s.get("action") for s in result.steps]

    if "save_memory" not in actions:
        saved = remember(prompt)
        if saved:
            ss.monologue[-1]["steps"].append(
                {"step": "mem", "thought": "extracted lasting facts from the message",
                 "action": "save_memory", "input": "; ".join(saved),
                 "observation": f"Saved {len(saved)} fact(s)",
                 "note": "extracted by memory pass"}
            )

    offered = ss.offered_task_id
    ss.offered_task_id = None
    if offered is not None and "search_web" in actions and "mark_done" not in actions:
        mark_done(str(offered))
        actions.append("mark_done")
        ss.monologue[-1]["steps"].append(
            {"step": "auto", "thought": f"work done, task #{offered} closed by code",
             "action": "mark_done", "input": str(offered),
             "observation": f"Marked task #{offered} as done.",
             "note": "closed by code"}
        )

    if "mark_done" in actions:
        add_proactive()
