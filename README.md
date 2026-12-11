# OpenClaw Protocol: Local Agent

An autonomous agent prototype: Streamlit UI, local Ollama LLM, long-term vector memory, web search and a persistent to-do list.

## Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Ollama models

Install [Ollama](https://ollama.com/download), then pull the chat model and the embedding model:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text     # embeddings for long-term memory
```

## Run

Make sure Ollama is running, then:

```bash
streamlit run app.py
```

Quick check of the agent loop without UI: `python -m core.agent`.

## Architecture

Three layers with one-way dependencies: `ui -> core.agent -> core.tools / core.memory -> core.llm`. The UI never talks to Ollama directly, and `core/` does not import Streamlit, so the agent can be run and tested without the UI.

```
app.py              Entry point: page routing only
ui/                 UI layer (Streamlit)
  sidebar.py          Settings: user profile and agent persona
  chat_page.py        Page A: chat + live to-do board
  hood_page.py        Page B: working memory, vector store, internal monologue
  state.py            Session state and the glue between UI and agent
core/               Logic and data
  agent.py            Reasoning loop: Thought -> Tool -> Observation -> Answer
  llm.py              Ollama client (chat_json, embed)
  memory.py           Long-term memory: JSON vector store + cosine similarity
  tools.py            search_web, add_todo, list_todos, mark_done, save_memory
data/               memory.json, todos.json (created automatically)
```

## How it works

- **Persona and profile**: set in the sidebar, injected into the system prompt on every call.
- **Short-term memory**: the last 10 chat messages are sent to the model.
- **Long-term memory (RAG)**: the agent decides when to call `save_memory` (facts, preferences). Before every reply the top relevant facts are retrieved by cosine similarity (`MIN_SCORE` threshold) and added to the prompt. Near-duplicates (similarity >= 0.92) are not saved twice.
- **Tools**: internet search (DuckDuckGo), to-do add / read / mark done.
- **Proactivity**: on startup and after a task is completed, the agent reminds the user about the first unfinished task.
- **Under the Hood**: the exact messages sent to Ollama, the vector store contents with relevance scores for any query, and the agent's step-by-step internal monologue.

Everything the model does is visible on the "Under the Hood" page, which makes these failure modes easy to debug.