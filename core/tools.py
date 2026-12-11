import json
from pathlib import Path
from ddgs import DDGS

from core.memory import save_memory

TODO_PATH = Path(__file__).resolve().parent.parent / "data" / "todos.json"


def get_todos() -> list[dict]:
    """Read all tasks from disk (used by the tools and by the UI board)."""
    if not TODO_PATH.exists():
        return []
    try:
        return json.loads(TODO_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def _save(items: list[dict]) -> None:
    TODO_PATH.parent.mkdir(parents=True, exist_ok=True)
    TODO_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def add_todo(text: str) -> str:
    text = str(text).strip()
    if not text:
        return "Error: empty task text."
    items = get_todos()
    if any(i["text"].lower() == text.lower() and not i["done"] for i in items):
        return f"Task already exists: {text}"
    new_id = max((i["id"] for i in items), default=0) + 1
    items.append({"id": new_id, "text": text, "done": False})
    _save(items)
    return f"Added task #{new_id}: {text}"


def list_todos(_: str = "") -> str:
    items = get_todos()
    if not items:
        return "The to-do list is empty."
    lines = []
    for item in items:
        status = "done" if item["done"] else "pending"
        lines.append(f"#{item['id']} ({status}) {item['text']}")
    return "\n".join(lines)


def mark_done(task_id: str) -> str:
    try:
        task_id = int(str(task_id).strip().lstrip("#"))
    except ValueError:
        return "Error: task id must be a number."
    items = get_todos()
    for item in items:
        if item["id"] == task_id:
            item["done"] = True
            _save(items)
            return f"Marked task #{task_id} as done."
    return f"Error: no task with id {task_id}."


def search_web(query: str) -> str:
    query = str(query).strip()
    if not query:
        return "Error: empty search query."
    try:
        results = DDGS().text(query, max_results=4)
    except Exception as e:
        return f"Search failed: {e}"
    if not results:
        return "No results found."
    lines = []
    for r in results:
        lines.append(f"- {r['title']}: {r['body']}")
    return "\n".join(lines)


TOOLS = {
    "search_web": {"fn": search_web, "desc": "search the internet. input: search query"},
    "add_todo": {"fn": add_todo, "desc": "add a task to the to-do list. input: task text"},
    "list_todos": {"fn": list_todos, "desc": "show all tasks with ids. input: empty string"},
    "save_memory": {
        "fn": save_memory,
        "desc": "save an important lasting fact or preference about the user to long-term memory. input: one short sentence",
    },
    "mark_done": {"fn": mark_done, "desc": "mark a task as done. input: task id number"},
}


def tools_description() -> str:
    return "\n".join(f"- {name}: {t['desc']}" for name, t in TOOLS.items())


def run_tool(name: str, tool_input: str) -> str:
    """Execute a tool by name. Never raises: errors become observations for the model."""
    tool = TOOLS.get(name)
    if tool is None:
        return f"Error: unknown tool '{name}'. Available: {', '.join(TOOLS)}."
    try:
        return tool["fn"](tool_input)
    except Exception as e:
        return f"Error while running {name}: {e}"
