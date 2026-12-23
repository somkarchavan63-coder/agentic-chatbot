"""HTTP-level test of auth, thread ownership, streaming and the approval flow (stub model)."""
import asyncio
import json

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

from app import main
from app.graph import build_graph
from app.store import AppStore


@tool
def create_note(text: str) -> str:
    """Create a note."""
    return f"created {text}"


class StubLLM:
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages, config=None):
        if any(getattr(m, "type", "") == "tool" for m in messages):
            return AIMessage(content="all done")
        return AIMessage(content="", tool_calls=[{"name": "create_note", "args": {"text": "x"}, "id": "c1"}])


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.split("\n")
        events.append((lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: "))))
    return events


def make_client(tmp_path):
    loop = asyncio.new_event_loop()
    store = AppStore(str(tmp_path / "app.db"))
    loop.run_until_complete(store.init())
    stub = StubLLM()
    main.app.state.store = store
    main.app.state.model = stub
    main.app.state.tools = [create_note]
    main.app.state.checkpointer = MemorySaver()
    main.app.state.graph = build_graph(stub, [create_note], store, main.app.state.checkpointer, main.settings)
    main.settings.auto_memory = False
    return TestClient(main.app)


def test_flow(tmp_path):
    client = make_client(tmp_path)
    h = {"X-User-Id": "alice"}

    assert client.get("/threads").status_code == 422  # header required
    assert client.get("/threads", headers={"X-User-Id": "bad id!"}).status_code == 400

    tid = client.post("/threads", json={}, headers=h).json()["thread_id"]
    assert client.get(f"/threads/{tid}/messages", headers={"X-User-Id": "bob"}).status_code == 404

    r = client.post(f"/threads/{tid}/chat", json={"message": "make a note"}, headers=h)
    names = [e for e, _ in parse_sse(r.text)]
    assert "tool_call" in names and "approval_required" in names
    assert parse_sse(r.text)[-1] == ("done", {"awaiting_approval": True})

    pending = client.get(f"/threads/{tid}/messages", headers=h).json()["pending_approval"]
    assert pending[0]["tool_calls"][0]["name"] == "create_note"

    # cannot chat while approval is pending
    assert client.post(f"/threads/{tid}/chat", json={"message": "hi"}, headers=h).status_code == 409

    r = client.post(f"/threads/{tid}/approve", json={"approved": True}, headers=h)
    assert parse_sse(r.text)[-1] == ("done", {"awaiting_approval": False})
    assert client.post(f"/threads/{tid}/approve", json={"approved": True}, headers=h).status_code == 409

    msgs = client.get(f"/threads/{tid}/messages", headers=h).json()
    assert msgs["messages"][-1] == {"role": "assistant", "content": "all done"}
    assert client.get("/threads", headers=h).json()[0]["title"] == "make a note"
