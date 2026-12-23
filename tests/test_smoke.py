"""Offline smoke tests: memory store, trimming, approval flow (no API keys needed)."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.config import Settings
from app.graph import build_graph
from app.store import AppStore, looks_secret
from app.tools import is_sensitive



class StubLLM:
    """Pretends to be a chat model: first asks for a tool, then answers."""

    def __init__(self, tool_name: str):
        self.tool_name = tool_name
        self.seen_system = None

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages, config=None):
        self.seen_system = messages[0].content
        if any(getattr(m, "type", "") == "tool" for m in messages):
            return AIMessage(content="done")
        return AIMessage(
            content="",
            tool_calls=[{"name": self.tool_name, "args": {"text": "hi"}, "id": "call_1"}],
        )


@tool
def create_note(text: str) -> str:
    """Create a note (sensitive: name starts with create_)."""
    return f"created {text}"


@tool
def read_note(text: str) -> str:
    """Read a note (not sensitive)."""
    return f"read {text}"


async def make_store(tmp_path):
    store = AppStore(str(tmp_path / "app.db"), max_facts=3)
    await store.init()
    return store


async def test_profile_store(tmp_path):
    store = await make_store(tmp_path)
    await store.add_facts("u1", ["Name is Asha", "name is asha", "Likes Python", "my api key is abc"])
    facts = await store.list_facts("u1")
    assert [f["fact"] for f in facts] == ["Name is Asha", "Likes Python"]  # dedup + secret filtered
    await store.add_facts("u1", ["A", "B", "C"])
    assert len(await store.list_facts("u1")) == 3  # capped
    assert await store.list_facts("other") == []  # isolated per user
    await store.close()


async def test_threads_are_per_user(tmp_path):
    store = await make_store(tmp_path)
    tid = await store.create_thread("u1", "hello")
    assert await store.get_thread(tid, "u1")
    assert await store.get_thread(tid, "u2") is None
    await store.close()


def test_sensitivity_and_secrets():
    assert is_sensitive("create_issue") and is_sensitive("write_file")
    assert not is_sensitive("read_file") and not is_sensitive("tavily_search")
    # write tools that the old prefix rule missed
    for name in ["append_file", "copy_file", "issue_write", "sub_issue_write",
                 "pull_request_review_write", "request_copilot_review", "some_future_tool"]:
        assert is_sensitive(name), name
    # read tools seen in the real tool list
    for name in ["get_file_contents", "list_issues", "search_code", "issue_read",
                 "pull_request_read", "directory_tree", "read_text_file", "list_allowed_directories"]:
        assert not is_sensitive(name), name
    assert looks_secret("ghp_abcdef") and not looks_secret("Likes tea")


async def _run(tmp_path, tool_name, decision):
    store = await make_store(tmp_path)
    await store.add_facts("u1", ["Name is Asha"])
    llm = StubLLM(tool_name)
    settings = Settings(require_approval=True)
    graph = build_graph(llm, [create_note, read_note], store, MemorySaver(), settings)
    cfg = {"configurable": {"thread_id": "t1", "user_id": "u1"}}

    await graph.ainvoke({"messages": [HumanMessage(content="go")]}, cfg)
    state = await graph.aget_state(cfg)
    result = None
    if state.next:  # paused for approval
        result = await graph.ainvoke(Command(resume={"approved": decision}), cfg)
    else:
        result = state.values
    await store.close()
    return llm, state, result


async def test_profile_in_system_prompt(tmp_path):
    llm, _, _ = await _run(tmp_path, "read_note", True)
    assert "Name is Asha" in llm.seen_system


async def test_safe_tool_runs_without_approval(tmp_path):
    _, state, result = await _run(tmp_path, "read_note", True)
    assert not state.next
    assert result["messages"][-1].content == "done"


async def test_sensitive_tool_pauses_then_runs_when_approved(tmp_path):
    _, state, result = await _run(tmp_path, "create_note", True)
    assert state.next == ("tools",)
    contents = [m.content for m in result["messages"]]
    assert "created hi" in contents and contents[-1] == "done"


async def test_sensitive_tool_rejected(tmp_path):
    _, state, result = await _run(tmp_path, "create_note", False)
    assert state.next == ("tools",)
    contents = [m.content for m in result["messages"]]
    assert not any(c == "created hi" for c in contents)
    assert any("rejected" in c for c in contents)
