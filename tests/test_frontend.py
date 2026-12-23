"""Headless Streamlit tests with a fake backend client (no server, no keys)."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
sys.path.insert(0, str(FRONTEND))

import backend_client  # noqa: E402
from backend_client import BackendError, parse_sse  # noqa: E402


def test_parse_sse():
    lines = ["event: token", 'data: {"text": "Hi"}', "", "event: done", 'data: {"awaiting_approval": false}', ""]
    assert list(parse_sse(lines)) == [("token", {"text": "Hi"}), ("done", {"awaiting_approval": False})]
    assert list(parse_sse(["event: done", 'data: {"x": 1}'])) == [("done", {"x": 1})]  # no trailing blank


class FakeClient:
    approvals: list = []
    mode = "normal"

    def __init__(self, base_url, user_id, api_key=""):
        pass

    def health(self):
        return {"status": "ok", "tools": ["tavily_search", "create_issue"]}

    def list_threads(self):
        return [{"thread_id": "t1", "title": "Old chat", "created_at": "x"}]

    def create_thread(self, title=None):
        return {"thread_id": "t-new"}

    def get_messages(self, thread_id):
        return {"messages": [{"role": "user", "content": "earlier"}], "awaiting_approval": False, "pending_approval": []}

    def list_facts(self):
        return [{"id": 1, "fact": "Name is Asha", "created_at": "x"}]

    def chat(self, thread_id, message):
        if FakeClient.mode == "approval":
            yield "tool_call", {"name": "create_issue", "args": {"title": "Bug"}}
            yield "approval_required", {"tool_calls": [{"id": "c1", "name": "create_issue", "args": {"title": "Bug"}}]}
            yield "done", {"awaiting_approval": True}
        elif FakeClient.mode == "down":
            raise BackendError(0, "Connection lost")
        else:
            yield "token", {"text": "Hello "}
            yield "token", {"text": "there"}
            yield "done", {"awaiting_approval": False}

    def approve(self, thread_id, approved):
        FakeClient.approvals.append(approved)
        yield "token", {"text": "Issue created." if approved else "Okay, cancelled."}
        yield "done", {"awaiting_approval": False}


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(backend_client, "BackendClient", FakeClient)
    FakeClient.approvals, FakeClient.mode = [], "normal"
    return AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=15)


def texts(at):
    return [m.markdown[0].value for m in at.chat_message if m.markdown]


def test_renders_sidebar_and_memory(app):
    at = app.run()
    assert not at.exception
    labels = [b.label for b in at.sidebar.button]
    assert "➕ New chat" in labels and "Old chat" in labels
    assert any("Name is Asha" in m.value for m in at.sidebar.markdown)


def test_send_message_streams_reply(app):
    at = app.run()
    at.chat_input[0].set_value("hi").run()
    assert not at.exception
    assert texts(at)[-2:] == ["hi", "Hello there"]


def test_open_old_thread_loads_history(app):
    at = app.run()
    next(b for b in at.sidebar.button if b.label == "Old chat").click().run()
    assert "earlier" in texts(at)


def test_approval_flow(app):
    FakeClient.mode = "approval"
    at = app.run()
    at.chat_input[0].set_value("file a bug").run()
    assert not at.exception
    assert at.chat_input[0].disabled  # blocked while waiting
    assert any("Approval needed" in w.value for w in at.warning)
    next(b for b in at.button if b.label == "✅ Approve").click().run()
    assert FakeClient.approvals == [True]
    assert "Issue created." in texts(at)
    assert not at.chat_input[0].disabled


def test_reject_flow(app):
    FakeClient.mode = "approval"
    at = app.run()
    at.chat_input[0].set_value("file a bug").run()
    next(b for b in at.button if b.label == "❌ Reject").click().run()
    assert FakeClient.approvals == [False]
    assert "Okay, cancelled." in texts(at)


def test_backend_error_is_shown(app):
    FakeClient.mode = "down"
    at = app.run()
    at.chat_input[0].set_value("hi").run()
    assert any("Connection lost" in e.value for e in at.error)
