"""Streamlit frontend for the chatbot backend.

Run:  streamlit run frontend/streamlit_app.py
"""
import json
import os

import streamlit as st

from backend_client import BackendClient, BackendError

st.set_page_config(page_title="Chatbot", page_icon="💬", layout="wide")

DEFAULT_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
DEFAULT_USER = os.getenv("DEFAULT_USER_ID", "demo")
DEFAULT_KEY = os.getenv("BACKEND_API_KEY", "")

ss = st.session_state
ss.setdefault("thread_id", None)
ss.setdefault("messages", [])   # [{"role", "content", "tools"?}]
ss.setdefault("pending", None)  # {"tool_calls": [...]} while waiting for approval
ss.setdefault("decision", None)  # True / False after the user clicks a button
ss.setdefault("flash", None)    # error message to show after a rerun


def reset_chat() -> None:
    ss.thread_id = None
    ss.messages = []
    ss.pending = None
    ss.decision = None


# --------------------------------------------------------------------------
# Sidebar: connection
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("💬 Chatbot")
    with st.expander("⚙️ Connection"):
        base_url = st.text_input("Backend URL", value=DEFAULT_URL, key="base_url")
        user_id = st.text_input("User ID", value=DEFAULT_USER, key="user_id").strip()
        api_key = st.text_input("API key (optional)", value=DEFAULT_KEY, type="password", key="api_key")

if not user_id:
    st.sidebar.error("Enter a user ID.")
    st.stop()

client = BackendClient(base_url, user_id, api_key)

if ss.get("active_conn") != (base_url, user_id):  # switched user/backend: start clean
    reset_chat()
    ss.active_conn = (base_url, user_id)

try:
    health = client.health()
    threads = client.list_threads()
except BackendError as exc:
    st.error(f"Could not connect to the backend at {base_url}.\n\n{exc}")
    st.markdown(
        "**The backend is not running, or it crashed while starting.**\n\n"
        "1. Look at the window where the backend runs. If it printed an error or closed, "
        "that error is the real problem.\n"
        "2. Start it from the project folder: `uvicorn app.main:app --port 8000` "
        "(or double-click `start_backend.bat`).\n"
        "3. Wait for `Application startup complete`, then reload this page."
    )
    st.stop()

with st.sidebar:
    with st.expander("⚙️ Connection"):
        tools = health.get("tools", [])
        st.caption(f"✅ Connected · {len(tools)} tools loaded")
        if tools:
            st.caption(", ".join(f"`{t}`" for t in tools))


def load_thread(thread_id: str) -> None:
    data = client.get_messages(thread_id)
    ss.thread_id = thread_id
    ss.messages = data["messages"]
    ss.decision = None
    calls = [c for p in data.get("pending_approval", []) for c in p.get("tool_calls", [])]
    ss.pending = {"tool_calls": calls} if calls else None


# --------------------------------------------------------------------------
# Sidebar: threads and memory
# --------------------------------------------------------------------------
with st.sidebar:
    if st.button("➕ New chat", width="stretch"):
        reset_chat()
        st.rerun()

    st.caption("Conversations")
    for t in threads:
        label = (t["title"] or "New chat")[:40]
        current = t["thread_id"] == ss.thread_id
        if st.button(label, key=f"thread_{t['thread_id']}", width="stretch",
                     type="primary" if current else "secondary"):
            try:
                load_thread(t["thread_id"])
            except BackendError as exc:
                ss.flash = str(exc)
            st.rerun()

    if ss.thread_id:
        with st.popover("🗑 Delete this chat", width="stretch"):
            st.write("Delete this conversation permanently?")
            if st.button("Yes, delete", key="confirm_delete"):
                try:
                    client.delete_thread(ss.thread_id)
                    reset_chat()
                except BackendError as exc:
                    ss.flash = str(exc)
                st.rerun()

    st.divider()
    with st.expander("🧠 What I remember about you"):
        try:
            facts = client.list_facts()
        except BackendError:
            facts = []
        if not facts:
            st.caption("Nothing yet. Tell me about yourself!")
        for fact in facts:
            c1, c2 = st.columns([8, 1])
            c1.write(fact["fact"])
            if c2.button("✕", key=f"fact_{fact['id']}", help="Forget this"):
                client.delete_fact(fact["id"])
                st.rerun()
        if facts and st.button("Clear all memory", key="clear_facts"):
            client.clear_facts()
            st.rerun()
        st.button("🔄 Refresh", key="refresh_facts")
        st.caption("Memory updates a few seconds after each reply.")


# --------------------------------------------------------------------------
# Chat helpers
# --------------------------------------------------------------------------
def render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        for name in message.get("tools", []):
            st.caption(f"🔧 Used `{name}`")
        if message["content"]:
            st.markdown(message["content"])


def consume(events) -> None:
    """Render a live assistant reply from SSE events and save it to the session."""
    text, tools, approval, error = "", [], None, None
    with st.chat_message("assistant"):
        tool_box = st.container()
        text_box = st.empty()
        text_box.markdown("▌")
        try:
            for event, data in events:
                if event == "token":
                    text += data["text"]
                    text_box.markdown(text + "▌")
                elif event == "tool_call":
                    tools.append(data["name"])
                    tool_box.caption(f"🔧 Using `{data['name']}`…")
                elif event == "approval_required":
                    approval = approval or {"tool_calls": []}
                    approval["tool_calls"].extend(data.get("tool_calls", []))
                elif event == "error":
                    error = data.get("message", "Unknown error")
        except BackendError as exc:
            error = str(exc)
        text_box.markdown(text)

    if text or tools:
        ss.messages.append({"role": "assistant", "content": text, "tools": tools})
    ss.pending = approval
    ss.flash = error
    st.rerun()


# --------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------
if ss.flash:
    st.error(ss.flash)
    ss.flash = None

if not ss.messages and not ss.pending:
    st.info("👋 Ask me anything. I can search the web, work with GitHub and files, and I remember useful details about you.")

for message in ss.messages:
    render_message(message)

# 1) The user just clicked Approve / Reject
if ss.decision is not None and ss.thread_id:
    approved, ss.decision, ss.pending = ss.decision, None, None
    consume(client.approve(ss.thread_id, approved))

# 2) Waiting for approval
if ss.pending:
    with st.chat_message("assistant"):
        st.warning("**Approval needed.** I'd like to run:")
        for call in ss.pending["tool_calls"]:
            st.markdown(f"**`{call['name']}`**")
            st.code(json.dumps(call["args"], indent=2, ensure_ascii=False), language="json")
        approve_col, reject_col, _ = st.columns([1, 1, 4])
        if approve_col.button("✅ Approve", key="approve", type="primary"):
            ss.decision = True
            st.rerun()
        if reject_col.button("❌ Reject", key="reject"):
            ss.decision = False
            st.rerun()

# 3) New user message
prompt = st.chat_input("Message…", disabled=bool(ss.pending))
if prompt:
    try:
        if not ss.thread_id:
            ss.thread_id = client.create_thread()["thread_id"]
    except BackendError as exc:
        st.error(str(exc))
        st.stop()
    user_message = {"role": "user", "content": prompt}
    ss.messages.append(user_message)
    render_message(user_message)
    consume(client.chat(ss.thread_id, prompt))
