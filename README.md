# Chatbot Backend

LangGraph + Gemini agent behind a FastAPI service.

- **Web search:** Tavily
- **MCP client:** GitHub (remote server) and file system (local server)
- **Conversations:** SQLite (checkpointer + thread registry)
- **Long-term user profile:** loaded into every conversation, updated automatically
- **Context trimming:** profile is always sent, chat history is trimmed to a token budget
- **Streamlit frontend** (streamed replies, approval cards, memory panel)
- **Approval step** before any write action (GitHub create/update/delete, file writes)
- **LangSmith tracing**

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # fill in the keys
uvicorn app.main:app --reload
```

Requirements: Python 3.11+, Node.js (the file system MCP server runs via `npx`).

Keys: `GOOGLE_API_KEY`, `TAVILY_API_KEY`, `GITHUB_TOKEN` (fine-grained token, minimum scopes),
optionally `LANGSMITH_API_KEY`. Any tool whose key is missing is simply disabled.

Start-up logs list every loaded MCP tool name. Use them to fill `GITHUB_TOOL_ALLOWLIST`
if you want to cut the GitHub tool list down (recommended: fewer tools = cheaper, more accurate).

## API

All routes except `/health` need an `X-User-Id` header (and `X-API-Key` if `API_KEY` is set).

| Method | Route | Purpose |
|---|---|---|
| POST | `/threads` | Create a thread |
| GET | `/threads` | List the user's threads |
| DELETE | `/threads/{id}` | Delete a thread and its history |
| GET | `/threads/{id}/messages` | Read history (+ `awaiting_approval`, `pending_approval`) |
| POST | `/threads/{id}/chat` | Send a message, streamed as SSE |
| POST | `/threads/{id}/approve` | `{"approved": true/false}`, resumes a paused action |
| GET | `/profile` | See what the bot remembers |
| DELETE | `/profile/{fact_id}` | Forget one fact |
| DELETE | `/profile` | Forget everything |
| GET | `/health` | Status + loaded tool names |

SSE events: `token`, `tool_call`, `approval_required`, `error`, `done`.

```bash
H='-H X-User-Id:alice'
TID=$(curl -s -X POST localhost:8000/threads $H -H 'Content-Type: application/json' -d '{}' | python -c 'import sys,json;print(json.load(sys.stdin)["thread_id"])')
curl -N -X POST localhost:8000/threads/$TID/chat $H -H 'Content-Type: application/json' \
  -d '{"message":"Hi, I am Asha and I mostly write Python. Search for the latest LangGraph release."}'
```

When a write action is requested, the stream ends with `approval_required` and
`done {"awaiting_approval": true}`. Show the user the action, then call `/approve`.
New chat messages are rejected (409) until the pending action is approved or rejected.

## Frontend (Streamlit)

```bash
pip install -r frontend/requirements.txt
streamlit run frontend/app.py
```

Start the backend first (`uvicorn app.main:app --reload`), then open http://localhost:8501.

- **Sidebar:** new chat, thread list, delete chat, and a "What I remember about you" panel
  (forget one fact or clear all).
- **Connection settings:** backend URL, user ID and optional API key. Defaults come from the
  `BACKEND_URL`, `DEFAULT_USER_ID` and `BACKEND_API_KEY` environment variables. The panel also
  lists the tools the backend loaded, which is a quick way to confirm the MCP servers connected.
- **Chat:** replies stream in as they are generated, with a 🔧 line for each tool the bot uses.
- **Approval:** when the bot wants to run a write action, an approval card shows the tool name and
  arguments with Approve / Reject buttons. The chat box is disabled until you decide. If you
  refresh the page mid-approval, the card is restored.
- Switching the user ID starts a clean session with that user's threads and memory.

## How it works

1. `chat_node` loads the user's profile facts, puts them in the system prompt, trims history
   (`MAX_CONTEXT_TOKENS`), and calls Gemini.
2. If the model calls tools, `tools_node` pauses with `interrupt` for every tool that is not clearly
   read-only (names like `get_*`, `list_*`, `search_*`, `read_*`, `*_read`). The rule is fail-closed, so
   unknown or newly added tools ask for approval.
3. After each reply, a background step extracts durable facts the *user* stated and saves them.
   Secrets are filtered out, and facts from tool output are never stored.

## Tests

```bash
pytest
```

Runs offline with stub models: profile store, per-user isolation, approval pause/resume/reject, the HTTP flow,
and the Streamlit app (via Streamlit's headless `AppTest`). The frontend tests need `streamlit` installed.

## Before going to production

- Replace the `X-User-Id` header with real authentication (JWT/OAuth). Right now it trusts the caller.
- Move to Postgres (`langgraph-checkpoint-postgres`) for multiple workers or servers.
- Confirm `GEMINI_MODEL` is valid for your account.
- Verify the GitHub MCP URL and tool names against GitHub's current docs; they change between versions.
- The approval rule is name-based and fail-closed. If a harmless read tool keeps asking for approval,
  add its name to `READ_ONLY_NAMES` in `app/tools.py`.
- Token counting is approximate; swap in a real counter if you need exact budgets.
