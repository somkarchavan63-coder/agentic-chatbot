"""FastAPI backend: threads, streaming chat, tool-approval, user profile."""
import asyncio
import hmac
import json
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.config import get_settings
from app.graph import build_graph
from app.memory import extract_and_save
from app.store import AppStore
from app.tools import load_tools

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chatbot")
settings = get_settings()

_USER_ID_RE = re.compile(r"^[A-Za-z0-9_.@-]{1,64}$")
_background: set[asyncio.Task] = set()


# --------------------------------------------------------------------------
# Lifespan: connect everything once at startup
# --------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    Path(settings.app_db_path).parent.mkdir(parents=True, exist_ok=True)
    Path(settings.checkpoint_db_path).parent.mkdir(parents=True, exist_ok=True)

    store = AppStore(settings.app_db_path, max_facts=settings.max_profile_facts)
    await store.init()

    model = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        api_key=settings.google_api_key or None,
        max_retries=6,
        temperature=0,
    )
    tools = await load_tools(settings)

    async with AsyncSqliteSaver.from_conn_string(settings.checkpoint_db_path) as checkpointer:
        app.state.store = store
        app.state.model = model
        app.state.tools = tools
        app.state.checkpointer = checkpointer
        app.state.graph = build_graph(model, tools, store, checkpointer, settings)
        yield

    await store.close()


app = FastAPI(title="Chatbot Backend", lifespan=lifespan)


# --------------------------------------------------------------------------
# Auth (simple: shared secret + user id header; replace with real auth in production)
# --------------------------------------------------------------------------
async def current_user(
    x_user_id: str = Header(...),
    x_api_key: str | None = Header(default=None),
) -> str:
    if settings.api_key and not hmac.compare_digest(x_api_key or "", settings.api_key):
        raise HTTPException(401, "Invalid API key")
    if not _USER_ID_RE.match(x_user_id):
        raise HTTPException(400, "Invalid X-User-Id")
    return x_user_id


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
class ThreadCreate(BaseModel):
    title: str | None = Field(default=None, max_length=100)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)


class ApprovalRequest(BaseModel):
    approved: bool


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _text(content) -> str:
    """Gemini may return a string or a list of content parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            p if isinstance(p, str) else p.get("text", "")
            for p in content
            if isinstance(p, (str, dict))
        )
    return ""


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _config(thread_id: str, user_id: str) -> dict:
    return {
        "configurable": {"thread_id": thread_id, "user_id": user_id},
        "recursion_limit": settings.recursion_limit,
        "run_name": "chatbot",
        "tags": ["chatbot-backend"],
        "metadata": {"thread_id": thread_id, "user_id": user_id},
    }


async def _owned_thread(request: Request, thread_id: str, user_id: str) -> dict:
    thread = await request.app.state.store.get_thread(thread_id, user_id)
    if not thread:
        raise HTTPException(404, "Thread not found")
    return thread


async def _stream(request: Request, graph_input, thread_id: str, user_id: str, user_text: str | None):
    graph = request.app.state.graph
    reply_parts: list[str] = []
    interrupted = False
    try:
        async for mode, data in graph.astream(
            graph_input, _config(thread_id, user_id), stream_mode=["messages", "updates"]
        ):
            if mode == "messages":
                chunk, meta = data
                if meta.get("langgraph_node") == "chat_node" and isinstance(chunk, AIMessageChunk):
                    text = _text(chunk.content)
                    if text:
                        reply_parts.append(text)
                        yield _sse("token", {"text": text})
            elif mode == "updates":
                if "__interrupt__" in data:
                    interrupted = True
                    for item in data["__interrupt__"]:
                        yield _sse("approval_required", item.value)
                    continue
                for node, update in data.items():
                    if node == "chat_node" and isinstance(update, dict):
                        last = update["messages"][-1]
                        if isinstance(last, AIMessage):
                            for call in last.tool_calls:
                                yield _sse("tool_call", {"name": call["name"], "args": call["args"]})
    except Exception:
        logger.exception("stream failed")
        yield _sse("error", {"message": "Something went wrong while generating the reply."})
        return

    yield _sse("done", {"awaiting_approval": interrupted})

    reply = "".join(reply_parts).strip()
    if settings.auto_memory and user_text and reply and not interrupted:
        task = asyncio.create_task(
            extract_and_save(request.app.state.model, request.app.state.store, user_id, user_text, reply)
        )
        _background.add(task)
        task.add_done_callback(_background.discard)


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.get("/health")
async def health(request: Request):
    return {"status": "ok", "tools": [t.name for t in request.app.state.tools]}


@app.post("/threads")
async def create_thread(body: ThreadCreate, request: Request, user_id: str = Depends(current_user)):
    thread_id = await request.app.state.store.create_thread(user_id, body.title)
    return {"thread_id": thread_id, "title": body.title}


@app.get("/threads")
async def list_threads(request: Request, user_id: str = Depends(current_user)):
    return await request.app.state.store.list_threads(user_id)


@app.delete("/threads/{thread_id}")
async def delete_thread(thread_id: str, request: Request, user_id: str = Depends(current_user)):
    await _owned_thread(request, thread_id, user_id)
    await request.app.state.checkpointer.adelete_thread(thread_id)
    await request.app.state.store.delete_thread(thread_id, user_id)
    return {"deleted": True}


@app.get("/threads/{thread_id}/messages")
async def get_messages(thread_id: str, request: Request, user_id: str = Depends(current_user)):
    await _owned_thread(request, thread_id, user_id)
    snapshot = await request.app.state.graph.aget_state(_config(thread_id, user_id))
    out = []
    for m in snapshot.values.get("messages", []):
        if isinstance(m, HumanMessage):
            out.append({"role": "user", "content": _text(m.content)})
        elif isinstance(m, AIMessage) and _text(m.content).strip():
            out.append({"role": "assistant", "content": _text(m.content)})
    pending = [i.value for task in snapshot.tasks for i in task.interrupts]
    return {"messages": out, "awaiting_approval": bool(snapshot.next), "pending_approval": pending}


@app.post("/threads/{thread_id}/chat")
async def chat(thread_id: str, body: ChatRequest, request: Request, user_id: str = Depends(current_user)):
    thread = await _owned_thread(request, thread_id, user_id)
    snapshot = await request.app.state.graph.aget_state(_config(thread_id, user_id))
    if snapshot.next:
        raise HTTPException(409, "An action is waiting for approval. Call /approve first.")

    if not thread["title"]:
        await request.app.state.store.set_title(thread_id, body.message[:60])

    graph_input = {"messages": [HumanMessage(content=body.message)]}
    return StreamingResponse(
        _stream(request, graph_input, thread_id, user_id, body.message),
        media_type="text/event-stream",
    )


@app.post("/threads/{thread_id}/approve")
async def approve(thread_id: str, body: ApprovalRequest, request: Request, user_id: str = Depends(current_user)):
    await _owned_thread(request, thread_id, user_id)
    snapshot = await request.app.state.graph.aget_state(_config(thread_id, user_id))
    if not snapshot.next:
        raise HTTPException(409, "Nothing is waiting for approval.")
    return StreamingResponse(
        _stream(request, Command(resume={"approved": body.approved}), thread_id, user_id, None),
        media_type="text/event-stream",
    )


@app.get("/profile")
async def get_profile(request: Request, user_id: str = Depends(current_user)):
    return {"facts": await request.app.state.store.list_facts(user_id)}


@app.delete("/profile/{fact_id}")
async def delete_fact(fact_id: int, request: Request, user_id: str = Depends(current_user)):
    if not await request.app.state.store.delete_fact(user_id, fact_id):
        raise HTTPException(404, "Fact not found")
    return {"deleted": True}


@app.delete("/profile")
async def clear_profile(request: Request, user_id: str = Depends(current_user)):
    await request.app.state.store.clear_facts(user_id)
    return {"deleted": True}
