"""App database: thread registry + long-term user profile (facts)."""
import re
import uuid
from datetime import datetime, timezone

import aiosqlite

_SECRET_RE = re.compile(
    r"(api[_ -]?key|password|passwd|secret|token|ghp_|github_pat_|sk-[A-Za-z0-9]|AIza[0-9A-Za-z_-]{10,})",
    re.IGNORECASE,
)


def looks_secret(text: str) -> bool:
    return bool(_SECRET_RE.search(text))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


SCHEMA = """
CREATE TABLE IF NOT EXISTS threads (
    thread_id  TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL,
    title      TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_threads_user ON threads(user_id, created_at);

CREATE TABLE IF NOT EXISTS user_facts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    TEXT NOT NULL,
    fact       TEXT NOT NULL,
    fact_norm  TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(user_id, fact_norm)
);
"""


class AppStore:
    def __init__(self, path: str, max_facts: int = 40):
        self.path = path
        self.max_facts = max_facts
        self.db: aiosqlite.Connection | None = None

    async def init(self) -> None:
        self.db = await aiosqlite.connect(self.path)
        await self.db.execute("PRAGMA journal_mode=WAL")
        await self.db.executescript(SCHEMA)
        await self.db.commit()

    async def close(self) -> None:
        if self.db:
            await self.db.close()

    # ---------------- threads ----------------
    async def create_thread(self, user_id: str, title: str | None = None) -> str:
        thread_id = str(uuid.uuid4())
        await self.db.execute(
            "INSERT INTO threads (thread_id, user_id, title, created_at) VALUES (?,?,?,?)",
            (thread_id, user_id, title, _now()),
        )
        await self.db.commit()
        return thread_id

    async def get_thread(self, thread_id: str, user_id: str) -> dict | None:
        async with self.db.execute(
            "SELECT thread_id, title, created_at FROM threads WHERE thread_id=? AND user_id=?",
            (thread_id, user_id),
        ) as cur:
            row = await cur.fetchone()
        return {"thread_id": row[0], "title": row[1], "created_at": row[2]} if row else None

    async def list_threads(self, user_id: str) -> list[dict]:
        async with self.db.execute(
            "SELECT thread_id, title, created_at FROM threads WHERE user_id=? ORDER BY created_at DESC",
            (user_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [{"thread_id": r[0], "title": r[1], "created_at": r[2]} for r in rows]

    async def set_title(self, thread_id: str, title: str) -> None:
        await self.db.execute("UPDATE threads SET title=? WHERE thread_id=?", (title, thread_id))
        await self.db.commit()

    async def delete_thread(self, thread_id: str, user_id: str) -> bool:
        cur = await self.db.execute(
            "DELETE FROM threads WHERE thread_id=? AND user_id=?", (thread_id, user_id)
        )
        await self.db.commit()
        return cur.rowcount > 0

    # ---------------- user facts ----------------
    async def list_facts(self, user_id: str) -> list[dict]:
        async with self.db.execute(
            "SELECT id, fact, created_at FROM user_facts WHERE user_id=? ORDER BY id ASC",
            (user_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [{"id": r[0], "fact": r[1], "created_at": r[2]} for r in rows]

    async def add_facts(self, user_id: str, facts: list[str]) -> int:
        added = 0
        for fact in facts:
            fact = " ".join(fact.split())[:200]
            if not fact or looks_secret(fact):
                continue
            cur = await self.db.execute(
                "INSERT OR IGNORE INTO user_facts (user_id, fact, fact_norm, created_at) VALUES (?,?,?,?)",
                (user_id, fact, fact.lower(), _now()),
            )
            added += cur.rowcount
        # keep only the newest N facts
        await self.db.execute(
            "DELETE FROM user_facts WHERE user_id=? AND id NOT IN "
            "(SELECT id FROM user_facts WHERE user_id=? ORDER BY id DESC LIMIT ?)",
            (user_id, user_id, self.max_facts),
        )
        await self.db.commit()
        return added

    async def remove_facts(self, user_id: str, facts: list[str]) -> int:
        removed = 0
        for fact in facts:
            cur = await self.db.execute(
                "DELETE FROM user_facts WHERE user_id=? AND fact_norm=?",
                (user_id, " ".join(fact.split()).lower()),
            )
            removed += cur.rowcount
        await self.db.commit()
        return removed

    async def delete_fact(self, user_id: str, fact_id: int) -> bool:
        cur = await self.db.execute(
            "DELETE FROM user_facts WHERE user_id=? AND id=?", (user_id, fact_id)
        )
        await self.db.commit()
        return cur.rowcount > 0

    async def clear_facts(self, user_id: str) -> None:
        await self.db.execute("DELETE FROM user_facts WHERE user_id=?", (user_id,))
        await self.db.commit()

    async def profile_text(self, user_id: str) -> str:
        facts = await self.list_facts(user_id)
        return "\n".join(f"- {f['fact']}" for f in facts)
