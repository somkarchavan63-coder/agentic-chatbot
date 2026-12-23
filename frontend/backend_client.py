"""Thin HTTP client for the chatbot backend (including the SSE stream)."""
import json
from collections.abc import Iterable, Iterator

import httpx


class BackendError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def parse_sse(lines: Iterable[str]) -> Iterator[tuple[str, dict]]:
    """Turn Server-Sent-Event lines into (event, data) tuples."""
    event, data = "message", []
    for line in lines:
        if line == "":
            if data:
                yield event, json.loads("\n".join(data))
            event, data = "message", []
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    if data:  # stream ended without a trailing blank line
        yield event, json.loads("\n".join(data))


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
        if isinstance(detail, str):
            return detail
    except Exception:
        pass
    return f"HTTP {response.status_code}"


class BackendClient:
    def __init__(self, base_url: str, user_id: str, api_key: str = ""):
        self.base = base_url.rstrip("/")
        self.headers = {"X-User-Id": user_id}
        if api_key:
            self.headers["X-API-Key"] = api_key

    # ---------- plain JSON calls ----------
    def _request(self, method: str, path: str, **kwargs):
        try:
            with httpx.Client(timeout=30) as client:
                response = client.request(method, f"{self.base}{path}", headers=self.headers, **kwargs)
        except httpx.HTTPError as exc:
            raise BackendError(0, f"Cannot reach backend: {exc}") from exc
        if response.status_code >= 400:
            raise BackendError(response.status_code, _detail(response))
        return response.json()

    def health(self) -> dict:
        return self._request("GET", "/health")

    def list_threads(self) -> list[dict]:
        return self._request("GET", "/threads")

    def create_thread(self, title: str | None = None) -> dict:
        return self._request("POST", "/threads", json={"title": title})

    def delete_thread(self, thread_id: str) -> None:
        self._request("DELETE", f"/threads/{thread_id}")

    def get_messages(self, thread_id: str) -> dict:
        return self._request("GET", f"/threads/{thread_id}/messages")

    def list_facts(self) -> list[dict]:
        return self._request("GET", "/profile")["facts"]

    def delete_fact(self, fact_id: int) -> None:
        self._request("DELETE", f"/profile/{fact_id}")

    def clear_facts(self) -> None:
        self._request("DELETE", "/profile")

    # ---------- streaming calls ----------
    def _stream(self, path: str, payload: dict) -> Iterator[tuple[str, dict]]:
        timeout = httpx.Timeout(300, connect=10)
        try:
            with httpx.Client(timeout=timeout) as client:
                with client.stream(
                    "POST", f"{self.base}{path}", json=payload, headers=self.headers
                ) as response:
                    if response.status_code >= 400:
                        response.read()
                        raise BackendError(response.status_code, _detail(response))
                    yield from parse_sse(response.iter_lines())
        except httpx.HTTPError as exc:
            raise BackendError(0, f"Connection lost: {exc}") from exc

    def chat(self, thread_id: str, message: str) -> Iterator[tuple[str, dict]]:
        return self._stream(f"/threads/{thread_id}/chat", {"message": message})

    def approve(self, thread_id: str, approved: bool) -> Iterator[tuple[str, dict]]:
        return self._stream(f"/threads/{thread_id}/approve", {"approved": approved})
