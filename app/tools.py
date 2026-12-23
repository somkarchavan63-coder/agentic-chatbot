"""Tool loading: Tavily search + MCP servers (GitHub, file system)."""
import logging
import os
from pathlib import Path

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from app.config import Settings

logger = logging.getLogger("chatbot.tools")

# Fail-closed approval rule: a tool is treated as read-only ONLY if its name clearly says so.
# Everything else (including tools added in future MCP server versions) needs approval.
READ_ONLY_PREFIXES = ("get_", "list_", "search_", "read_")
READ_ONLY_SUFFIXES = ("_read", "_get")
READ_ONLY_NAMES = {
    "directory_tree", "tavily_search", "tavily_extract", "tavily_crawl", "tavily_map",
    "run_secret_scanning",
}


def is_sensitive(tool_name: str) -> bool:
    read_only = (
        tool_name in READ_ONLY_NAMES
        or tool_name.startswith(READ_ONLY_PREFIXES)
        or tool_name.endswith(READ_ONLY_SUFFIXES)
    )
    return not read_only


def _mcp_servers(settings: Settings) -> dict[str, dict]:
    servers: dict[str, dict] = {}

    if settings.enable_filesystem_mcp:
        roots = []
        for root in settings.fs_roots:
            path = Path(root).resolve()
            path.mkdir(parents=True, exist_ok=True)
            roots.append(str(path))
        servers["filesystem"] = {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem", *roots],
        }

    if settings.enable_github_mcp and settings.github_token:
        servers["github"] = {
            "transport": "streamable_http",
            "url": settings.github_mcp_url,
            "headers": {"Authorization": f"Bearer {settings.github_token}"},
        }
    elif settings.enable_github_mcp:
        logger.warning("GITHUB_TOKEN not set: GitHub MCP disabled")

    return servers


async def load_tools(settings: Settings) -> list[BaseTool]:
    tools: list[BaseTool] = []

    # --- Tavily web search ---
    if settings.tavily_api_key:
        try:
            from langchain_tavily import TavilySearch

            # The Tavily client reads the key from the process environment, so set it
            # from our settings explicitly (they can differ, e.g. a stale system variable).
            os.environ["TAVILY_API_KEY"] = settings.tavily_api_key
            tools.append(TavilySearch(max_results=5))
        except Exception:  # web search is optional: never block startup
            logger.exception("Could not initialise Tavily: web search disabled")
    else:
        logger.warning("TAVILY_API_KEY not set: web search disabled")

    # --- MCP servers (loaded one by one so a failure doesn't take down the rest) ---
    servers = _mcp_servers(settings)
    if servers:
        client = MultiServerMCPClient(servers)
        for name in servers:
            try:
                server_tools = await client.get_tools(server_name=name)
            except Exception:
                logger.exception("Could not load MCP server '%s'", name)
                continue
            if name == "github" and settings.github_allowlist:
                server_tools = [t for t in server_tools if t.name in settings.github_allowlist]
            logger.info("MCP '%s' tools: %s", name, [t.name for t in server_tools])
            tools.extend(server_tools)

    # De-duplicate names (a clash would confuse the model)
    seen: set[str] = set()
    unique: list[BaseTool] = []
    for tool in tools:
        if tool.name in seen:
            logger.warning("Skipping duplicate tool name: %s", tool.name)
            continue
        seen.add(tool.name)
        unique.append(tool)

    logger.info("Loaded %d tools", len(unique))
    return unique
