
from functools import lru_cache

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load environment variables
load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )

    # Model
    google_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"

    # Tools
    tavily_api_key: str = ""
    enable_github_mcp: bool = True
    github_token: str = ""
    github_mcp_url: str = "https://api.githubcopilot.com/mcp/"
    github_tool_allowlist: str = ""
    enable_filesystem_mcp: bool = True
    filesystem_roots: str = "./workspace"

    # Storage
    app_db_path: str = "data/app.db"
    checkpoint_db_path: str = "data/checkpoints.db"

    # Behaviour
    max_context_tokens: int = 6000
    max_profile_facts: int = 40
    auto_memory: bool = True
    require_approval: bool = True
    recursion_limit: int = 25

    # API protection
    api_key: str = ""

    @property
    def fs_roots(self) -> list[str]:
        return [
            r.strip()
            for r in self.filesystem_roots.split(",")
            if r.strip()
        ]

    @property
    def github_allowlist(self) -> set[str]:
        return {
            t.strip()
            for t in self.github_tool_allowlist.split(",")
            if t.strip()
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
