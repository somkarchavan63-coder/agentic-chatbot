from app.config import get_settings

settings = get_settings()

print("Google key loaded:", bool(settings.google_api_key))
print("Tavily key loaded:", bool(settings.tavily_api_key))
print("GitHub token loaded:", bool(settings.github_token))