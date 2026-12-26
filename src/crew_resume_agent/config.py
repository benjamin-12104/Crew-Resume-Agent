"""Application configuration.

All settings that can change without touching the UI or agent logic live here.
Environment variables are loaded once, when this module is imported.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# The project root is two levels above this file:
#   src/crew_resume_agent/config.py -> src/crew_resume_agent -> src -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load .env from the project root first, then from the current working directory.
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(".env")

# --- Groq / LLM settings ---------------------------------------------------

GROQ_API_BASE_URL = "https://api.groq.com/openai/v1"

# CrewAI does not have a native Groq provider, so a "groq/..." model name
# routes through CrewAI's LiteLLM fallback. LiteLLM sends the part after
# "groq/" ("openai/gpt-oss-120b") to Groq's OpenAI-compatible endpoint.
GROQ_LLM_MODEL = "groq/openai/gpt-oss-120b"

# Enough room for a complete answer including the model's reasoning tokens.
GROQ_MAX_TOKENS = 1536

# Groq's free tier allows 10 requests/minute, 100 requests/day, and 8K
# tokens/minute. Pacing every request at 2 requests/minute keeps us comfortably
# below the per-minute limits. The daily 100-request cap is independent of RPM:
# one full workflow uses roughly 7-9 requests, so a handful of full runs can
# exhaust the daily quota. See rate_limit.py for global pacing and 429 handling.
CREW_MAX_RPM = 2

# Rate-limit recovery: retry a short per-minute 429 once after the server's
# suggested wait, but never retry daily RPD/TPD quota errors or long waits.
GROQ_RATE_LIMIT_MAX_RETRIES = 1
GROQ_MAX_RETRY_WAIT_SECONDS = 65

# Maximum number of follow-up questions the AI can ask the user.
MAX_CLARIFICATION_QUESTIONS = 3

# --- Embeddings / tools ----------------------------------------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_env(name: str) -> str:
    """Return an environment variable value ("" if it is not set)."""
    return os.getenv(name, "")


def has_serper_key() -> bool:
    """Whether the required SERPER_API_KEY is available."""
    return bool(get_env("SERPER_API_KEY"))


def default_groq_api_key() -> str:
    """Return the Groq API key from the environment, if one is configured."""
    return get_env("GROQ_API_KEY")
