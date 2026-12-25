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

# CrewAI uses the first part before "/" as the provider name ("openai") and
# sends the rest ("openai/gpt-oss-120b") as the model ID that Groq expects.
GROQ_LLM_MODEL = "openai/openai/gpt-oss-120b"

# Enough room for a complete answer including the model's reasoning tokens.
GROQ_MAX_TOKENS = 1536

# Groq's free tier allows 10 requests/minute and 8K tokens/minute. Pacing each
# crew at 2 requests/minute keeps us comfortably below those limits.
CREW_MAX_RPM = 1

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
