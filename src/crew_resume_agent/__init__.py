"""Crew Resume Agent — an AI-powered resume tailor and interview prep app.

Package layout:
    app.py       Streamlit script entry point (runs ui.render_app)
    ui.py        Streamlit page, state machine, and user interaction
    workflow.py  Background worker threads for the two AI phases
    crew.py      CrewAI agents, tasks, and crew runs
    tools.py     Resume PDF / web scraping / search tools
    config.py    Model, rate-limit, and environment configuration
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

APP_PATH = Path(__file__).with_name("app.py")


def main() -> None:
    """Launch the Streamlit app (console script: ``crew-resume-agent``)."""
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(APP_PATH), *sys.argv[1:]]
    )
