"""Streamlit script entry point.

Run this file with:

    uv run streamlit run src/crew_resume_agent/app.py

or simply use the project script:

    uv run crew-resume-agent
"""

from crew_resume_agent.ui import render_app

render_app()
