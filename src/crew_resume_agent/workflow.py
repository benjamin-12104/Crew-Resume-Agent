"""Background workers that connect the UI to the CrewAI phases.

Streamlit reruns the whole script whenever the user interacts with the page.
Running the long AI calls in a background thread keeps the UI responsive, and a
queue is used to send the final result (or error) safely back to the UI.
"""

from __future__ import annotations

import os
import queue
import tempfile
from typing import Any

from .crew import run_analysis_crew, run_generation_crew
from .progress import WorkProgress, track_work_progress


def _write_temp_resume(resume_bytes: bytes) -> str:
    """Save the uploaded PDF in the current directory for CrewAI tools.

    CrewAI tools only read files inside the current working directory, so the
    uploaded bytes are written to a temporary ``.resume_*.pdf`` file.
    """
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=".pdf", dir=os.getcwd(), prefix=".resume_"
    ) as temp_file:
        temp_file.write(resume_bytes)
        return temp_file.name


def _remove_file(path: str | None) -> None:
    """Delete a temporary file if it exists."""
    if path and os.path.exists(path):
        os.remove(path)


def analyze_worker(
    run_inputs: dict[str, Any],
    result_queue: "queue.Queue",
    progress: WorkProgress | None = None,
) -> None:
    """Background target for phase 1 (analysis + follow-up questions).

    Puts ``("finished", analysis_dict)`` or ``("failed", error_message)`` on
    the queue. When ``progress`` is given, live agent/tool updates are
    published to it for the UI while the phase runs.
    """
    resume_temp_path = None
    progress = progress or WorkProgress("Analyzing job posting and profile")
    try:
        resume_temp_path = _write_temp_resume(run_inputs["resume_bytes"])
        with track_work_progress(progress):
            analysis = run_analysis_crew(
                job_posting_url=run_inputs["job_url"],
                github_url=run_inputs["github_url"],
                personal_writeup=run_inputs["personal_writeup"],
                resume_file_path=resume_temp_path,
                groq_api_key=run_inputs["groq_api_key"],
            )
        result_queue.put(("finished", analysis))
    except Exception as exc:  # noqa: BLE001 - report any failure to the UI
        progress.set_error(f"{type(exc).__name__}: {exc}")
        result_queue.put(("failed", f"{type(exc).__name__}: {exc}"))
    finally:
        _remove_file(resume_temp_path)


def generate_worker(
    run_inputs: dict[str, Any],
    analysis: dict[str, Any],
    clarifications: list[dict[str, str]],
    result_queue: "queue.Queue",
    progress: WorkProgress | None = None,
) -> None:
    """Background target for phase 2 (tailored resume + interview prep).

    Puts ``("finished", {"tailored": ..., "interview": ...})`` or
    ``("failed", error_message)`` on the queue. When ``progress`` is given,
    live agent/tool updates are published to it for the UI while the phase
    runs.
    """
    resume_temp_path = None
    progress = progress or WorkProgress(
        "Creating tailored resume and interview materials"
    )
    try:
        resume_temp_path = _write_temp_resume(run_inputs["resume_bytes"])
        with track_work_progress(progress):
            tailored_resume, interview_materials = run_generation_crew(
                research_output=analysis.get("research", ""),
                profile_output=analysis.get("profile", ""),
                clarifications=clarifications,
                resume_file_path=resume_temp_path,
                groq_api_key=run_inputs["groq_api_key"],
            )
        result_queue.put(
            (
                "finished",
                {
                    "tailored": tailored_resume,
                    "interview": interview_materials,
                },
            )
        )
    except Exception as exc:  # noqa: BLE001 - report any failure to the UI
        progress.set_error(f"{type(exc).__name__}: {exc}")
        result_queue.put(("failed", f"{type(exc).__name__}: {exc}"))
    finally:
        _remove_file(resume_temp_path)
