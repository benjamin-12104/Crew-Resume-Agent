"""Streamlit user interface for the Crew Resume Agent.

The page follows a small state machine stored in ``st.session_state["phase"]``:

    input -> analyzing -> questions -> generating -> completed
                      \\-> generating (when no questions are needed)
    any working phase -> error

All original inputs are locked as soon as the user clicks Generate. The only
inputs that appear later are the AI's optional follow-up questions.
"""

from __future__ import annotations

import queue
import threading
from typing import Any, Callable

import streamlit as st

from .config import default_groq_api_key, has_serper_key
from .evaluation_tab import render_evaluation_tab
from .progress import WorkProgress
from .workflow import analyze_worker, generate_worker


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

STATE_DEFAULTS: dict[str, Any] = {
    "phase": "input",  # input | analyzing | questions | generating | completed | error
    "run_inputs": None,
    "resume_name": "",
    "analysis": None,
    "clarifications": [],
    "results": None,
    "error": None,
    "just_completed": False,
    "last_progress": None,
}

# Keys removed when the user clicks "Start New".
RESET_KEYS = [
    "phase",
    "run_inputs",
    "resume_name",
    "analysis",
    "clarifications",
    "results",
    "error",
    "just_completed",
    "last_progress",
    # Widget keys
    "resume_uploader",
    "job_url",
    "github_url",
    "personal_writeup",
    "clarify_extra",
]

CSS = """
<style>
.block-container {
    max-width: 1060px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}
.hero {
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 1.1rem;
    margin-bottom: 1.5rem;
    color: #475569;
}
.hero h1 {
    margin: 0 0 0.35rem 0;
    font-size: 1.9rem;
    line-height: 1.2;
    color: #475569;
    letter-spacing: -0.02em;
}
.hero p {
    margin: 0;
    color: #475569;
    font-size: 0.98rem;
    line-height: 1.5;
}
.section-label {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #64748b;
    margin: 1.35rem 0 0.45rem 0;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem;
}
.sidebar-preview-note {
    font-size: 0.82rem;
    color: #64748b;
    margin-bottom: 0.75rem;
}
div[data-testid="stButton"] > button[kind="primary"] {
    font-weight: 600;
    border-radius: 8px;
}
@media (max-width: 760px) {
    .block-container {
        padding-top: 1.5rem;
    }
}
</style>
"""


def _init_state() -> None:
    """Create default session-state entries on first load."""
    for key, value in STATE_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "groq_api_key" not in st.session_state:
        st.session_state["groq_api_key"] = default_groq_api_key()


def _reset_app() -> None:
    """Unlock the inputs and clear everything from the previous run."""
    for key in RESET_KEYS:
        st.session_state.pop(key, None)
    for key in list(st.session_state.keys()):
        if key.startswith("answer_"):
            st.session_state.pop(key, None)
    st.rerun()


# ---------------------------------------------------------------------------
# Background worker helper
# ---------------------------------------------------------------------------

_STEP_STATUS_MARKERS = {
    "active": "In progress",
    "done": "Done",
    "error": "Failed",
}


def _progress_label(snapshot: dict[str, Any], fallback: str) -> str:
    """Short always-visible label for the collapsed status dropdown."""
    agent = snapshot.get("current_agent")
    action = snapshot.get("current_action")
    if agent:
        return f"Working: {agent} — {action or 'working'}"
    if action:
        return f"Working: {action}"
    return fallback


def _progress_details(snapshot: dict[str, Any]) -> str:
    """Markdown shown inside the expandable work-details dropdown."""
    lines = [f"**Phase:** {snapshot.get('phase_label') or 'Working'}"]
    agent = snapshot.get("current_agent")
    action = snapshot.get("current_action")
    lines.append(f"**Current agent:** {agent or 'Starting…'}")
    lines.append(f"**Doing now:** {action or 'Getting ready'}")
    steps = snapshot.get("steps") or []
    if steps:
        lines.append("")
        lines.append("**Work steps**")
        for step in steps[-15:]:
            marker = _STEP_STATUS_MARKERS.get(step.get("status", ""), "Step")
            lines.append(
                f"- **{marker}:** {step.get('agent')} — {step.get('action')}"
            )
    else:
        lines.append("")
        lines.append("_Waiting for the first agent to start…_")
    return "\n".join(lines)


def _render_saved_work_details() -> None:
    """Keep the last phase's agent work log available as a dropdown."""
    snapshot = st.session_state.get("last_progress")
    if not snapshot:
        return
    with st.expander("Show agent work details", expanded=False):
        st.markdown(_progress_details(snapshot))


def _run_worker_in_background(
    target: Callable[..., None],
    args: tuple[Any, ...],
    message: str,
    progress: WorkProgress | None = None,
) -> tuple[str, Any]:
    """Run a worker in a thread and wait for its result while showing progress.

    A collapsed ``st.status`` dropdown shows which agent is currently working
    and updates its contents with the work log as CrewAI events arrive.

    Returns:
        The ``(kind, payload)`` tuple put on the queue by the worker.
    """
    progress = progress or WorkProgress(message)
    worker_status = st.status(message, expanded=False, state="running")
    progress_details = worker_status.empty()
    progress_details.markdown(_progress_details(progress.snapshot()))

    result_queue: "queue.Queue" = queue.Queue()
    worker = threading.Thread(
        target=target,
        args=(*args, result_queue, progress),
        daemon=True,
    )
    worker.start()

    kind, payload = "failed", "The process stopped unexpectedly."
    last_version = -1
    while True:
        snapshot = progress.snapshot()
        if snapshot["version"] != last_version:
            worker_status.update(
                label=_progress_label(snapshot, message),
                state="running",
            )
            progress_details.markdown(_progress_details(snapshot))
            last_version = snapshot["version"]
        try:
            kind, payload = result_queue.get(timeout=0.2)
            break
        except queue.Empty:
            if not worker.is_alive():
                try:
                    kind, payload = result_queue.get_nowait()
                except queue.Empty:
                    pass
                break

    worker.join(timeout=1)
    snapshot = progress.snapshot()
    if kind == "finished":
        worker_status.update(
            label="Agents finished their work",
            state="complete",
        )
    else:
        worker_status.update(
            label="Work stopped with an error",
            state="error",
        )
    progress_details.markdown(_progress_details(snapshot))
    return kind, payload


# ---------------------------------------------------------------------------
# UI sections
# ---------------------------------------------------------------------------

def _render_inputs(locked: bool) -> tuple[Any, str, str, str, str]:
    """Render the two input tabs and return their current values."""
    details_tab, api_tab = st.tabs(["Resume & Job Details", "Groq API Key"])

    with details_tab:
        st.markdown('<div class="section-label">1. Resume</div>', unsafe_allow_html=True)
        if locked:
            uploaded_file = None
            st.text_input(
                "Resume file (PDF)",
                value=st.session_state.get("resume_name", "resume.pdf"),
                disabled=True,
                key="locked_resume_display",
            )
        else:
            uploaded_file = st.file_uploader(
                "Upload your resume (PDF)",
                type="pdf",
                help="Upload a PDF resume with selectable text (not a scanned image).",
                key="resume_uploader",
            )

        st.markdown(
            '<div class="section-label">2. Job &amp; Personal Details</div>',
            unsafe_allow_html=True,
        )
        col1, col2 = st.columns(2)
        with col1:
            job_url = st.text_input(
                "Job Posting URL",
                key="job_url",
                placeholder="https://company.com/careers/job-posting",
                help="Paste the full link to the job posting you want to apply for.",
                disabled=locked,
            )
        with col2:
            github_url = st.text_input(
                "GitHub Profile URL",
                key="github_url",
                placeholder="https://github.com/your-username",
                help="Paste the link to your GitHub profile, e.g. https://github.com/username.",
                disabled=locked,
            )

        personal_writeup = st.text_area(
            "Personal Summary / Write-up",
            key="personal_writeup",
            height=150,
            placeholder=(
                "Write a short description about yourself, for example: "
                "\"I am a Python developer with 2 years of experience building web apps "
                "with Flask/FastAPI. I have worked on REST APIs, SQL databases, and "
                "automation scripts. I am looking for a backend developer role.\""
            ),
            help=(
                "Describe your key skills, work experience, projects, strengths, and the role "
                "you are targeting. The AI uses this to personalize your resume and interview "
                "preparation."
            ),
            disabled=locked,
        )

    with api_tab:
        st.markdown(
            '<div class="section-label">Groq API Key</div>', unsafe_allow_html=True
        )
        groq_api_key = st.text_input(
            "Groq API Key",
            key="groq_api_key",
            type="password",
            placeholder="gsk_...",
            help=(
                "Your Groq API key is used for the openai/gpt-oss-120b model. "
                "Get a key at console.groq.com/keys."
            ),
            disabled=locked,
        )
        st.caption(
            "Model: openai/gpt-oss-120b via Groq. Processing is paced for Groq's "
            "free-tier limits (10 requests/min, 100 requests/day, 8K tokens/min, "
            "200K tokens/day)."
        )
        st.info(
            "Your key is kept only in this browser session and is not displayed or "
            "written to disk. If you set GROQ_API_KEY in .env, it is loaded here "
            "automatically."
        )

    return uploaded_file, job_url, github_url, personal_writeup, groq_api_key


def _render_questions(top_notice: Any) -> None:
    """Show the AI's follow-up questions and collect optional answers."""
    analysis = st.session_state.get("analysis") or {}
    questions = analysis.get("questions") or []

    top_notice.info(
        "The AI analyzed your resume, GitHub profile, and the job posting. "
        "A few extra details below can make your resume stronger — answer what "
        "you can, or skip to generate with your existing information."
    )

    st.markdown(
        '<div class="section-label">Additional Information (Optional)</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Your original inputs stay locked. Only answer what applies to you; "
        "leave the rest blank."
    )
    _render_saved_work_details()

    for index, question in enumerate(questions):
        st.text_area(
            question,
            key=f"answer_{index}",
            height=80,
            placeholder="Your answer (optional)",
        )

    st.text_area(
        "Anything else you would like the AI to know?",
        key="clarify_extra",
        height=80,
        placeholder="Any other relevant experience, skills, or achievements (optional)",
    )

    col1, col2 = st.columns(2)
    with col1:
        continue_clicked = st.button(
            "Continue & Generate",
            type="primary",
            use_container_width=True,
            key="continue_generate",
        )
    with col2:
        skip_clicked = st.button(
            "Skip & Generate",
            use_container_width=True,
            key="skip_generate",
        )

    if continue_clicked:
        clarifications = []
        for index, question in enumerate(questions):
            answer = str(st.session_state.get(f"answer_{index}", "")).strip()
            if answer:
                clarifications.append({"question": question, "answer": answer})
        extra = str(st.session_state.get("clarify_extra", "")).strip()
        if extra:
            clarifications.append(
                {
                    "question": "Additional information from the candidate",
                    "answer": extra,
                }
            )
        st.session_state.clarifications = clarifications
        st.session_state.phase = "generating"
        st.rerun()

    if skip_clicked:
        st.session_state.clarifications = []
        st.session_state.phase = "generating"
        st.rerun()


def _render_results(top_notice: Any) -> None:
    """Show the completion notification, sidebar preview, and result tabs."""
    results = st.session_state.results
    tailored_resume = results["tailored"]
    interview_materials = results["interview"]

    # This placeholder was created at the top of the page, so the banner appears
    # above the form even though it is filled in here.
    top_notice.success(
        "Process completed! Your tailored resume and interview preparation "
        "materials are ready."
    )
    if st.session_state.get("just_completed"):
        st.session_state.just_completed = False
        st.toast("Process completed!", icon="✅")

    _render_saved_work_details()

    with st.sidebar:
        st.markdown("## Resume Preview")
        st.markdown(
            '<div class="sidebar-preview-note">Preview of your tailored resume.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(tailored_resume)

    resume_tab, interview_tab = st.tabs(
        ["Tailored Resume", "Interview Questions & Talking Points"]
    )
    with resume_tab:
        st.download_button(
            "Download Tailored Resume",
            data=tailored_resume,
            file_name="tailored_resume.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.markdown(tailored_resume)
    with interview_tab:
        st.download_button(
            "Download Interview Materials",
            data=interview_materials,
            file_name="interview_materials.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.markdown(interview_materials)


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

def _render_tailor_tab() -> None:
    """Render the original resume-tailoring workflow page."""
    # Completion / error notifications render here at the top of the page.
    top_notice = st.empty()

    if not has_serper_key():
        st.error(
            "SERPER_API_KEY is missing. Add it to your .env file and restart the app."
        )
        return

    phase = st.session_state.phase
    locked = phase != "input"

    uploaded_file, job_url, github_url, personal_writeup, groq_api_key = (
        _render_inputs(locked)
    )

    st.markdown("---")

    # ------------------------------------------------------------------
    # State: waiting for the user to submit the initial form
    # ------------------------------------------------------------------
    if phase == "input":
        if st.button(
            "Generate Tailored Resume & Interview Prep",
            type="primary",
            use_container_width=True,
            key="generate",
        ):
            missing = []
            if uploaded_file is None:
                missing.append("PDF resume")
            if not job_url.strip():
                missing.append("Job Posting URL")
            if not github_url.strip():
                missing.append("GitHub Profile URL")
            if not personal_writeup.strip():
                missing.append("Personal Summary / Write-up")
            if not groq_api_key.strip():
                missing.append("Groq API Key")

            if missing:
                st.error("Please provide: " + ", ".join(missing))
            else:
                st.session_state.run_inputs = {
                    "resume_bytes": uploaded_file.getvalue(),
                    "resume_name": uploaded_file.name,
                    "job_url": job_url.strip(),
                    "github_url": github_url.strip(),
                    "personal_writeup": personal_writeup.strip(),
                    "groq_api_key": groq_api_key.strip(),
                }
                st.session_state.resume_name = uploaded_file.name
                st.session_state.phase = "analyzing"
                st.session_state.analysis = None
                st.session_state.clarifications = []
                st.session_state.results = None
                st.session_state.error = None
                st.session_state.just_completed = False
                st.rerun()

    # ------------------------------------------------------------------
    # State: phase 1 — research + profile + follow-up questions
    # ------------------------------------------------------------------
    elif phase == "analyzing":
        progress = WorkProgress("Analyzing job posting and candidate profile")
        kind, payload = _run_worker_in_background(
            analyze_worker,
            (st.session_state.run_inputs,),
            "Analyzing the job posting, your resume, and your GitHub profile. "
            "This can take a minute — please wait.",
            progress,
        )
        st.session_state.last_progress = progress.snapshot()
        if kind == "finished":
            st.session_state.analysis = payload
            if payload.get("questions"):
                st.session_state.phase = "questions"
            else:
                # Nothing important is missing; go straight to generation.
                st.session_state.clarifications = []
                st.session_state.phase = "generating"
        else:
            st.session_state.error = payload
            st.session_state.phase = "error"
        st.rerun()

    # ------------------------------------------------------------------
    # State: ask the user for any missing information
    # ------------------------------------------------------------------
    elif phase == "questions":
        _render_questions(top_notice)

    # ------------------------------------------------------------------
    # State: phase 2 — tailored resume + interview preparation
    # ------------------------------------------------------------------
    elif phase == "generating":
        progress = WorkProgress(
            "Creating tailored resume and interview preparation materials"
        )
        kind, payload = _run_worker_in_background(
            generate_worker,
            (
                st.session_state.run_inputs,
                st.session_state.analysis,
                st.session_state.get("clarifications", []),
            ),
            "Creating your tailored resume and interview preparation materials. "
            "This can take a couple of minutes — please wait.",
            progress,
        )
        st.session_state.last_progress = progress.snapshot()
        if kind == "finished":
            st.session_state.results = payload
            st.session_state.phase = "completed"
            st.session_state.just_completed = True
        else:
            st.session_state.error = payload
            st.session_state.phase = "error"
        st.rerun()

    # ------------------------------------------------------------------
    # State: finished — notification on top, preview on the side
    # ------------------------------------------------------------------
    elif phase == "completed":
        _render_results(top_notice)

    # ------------------------------------------------------------------
    # State: something went wrong
    # ------------------------------------------------------------------
    elif phase == "error":
        top_notice.error(
            f"Generation failed: {st.session_state.error or 'Unknown error'}"
        )
        _render_saved_work_details()

    # Allow starting over from any idle screen after the initial submit.
    if phase in ("questions", "completed", "error"):
        if st.button("Start New", use_container_width=True, key="start_new"):
            _reset_app()


def render_app() -> None:
    """Render the complete Streamlit application."""
    st.set_page_config(
        page_title="AI Resume Tailor & Interview Prep",
        page_icon="📄",
        layout="centered",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    _init_state()

    st.markdown(
        """
        <div class="hero">
            <h1>AI Resume Tailor &amp; Interview Prep</h1>
            <p>Upload your resume, paste the job details, and let AI create a tailored
            resume plus interview questions matched to the job description.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tailor_tab, evaluation_tab = st.tabs(["Resume Tailor", "Evaluation"])
    with tailor_tab:
        _render_tailor_tab()
    with evaluation_tab:
        render_evaluation_tab()
