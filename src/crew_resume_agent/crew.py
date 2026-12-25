"""CrewAI agents, tasks and crew runs.

The workflow has two phases:

1. ``run_analysis_crew``
   - Agent 1 (Tech Job Researcher) extracts the job requirements.
   - Agent 2 (Personal Profiler) builds a profile from the PDF resume, GitHub
     profile, and personal write-up.
   - A short LLM call then compares the two and returns follow-up questions
     for information that is missing or unclear.

2. ``run_generation_crew``
   - Agent 3 (Resume Strategist) writes the tailored resume.
   - Agent 4 (Interview Preparer) writes interview questions and talking points.
   - Both use verified information plus any answers the user gave.
"""

from __future__ import annotations

import json
from typing import Any

from crewai import Agent, Crew, LLM, Task

from .config import (
    CREW_MAX_RPM,
    GROQ_API_BASE_URL,
    GROQ_LLM_MODEL,
    GROQ_MAX_TOKENS,
    MAX_CLARIFICATION_QUESTIONS,
)
from .tools import create_tools


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def create_llm(groq_api_key: str) -> LLM:
    """Create the Groq-backed LLM used by every agent."""
    return LLM(
        model=GROQ_LLM_MODEL,
        base_url=GROQ_API_BASE_URL,
        api_key=groq_api_key,
        max_tokens=GROQ_MAX_TOKENS,
        reasoning_effort="low",
        temperature=0.2,
    )


def _make_agent(
    llm: LLM,
    role: str,
    goal: str,
    backstory: str,
    tools: list[Any] | None = None,
) -> Agent:
    """Build an agent with settings shared by all agents in the crew."""
    return Agent(
        role=role,
        goal=goal,
        backstory=backstory,
        tools=tools or [],
        llm=llm,
        verbose=False,
        max_iter=3,
    )


def format_clarifications(clarifications: list[dict[str, str]]) -> str:
    """Turn question/answer pairs into readable text for the AI prompts."""
    lines = []
    for item in clarifications:
        answer = str(item.get("answer", "")).strip()
        if not answer:
            continue
        question = str(item.get("question", "")).strip()
        lines.append(f"- Q: {question}\n  A: {answer}")
    if not lines:
        return "No additional information was provided."
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Follow-up question generation
# ---------------------------------------------------------------------------

CLARIFICATION_PROMPT = """You are helping tailor a candidate's resume to a specific job.

Read the JOB REQUIREMENTS and CANDIDATE PROFILE below. Identify only the
important information that is MISSING or UNCLEAR and that you need from the
candidate to write a stronger, truthful resume.

Rules:
- Ask at most {max_questions} questions.
- Only ask for facts that are not already present in the profile or resume.
- Focus on missing measurable results, job-required skills that are not
  evidenced, project scope, responsibilities, or dates.
- Each question must be short, specific, and answerable in 1-2 sentences.
- Never ask for sensitive identifiers (SSN, passport, bank details, passwords).
- If nothing important is missing, return an empty list.

Return ONLY valid JSON in exactly this shape:
{{"questions": ["question 1", "question 2"]}}

JOB REQUIREMENTS:
{research_output}

CANDIDATE PROFILE:
{profile_output}
"""


def _extract_questions_from_json(raw: str) -> list[str] | None:
    """Try to parse a JSON object/list from the LLM response."""
    text = raw.strip()
    if text.startswith("```"):
        text = "\n".join(
            line for line in text.splitlines() if not line.strip().startswith("```")
        ).strip()

    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict):
            return data.get("questions", [])
        if isinstance(data, list):
            return data
    return None


def parse_questions(raw: str) -> list[str]:
    """Convert the clarifier LLM output into a clean list of questions.

    Falls back to line-by-line question extraction if the model did not
    return valid JSON. Always returns at most MAX_CLARIFICATION_QUESTIONS.
    """
    raw = str(raw or "")
    items = _extract_questions_from_json(raw)
    if items is None:
        # Fallback: keep lines that look like questions.
        items = []
        for line in raw.splitlines():
            line = line.strip().lstrip("-*•0123456789. ").strip()
            if line.endswith("?") and len(line) > 8:
                items.append(line)
    if not isinstance(items, list):
        return []

    questions: list[str] = []
    seen: set[str] = set()
    for item in items:
        question = str(item).strip().lstrip("-*•0123456789. ").strip()
        if not question or question.lower() in seen:
            continue
        seen.add(question.lower())
        questions.append(question)
        if len(questions) >= MAX_CLARIFICATION_QUESTIONS:
            break
    return questions


def generate_clarifying_questions(
    llm: LLM,
    research_output: str,
    profile_output: str,
) -> list[str]:
    """Ask the AI which extra details it needs from the user."""
    prompt = CLARIFICATION_PROMPT.format(
        max_questions=MAX_CLARIFICATION_QUESTIONS,
        research_output=research_output or "(not available)",
        profile_output=profile_output or "(not available)",
    )
    raw = llm.call(prompt)
    return parse_questions(str(raw))


# ---------------------------------------------------------------------------
# Phase 1: research the job, profile the candidate, ask for missing info
# ---------------------------------------------------------------------------

def run_analysis_crew(
    job_posting_url: str,
    github_url: str,
    personal_writeup: str,
    resume_file_path: str,
    groq_api_key: str,
) -> dict[str, Any]:
    """Run the analysis phase.

    Returns:
        ``{"research": str, "profile": str, "questions": list[str]}``
    """
    llm = create_llm(groq_api_key)
    tools = create_tools(resume_file_path)

    researcher = _make_agent(
        llm,
        role="Tech Job Researcher",
        goal=(
            "Analyze job postings thoroughly to help job applicants understand "
            "what employers need."
        ),
        backstory=(
            "As a Job Researcher, your prowess in navigating and extracting critical "
            "information from job postings is unmatched. Your skills help pinpoint the "
            "necessary qualifications and skills sought by employers, forming the "
            "foundation for effective application tailoring."
        ),
        tools=[tools["scrape"], tools["search"]],
    )

    profiler = _make_agent(
        llm,
        role="Personal Profiler for Engineers",
        goal="Research job applicants to help them stand out in the job market.",
        backstory=(
            "Equipped with analytical prowess, you dissect and synthesize information "
            "from diverse sources to craft comprehensive personal and professional "
            "profiles, laying the groundwork for personalized resume enhancements."
        ),
        tools=[
            tools["scrape"],
            tools["search"],
            tools["read_resume"],
            tools["semantic_search"],
        ],
    )

    research_task = Task(
        description=(
            "Analyze the job posting at {job_posting_url} to extract the key skills, "
            "experience, qualifications, and responsibilities required for the role. "
            "Use the available tools to gather content and categorize the requirements."
        ),
        expected_output=(
            "A concise, structured list of job requirements, including necessary "
            "skills, qualifications, experience, and responsibilities."
        ),
        agent=researcher,
    )

    profile_task = Task(
        description=(
            "Compile a concise personal and professional profile using the uploaded PDF "
            "resume, the GitHub profile at {github_url}, and the personal write-up: "
            "{personal_writeup}. Use the tools to read the resume and gather "
            "information from these sources, then synthesize the candidate's skills, "
            "projects, experience, education, and strengths."
        ),
        expected_output=(
            "A concise profile document covering the candidate's skills, projects, "
            "experience, education, achievements, and strengths."
        ),
        agent=profiler,
    )

    crew = Crew(
        agents=[researcher, profiler],
        tasks=[research_task, profile_task],
        verbose=False,
        max_rpm=CREW_MAX_RPM,
    )
    result = crew.kickoff(
        inputs={
            "job_posting_url": job_posting_url,
            "github_url": github_url,
            "personal_writeup": personal_writeup,
        }
    )

    tasks_output = result.tasks_output
    research_output = tasks_output[0].raw if len(tasks_output) > 0 else ""
    profile_output = tasks_output[1].raw if len(tasks_output) > 1 else ""

    questions = generate_clarifying_questions(llm, research_output, profile_output)
    return {
        "research": research_output,
        "profile": profile_output,
        "questions": questions,
    }


# ---------------------------------------------------------------------------
# Phase 2: tailored resume and interview preparation
# ---------------------------------------------------------------------------

RESUME_STRATEGY_DESCRIPTION = """Create a tailored resume in clean Markdown for the candidate, based ONLY on the verified information below. Do not invent any experience, skills, dates, metrics, or education.

JOB REQUIREMENTS:
{research_output}

CANDIDATE PROFILE:
{profile_output}

ADDITIONAL INFORMATION FROM THE CANDIDATE:
{clarification_answers}

Instructions:
- Highlight the skills, projects, and work experience that best match the job requirements.
- Use the additional information where relevant; treat it as verified candidate facts.
- Rewrite the summary, skills, work experience, projects, and education sections as needed.
- Keep the resume truthful, professional, concise, and ATS-friendly.
- Return the complete resume in clean Markdown format only.
"""

INTERVIEW_DESCRIPTION = """Create concise interview preparation materials for the candidate based on the job requirements, candidate profile, additional information, and the tailored resume from the previous task.

JOB REQUIREMENTS:
{research_output}

CANDIDATE PROFILE:
{profile_output}

ADDITIONAL INFORMATION FROM THE CANDIDATE:
{clarification_answers}

Instructions:
- List likely technical and behavioral interview questions for this role.
- For each question, give suggested talking points tied to the candidate's real experience.
- Explain how the candidate's background matches the key job requirements.
- Do not invent experience; if the candidate lacks a requirement, suggest an honest way to address it.
- Use clean Markdown format only.
"""


def run_generation_crew(
    research_output: str,
    profile_output: str,
    clarifications: list[dict[str, str]],
    resume_file_path: str,
    groq_api_key: str,
) -> tuple[str, str]:
    """Run the generation phase.

    Returns:
        ``(tailored_resume_markdown, interview_materials_markdown)``
    """
    llm = create_llm(groq_api_key)
    tools = create_tools(resume_file_path)
    clarification_answers = format_clarifications(clarifications)

    resume_strategist = _make_agent(
        llm,
        role="Resume Strategist for Engineers",
        goal=(
            "Find the best ways to make a resume stand out for a specific job "
            "description."
        ),
        backstory=(
            "With a strategic mind and an eye for detail, you excel at refining resumes "
            "to highlight the most relevant skills and experiences, ensuring they "
            "resonate perfectly with the job's requirements."
        ),
        tools=[
            tools["scrape"],
            tools["search"],
            tools["read_resume"],
            tools["semantic_search"],
        ],
    )

    interview_preparer = _make_agent(
        llm,
        role="Engineering Interview Preparer",
        goal=(
            "Create interview questions and talking points from the resume and job "
            "description."
        ),
        backstory=(
            "Your role is crucial in anticipating the dynamics of interviews. With your "
            "ability to formulate key questions and talking points, you prepare "
            "candidates for success, ensuring they can confidently address all aspects "
            "of the job they are applying for."
        ),
        tools=[
            tools["scrape"],
            tools["search"],
            tools["read_resume"],
            tools["semantic_search"],
        ],
    )

    resume_strategy_task = Task(
        description=RESUME_STRATEGY_DESCRIPTION,
        expected_output=(
            "A complete tailored resume in Markdown that highlights the candidate's "
            "qualifications and experience relevant to the job description."
        ),
        agent=resume_strategist,
    )

    interview_preparation_task = Task(
        description=INTERVIEW_DESCRIPTION,
        expected_output=(
            "A Markdown document with interview questions, suggested talking points, "
            "and how the candidate's experience matches the job description."
        ),
        context=[resume_strategy_task],
        agent=interview_preparer,
    )

    crew = Crew(
        agents=[resume_strategist, interview_preparer],
        tasks=[resume_strategy_task, interview_preparation_task],
        verbose=False,
        max_rpm=CREW_MAX_RPM,
    )
    result = crew.kickoff(
        inputs={
            "research_output": research_output or "(not available)",
            "profile_output": profile_output or "(not available)",
            "clarification_answers": clarification_answers,
        }
    )

    tasks_output = result.tasks_output
    tailored_resume = tasks_output[0].raw if len(tasks_output) > 0 else ""
    interview_materials = tasks_output[1].raw if len(tasks_output) > 1 else ""

    if not tailored_resume.strip() or not interview_materials.strip():
        raise RuntimeError("The AI did not return the resume or interview materials.")

    return tailored_resume, interview_materials
