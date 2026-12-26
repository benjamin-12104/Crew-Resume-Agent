# Crew Resume Agent — Complete Project Guide

This guide explains **every part of the project** in simple language: what the
app does, how the files work together, what happens step by step, and how to
change things safely.

If you only want setup and run instructions, read `README.md`. Read this file
to understand the code.

---

## 1. What the app does in one minute

The app is a **Resume Tailor & Interview Prep** assistant.

You give it:

1. Your current resume as a **PDF**
2. The **URL of a job posting**
3. Your **GitHub profile URL**
4. A short **personal summary**
5. Your **Groq API key** (pre-filled from `.env` if present)

The app then:

1. Reads the job posting and your background.
2. **Asks you for any missing information** it needs to write a stronger resume.
3. Uses your answers (if any) to create a **tailored resume** and **interview
   questions with talking points**.
4. Shows a **"Process completed!"** notification at the top, a **resume preview
   in the sidebar**, and the full results in two tabs with download buttons.

All original inputs lock as soon as you click **Generate**. They stay locked
until you click **Start New**.

---

## 2. Visual overview of the process

```
                    +-------------------------------+
                    |  User fills the form          |
                    |  Resume PDF + Job URL +       |
                    |  GitHub URL + Summary + Key   |
                    +---------------+---------------+
                                    |
                         clicks "Generate"
                                    |
                                    v
      +-------------------------------------------------------+
      |  PHASE 1 — ANALYSIS  (workflow.analyze_worker)        |
      |                                                       |
      |  Agent 1: Tech Job Researcher                         |
      |    tools: scrape website, web search                  |
      |    output: job requirements                           |
      |                                                       |
      |  Agent 2: Personal Profiler for Engineers             |
      |    tools: scrape, search, read PDF, semantic PDF      |
      |    output: candidate profile                          |
      |                                                       |
      |  Clarifier (one LLM call)                             |
      |    compares the two outputs and asks:                 |
      |    "What important information is missing?"           |
      +---------------------------+---------------------------+
                                  |
                   +--------------+--------------+
                   |                             |
              questions found                no questions
                   |                             |
                   v                             |
      +-------------------------------+          |
      |  UI: Optional questions       |          |
      |  User answers what they can   |          |
      |  or clicks "Skip & Generate"  |          |
      +---------------+---------------+          |
                      |                          |
                      +------------+-------------+
                                   |
                                   v
      +-------------------------------------------------------+
      |  PHASE 2 — GENERATION  (workflow.generate_worker)     |
      |                                                       |
      |  Agent 3: Resume Strategist for Engineers             |
      |    output: tailored resume (Markdown)                 |
      |                                                       |
      |  Agent 4: Engineering Interview Preparer              |
      |    output: interview questions + talking points       |
      +---------------------------+---------------------------+
                                  |
                                  v
      +-------------------------------------------------------+
      |  UI: Results                                          |
      |  - "Process completed!" banner at the top             |
      |  - Resume preview in the sidebar                      |
      |  - Tabs with full content and download buttons        |
      |  - "Start New" button unlocks the inputs              |
      +-------------------------------------------------------+
```

---

## 3. Folder map

```
crew-resume-agent/
├── .env                      # Your real API keys (not committed to git)
├── .env.example              # Template showing which keys are needed
├── .gitignore                # Keeps .env and temporary files out of git
├── .python-version           # Python version for uv (3.12)
├── pyproject.toml            # Dependencies, CPU PyTorch index, entry point
├── uv.lock                   # Exact locked dependency versions
├── README.md                 # Quick start, setup, and troubleshooting
├── PROJECT_GUIDE.md          # This detailed explanation
├── EVALUATION_GUIDE.md       # Evaluation system guide, metrics, and report example
├── evaluation/               # Separate evaluation runner, dataset, fixtures, scoring, reports
├── tests/                    # Pytest suite for evaluation scoring and tools (no API calls)
└── src/
    └── crew_resume_agent/
        ├── __init__.py       # Package entry point: launches Streamlit
        ├── app.py            # Streamlit script that starts the UI
        ├── ui.py             # Resume Tailor tab: Streamlit UI and state machine
        ├── evaluation_tab.py # Evaluation tab: read-only dashboard of saved reports
        ├── progress.py       # Thread-safe live agent/work progress for the UI
        ├── config.py         # Settings, environment loading, constants
        ├── rate_limit.py     # Global request pacer + Groq 429 handling
        ├── crew.py           # Agents, tasks, prompts, crew runs
        ├── tools.py          # PDF reader, PDF search, scraper, web search
        └── workflow.py       # Background workers + temporary PDF handling
```

The evaluation system is documented separately in **`EVALUATION_GUIDE.md`**. Its
runner is intentionally independent of the Streamlit workflow: it reuses
`crew.py`/`tools.py` without modifying them, runs the same two-phase workflow
for selected dataset cases, and produces deterministic JSON/CSV/Markdown
reports. It is dry-run by default and only calls real APIs when `--live` is
passed. The app adds a read-only **Evaluation** tab that displays the metrics
from saved reports without running the workflow or making API calls.

The code is split **by responsibility**:

| Layer | File | Responsibility |
|---|---|---|
| Entry | `__init__.py`, `app.py` | Start the web app |
| Presentation | `ui.py`, `evaluation_tab.py` | Draw the page and evaluation dashboard, handle clicks, show results and live progress |
| Orchestration | `workflow.py`, `progress.py` | Run AI work in background threads, collect live agent/tool progress, manage temp files |
| AI logic | `crew.py`, `rate_limit.py` | Define agents, tasks, prompts, run crews, pace requests and handle Groq 429s |
| Capabilities | `tools.py` | Give agents ways to read PDFs, scrape pages, search |
| Settings | `config.py` | One place for model names, limits, env variables |

---

## 4. Every file explained

### 4.1 `config.py` — settings in one place

Loads `.env` files once and defines constants used by the other modules.

| Name | Meaning |
|---|---|
| `PROJECT_ROOT` | Project folder, found from this file's location |
| `GROQ_API_BASE_URL` | Groq's OpenAI-compatible API URL |
| `GROQ_LLM_MODEL` | `"groq/openai/gpt-oss-120b"` (see note below) |
| `GROQ_MAX_TOKENS` | `1536` — maximum tokens per model response |
| `CREW_MAX_RPM` | `2` — shared pacing limit for every LLM request |
| `GROQ_RATE_LIMIT_MAX_RETRIES` | `1` — max retry for a short transient 429 |
| `GROQ_MAX_RETRY_WAIT_SECONDS` | `65` — longest server-suggested wait retried |
| `MAX_CLARIFICATION_QUESTIONS` | `3` — max follow-up questions asked to the user |
| `EMBEDDING_MODEL` | Local model for semantic resume search |

Helper functions:

- `get_env(name)` — read an environment variable safely.
- `has_serper_key()` — true if `SERPER_API_KEY` is set.
- `default_groq_api_key()` — returns `GROQ_API_KEY` for pre-filling the UI.

**Why the model name is `groq/openai/gpt-oss-120b`:** CrewAI has no native Groq
provider, so the `groq/` prefix selects CrewAI's LiteLLM fallback. LiteLLM
removes that prefix and sends `openai/gpt-oss-120b` to Groq's OpenAI-compatible
endpoint. The project depends on `crewai[litellm]` for this path. Litellm also
receives `num_retries=0` and `max_retries=0` from `create_llm`, which disables
hidden SDK retries.

**`rate_limit.py`** (shared pacing and 429 handling):

- `RequestPacer` reserves evenly-spaced request start times (at 2 RPM, one
  request about every 30.5 seconds) using a lock and monotonic clock.
- `get_request_pacer(max_rpm)` returns one shared pacer per RPM setting for the
  whole process, so both crews and the direct follow-up-question call share it.
- `GroqRateLimitError` is raised when retries are exhausted or the daily quota
  is gone, with a message explaining what to do.
- `parse_retry_after_seconds` reads a `Retry-After` header or Groq's
  `try again in 14m24s` hint.
- `call_with_rate_limit` paces before each attempt, raises immediately with an
  actionable message for daily `RPD`/`TPD` quota errors (no retry), retries a
  short transient 429 once after the suggested wait, and never sleeps for a
  hint longer than `GROQ_MAX_RETRY_WAIT_SECONDS`.

---

### 4.2 `tools.py` — what the agents can use

A **tool** is a function an agent can call while working. This file defines:

| Tool | What it does |
|---|---|
| `ReadResumePDFTool` | Opens the uploaded PDF with `pymupdf` and returns all text |
| `SerperDevTool` | Runs a Google search using the Serper API |
| `ScrapeWebsiteTool` | Reads the text of a web page (job posting, GitHub page) |
| `PDFSearchTool` | Searches the PDF semantically with a local embedding model |

`create_tools(resume_file_path)` builds all four tools for one run and returns
a dictionary:

```python
{
    "search": SerperDevTool(),
    "scrape": ScrapeWebsiteTool(),
    "read_resume": ReadResumePDFTool(pdf_path=...),
    "semantic_search": PDFSearchTool(pdf=...),
}
```

The local embedding model `sentence-transformers/all-MiniLM-L6-v2` runs on your
machine (no API key). It is used only by `PDFSearchTool`.

---

### 4.3 `crew.py` — the AI workers

This is where the agents, tasks, and prompts live.

#### Shared helpers

- `create_llm(groq_api_key)` — creates a `RateLimitedGroqLLM` (a CrewAI `LLM`
  subclass) with `num_retries=0`, `max_retries=0`, and `is_litellm=True`; its
  `call` method runs through the shared pacer and 429 handler instead of
  CrewAI's built-in retry wrapper.
- `_make_agent(...)` — creates an agent with shared settings (`max_iter=2`,
  `max_retry_limit=0`, `verbose=False`).
- `format_clarifications(clarifications)` — turns the user's question/answer
  pairs into text that can be placed in a prompt.

#### The four agents

| Agent | Role in the process | Tools | Final output |
|---|---|---|---|
| Tech Job Researcher | Studies the job posting | scrape, search | List of job requirements |
| Personal Profiler for Engineers | Builds a profile of you | scrape, search, read PDF, semantic PDF | Candidate profile |
| Resume Strategist for Engineers | Writes the tailored resume | scrape, search, read PDF, semantic PDF | Tailored resume (Markdown) |
| Engineering Interview Preparer | Prepares interview material | scrape, search, read PDF, semantic PDF | Interview questions + talking points |

#### Phase 1: `run_analysis_crew(...)`

1. Creates the LLM and tools.
2. Creates the Researcher and Profiler agents and their two tasks.
3. Runs the crew with `max_rpm=CREW_MAX_RPM`.
4. Reads the two task outputs:
   - `result.tasks_output[0].raw` → job requirements
   - `result.tasks_output[1].raw` → candidate profile
5. Calls `generate_clarifying_questions(...)`, which asks the LLM to compare
   the requirements and profile and list missing information.
6. Returns:

```python
{
    "research": "...",   # job requirements text
    "profile": "...",    # candidate profile text
    "questions": ["...", "..."],  # may be empty
}
```

#### How follow-up questions work

`CLARIFICATION_PROMPT` tells the model to:

- Ask at most `MAX_CLARIFICATION_QUESTIONS` questions.
- Ask only about facts **not already present** in the resume/profile.
- Focus on missing results, skills required by the job, project scope, dates.
- Never ask for sensitive identifiers.
- Return only JSON: `{"questions": ["...", "..."]}`

`parse_questions(raw)` handles the JSON response safely. If the response is not
valid JSON, it falls back to collecting lines that end with `?` and limits the
list to `MAX_CLARIFICATION_QUESTIONS` (3) unique questions.

If no questions are needed, the list is empty and the UI skips the question
screen automatically.

#### Phase 2: `run_generation_crew(...)`

Inputs:

- `research_output` (job requirements)
- `profile_output` (candidate profile)
- `clarifications` (list of `{question, answer}` dictionaries)
- `resume_file_path`
- `groq_api_key`

Flow:

1. `format_clarifications` converts answers into text (or "No additional
   information was provided.").
2. Agent 3 gets `RESUME_STRATEGY_DESCRIPTION`, which says: use **only** verified
   information, do not invent anything, use the extra answers as facts, and
   return clean Markdown.
3. Agent 4 gets `INTERVIEW_DESCRIPTION` and the tailored resume as context.
4. The crew runs with `max_rpm=CREW_MAX_RPM`.
5. Returns `(tailored_resume, interview_materials)` from the two task outputs.

No Markdown files are written to disk for these outputs; the text goes straight
back to the UI.

---

### 4.4 `workflow.py` — background workers

Streamlit runs your script from top to bottom on every interaction. Long AI
calls would freeze the page, so they run in background threads.

Two worker functions exist, one per phase:

| Function | Purpose | Queue result |
|---|---|---|
| `analyze_worker(run_inputs, result_queue, progress=None)` | Runs Phase 1 | `("finished", analysis_dict)` or `("failed", error_text)` |
| `generate_worker(run_inputs, analysis, clarifications, result_queue, progress=None)` | Runs Phase 2 | `("finished", {"tailored": ..., "interview": ...})` or `("failed", error_text)` |

Both workers use two small helpers:

- `_write_temp_resume(resume_bytes)` — writes the uploaded PDF to a temporary
  `.resume_*.pdf` file in the current folder. This is needed because CrewAI
  tools only read files inside the current working directory.
- `_remove_file(path)` — deletes the temporary PDF when the worker finishes,
  even if something failed.

#### Live progress (`progress.py`)

- `WorkProgress` holds a small thread-safe snapshot: current agent, current
  action, and up to 40 recent agent/tool steps.
- `track_work_progress(progress)` temporarily listens to CrewAI's event bus
  while a worker runs. Agent start/finish events update the current agent,
  tool events record tool use and errors, and direct clarifier LLM calls are
  shown as the **Clarifier** step.
- Each worker wraps its crew call in `track_work_progress(progress)`; the UI
  thread polls `progress.snapshot()` and updates the status dropdown without
  blocking. On an exception, the worker records the error in the progress log
  before putting the failure on the queue.

---

### 4.5 `ui.py` — the Streamlit page

`render_app()` is the main function. It draws the page hero and two top-level
tabs: **Resume Tailor** (the original workflow, implemented by
`_render_tailor_tab()`) and **Evaluation** (the read-only metrics dashboard in
`evaluation_tab.py`). The tab widgets are rendered on every rerun, but the
Evaluation tab only reads JSON/CSV/Markdown files on disk.

#### Page state machine

The page stores its current step in `st.session_state["phase"]`:

| Phase | What the user sees | What happens next |
|---|---|---|
| `input` | Form with two tabs: **Resume & Job Details** and **Groq API Key** | Clicking **Generate** validates the form, saves `run_inputs`, locks inputs, moves to `analyzing` |
| `analyzing` | Collapsible status dropdown with the active agent/action and work log; all inputs disabled | `analyze_worker` runs. If questions exist → `questions`; if not → `generating`; on error → `error` |
| `questions` | Optional text boxes for each AI question + extra info box; last work log dropdown; buttons **Continue & Generate** and **Skip & Generate** | Saves answers, moves to `generating` |
| `generating` | Collapsible status dropdown with the active agent/action and work log; all inputs disabled | `generate_worker` runs. On success → `completed`; on error → `error` |
| `completed` | Top success banner, saved work log dropdown, sidebar resume preview, result tabs, **Start New** | Clicking **Start New** clears state and returns to `input` |
| `error` | Top error message, saved work log dropdown, **Start New** | Clicking **Start New** returns to `input` |

#### Session-state keys

| Key | Holds |
|---|---|
| `phase` | Current page state (see table above) |
| `run_inputs` | Saved form values: `resume_bytes`, `resume_name`, `job_url`, `github_url`, `personal_writeup`, `groq_api_key` |
| `resume_name` | File name shown in the locked resume field |
| `analysis` | Result of Phase 1: `research`, `profile`, `questions` |
| `clarifications` | List of `{question, answer}` from the user |
| `results` | `{"tailored": ..., "interview": ...}` |
| `error` | Last error message, if any |
| `just_completed` | True once after completion so the toast shows only once |
| `last_progress` | Snapshot of the last phase's agent/tool work log, shown in the saved details dropdown |
| `groq_api_key` | The API key input widget (pre-filled from `.env`) |

#### Important UI functions

| Function | Purpose |
|---|---|
| `_init_state()` | Creates default session-state values on first load |
| `_reset_app()` | Removes run data and widget keys, then reruns to `input` |
| `_run_worker_in_background(target, args, message, progress=None)` | Starts a worker thread, shows a collapsible `st.status` dropdown updated with the active agent/action and work log, waits for the queue result, returns `(kind, payload)` |
| `_progress_label(snapshot, fallback)` / `_progress_details(snapshot)` | Build the always-visible status label and the Markdown inside the expandable work log |
| `_render_saved_work_details()` | Shows the last phase's `last_progress` snapshot in a **Show agent work details** dropdown on later screens |
| `_render_inputs(locked)` | Draws the two input tabs and returns the current values |
| `_render_questions(top_notice)` | Draws the follow-up questions, collects answers, handles **Continue** / **Skip** |
| `_render_results(top_notice)` | Shows completion banner, toast, sidebar preview, and result tabs |
| `_render_tailor_tab()` | Runs the original workflow state machine shown in the **Resume Tailor** tab |
| `render_evaluation_tab()` (in `evaluation_tab.py`) | Draws the **Evaluation** tab: report selector, basic metrics, failed cases, recommendations, downloads |
| `render_app()` | Ties the page, **Resume Tailor** tab, and **Evaluation** tab together |

#### Evaluation tab (`evaluation_tab.py`)

- Discovers valid `*/evaluation_report.json` files under
  `evaluation/reports/` (override with `EVALUATION_REPORTS_DIR` if needed).
- Defaults to the report with the most successful workflow executions, then
  lets you switch reports with the **Evaluation report** dropdown.
- Shows scope and execution/rejection counts, the basic metrics (task
  completion, answer accuracy, tool usage accuracy, failure rate, validation
  rejection accuracy), performance (execution time, LLM calls, tokens, API
  failures), failed cases with reasons, recommendations, an all-case table, and
  JSON/CSV/Markdown download buttons. Detailed per-agent checks, quality
  heuristics, and output text are not included.
- It never calls the evaluator, agents, tools, or any API; it is purely a
  read-only view of saved reports.
- The original workflow behaviour is unchanged; **Start New** still resets the
  workflow state as before.

#### How freezing inputs works

- When `phase == "input"`, widgets are enabled.
- Clicking **Generate** validates the fields, copies the PDF bytes and values
  into `run_inputs`, sets `phase = "analyzing"`, and calls `st.rerun()`.
- On every later phase, `locked = phase != "input"`, so every original input is
  drawn with `disabled=True`.
- The only editable fields after that point are the optional follow-up
  questions during the `questions` phase.
- **Start New** resets the state so the original inputs become editable again.

#### How the notification appears at the top

`top_notice = st.empty()` is created right below the page title. Later, during
the `completed` or `error` phase, `top_notice.success(...)` or
`top_notice.error(...)` fills that placeholder. Because the placeholder sits at
the top of the page, the message always appears at the top even though it is
filled in later.

#### How the sidebar preview works

After completion, `_render_results` uses `with st.sidebar:` to show the tailored
resume Markdown. Streamlit's sidebar appears on the side (right side by default)
and stays visible while scrolling.

---

### 4.6 `app.py`, `__init__.py`, and `pyproject.toml`

- `app.py` is the Streamlit script. It simply calls `render_app()`.
- `__init__.py` defines `main()`, which launches Streamlit with `app.py`. This
  is the entry point for `uv run crew-resume-agent`.
- `pyproject.toml` declares dependencies, configures the CPU-only PyTorch
  index, and maps the command `crew-resume-agent` to
  `crew_resume_agent:main`.

---

## 5. Step-by-step: what happens when you click Generate

1. `ui.render_app()` is running in phase `input`.
2. You click **Generate Tailored Resume & Interview Prep**.
3. The button handler checks the required fields.
4. If something is missing, `st.error(...)` lists it and nothing starts.
5. Otherwise `ui.py` saves:
   - `run_inputs` (PDF bytes + form values)
   - `phase = "analyzing"`
   - clears old analysis, clarifications, results, and error
   - calls `st.rerun()`
6. The page reruns in phase `analyzing`. All original inputs are now disabled.
7. `ui.py` calls `_run_worker_in_background(analyze_worker, ...)`.
8. `analyze_worker`:
   - writes the PDF bytes to a temporary `.resume_*.pdf`
   - calls `crew.run_analysis_crew(...)`
   - `run_analysis_crew` runs the Researcher and Profiler crew, then asks the
     LLM for follow-up questions
   - sends `("finished", analysis)` back through the queue
   - deletes the temporary PDF
9. The UI receives the result:
   - if `analysis["questions"]` is not empty → `phase = "questions"`
   - otherwise → `clarifications = []`, `phase = "generating"`
   - reruns the page.
10. In phase `questions`, the page shows one optional text box per question,
    plus a general extra-information box, and two buttons:
    - **Continue & Generate** saves non-empty answers in `clarifications`
    - **Skip & Generate** saves an empty list
    - both set `phase = "generating"` and rerun.
11. In phase `generating`, `ui.py` runs `generate_worker` in the background.
12. `generate_worker` writes the temporary PDF again, calls
    `crew.run_generation_crew(...)` with the analysis and answers, and sends
    back `{"tailored": ..., "interview": ...}`. The temporary PDF is deleted.
13. On success, the UI stores `results`, sets `phase = "completed"` and
    `just_completed = True`, then reruns.
14. `_render_results` fills the top placeholder with the completion message,
    shows a toast once, puts the resume preview in the sidebar, and draws the
    two result tabs with download buttons.
15. Clicking **Start New** calls `_reset_app()`, which clears the run data and
    returns to the unlocked input form.

If any AI call fails, the worker sends `("failed", error_text)`, the UI stores
the error, moves to phase `error`, and shows the message at the top.

---

## 6. Data shapes passed between modules

**`run_inputs`** (created by `ui.py`, used by `workflow.py`):

```python
{
    "resume_bytes": b"%PDF-1.4 ...",
    "resume_name": "my_resume.pdf",
    "job_url": "https://company.com/careers/job",
    "github_url": "https://github.com/username",
    "personal_writeup": "Short description of skills and experience",
    "groq_api_key": "gsk_...",
}
```

**`analysis`** (returned by `run_analysis_crew`, stored in `analysis`):

```python
{
    "research": "Job requirements...",
    "profile": "Candidate profile...",
    "questions": ["Question 1?", "Question 2?"],
}
```

**`clarifications`** (built by the questions screen):

```python
[
    {"question": "Question 1?", "answer": "User's answer"},
    {"question": "Additional information from the candidate", "answer": "Extra notes"},
]
```

**`results`** (returned by `run_generation_crew`):

```python
{
    "tailored": "# Tailored Resume in Markdown...",
    "interview": "## Interview Questions in Markdown...",
}
```

---

## 7. Rate limits and model settings

Groq free-tier limits for this project's use:

| Limit | Value | How the project handles it |
|---|---|---|
| Requests per minute | 10 | A process-wide `RequestPacer` spaces every LLM attempt at `CREW_MAX_RPM = 2` (~30.5 s between starts), including the clarifier call |
| Requests per day | 100 | Impossible to increase with RPM pacing; each workflow uses roughly 7–9 requests, so the app reports RPD exhaustion clearly instead of retrying/wasting requests. `max_iter=2` and `max_retry_limit=0` limit extra loops/retries |
| Tokens per minute | 8K | Concise prompts; `GROQ_MAX_TOKENS=1536`; requests are spaced out |
| Tokens per day | 200K | Same as above; avoid running several generations/live evaluations at once |

The two phases run as **separate crews**, but they share one pacer with the
single direct follow-up-question call. Pacing alone was not enough in earlier
runs for two reasons:

1. CrewAI's `max_rpm` pacing is per crew and does not cover the direct
   clarifier call; it also did not stop hidden retries.
2. CrewAI, LiteLLM, and the OpenAI SDK could silently retry a 429. One failed
   logical call became several HTTP requests; the saved `smoke_live` report
   showed 4 captured LLM calls for one failed case (1 success + 3 identical 429
   failures).

The app now disables those hidden retries (`num_retries=0`, `max_retries=0`,
`max_retry_limit=0`), unwraps CrewAI's own retry wrapper, paces every attempt,
never retries a daily `RPD`/`TPD` quota error, and retries a short transient 429
at most once. A daily quota 429 looks like `requests per day (RPD): Limit 100,
Used 100, Requested 1`; lowering `max_rpm` cannot fix it because the daily cap is
separate from the per-minute cap.

**Important:** `openai/gpt-oss-120b` spends tokens on internal reasoning. If
`max_tokens` is set too low (for example 100), the response can be empty. Keep
`GROQ_MAX_TOKENS` around 1000–2000.

---

## 8. How to change things (recipes)

### Change the model or token settings

Edit `config.py`:

```python
GROQ_LLM_MODEL = "groq/openai/gpt-oss-120b"
GROQ_MAX_TOKENS = 1536
CREW_MAX_RPM = 2
GROQ_RATE_LIMIT_MAX_RETRIES = 1
GROQ_MAX_RETRY_WAIT_SECONDS = 65
```

### Change how many follow-up questions the AI may ask

Edit `MAX_CLARIFICATION_QUESTIONS` in `config.py` (default `3`).

### Change the wording of the follow-up questions

Edit `CLARIFICATION_PROMPT` in `crew.py`. Keep the JSON instruction line with
double braces `{{` and `}}` because it is formatted with `.format(...)`.

### Change the resume or interview instructions

Edit `RESUME_STRATEGY_DESCRIPTION` or `INTERVIEW_DESCRIPTION` in `crew.py`.
Dynamic values are written in single curly braces, for example
`{research_output}`, `{profile_output}`, `{clarification_answers}`. These are
filled in from the `inputs` dictionary passed to `crew.kickoff(...)`.

### Add a new agent or task

1. Create the agent with `_make_agent(...)`.
2. Create a `Task(description=..., expected_output=..., agent=...)`.
3. Add both to the `Crew(agents=[...], tasks=[...])`.
4. Read its result from `result.tasks_output[index].raw`.
5. Update the returned dictionary and the UI if it adds a new result type.

### Change UI text, layout, or colours

- Page text and widget labels: edit `_render_inputs`, `_render_questions`, or
  `_render_results` in `ui.py`.
- Colours, spacing, and fonts: edit the `CSS` string in `ui.py`.
- Hero title/subtitle: edit the HTML in `render_app()`.

### Change the state machine (add a step)

1. Add the new phase name to the table of phases in `ui.py` and handle it in
   `render_app()`.
2. Add any new data keys to `STATE_DEFAULTS` and to `RESET_KEYS` if they need
   to be cleared by **Start New**.

---

## 9. Running, testing, and troubleshooting

### Install

```bash
uv sync
```

### Run

```bash
uv run streamlit run src/crew_resume_agent/app.py
```

or:

```bash
uv run crew-resume-agent
```

The app opens at `http://localhost:8501`.

### Quick import/syntax check

```bash
uv run python -m py_compile src/crew_resume_agent/*.py
```

### Common problems

| Problem | Likely cause / fix |
|---|---|
| `SERPER_API_KEY is missing` | Add it to `.env` and restart the app |
| `Please provide: Groq API Key` | Paste a Groq key in the Groq API Key tab or set `GROQ_API_KEY` in `.env` |
| Groq 401 | Invalid key — get one at https://console.groq.com/keys |
| Groq 429 | Rate limit reached. If the message mentions `requests per day (RPD)`/`tokens per day (TPD)` such as `Limit 100, Used 100, Requested 1`, the daily quota is exhausted: wait for reset, use another key, or run fewer live cases. Lowering `max_rpm` cannot increase the daily cap. Short per-minute 429s are retried once automatically; long waits are reported instead of slept. |
| Empty AI response | `max_tokens` too low for the reasoning model — keep it around 1000–2000 |
| PDF upload fails | Use a text-based PDF (not a scanned image); it must end in `.pdf` |
| Scraping fails | Some job sites block scrapers; try another posting URL |
| Inputs stay disabled | Expected after **Generate**; click **Start New** to unlock |
| Embedding model download error | Keep internet access once so `all-MiniLM-L6-v2` can cache locally |

### Manual smoke tests

1. **Groq model:**

   ```bash
   uv run python - <<'PY'
   import os
   from dotenv import load_dotenv
   from crew_resume_agent.crew import create_llm

   load_dotenv(".env")
   llm = create_llm(os.environ["GROQ_API_KEY"])
   print(llm.call("Reply with exactly: GROQ_OK"))
   PY
   ```

2. **Follow-up question parser:**

   ```bash
   uv run python - <<'PY'
   from crew_resume_agent.crew import parse_questions
   print(parse_questions('```json\n{"questions": ["What was the impact?", "Which tools did you use?"]}\n```'))
   PY
   ```

3. **Running a full generation:** open the app, fill the form, click
   **Generate**, and confirm the status dropdown shows the current agent and
   updates as tools and tasks progress. Answer or skip the questions if shown,
   then check the top notification, work log dropdown, sidebar preview, and
   both result tabs.
4. **Evaluation tab:** open the **Evaluation** tab and switch the
   **Evaluation report** dropdown between the saved reports. Confirm the basic
   metrics update and the download buttons work without making any API call.

---

## 10. Security and privacy

- `.env` is ignored by git so API keys are not committed.
- A Groq key typed in the UI is kept only in the current Streamlit session and
  is not written to disk.
- The uploaded PDF is written to a temporary `.resume_*.pdf` file in the
  working directory only while a worker is running; it is deleted afterwards.
- Generated resume and interview Markdown are returned as text and are not
  saved as files on the server. Downloads happen in your browser.
- The local embedding model runs on your machine and does not send your resume
  to a third party.
- Agents use the Serper API for web search and Groq for generation; your
  inputs and relevant page content are sent to those services as needed.
