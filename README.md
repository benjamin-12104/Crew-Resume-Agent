# Crew Resume Agent

An AI-powered **Resume Tailor & Interview Prep** web app built with **Streamlit** and **CrewAI**.

Upload your PDF resume, paste a job posting URL, your GitHub profile URL, and a short
personal summary. The app then:

1. Analyzes the job description.
2. Builds a profile from your resume, GitHub, and write-up.
3. **Asks you for any missing information** it needs to write a stronger resume.
4. Creates a tailored resume that matches the job description.
5. Prepares interview questions and talking points.

The app uses **Groq's `openai/gpt-oss-120b`** model for the AI work and a **local
`sentence-transformers/all-MiniLM-L6-v2`** model for semantic resume search.

> New to the code? Read [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md) for a complete,
> beginner-friendly explanation of every file and every step of the process.

---

## 1. What is used in this project?

### Main Python libraries

| Library | Purpose |
|---|---|
| `streamlit` | Web UI: upload form, loading state, questions, sidebar resume preview, results tabs, downloads. |
| `crewai` | Multi-agent orchestration (Agents, Tasks, Crew, LLM). |
| `crewai-tools` | Tools used by agents: `SerperDevTool`, `ScrapeWebsiteTool`, `PDFSearchTool`. |
| `pymupdf` | Extracts full text from the uploaded PDF resume (`ReadResumePDFTool`). |
| `sentence-transformers` | Runs the local `all-MiniLM-L6-v2` embedding model. |
| `torch` (CPU build) | Backend for `sentence-transformers`; installed from the CPU-only PyTorch index. |
| `chromadb` | Vector store used internally by CrewAI's PDF semantic search (`PDFSearchTool`). |
| `python-dotenv` | Loads API keys from `.env`. |

### External services / models

| Service / Model | Purpose |
|---|---|
| **Groq API — `openai/gpt-oss-120b`** | LLM that powers all agents and follow-up questions. API key can come from `.env` or the UI. |
| **Groq free-tier limits** | 10 requests/min, 100 requests/day, 8K tokens/min, 200K tokens/day. Each crew is paced with `max_rpm=2` and concise outputs to stay within these limits. |
| **Serper API** | Google search results used by agents when researching the job and candidate. |
| **`sentence-transformers/all-MiniLM-L6-v2`** | Local embedding model used for semantic PDF resume search. No API key needed. |

---

## 2. The AI process

The work is split into two phases so the AI can ask for missing details before
writing your final documents.

### Phase 1 — Analysis

| Agent | What it does |
|---|---|
| **Tech Job Researcher** | Scrapes/searches the job posting and extracts key skills, qualifications, and responsibilities. |
| **Personal Profiler** | Reads the PDF resume, GitHub profile, and personal write-up and builds a profile of skills, projects, experience, and strengths. |

After those two agents finish, a short AI call compares the job requirements
with the candidate profile and returns **up to 5 optional follow-up questions**
about missing or unclear information (for example: missing metrics, project
scope, or job-required tools you may have used). If nothing important is
missing, no questions are shown and the app continues automatically.

### Phase 2 — Generation

| Agent | What it does |
|---|---|
| **Resume Strategist** | Creates a tailored resume for the job description using only verified information, including any answers you provided. |
| **Interview Preparer** | Creates likely interview questions and talking points linked to your real experience and the job requirements. |

Both phases run without writing Markdown files to disk; the text is returned
directly to the UI.

### Progress, questions, and results in the UI

- When you click **Generate**, all original inputs are immediately **locked/frozen**.
- A simple loading message is shown while the AI works (no agent-by-agent details).
- If the AI needs more information, an **Additional Information** screen appears
  with optional question boxes and two buttons: **Continue & Generate** and
  **Skip & Generate**. Your original inputs stay locked during this step.
- When the run finishes, a **Process completed** notification appears at the top
  of the page and a **Resume Preview** appears in the sidebar.
- Results are shown in the **Tailored Resume** and **Interview Questions &
  Talking Points** tabs with download buttons.
- Use **Start New** to unlock the inputs for another run.
- The page has two top-level tabs: **Resume Tailor** (the workflow above) and
  **Evaluation**. The **Evaluation** tab is a read-only dashboard of saved
  reports under `evaluation/reports/`; it never runs the workflow or calls an
  API. See [Evaluation system](#11-evaluation-system-optional).

---

## 3. Project structure

```
crew-resume-agent/
├── .env                      # Your secrets (SERPER_API_KEY, GROQ_API_KEY) – not committed
├── .env.example              # Template for .env
├── .python-version           # Python 3.12
├── pyproject.toml            # Dependencies and uv config
├── uv.lock                   # Locked dependency versions
├── README.md                 # Setup and usage (this file)
├── PROJECT_GUIDE.md          # Detailed explanation of every part of the project
├── EVALUATION_GUIDE.md       # Beginner-friendly guide to the evaluation system
├── evaluation/               # Separate evaluation runner, dataset, scoring, reports
│   ├── evaluator.py          # CLI: validate dataset, run selected cases, write reports
│   ├── test_dataset.json     # 24 test cases (normal/complex/invalid/empty/edge/insufficient)
│   ├── fixtures.py           # Deterministic resume PDFs and localhost job/GitHub pages
│   ├── tracer.py             # Temporary LLM/token/tool/task trace collection
│   ├── metrics.py            # Keyword, quality, token, and timing metrics
│   ├── tool_evaluator.py     # Tool usage checks and output-utilization heuristic
│   ├── agent_evaluator.py    # Per-agent and clarifier scoring
│   ├── report_generator.py   # JSON / CSV / Markdown report writer
│   └── reports/              # Generated reports
├── tests/                    # Pytest suite (no API calls)
│   ├── conftest.py
│   ├── test_crew.py
│   ├── test_agents.py
│   ├── test_tools.py
│   ├── test_evaluation.py
│   └── test_evaluation_tab.py
└── src/
    └── crew_resume_agent/
        ├── __init__.py       # Package entry point (launches the Streamlit app)
        ├── app.py            # Streamlit script entry point
        ├── config.py         # Model, rate-limit, and environment settings
        ├── tools.py          # PDF reader, PDF search, scraper, web search tools
        ├── crew.py           # Agents, tasks, prompts, and crew runs
        ├── workflow.py       # Background workers and temporary PDF handling
        ├── evaluation_tab.py # Read-only Evaluation dashboard tab (reads saved reports)
        └── ui.py             # Streamlit page, state machine, and results display
```

---

## 4. Prerequisites

- Python **3.12** (managed automatically by `uv`)
- [`uv`](https://docs.astral.sh/uv/)
- A **Serper API key** in `.env`:
  ```env
  SERPER_API_KEY=your_serper_api_key_here
  ```
- A **Groq API key**:
  - Either add it to `.env`:
    ```env
    GROQ_API_KEY=your_groq_api_key_here
    ```
  - Or paste it in the **Groq API Key** tab of the app UI.

Get keys from:
- Groq: https://console.groq.com/keys
- Serper: https://serper.dev/

---

## 5. Installation

Dependencies are declared in `pyproject.toml` and locked in `uv.lock`.
Install everything into `.venv`:

```bash
uv sync
```

Notes:
- `torch` is configured to use the **CPU-only PyTorch index**
  (`https://download.pytorch.org/whl/cpu`) via `[tool.uv.sources]`, avoiding large CUDA downloads.
- The embedding model `sentence-transformers/all-MiniLM-L6-v2` is cached in
  `~/.cache/huggingface/hub`; it downloads automatically on first use if missing.

---

## 6. Run the app

From the project root:

```bash
uv run streamlit run src/crew_resume_agent/app.py
```

Streamlit prints a local URL (usually `http://localhost:8501`). Open it in your browser.

You can also start it via the project entry point:

```bash
uv run crew-resume-agent
```

### Using the app

1. **Upload Resume:** choose a `.pdf` resume. The PDF should contain selectable text, not a scanned image.
2. **Job & Personal Details:**
   - **Job Posting URL:** link to the job posting.
   - **GitHub Profile URL:** link to your GitHub profile.
   - **Personal Summary / Write-up:** short description of your skills, experience, projects, and target role.
3. **Groq API Key** tab: enter your key (pre-filled from `.env` if present; shown masked).
4. Click **Generate Tailored Resume & Interview Prep**.
   - Inputs lock immediately.
   - A simple loading message is shown while the AI analyzes the job and your background.
5. **Additional Information (if the AI asks):**
   - The AI may ask up to 5 optional questions about missing or unclear details.
   - Answer what you can, add anything else in the extra box, then click **Continue & Generate**.
   - Or click **Skip & Generate** to continue with your existing information.
6. When generation finishes, a **Process completed** notification appears at the top and a preview of your tailored resume appears in the sidebar.
7. Review and download from the **Tailored Resume** and **Interview Questions & Talking Points** tabs.
8. Click **Start New** to unlock the inputs for another run.
9. Open the **Evaluation** tab at any time to view every metric from saved
   evaluation reports (scope, execution counts, accuracy, tool usage, output
   quality, per-agent metrics, performance, failed cases, recommendations, and
   report downloads). Use the **Evaluation report** selector to switch between
   reports such as `dry_run`, `live_full_attempt`, and `smoke_live`.

---

## 7. Configuration

### `.env`

```env
SERPER_API_KEY=your_serper_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```

The app loads these with `python-dotenv` (see `src/crew_resume_agent/config.py`).
`.env` is ignored by git.

### LLM settings (`src/crew_resume_agent/config.py`)

```python
GROQ_API_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_LLM_MODEL = "openai/openai/gpt-oss-120b"
GROQ_MAX_TOKENS = 1536
CREW_MAX_RPM = 2
MAX_CLARIFICATION_QUESTIONS = 5
```

The `LLM` itself is created in `crew.py` (`create_llm`):

```python
LLM(
    model=GROQ_LLM_MODEL,
    base_url=GROQ_API_BASE_URL,
    api_key=groq_api_key,
    max_tokens=GROQ_MAX_TOKENS,
    reasoning_effort="low",
    temperature=0.2,
)
```

Why the model name has two `openai/` parts: CrewAI uses the first part as the provider
name and sends the rest as the model ID. Groq's actual model ID is `openai/gpt-oss-120b`.

Rate-limit choices:
- `max_rpm=2` per crew keeps requests below the 10 requests/minute limit and helps stay under the 8K tokens/minute limit.
- `max_tokens=1536` and concise task prompts reduce token usage. (The reasoning model can return an empty answer if this is set too low.)
- `max_iter=3` on each agent limits extra tool-use loops and keeps request counts low.

### Embedding settings (`src/crew_resume_agent/tools.py`)

```python
PDFSearchTool(
    pdf=resume_file_path,
    config={
        "embedding_model": {
            "provider": "sentence-transformer",
            "config": {"model_name": "sentence-transformers/all-MiniLM-L6-v2"},
        },
    },
)
```

---

## 8. Quick smoke tests

### Test the Groq model

```bash
uv run python - <<'PY'
import os
from dotenv import load_dotenv
from crewai import LLM

load_dotenv(".env")
llm = LLM(
    model="openai/openai/gpt-oss-120b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
    max_tokens=400,
    reasoning_effort="low",
)
print(llm.call("Reply with exactly: GROQ_OK"))
PY
```

Expected output: `GROQ_OK`.

### Test the embedding model

```bash
uv run python - <<'PY'
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
vec = model.encode("hello world")
print("Embedding size:", len(vec))
PY
```

Expected output: `Embedding size: 384`.

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `SERPER_API_KEY is missing` | Add `SERPER_API_KEY=...` to `.env` and restart the app. |
| `Please provide: Groq API Key` | Paste a Groq key in the UI section or set `GROQ_API_KEY` in `.env`. |
| Groq 401 / invalid API key | Check the key at https://console.groq.com/keys. |
| Groq 429 / rate limit | Free-tier limits are 10 req/min, 100 req/day, 8K tokens/min, 200K tokens/day. Wait and try again; avoid running multiple generations at once. |
| Empty AI response | `GROQ_MAX_TOKENS` is too low for the reasoning model; keep it around 1000–2000. |
| Generation is slow | The crews are intentionally paced with `max_rpm=2` to respect Groq's limits. |
| Upload rejected | Resume must be a `.pdf` file with selectable text (not a scanned image). |
| Inputs are disabled | Inputs stay locked while running and after results load. Click **Start New** to unlock. |
| Embedding model download fails | Ensure internet access once, or keep `~/.cache/huggingface` populated. |
| Scraping fails on some job sites | Some sites block scrapers; try another job posting URL. |

---

## 10. Security notes

- Do not commit `.env` (already in `.gitignore`).
- A Groq API key entered in the UI is kept only in the current Streamlit session and is not written to disk.
- Uploaded resumes are written to a temporary file inside the project working directory only during processing and removed afterwards.
- Generated resume and interview Markdown stay in memory and are transferred to your browser only when displayed or downloaded.

---

## 11. Evaluation system (optional)

The project includes a separate evaluation system that measures the existing
agents, tools, and workflow without changing how the app runs. It uses
deterministic Python checks (no LLM judge / paid evaluation API) and runs the
existing workflow once per selected case. Reports are also displayed in the
app's **Evaluation** tab (a read-only dashboard; it never triggers a run or API
call).

```bash
# Dev/test dependencies (also installs pytest)
uv sync

# Run the test suite (no API calls)
uv run pytest -q

# Safe dry run of all 24 dataset cases (validates inputs, no API calls)
uv run python -m evaluation.evaluator --output-dir evaluation/reports/dry_run

# One real live case (uses GROQ_API_KEY / SERPER_API_KEY from .env)
uv run python -m evaluation.evaluator --live --case-id N01 \
    --output-dir evaluation/reports/smoke_live
```

Reports are saved as `evaluation_report.json`, `evaluation_report.csv`, and
`evaluation_report.md` in `--output-dir`. Invalid/empty inputs are rejected by
preflight validation before any API call; dry-run and unexecuted metrics are
reported as `N/A`, never as claimed accuracy.

After generating a report (or using the included examples under
`evaluation/reports/`), start the app and open the **Evaluation** tab:

```bash
uv run streamlit run src/crew_resume_agent/app.py
```

The tab shows every metric from the selected report, including scope,
execution counts, task completion and accuracy, tool usage, output quality,
per-agent performance, timing/LLM/token metrics, failed cases,
recommendations, and JSON/CSV/Markdown downloads. The report is chosen from
the **Evaluation report** dropdown; **Refresh reports** reloads the folder
after you generate a new report from the CLI.

See **[EVALUATION_GUIDE.md](EVALUATION_GUIDE.md)** for the dataset schema,
metric definitions, every new file, CLI options, and an example report.
