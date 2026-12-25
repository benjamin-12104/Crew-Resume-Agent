"""Deterministic local fixtures used by live evaluation cases.

Instead of depending on real job postings, GitHub accounts, or external
websites (which change over time and are hard to score), evaluation uses
synthetic resumes and a tiny local HTTP server. The same text is always served
for the same path, so expected keywords and tool usage stay repeatable.

The fixture server only listens on ``localhost`` while the evaluator is
running. The evaluator allows that private host for CrewAI's scrape tool via
the ``CREWAI_TOOLS_ALLOWED_PRIVATE_HOSTS=localhost`` environment variable.
"""

from __future__ import annotations

import textwrap
import threading
from contextlib import AbstractContextManager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


# ---------------------------------------------------------------------------
# Resume fixtures (rendered to real PDF bytes on demand)
# ---------------------------------------------------------------------------

RESUME_TEXTS: dict[str, str] = {
    "fullstack": """ALEX MORGAN
Senior Full-Stack Engineer | Seattle, WA | alex.morgan@example.com | github.com/alexmorgan

SUMMARY
Full-stack engineer with 5 years of experience building web applications and REST APIs with Python, TypeScript, React, Node.js, and PostgreSQL. Comfortable with AWS, Docker, and CI/CD.

SKILLS
Languages: Python, TypeScript, JavaScript, SQL
Frameworks: React, Node.js, FastAPI, Django, Express
Data: PostgreSQL, Redis
Cloud/DevOps: AWS (ECS, S3, Lambda), Docker, GitHub Actions

EXPERIENCE
Senior Software Engineer, BrightCart (2021 - Present)
- Led migration of the checkout API to FastAPI, reducing p95 latency by 38%.
- Built React storefront features used by 250,000 monthly shoppers.
- Mentored 3 engineers and introduced API contract tests.
Software Engineer, Northwind Labs (2019 - 2021)
- Developed Node.js services and React dashboards for inventory planning.
- Set up CI/CD pipelines with GitHub Actions and Docker.

PROJECTS
OpenBudget - Open-source budgeting app with React and FastAPI; 1,200 GitHub stars.

EDUCATION
BSc Computer Science, University of Washington (2019)
""",
    "backend": """PRIYA NAIR
Backend Engineer | Austin, TX | github.com/priyanair

SUMMARY
Backend engineer with 6 years of experience designing payment systems and microservices with Java, Python, Go, Kafka, and PostgreSQL. Experienced with AWS and Terraform.

SKILLS
Languages: Java, Python, Go, SQL
Frameworks: Spring Boot, FastAPI
Data/Streaming: PostgreSQL, Kafka, Redis
Cloud/DevOps: AWS, Terraform, Docker, Jenkins

EXPERIENCE
Senior Backend Engineer, FinLedger (2020 - Present)
- Designed a double-entry ledger service processing 2 million transactions per day.
- Reduced reconciliation time by 45% with event-driven Kafka workflows.
- Owned Terraform modules and on-call runbooks for payment APIs.
Backend Engineer, PayNorth (2018 - 2020)
- Built Spring Boot REST services and PostgreSQL schemas for merchant onboarding.

EDUCATION
MSc Computer Science, University of Texas at Austin (2018)
""",
    "frontend": """JORDAN LEE
Senior Frontend Engineer | Portland, OR | github.com/jordanlee

SUMMARY
Frontend engineer with 4 years of experience building accessible, high-performance web apps with TypeScript, React, and Next.js. Focused on web performance and design systems.

SKILLS
Languages: TypeScript, JavaScript, HTML, CSS
Frameworks: React, Next.js, Storybook, Jest
Practices: Accessibility (WCAG), Core Web Vitals, GraphQL, Playwright

EXPERIENCE
Frontend Engineer, PixelWorks (2021 - Present)
- Improved largest contentful paint from 4.1s to 1.8s on the main storefront.
- Built a design system adopted by 6 product teams and raised WCAG compliance.
Software Engineer, Craftly (2020 - 2021)
- Developed GraphQL-backed React components and Playwright tests.

EDUCATION
BSc Information Systems, Oregon State University (2020)
""",
    "ml": """SOFIA RAMIREZ
Machine Learning Engineer | Boston, MA | github.com/sofiaramirez

SUMMARY
Machine learning engineer with 5 years of experience deploying Python models with PyTorch and scikit-learn. Skilled in MLOps, SQL, Airflow, and SageMaker, with healthcare NLP experience.

SKILLS
Languages: Python, SQL
ML: PyTorch, scikit-learn, XGBoost, NLP, model evaluation
MLOps/Data: SageMaker, Airflow, Docker, AWS, Spark

EXPERIENCE
Machine Learning Engineer, HealthPredict (2021 - Present)
- Built a patient churn model with AUC 0.86 that reduced false positives by 22%.
- Deployed NLP models that extract risk factors from clinical notes.
- Automated training pipelines with Airflow and SageMaker.
Data Scientist, Medix Analytics (2019 - 2021)
- Developed scikit-learn risk models and SQL data pipelines for hospital clients.

EDUCATION
MSc Data Science, Boston University (2019)
""",
    "platform": """DANIEL OKAFOR
Staff Platform Engineer | Denver, CO | github.com/danielokafor

SUMMARY
Platform and DevOps engineer with 8 years of experience running Kubernetes, AWS, and GCP infrastructure. Skilled in Terraform, Python, Go, observability, and incident response.

SKILLS
Cloud: AWS, GCP
Platform: Kubernetes (EKS, GKE), Docker, Terraform, Helm
Languages: Python, Go, Bash
Practices: CI/CD, Prometheus, Grafana, incident response, mentoring

EXPERIENCE
Staff Platform Engineer, CloudBridge (2020 - Present)
- Migrated 40 services to Amazon EKS and cut deploy time by 65%.
- Built Terraform modules and Prometheus/Grafana dashboards for 99.95% uptime.
- Mentor 5 site reliability engineers and lead post-incident reviews.
Senior DevOps Engineer, Tundra Tech (2018 - 2020)
- Automated GCP infrastructure with Terraform and Python; ran incident response rotations.

EDUCATION
BSc Computer Engineering, University of Lagos (2018)
""",
    "data_engineer": """MAYA CHEN
Data Engineer | Chicago, IL | github.com/mayachen

SUMMARY
Data engineer with 5 years of experience building batch and streaming pipelines with Python, SQL, Airflow, dbt, Snowflake, Kafka, and Spark on AWS.

SKILLS
Languages: Python, SQL
Pipelines: Airflow, dbt, Kafka, Spark
Warehouse/Cloud: Snowflake, AWS (S3, Glue, Lambda)

EXPERIENCE
Data Engineer, FlowMetrics (2021 - Present)
- Built Kafka and Spark streaming pipelines that reduced data freshness from 6 hours to 15 minutes.
- Modeled analytics tables in dbt and Snowflake; cut warehouse costs by 30%.
- Added dbt tests and data quality alerts for critical datasets.
Analytics Engineer, Lumen Retail (2019 - 2021)
- Developed Airflow batch pipelines and SQL transformations for sales reporting.

EDUCATION
BSc Computer Science, University of Illinois Chicago (2019)
""",
    "career_switcher": """TOM BECKER
Software Engineer transitioning from QA Automation | Berlin, Germany | github.com/tombecker

SUMMARY
QA automation engineer with 7 years in software testing and 2 years of hands-on Python development. Transitioning to backend engineering; building REST APIs with FastAPI, Django, and PostgreSQL.

SKILLS
Languages: Python, JavaScript, SQL
Testing: pytest, Playwright, Selenium, REST API testing
Web/Backend: FastAPI, Django, React, Docker, Git, AWS basics

EXPERIENCE
QA Automation Engineer, Nordicshop (2019 - Present)
- Built pytest and Playwright suites covering checkout flows; reduced regression time from 2 days to 4 hours.
- Wrote internal FastAPI services and Docker Compose environments for test data.
- Partnered with backend teams on API contract testing.
Test Engineer, AppHaus (2017 - 2019)
- Automated JavaScript browser tests and maintained CI pipelines.

PROJECTS
BookNest - Personal project: Django REST API with PostgreSQL and Docker, deployed on AWS Lightsail.

EDUCATION
BSc Software Engineering, Technical University of Berlin (2017)
""",
    "minimal": """ANA SILVA
Software Developer | Lisbon, Portugal | github.com/anasilva

SUMMARY
Developer with 2 years of experience maintaining a Django web application and writing Python data scripts. Familiar with SQL, Git, and AWS basics.

SKILLS
Languages: Python, SQL, HTML
Tools: Django, Git, Docker, AWS (EC2, S3)

EXPERIENCE
Junior Developer, LocalShop (2022 - Present)
- Maintained a Django inventory application for 30 stores.
- Wrote Python scripts to reconcile daily sales in PostgreSQL.
- Helped deploy updates to AWS EC2 using Docker.

EDUCATION
BSc Computer Science, University of Lisbon (2022)
""",
    "unicode": """RENÉE O'CONNOR-MÜLLER
Senior Full-Stack Engineer | Montréal, Canada | github.com/reneemuller

SUMMARY
Full-stack engineer with 6 years of experience building Python and TypeScript applications with React, Django, PostgreSQL, Docker, and AWS. Experienced in multilingual products and accessibility.

SKILLS
Languages: Python, TypeScript, SQL
Frameworks: React, Django, FastAPI
Data/Cloud: PostgreSQL, Redis, AWS, Docker, GitHub Actions

EXPERIENCE
Senior Software Engineer, Zürich Insurance Digital (2020 - Present)
- Led localization for a claims portal used in 12 countries and 8 languages.
- Built FastAPI services and React dashboards, cutting claim intake time by 30%.
- Mentored 4 engineers across Montréal and Zürich.
Software Engineer, Atelier Nord (2018 - 2020)
- Developed Django applications and PostgreSQL schemas for boutique e-commerce clients.

EDUCATION
BSc Software Engineering, McGill University (2018)
""",
    "sparse": """CHRIS DOE
Software Developer | chris.doe@example.com

SKILLS
Python, SQL, HTML, CSS

EXPERIENCE
Software Developer (dates not listed)
- Built internal web tools.

EDUCATION
Computer Science coursework
""",
    "grad": """SAM PATEL
Aspiring Backend Developer | sam.patel@example.com

PROJECTS
- Built a small to-do web app with Python and SQLite.
- Created a REST API for a class project.

EDUCATION
BSc Computer Science (2025)
""",
    "ux_switch": """MORGAN TAYLOR
UX Designer moving into Frontend Development | github.com/morgantaylor

SKILLS
Design: Figma, user research, prototyping
Web: HTML, CSS, basic JavaScript

EXPERIENCE
UX Designer, Bloom Studio (2020 - Present)
- Designed mobile app interfaces and ran user interviews.
- Worked with developers to review frontend implementation.

PROJECTS
- Personal portfolio site built with HTML and CSS.

EDUCATION
BA Interaction Design, Rhode Island School of Design (2020)
""",
}


def build_resume_pdf(fixture_name: str) -> bytes:
    """Render a named resume fixture to real PDF bytes (``""`` -> empty bytes)."""
    if not fixture_name:
        return b""
    try:
        text = RESUME_TEXTS[fixture_name]
    except KeyError as exc:  # pragma: no cover - dataset validation catches this
        raise KeyError(f"Unknown resume fixture: {fixture_name!r}") from exc

    import pymupdf

    lines: list[str] = []
    for raw_line in text.splitlines():
        if not raw_line.strip():
            lines.append("")
            continue
        lines.extend(textwrap.wrap(raw_line, width=92) or [""])

    doc = pymupdf.open()
    page = None
    y = 60.0
    for line in lines:
        if page is None or y > 760:
            page = doc.new_page(width=612, height=792)
            y = 60.0
        if line:
            page.insert_text((50, y), line, fontsize=10, fontname="helv")
        y += 14
    data = doc.tobytes()
    doc.close()
    return data


# ---------------------------------------------------------------------------
# HTML fixtures (job postings and GitHub profile pages)
# ---------------------------------------------------------------------------

def _job_page(title: str, company_line: str, summary: str, requirements: list[str], responsibilities: list[str]) -> str:
    req_html = "".join(f"<li>{item}</li>" for item in requirements)
    resp_html = "".join(f"<li>{item}</li>" for item in responsibilities)
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>{title} - {company_line}</title></head>
<body>
<h1>{title}</h1>
<p>{company_line}</p>
<h2>About the role</h2>
<p>{summary}</p>
<h2>Requirements</h2>
<ul>{req_html}</ul>
<h2>Responsibilities</h2>
<ul>{resp_html}</ul>
</body>
</html>
"""


def _github_page(name: str, repos: list[tuple[str, str, str]]) -> str:
    repo_html = "".join(
        f"<li><strong>{repo}</strong> ({language}) - {description}</li>"
        for repo, language, description in repos
    )
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>{name} - GitHub</title></head>
<body>
<h1>{name}</h1>
<p>Software engineer profile. Public repositories:</p>
<ul>{repo_html}</ul>
</body>
</html>
"""


FIXTURE_PAGES: dict[str, str] = {
    "/jobs/fullstack.html": _job_page(
        "Senior Full-Stack Engineer",
        "BrightLane - Seattle, WA (Hybrid)",
        "Build and scale the BrightLane commerce platform used by independent retailers.",
        [
            "5+ years building web applications with Python and TypeScript",
            "Strong experience with React and Node.js",
            "Experience designing REST APIs and relational databases such as PostgreSQL",
            "Hands-on experience with AWS, Docker, and CI/CD pipelines",
            "Experience with automated testing",
            "Nice to have: GraphQL and Kubernetes",
        ],
        [
            "Design and ship customer-facing features end to end",
            "Own API reliability, observability, and performance",
            "Collaborate with product and design in a hybrid team",
        ],
    ),
    "/jobs/backend.html": _job_page(
        "Backend Engineer, Payments",
        "FinPeak - New York, NY",
        "Join the payments platform team building reliable money-movement services.",
        [
            "4+ years of backend engineering experience",
            "Proficiency in Java or Go, plus working knowledge of Python",
            "Experience with Kafka and event-driven microservices",
            "Strong SQL and PostgreSQL skills",
            "Experience with AWS and Terraform",
            "Experience with REST APIs, on-call, and production reliability",
        ],
        [
            "Design and operate payment microservices",
            "Improve reliability, observability, and incident readiness",
            "Review code and contribute to architecture decisions",
        ],
    ),
    "/jobs/lead_backend.html": _job_page(
        "Lead Backend Engineer, Payments",
        "FinPeak - New York, NY",
        "Lead the payments platform team building reliable money-movement services.",
        [
            "6+ years of backend engineering experience",
            "Proficiency in Java or Go, plus working knowledge of Python",
            "Experience with Kafka and event-driven microservices",
            "Strong SQL and PostgreSQL skills",
            "Experience with AWS and Terraform",
            "Experience leading projects and mentoring engineers",
            "Experience with REST APIs, on-call, and production reliability",
        ],
        [
            "Lead the design and operation of payment microservices",
            "Mentor engineers and run technical design reviews",
            "Improve reliability, observability, and incident readiness",
        ],
    ),
    "/jobs/frontend.html": _job_page(
        "Senior Frontend Engineer",
        "Lumen UI - Remote (US)",
        "Own the customer-facing interface of the Lumen UI analytics product.",
        [
            "4+ years of frontend engineering experience",
            "Expertise in TypeScript and React",
            "Experience with Next.js",
            "Strong accessibility knowledge (WCAG)",
            "Experience improving web performance and Core Web Vitals",
            "Experience with GraphQL and automated testing",
            "Experience building or maintaining a design system is a plus",
        ],
        [
            "Build accessible, fast React interfaces",
            "Partner with design on the design system",
            "Write tests and review pull requests",
        ],
    ),
    "/jobs/ml.html": _job_page(
        "Machine Learning Engineer",
        "CareSignal Health - Boston, MA",
        "Deploy machine learning models that help care teams identify patient risk.",
        [
            "3+ years of machine learning engineering experience",
            "Strong Python skills",
            "Experience with PyTorch and scikit-learn",
            "Strong SQL skills",
            "Experience deploying ML models to production",
            "Experience with MLOps tooling such as SageMaker and Airflow",
            "Experience with NLP or healthcare data is a plus",
        ],
        [
            "Build and evaluate patient risk models",
            "Own training and deployment pipelines",
            "Work with clinicians and data scientists to measure model impact",
        ],
    ),
    "/jobs/platform.html": _job_page(
        "Staff Platform Engineer",
        "OrbitCloud - Remote (EU)",
        "Guide the platform organization that runs OrbitCloud's multi-cloud infrastructure.",
        [
            "7+ years of platform or DevOps engineering experience",
            "Deep Kubernetes experience",
            "Strong Terraform skills",
            "Experience with AWS and GCP",
            "Proficiency in Go and Python",
            "Experience with CI/CD, observability (Prometheus and Grafana), and incident response",
            "Experience mentoring engineers",
        ],
        [
            "Design reliable multi-cloud platform services",
            "Lead incident reviews and improve observability",
            "Mentor site reliability engineers",
        ],
    ),
    "/jobs/data.html": _job_page(
        "Data Engineer",
        "FlowMetrics - Chicago, IL (Hybrid)",
        "Build the data platform that powers FlowMetrics customer analytics.",
        [
            "4+ years of data engineering experience",
            "Strong Python and SQL skills",
            "Experience with Airflow and dbt",
            "Experience with Snowflake or a similar cloud warehouse",
            "Experience with Kafka and Spark",
            "Experience with AWS",
            "Experience with data quality testing",
        ],
        [
            "Build batch and streaming data pipelines",
            "Model analytics data in dbt and Snowflake",
            "Monitor data quality and pipeline reliability",
        ],
    ),
    "/jobs/career.html": _job_page(
        "Junior Backend Engineer",
        "NestPay - Berlin, Germany",
        "Join NestPay's small backend team and learn to build reliable payment APIs.",
        [
            "2+ years of software engineering experience",
            "Python experience",
            "Experience with FastAPI or Django",
            "Understanding of REST APIs",
            "SQL and PostgreSQL knowledge",
            "Experience with Docker, Git, and automated testing (pytest)",
            "AWS basics",
        ],
        [
            "Build and test backend endpoints",
            "Collaborate with QA and product teams",
            "Learn from code reviews and pair programming",
        ],
    ),
    "/jobs/fullstack_eu.html": _job_page(
        "Senior Full-Stack Engineer",
        "Kontor Digital - Zürich, Switzerland (Hybrid)",
        "Build multilingual e-commerce and insurance portals for European clients.",
        [
            "6+ years building web applications with Python and TypeScript",
            "Experience with React and Django or FastAPI",
            "Strong PostgreSQL knowledge",
            "Experience with AWS, Docker, and CI/CD",
            "Experience with multilingual or accessibility requirements",
            "English required; German or French is a plus",
        ],
        [
            "Lead full-stack delivery for client portals",
            "Mentor engineers and review code",
            "Partner with designers on accessible interfaces",
        ],
    ),
    "/jobs/junior_general.html": _job_page(
        "Software Engineer",
        "Cobalt Labs - Lisbon, Portugal (Hybrid)",
        "Join a small product team building workflow tools for retailers.",
        [
            "2+ years of software engineering experience",
            "Python and SQL",
            "Experience building REST APIs",
            "Experience with Django or FastAPI",
            "Git, Docker, and automated testing",
            "AWS basics",
        ],
        [
            "Build and maintain backend features",
            "Write tests and participate in code reviews",
            "Work with designers and support teams",
        ],
    ),
    "/github/alex.html": _github_page(
        "Alex Morgan",
        [
            ("openbudget", "Python / React", "Open-source budgeting app with FastAPI and React"),
            ("fastapi-checkout-demo", "Python", "Reference checkout API with PostgreSQL and Docker"),
        ],
    ),
    "/github/priya.html": _github_page(
        "Priya Nair",
        [
            ("ledger-sim", "Go", "Event-sourced ledger simulation with Kafka"),
            ("tf-payments", "HCL", "Terraform modules for payment infrastructure on AWS"),
        ],
    ),
    "/github/jordan.html": _github_page(
        "Jordan Lee",
        [
            ("a11y-ui", "TypeScript", "Accessible React component collection"),
            ("perf-budget", "JavaScript", "Core Web Vitals budget checker for Next.js apps"),
        ],
    ),
    "/github/sofia.html": _github_page(
        "Sofia Ramirez",
        [
            ("clinical-ner", "Python", "PyTorch NLP experiments on de-identified clinical notes"),
            ("churn-mlops", "Python", "SageMaker and Airflow churn model pipeline"),
        ],
    ),
    "/github/daniel.html": _github_page(
        "Daniel Okafor",
        [
            ("k8s-platform-demo", "Go", "Kubernetes operators and Prometheus alerts"),
            ("terraform-modules", "HCL", "Reusable AWS and GCP Terraform modules"),
        ],
    ),
    "/github/maya.html": _github_page(
        "Maya Chen",
        [
            ("streaming-labs", "Python", "Kafka and Spark streaming pipeline examples"),
            ("dbt-analytics", "SQL", "dbt models with tests for a Snowflake warehouse"),
        ],
    ),
    "/github/tom.html": _github_page(
        "Tom Becker",
        [
            ("booknest", "Python", "Django REST API with PostgreSQL and Docker"),
            ("api-test-kit", "Python", "pytest helpers for REST API contract tests"),
        ],
    ),
    "/github/ana.html": _github_page(
        "Ana Silva",
        [
            ("inventory-scripts", "Python", "Small Django and SQL utilities"),
        ],
    ),
    "/github/renee.html": _github_page(
        "Renée O'Connor-Müller",
        [
            ("localization-portal", "TypeScript", "React and FastAPI localization examples"),
            ("django-shop", "Python", "Django e-commerce starter with PostgreSQL"),
        ],
    ),
    "/github/sparse.html": _github_page(
        "Chris Doe",
        [
            ("web-tools", "Python", "Small internal web utilities"),
        ],
    ),
    "/github/grad.html": _github_page(
        "Sam Patel",
        [
            ("todo-app", "Python", "Class project to-do web app with SQLite"),
            ("class-api", "Python", "REST API course assignment"),
        ],
    ),
    "/github/ux.html": _github_page(
        "Morgan Taylor",
        [
            ("portfolio-site", "HTML / CSS", "Personal portfolio built with HTML and CSS"),
            ("ux-case-studies", "Markdown", "Mobile app UX case studies from Bloom Studio"),
        ],
    ),
}


# ---------------------------------------------------------------------------
# Local fixture HTTP server
# ---------------------------------------------------------------------------

class _FixtureHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        path = self.path.split("?", 1)[0]
        body = FIXTURE_PAGES.get(path)
        if body is None:
            self.send_response(404)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"Fixture not found")
            return
        encoded = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, fmt: str, *args: Any) -> None:
        """Keep the evaluation console output clean."""
        return


class FixtureServer(AbstractContextManager["FixtureServer"]):
    """Temporary HTTP server for fixture pages on ``http://localhost:<port>``."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self._server = ThreadingHTTPServer((host, port), _FixtureHandler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="evaluation-fixture-server",
            daemon=True,
        )
        self._started = False

    @property
    def base_url(self) -> str:
        port = self._server.server_address[1]
        return f"http://localhost:{port}"

    def start(self) -> "FixtureServer":
        if not self._started:
            self._thread.start()
            self._started = True
        return self

    def stop(self) -> None:
        if self._started:
            self._server.shutdown()
            self._server.server_close()
            self._thread.join(timeout=5.0)
            self._started = False

    def __enter__(self) -> "FixtureServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.stop()
        return False
