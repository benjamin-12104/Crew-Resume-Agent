"""CrewAI tools used by the agents.

Tools are the only way agents can read the PDF resume, scrape websites, or
search the web. Each tool wraps one external capability.
"""

from __future__ import annotations

from crewai.tools import BaseTool
from crewai_tools import PDFSearchTool, ScrapeWebsiteTool, SerperDevTool
import pymupdf

from .config import EMBEDDING_MODEL


class ReadResumePDFTool(BaseTool):
    """Read the complete text of the candidate's uploaded PDF resume."""

    name: str = "Read Resume PDF"
    description: str = (
        "Reads and returns the complete text of the candidate's uploaded PDF resume. "
        "Call this tool with no arguments to review the whole resume."
    )
    pdf_path: str

    def _run(self) -> str:
        """Extract text from every page of the PDF."""
        with pymupdf.open(self.pdf_path) as doc:
            return "\n".join(page.get_text() for page in doc)


def create_tools(resume_file_path: str) -> dict[str, BaseTool]:
    """Create the full set of tools for one run.

    Args:
        resume_file_path: Path to the temporary PDF file for this run.

    Returns:
        A dictionary with keys: ``search``, ``scrape``, ``read_resume`` and
        ``semantic_search``.
    """
    return {
        # Google search results via the Serper API.
        "search": SerperDevTool(),
        # Read the contents of a web page (job posting, GitHub profile, ...).
        "scrape": ScrapeWebsiteTool(),
        # Read the whole PDF resume as plain text.
        "read_resume": ReadResumePDFTool(pdf_path=resume_file_path),
        # Semantic search inside the PDF resume using a local embedding model.
        "semantic_search": PDFSearchTool(
            pdf=resume_file_path,
            config={
                "embedding_model": {
                    "provider": "sentence-transformer",
                    "config": {"model_name": EMBEDDING_MODEL},
                },
            },
        ),
    }
