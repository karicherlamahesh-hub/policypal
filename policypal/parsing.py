"""Step 1 of RAG: read the policy PDFs and cut them into chunks.

Each chunk is one numbered section of a policy (for example
"3. Probation"). A long section is split into smaller parts, always
between two numbered clauses, so no rule is ever cut in half.
Every chunk remembers its policy number, section and page, which is
what lets PolicyPal cite "KP-HR-01, Section 3.4".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from . import config

# "KP-HR-01 - Kaveri Pathway ... (fictional)" and "Page 2" are repeated
# on every page. They are noise for search, so we drop them.
PAGE_HEADER = re.compile(r"^KP-[A-Z]+-\d+ - .*\(fictional\)$")
PAGE_NUMBER = re.compile(r"^Page \d+$")
POLICY_LINE = re.compile(r"^Policy No:\s*(KP-[A-Z]+-\d+)")
SECTION_HEADING = re.compile(r"^(\d{1,2})\.\s+([A-Z][^\n]{1,80})$")
CLAUSE_START = re.compile(r"^(\d{1,2}\.\d{1,2})\s")


@dataclass
class Chunk:
    policy_id: str          # KP-HR-01
    policy_title: str       # Leave, Holiday and Attendance Policy
    section: str            # 3
    section_title: str      # Probation
    clauses: list[str]      # ["3.1", "3.2", ...]
    page: int               # page where the section starts
    file_name: str
    text: str               # the policy text of this chunk
    part: int = 1           # part number when a long section is split
    metadata: dict = field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        return f"{self.policy_id}-s{self.section}-p{self.part}"

    @property
    def label(self) -> str:
        """Human-readable citation, e.g. 'KP-HR-01, Section 3 (Probation)'."""
        return f"{self.policy_id}, Section {self.section} ({self.section_title})"

    @property
    def text_for_search(self) -> str:
        """Text that gets embedded. The heading is added on top so that a
        clause like '3.4 Leave in the first 30 days...' still carries the
        context 'Leave Policy > Probation' when it is searched."""
        return (
            f"{self.policy_title} ({self.policy_id})\n"
            f"Section {self.section}. {self.section_title}\n\n{self.text}"
        )


def _clean_lines(page_text: str) -> list[str]:
    lines = []
    for raw in page_text.splitlines():
        line = raw.strip()
        if not line or PAGE_HEADER.match(line) or PAGE_NUMBER.match(line):
            continue
        lines.append(line)
    return lines


def _join_wrapped(lines: list[str]) -> str:
    """PDF text comes as short wrapped lines. Re-join them so that each
    numbered clause is one paragraph."""
    paragraphs: list[str] = []
    for line in lines:
        if CLAUSE_START.match(line) or not paragraphs:
            paragraphs.append(line)
        else:
            paragraphs[-1] += " " + line
    return "\n".join(paragraphs)


def _split_long(text: str, limit: int) -> list[str]:
    """Split a long section between clauses, never inside one."""
    if len(text) <= limit:
        return [text]
    parts, current = [], ""
    for para in text.split("\n"):
        if current and len(current) + len(para) + 1 > limit:
            parts.append(current)
            current = para
        else:
            current = f"{current}\n{para}" if current else para
    if current:
        parts.append(current)
    return parts


def parse_pdf(path: Path, max_chars: int = config.MAX_CHUNK_CHARS) -> list[Chunk]:
    doc = pymupdf.open(path)
    policy_id = path.stem.split("_")[0]
    # The PDF's own title field is the most reliable source for the title.
    policy_title = (doc.metadata or {}).get("title", "").strip()

    # Collect (page_number, line) for the whole document.
    page_lines: list[tuple[int, str]] = []
    for page_no, page in enumerate(doc, start=1):
        for line in _clean_lines(page.get_text()):
            page_lines.append((page_no, line))
    doc.close()

    # The title block sits above the first numbered section.
    first_section = next(
        (i for i, (_, l) in enumerate(page_lines) if SECTION_HEADING.match(l)), None
    )
    if first_section is None:
        raise ValueError(f"No numbered sections found in {path.name}")
    header = [l for _, l in page_lines[:first_section]]
    for i, line in enumerate(header):
        m = POLICY_LINE.match(line)
        if m:
            policy_id = m.group(1)
            if not policy_title:
                # Title lines sit between the company name and "Policy No".
                policy_title = " ".join(header[1:i]) if i > 1 else ""
    policy_title = policy_title or path.stem.replace("_", " ")

    # Group lines under their section heading.
    sections: list[dict] = []
    for page_no, line in page_lines[first_section:]:
        heading = SECTION_HEADING.match(line)
        if heading and not CLAUSE_START.match(line):
            sections.append(
                {"num": heading.group(1), "title": heading.group(2).strip(),
                 "page": page_no, "lines": []}
            )
        else:
            sections[-1]["lines"].append(line)

    chunks: list[Chunk] = []
    for sec in sections:
        body = _join_wrapped(sec["lines"])
        if not body.strip():
            continue
        for part_no, part_text in enumerate(_split_long(body, max_chars), start=1):
            clauses = [m.group(1) for m in (CLAUSE_START.match(p) for p in part_text.split("\n")) if m]
            chunks.append(Chunk(
                policy_id=policy_id, policy_title=policy_title,
                section=sec["num"], section_title=sec["title"],
                clauses=clauses, page=sec["page"], file_name=path.name,
                text=part_text, part=part_no,
            ))
    return chunks


def load_all(policy_dir: Path = config.POLICY_DIR) -> list[Chunk]:
    pdfs = sorted(policy_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {policy_dir}")
    chunks: list[Chunk] = []
    for pdf in pdfs:
        chunks.extend(parse_pdf(pdf))
    return chunks
