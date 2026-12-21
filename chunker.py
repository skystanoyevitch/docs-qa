# chunker.py: split Markdown docs into small, self-describing chunks
import re
from pathlib import Path

from pydantic import BaseModel

HEADING = re.compile(r"^(#{1,6}) (.+)$")      # "## Check it { #check-it }"
ANCHOR = re.compile(r"\s*\{\s*#[^}]*\}\s*$")  # " { #check-it }" at the end of a heading


class Chunk(BaseModel):
    id: str              # "tutorial/first-steps.md#3"
    source: str          # "tutorial/first-steps.md"
    headings: list[str]  # ["First Steps", "Check it"]
    text: str            # breadcrumb line, blank line, then the content


def clean_heading(line):
    """'## First Steps { #first-steps }' -> 'First Steps'"""
    text = line.lstrip("#").strip()
    return ANCHOR.sub("", text).strip()


def split_sections(markdown):
    """Return [(heading_path, body), ...], one per section that has text in it."""
    sections = []
    path = []           # the headings we're currently under
    body = []           # lines of the current section
    in_code = False

    def finish():
        text = "\n".join(body).strip()
        if text:
            sections.append((list(path), text))

    for line in markdown.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        match = None if in_code else HEADING.match(line)
        if match:
            finish()
            level = len(match.group(1))
            path = path[: level - 1] + [clean_heading(line)]  # a ## drops everything at ## and deeper
            body = []
        else:
            body.append(line)
    finish()
    return sections


def paragraphs(text):
    """Split on blank lines, but never inside a ``` code block."""
    result, current, in_code = [], [], False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if line.strip() == "" and not in_code:
            if current:
                result.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        result.append("\n".join(current))
    return result


def split_long(text, max_chars, overlap=1):
    """Pack paragraphs into pieces of at most max_chars, repeating `overlap` paragraphs between pieces."""
    pieces, current = [], []
    for paragraph in paragraphs(text):
        if current and len("\n\n".join(current + [paragraph])) > max_chars:
            pieces.append("\n\n".join(current))
            carried = current[-overlap:] if overlap else []
            current = carried + [paragraph]
            if len("\n\n".join(current)) > max_chars:  # the carried paragraph doesn't fit: drop it
                current = [paragraph]
        else:
            current.append(paragraph)
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def chunk_file(path, root, max_chars=1500):
    source = Path(path).relative_to(root).as_posix()  # "tutorial/first-steps.md"
    chunks = []
    for headings, body in split_sections(Path(path).read_text(encoding="utf-8")):
        breadcrumb = " > ".join(headings)
        for piece in split_long(body, max_chars):
            text = f"{breadcrumb}\n\n{piece}" if breadcrumb else piece
            chunks.append(Chunk(id=f"{source}#{len(chunks)}", source=source, headings=headings, text=text))
    return chunks