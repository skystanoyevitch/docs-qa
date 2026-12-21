# test_chunker.py: the spec for chunker.py. Make these pass, one function at a time.
from pathlib import Path

from chunker import Chunk, chunk_file, clean_heading, split_long, split_sections


# ---------- 1. clean_heading ----------

def test_clean_heading_removes_hashes_and_anchor():
    assert clean_heading("## First Steps { #first-steps }") == "First Steps"


def test_clean_heading_without_anchor():
    assert clean_heading("### Check it") == "Check it"


# ---------- 2. split_sections ----------

DOC = """Intro text before any heading.

# First Steps { #first-steps }

Copy that to a file.

## Check it { #check-it }

Open your browser.

```python
# A Pydantic model
class Item(BaseModel):
    name: str
```

### Interactive docs

Go to /docs.

## Recap

Done.
"""


def test_split_sections_heading_paths():
    paths = [headings for headings, body in split_sections(DOC)]
    assert paths == [
        [],
        ["First Steps"],
        ["First Steps", "Check it"],
        ["First Steps", "Check it", "Interactive docs"],
        ["First Steps", "Recap"],  # a new ## replaces the old ## and everything under it
    ]


def test_split_sections_ignores_hash_lines_inside_code():
    sections = split_sections(DOC)
    check_it_body = sections[2][1]
    assert "# A Pydantic model" in check_it_body  # stayed in the body...
    assert all("A Pydantic model" not in headings for headings, _ in sections)  # ...and never became a heading


def test_split_sections_skips_empty_sections():
    doc = "# Title\n\n## Empty\n\n## Full\n\nSome text.\n"
    assert [h for h, _ in split_sections(doc)] == [["Title", "Full"]]


# ---------- 3. split_long ----------

def test_split_long_short_text_is_one_chunk():
    assert split_long("One paragraph.\n\nAnother one.", max_chars=1000) == ["One paragraph.\n\nAnother one."]


def test_split_long_respects_max_chars():
    paragraphs = [f"Paragraph {i} " + "x" * 80 for i in range(20)]
    pieces = split_long("\n\n".join(paragraphs), max_chars=300)
    assert len(pieces) > 1
    assert all(len(piece) <= 300 for piece in pieces)


def test_split_long_overlaps_one_paragraph():
    paragraphs = [f"Paragraph {i} " + "x" * 80 for i in range(20)]
    pieces = split_long("\n\n".join(paragraphs), max_chars=300, overlap=1)
    for previous, current in zip(pieces, pieces[1:]):
        last_paragraph = previous.split("\n\n")[-1]
        assert current.startswith(last_paragraph)  # each piece repeats the last paragraph of the one before


def test_split_long_keeps_code_block_whole():
    code = "```python\nline_one = 1\n\nline_two = 2\n```"  # a blank line INSIDE the code block
    text = "Intro paragraph.\n\n" + code + "\n\nOutro paragraph."
    pieces = split_long(text, max_chars=40, overlap=0)
    assert any(code in piece for piece in pieces)  # the code block was never cut in half


def test_split_long_oversized_paragraph_stays_whole():
    huge = "y" * 500
    assert split_long(huge, max_chars=100) == [huge]  # too big, but cutting mid-sentence is worse


# ---------- 4. chunk_file ----------

def test_chunk_file_builds_chunks(tmp_path):
    root = tmp_path / "docs"
    (root / "tutorial").mkdir(parents=True)
    (root / "tutorial" / "first-steps.md").write_text(DOC, encoding="utf-8")

    chunks = chunk_file(root / "tutorial" / "first-steps.md", root=root, max_chars=1500)

    assert all(isinstance(chunk, Chunk) for chunk in chunks)
    assert [chunk.id for chunk in chunks][:2] == ["tutorial/first-steps.md#0", "tutorial/first-steps.md#1"]
    assert all(chunk.source == "tutorial/first-steps.md" for chunk in chunks)

    recap = [chunk for chunk in chunks if chunk.headings == ["First Steps", "Recap"]][0]
    assert recap.text.startswith("First Steps > Recap\n\n")  # the breadcrumb travels with the text
    assert "Done." in recap.text