# build_chunks.py: run chunker.py over the whole docs folder and save the result
import argparse
import random
import statistics
from pathlib import Path

from chunker import chunk_file

SKIP = {"release-notes.md", "_llm-test.md"}  # a changelog and a test page: not documentation
SKIP_DIRS = {"reference"}                     # auto-generated API reference stubs

parser = argparse.ArgumentParser(description="Chunk every Markdown file in a docs folder.")
parser.add_argument("docs", help="e.g. fastapi-src/docs/en/docs")
parser.add_argument("--max-chars", type=int, default=1500)
args = parser.parse_args()

root = Path(args.docs)
files = [
    path for path in sorted(root.rglob("*.md"))
    if path.name not in SKIP and path.relative_to(root).parts[0] not in SKIP_DIRS
]

chunks = [chunk for path in files for chunk in chunk_file(path, root=root, max_chars=args.max_chars)]

with open("chunks.jsonl", "w", encoding="utf-8") as out:
    for chunk in chunks:
        out.write(chunk.model_dump_json() + "\n")  # one JSON object per line

sizes = [len(chunk.text) for chunk in chunks]
print(f"{len(files)} files -> {len(chunks)} chunks, saved to chunks.jsonl")
print(f"chunk size in characters: median {statistics.median(sizes):.0f}, max {max(sizes)}")
print(f"chunks over {args.max_chars} characters: {sum(size > args.max_chars for size in sizes)}")

random.seed(7)
for chunk in random.sample(chunks, 2):
    print(f"\n----- {chunk.id} -----\n{chunk.text[:400]}")