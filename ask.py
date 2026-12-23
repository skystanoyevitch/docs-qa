# ask.py: ask a question, see the 5 chunks closest to it
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval import MODEL_NAME, load_chunks, search

chunks = load_chunks("chunks.jsonl")
index = np.load("index.npz")
if list(index["ids"]) != [chunk.id for chunk in chunks]:
    raise SystemExit("index.npz doesn't match chunks.jsonl. Run build_index.py again.")

model = SentenceTransformer(MODEL_NAME)
question = " ".join(sys.argv[1:]) or input("Question: ")

for rank, (chunk, score) in enumerate(search(question, model, index["vectors"], chunks), start=1):
    print(f"{rank}. {score:.3f}  {chunk.id}")
    print(f"   {chunk.text.splitlines()[0]}")