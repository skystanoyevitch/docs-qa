# build_index.py: embed every chunk once and save the vectors to index.npz
import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval import MODEL_NAME, load_chunks

chunks = load_chunks("chunks.jsonl")
print(f"Loaded {len(chunks)} chunks. Loading {MODEL_NAME} (downloads the first time)...")
model = SentenceTransformer(MODEL_NAME)

vectors = model.encode(
    [chunk.text for chunk in chunks],  # chunks get NO prefix. Only questions do.
    batch_size=32,
    normalize_embeddings=True,         # every vector gets length 1
    show_progress_bar=True,
)

np.savez("index.npz", vectors=vectors, ids=np.array([chunk.id for chunk in chunks]))
print(f"Saved {vectors.shape[0]} vectors of {vectors.shape[1]} numbers each to index.npz")