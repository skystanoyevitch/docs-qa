# eval_retrieval.py: score search against your test questions
import json

import numpy as np
from sentence_transformers import SentenceTransformer

from metrics import first_relevant_rank, mrr, recall_at_k
from retrieval import MODEL_NAME, load_chunks, search

K_VALUES = [1, 3, 5, 10]

with open("retrieval_questions.json", encoding="utf-8") as f:
    questions = json.load(f)

chunks = load_chunks("chunks.jsonl")
index = np.load("index.npz")
if list(index["ids"]) != [chunk.id for chunk in chunks]:
    raise SystemExit("index.npz doesn't match chunks.jsonl. Run build_index.py again.")
model = SentenceTransformer(MODEL_NAME)

ranks = []
for item in questions:
    results = search(item["question"], model, index["vectors"], chunks, k=max(K_VALUES))
    rank = first_relevant_rank([chunk.source for chunk, score in results], item["relevant"])
    ranks.append(rank)
    print(f"{'miss' if rank is None else rank:>4}  {item['question']}")

print(f"\n{len(questions)} questions, {len(chunks)} chunks")
for k in K_VALUES:
    print(f"recall@{k:<3}{recall_at_k(ranks, k):.2f}")
print(f"MRR@{max(K_VALUES):<6}{mrr(ranks):.2f}")