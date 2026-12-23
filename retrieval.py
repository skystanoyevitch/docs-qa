# retrieval.py: find the chunks whose meaning is closest to a question
import numpy as np

from chunker import Chunk

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # 3a: from the model card, space at the end


# 3b
def load_chunks(path):
    """Read chunks.jsonl back into a list of Chunk objects, in file order."""
    with open(path, encoding="utf-8") as f:          # the file closes itself when this block ends
        return [Chunk.model_validate_json(line)       # one JSON line in, one Chunk out
                for line in f
                if line.strip()]                      # skip blank lines


# 3c
def cosine_scores(query_vector, matrix):
    """One cosine similarity per row of matrix: dot product divided by both lengths."""
    dots = matrix @ query_vector                      # one dot product per row, shape (number_of_chunks,)
    row_lengths = np.linalg.norm(matrix, axis=1)      # axis=1: one length per row
    query_length = np.linalg.norm(query_vector)       # one number
    return dots / (row_lengths * query_length)        # divides position by position


# 3d
def top_k(scores, k):
    """Positions of the k highest scores, highest first, as plain ints."""
    order = np.argsort(scores)[::-1]                  # argsort sorts low to high, [::-1] flips it
    return [int(i) for i in order[:k]]                # [:k] is safe when k is bigger than the list


# 3e
def search(question, model, matrix, chunks, k=5):
    """Embed the question, score every chunk, return the k best as (chunk, score) pairs."""
    query_vector = model.encode(QUERY_PREFIX + question, normalize_embeddings=True)  # prefix on questions only
    scores = cosine_scores(query_vector, matrix)
    return [(chunks[i], float(scores[i])) for i in top_k(scores, k)]  # row i of the matrix is chunk i