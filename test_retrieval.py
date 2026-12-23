# test_retrieval.py: the spec for retrieval.py. Make these pass, one function at a time.
import numpy as np
import pytest

from chunker import Chunk
from retrieval import QUERY_PREFIX, cosine_scores, load_chunks, search, top_k


def make_chunk(n):
    return Chunk(id=f"page.md#{n}", source="page.md", headings=["Page"], text=f"Page\n\nchunk {n}")


class FakeModel:
    """Stands in for SentenceTransformer in tests: hand-made vectors, and a record of what it was asked."""

    def __init__(self, vectors):
        self.vectors = vectors  # {"text": [numbers]}
        self.seen = []

    def encode(self, text, normalize_embeddings=False, **kwargs):
        self.seen.append(text)
        vector = np.array(self.vectors[text], dtype=float)
        return vector / np.linalg.norm(vector) if normalize_embeddings else vector


# ---------- 1. load_chunks ----------

def test_load_chunks_reads_every_line(tmp_path):
    path = tmp_path / "chunks.jsonl"
    path.write_text("\n".join(make_chunk(n).model_dump_json() for n in range(3)) + "\n", encoding="utf-8")

    chunks = load_chunks(path)

    assert [chunk.id for chunk in chunks] == ["page.md#0", "page.md#1", "page.md#2"]
    assert all(isinstance(chunk, Chunk) for chunk in chunks)


# ---------- 2. cosine_scores ----------

def test_cosine_scores_hand_worked_example():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    query = np.array([1.0, 0.0])
    # same direction = 1, at right angles = 0, 45 degrees apart = 1/sqrt(2)
    assert cosine_scores(query, matrix) == pytest.approx([1.0, 0.0, 0.7071], abs=1e-4)


def test_cosine_scores_ignores_length():
    matrix = np.array([[3.0, 0.0], [0.5, 0.0]])  # same direction, different lengths
    query = np.array([2.0, 0.0])
    assert cosine_scores(query, matrix) == pytest.approx([1.0, 1.0])


def test_cosine_scores_one_score_per_chunk():
    matrix = np.random.default_rng(0).normal(size=(10, 384))
    query = np.random.default_rng(1).normal(size=384)
    assert cosine_scores(query, matrix).shape == (10,)


# ---------- 3. top_k ----------

def test_top_k_highest_first():
    assert top_k(np.array([0.1, 0.9, 0.5, 0.7]), k=2) == [1, 3]


def test_top_k_when_k_is_bigger_than_the_list():
    assert top_k(np.array([0.2, 0.8, 0.5]), k=10) == [1, 2, 0]


def test_top_k_returns_plain_python_ints():
    assert all(type(i) is int for i in top_k(np.array([0.3, 0.1]), k=2))


# ---------- 4. search ----------

def test_search_finds_the_closest_chunk():
    chunks = [make_chunk(n) for n in range(3)]
    matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    model = FakeModel({QUERY_PREFIX + "my question": [0.1, 0.2, 0.9]})  # points mostly at chunk 2

    results = search("my question", model, matrix, chunks, k=2)

    assert [chunk.id for chunk, score in results] == ["page.md#2", "page.md#1"]
    assert results[0][1] > results[1][1]  # scores come back highest first
    assert all(type(score) is float for _, score in results)


def test_search_adds_the_query_prefix():
    chunks = [make_chunk(0)]
    model = FakeModel({QUERY_PREFIX + "hello": [1.0]})
    search("hello", model, np.array([[1.0]]), chunks, k=1)
    assert model.seen == [QUERY_PREFIX + "hello"]  # the question was embedded WITH the prefix


def test_query_prefix_matches_the_model_card():
    assert QUERY_PREFIX == "Represent this sentence for searching relevant passages: "