# test_metrics.py: the spec for metrics.py. Make these pass, one function at a time.
import pytest

from metrics import first_relevant_rank, recall_at_k, mrr


# ---------- 1. first_relevant_rank ----------

def test_rank_of_first_relevant_result():
    sources = ["tutorial/body.md", "tutorial/cors.md", "tutorial/cors.md"]
    assert first_relevant_rank(sources, ["tutorial/cors.md"]) == 2  # ranks start at 1, not 0


def test_rank_is_none_when_nothing_relevant_came_back():
    assert first_relevant_rank(["a.md", "b.md"], ["c.md"]) is None


def test_any_of_several_relevant_files_counts():
    sources = ["a.md", "b.md", "c.md"]
    assert first_relevant_rank(sources, ["c.md", "b.md"]) == 2  # the first one found, whichever it is


def test_rank_counts_chunks_not_files():
    sources = ["a.md", "a.md", "a.md", "b.md"]  # three chunks from the same wrong file
    assert first_relevant_rank(sources, ["b.md"]) == 4


# ---------- 2. recall_at_k ----------

RANKS = [1, 3, None, 2]  # four questions: found at rank 1, rank 3, not found, rank 2


def test_recall_at_1():
    assert recall_at_k(RANKS, k=1) == 0.25  # only the first question


def test_recall_at_3():
    assert recall_at_k(RANKS, k=3) == 0.75  # rank 3 counts: "within the top 3" includes 3


def test_recall_misses_never_count():
    assert recall_at_k(RANKS, k=100) == 0.75  # None is a miss at every k


# ---------- 3. mrr ----------

def test_mrr_pinecone_example():
    assert mrr([2, 1, 5]) == pytest.approx(0.5667, abs=1e-4)  # (1/2 + 1/1 + 1/5) / 3


def test_mrr_counts_a_miss_as_zero():
    assert mrr([1, None]) == 0.5  # (1/1 + 0) / 2