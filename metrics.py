def first_relevant_rank(sources, relevant):
    for index,  source in enumerate(sources, start=1):
        if source in relevant:
            return index
    return None


def recall_at_k(ranks, k):
    count = sum(1 for rank in ranks if rank is not None and rank <= k)
    return count  / len(ranks)

# def mrr(ranks):
#     for rank in ranks:
#         if rank is not None and rank > 0:
#             found = rank / 1
#             return found
#         if rank is None:
#             misses = 0
#             return misses
#         return rank / len(ranks)

def mrr(ranks):
    average_mrr =  sum((1 / rank if rank is not None and rank  > 0 else 0) for rank in ranks )
    return average_mrr / len(ranks)

# total = sum((1 / r if r is not None and r > 0 else 0) for r in ranks)

        




# Add up 1 / rank for every rank that isn't None. Misses add nothing, which is the same as adding 0.
# Divide by len(ranks), all the questions, not only the ones that were found.
# Run uv run pytest -v -k mrr, then the whole file. You want 9 passed
