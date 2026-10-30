from vectordb.store import ChromaStore
from retrieval.bm25_search import BM25CodeSearch

store = ChromaStore(
    persist_path="data/chroma_db",
    collection_name="code_chunks",
    reset=False,
)

search = BM25CodeSearch(store.collection)

results = search.search(
    "HTTPAdapter handle HTTP connections",
    n_results=5,
)

print("\nBM25 SEARCH RESULTS")
print("-" * 50)

for rank, result in enumerate(results, start=1):
    print(f"\nRank: {rank}")
    print(f"Score: {result['bm25_score']:.3f}")
    print(f"Name: {result['metadata'].get('name', '')}")
    print(f"File: {result['metadata'].get('file', '')}")