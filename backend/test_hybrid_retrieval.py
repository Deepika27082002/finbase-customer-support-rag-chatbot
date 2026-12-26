
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retriever import HybridRetriever


def test_hybrid_retrieval():

    embedding_service = EmbeddingService()
    vector_store = VectorStore()

    retriever = HybridRetriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
        candidate_k=15,
        rrf_constant=60
    )

    query = "What is the minimum deposit amount for a fixed deposit?"

    print("\nCustomer question:")
    print(query)

    results = retriever.search(
        query=query,
        top_k=5
    )

    print("\n========== HYBRID SEARCH RESULTS ==========")

    for rank, result in enumerate(results, start=1):

        metadata = result["metadata"]

        print(f"\nResult {rank}")
        print("Source:", metadata.get("source"))
        print("Page:", metadata.get("page"))
        print("Category:", metadata.get("category"))

        print("RRF Score:", round(result["rrf_score"], 5))
        print("Semantic Distance:", result["semantic_distance"])
        print("BM25 Score:", round(result["bm25_score"], 4))

        print("\nRetrieved content:")
        print(result["content"][:700])

        print("-" * 70)


if __name__ == "__main__":
    test_hybrid_retrieval()
