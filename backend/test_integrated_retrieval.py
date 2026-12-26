
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retriever import HybridRetriever
from app.services.reranker import DocumentReranker


def test_integrated_retrieval():

    queries = [
        "What is the minimum deposit amount for a fixed deposit?",
        "What is the maximum amount I can deposit in a fixed deposit?",
        "What are the available fixed deposit tenures?",
        "How can I make a UPI payment?",
        "What are the benefits of credit cards?",
        "How do I open a savings account?",
        "What are the personal loan repayment tenures?",
        "How can I protect my account?"
    ]

    embedding_service = EmbeddingService()
    vector_store = VectorStore()

    retriever = HybridRetriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
        candidate_k=50
    )

    reranker = DocumentReranker()

    for query in queries:

        print("\n" + "=" * 80)
        print("QUERY:", query)

        # Step 1: Metadata-aware hybrid retrieval
        candidates = retriever.search(
            query=query,
            top_k=30
        )

        print("Candidates retrieved:", len(candidates))

        # Step 2: Cross-encoder + intent adjustment
        results = reranker.rerank(
            query=query,
            candidates=candidates,
            top_k=3
        )

        # Step 3: Display final results
        print("\nFINAL RERANKED RESULTS")

        for rank, result in enumerate(results, start=1):

            metadata = result["metadata"]

            print(f"\nRank: {rank}")
            print("Category:", metadata.get("category"))
            print("Source:", metadata.get("source"))
            print("Page:", metadata.get("page"))

            print(
                "Cross-encoder score:",
                round(result["reranker_score"], 4)
            )

            print(
                "Intent penalty:",
                result["intent_penalty"]
            )

            print(
                "Final score:",
                round(result["final_score"], 4)
            )

            print("Content:")
            print(result["content"][:450])


if __name__ == "__main__":
    test_integrated_retrieval()
