
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retriever import HybridRetriever
from app.services.reranker import DocumentReranker


def test_multiple_queries():

    queries = [
        "What is the minimum deposit amount for a fixed deposit?",
        "What is the maximum amount I can deposit in a fixed deposit?",
        "What are the available fixed deposit tenures?",
        "What interest rate is offered to senior citizens?",
        "What happens if I withdraw my fixed deposit early?"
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

        candidates = retriever.search(
            query=query,
            top_k=30
        )

        results = reranker.rerank(
            query=query,
            candidates=candidates,
            top_k=3
        )

        for rank, result in enumerate(results, start=1):

            metadata = result["metadata"]

            print(f"\nRank: {rank}")
            print("Source:", metadata.get("source"))
            print("Page:", metadata.get("page"))
            print("Original score:", round(
                result["reranker_score"], 4
            ))
            print("Intent penalty:", result["intent_penalty"])
            print("Final score:", round(
                result["final_score"], 4
            ))
            print("Content:", result["content"][:400])


if __name__ == "__main__":
    test_multiple_queries()
