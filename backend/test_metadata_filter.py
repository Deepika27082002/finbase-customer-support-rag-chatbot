
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retriever import HybridRetriever


def test_metadata_filter():

    queries = [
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
        candidate_k=15
    )

    for query in queries:

        print("\n" + "=" * 70)
        print("QUERY:", query)

        results = retriever.search(
            query=query,
            top_k=5
        )

        print("Results returned:", len(results))

        for rank, result in enumerate(results, start=1):

            metadata = result["metadata"]

            print(f"\nRank: {rank}")
            print("Category:", metadata.get("category"))
            print("Source:", metadata.get("source"))
            print("Page:", metadata.get("page"))
            print("Content:", result["content"][:250])


if __name__ == "__main__":
    test_metadata_filter()
