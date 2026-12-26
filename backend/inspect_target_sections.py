from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retriever import HybridRetriever


queries = [
    "UPI payment process steps",
    "credit card benefits and features",
    "steps to open a savings account",
    "personal loan repayment tenure",
    "account protection and security measures",
    "fixed deposit tenure options"
]


def inspect_sections():

    embedding_service = EmbeddingService()
    vector_store = VectorStore()

    retriever = HybridRetriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
        candidate_k=50
    )

    for query in queries:

        print("\n" + "=" * 80)
        print("QUERY:", query)

        results = retriever.search(
            query=query,
            top_k=5
        )

        for rank, result in enumerate(results, start=1):

            metadata = result["metadata"]

            print(f"\nRank: {rank}")
            print("Source:", metadata.get("source"))
            print("Page:", metadata.get("page"))
            print("Category:", metadata.get("category"))
            print("Content:")
            print(result["content"][:700])


if __name__ == "__main__":
    inspect_sections()