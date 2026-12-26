
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore


def test_retrieval():

    # Initialize embedding model
    embedding_service = EmbeddingService()

    # Connect to existing ChromaDB collection
    vector_store = VectorStore()

    # Customer question
    query = "What is the minimum deposit amount for a fixed deposit?"

    print("\nCustomer question:")
    print(query)

    # Convert question into embedding
    query_embedding = (
        embedding_service.generate_query_embedding(query)
    )

    # Retrieve top 5 relevant chunks
    results = vector_store.search(
        query_embedding=query_embedding,
        top_k=5
    )

    print("\n========== RETRIEVED RESULTS ==========")

    for index, (text, metadata, distance) in enumerate(
        zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ),
        start=1
    ):

        print(f"\nResult {index}")

        print("Source:", metadata["source"])
        print("Page:", metadata["page"])
        print("Category:", metadata["category"])
        print("Distance:", distance)

        print("\nRetrieved text:")
        print(text[:500])

        print("-" * 60)


if __name__ == "__main__":
    test_retrieval()
