
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retriever import HybridRetriever
from app.services.reranker import DocumentReranker


def test_reranking():

    query = "What is the minimum deposit amount for a fixed deposit?"

    embedding_service = EmbeddingService()
    vector_store = VectorStore()

    retriever = HybridRetriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
        candidate_k=50,
        rrf_constant=60
    )

    reranker = DocumentReranker()

    # Step 1: Retrieve 30 candidates
    candidates = retriever.search(
        query=query,
        top_k=30
    )

    print("\nCandidates retrieved:", len(candidates))

    # Step 2: Rerank all 30 candidates
    all_reranked = reranker.rerank(
        query=query,
        candidates=candidates,
        top_k=30
    )

    # Step 3: Find target passage using its content
    target_found = False

    for rank, result in enumerate(all_reranked, start=1):

        metadata = result["metadata"]
        content = result["content"].lower()

        if (
            metadata.get("source") == "sample_1.pdf"
            and metadata.get("page") == 1
            and "minimum deposit" in content
        ):

            hybrid_rank = next(
                (
                    i for i, candidate in enumerate(
                        candidates, start=1
                    )
                    if candidate["id"] == result["id"]
                ),
                "Not found"
            )

            print("\n========== TARGET CHUNK ==========")
            print("Hybrid rank:", hybrid_rank)
            print("Cross-encoder rank:", rank)
            print(
                "Cross-encoder score:",
                result["reranker_score"]
            )
            print("Content:")
            print(result["content"])

            target_found = True
            break

    if not target_found:
        print(
            "\nTarget passage is not present "
            "in the 30 reranked candidates."
        )

    # Step 4: Display top five reranked results
    print("\n========== TOP 5 RERANKED RESULTS ==========")

    for rank, result in enumerate(all_reranked[:5], start=1):

        metadata = result["metadata"]

        print(f"\nResult {rank}")
        print("Source:", metadata.get("source"))
        print("Page:", metadata.get("page"))
        print("Chunk:", metadata.get("chunk_index"))
        print("Original score:", round(result["reranker_score"], 4))
        print("Intent penalty:", result["intent_penalty"])
        print("Final score:", round(result["final_score"], 4))
        print("Content:")
        print(result["content"][:700])
        print("-" * 60)


if __name__ == "__main__":
    test_reranking()
