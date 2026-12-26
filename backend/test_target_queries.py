
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retriever import HybridRetriever
from app.services.reranker import DocumentReranker


def main():

    print("\n" + "=" * 80)
    print("FINBASE - TARGETED RETRIEVAL TEST")
    print("=" * 80)

    # 1. Load embedding model
    print("\n[1] Loading embedding model...")

    embedding_service = EmbeddingService()

    # 2. Connect to ChromaDB
    print("\n[2] Connecting to ChromaDB...")

    vector_store = VectorStore()

    print("Total indexed documents:",
          vector_store.get_collection_count())

    # 3. Initialize hybrid retriever
    print("\n[3] Initializing Hybrid Retriever...")

    retriever = HybridRetriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
        candidate_k=50
    )

    # 4. Initialize reranker
    print("\n[4] Initializing Cross Encoder...")

    reranker = DocumentReranker()

    # 5. Test queries
    test_queries = [
        "How do I open a savings account?",

        "What are the benefits of FinBase credit cards?",

        "Which FinBase credit card offers cashback and lounge access?"
    ]

    # 6. Execute retrieval
    for query in test_queries:

        print("\n" + "=" * 80)
        print("QUERY:", query)
        print("=" * 80)

        # Hybrid retrieval
        candidates = retriever.search(
            query=query,
            top_k=30
        )

        print("\nHybrid candidates:", len(candidates))

        # Display whether target chunks entered candidate pool
        target_ids = [
            "sample_4.pdf_page_1_chunk_438",
            "sample_3.pdf_page_1_chunk_291",
            "sample_3.pdf_page_2_chunk_292",
            "sample_3.pdf_page_2_chunk_293"
        ]

        retrieved_ids = {
            candidate["id"] for candidate in candidates
        }

        print("\nTARGET CHUNK RECALL CHECK")

        for target_id in target_ids:
            status = (
                "FOUND" if target_id in retrieved_ids
                else "NOT FOUND"
            )
            print(target_id, ":", status)

        # Cross-encoder reranking
        results = reranker.rerank(
            query=query,
            candidates=candidates,
            top_k=5
        )

        print("\nFINAL TOP 5 RESULTS")

        for rank, result in enumerate(results, start=1):

            metadata = result["metadata"]

            print("\nRank:", rank)
            print("Chunk ID:", result["id"])
            print("Source:", metadata.get("source"))
            print("Page:", metadata.get("page"))
            print("Category:", metadata.get("category"))

            print(
                "Cross Encoder Score:",
                round(result["reranker_score"], 4)
            )

            print(
                "Intent Penalty:",
                result["intent_penalty"]
            )

            print(
                "Final Score:",
                round(result["final_score"], 4)
            )

            print("Content:")
            print(result["content"][:600])

    print("\n" + "=" * 80)
    print("ALL TESTS COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
