
from typing import Any

from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retriever import HybridRetriever
from app.services.reranker import DocumentReranker
from app.services.llm_service import GeminiGenerationService


class RAGPipeline:

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
        retriever: HybridRetriever | None = None,
        reranker: DocumentReranker | None = None,
        llm_service: GeminiGenerationService | None = None,
    ):

        print("Initializing FinBase RAG Pipeline...")

        # Step 1: Initialize embedding service
        self.embedding_service = (
            embedding_service or EmbeddingService()
        )

        # Step 2: Initialize vector store
        self.vector_store = (
            vector_store or VectorStore()
        )

        # Step 3: Initialize hybrid retriever
        self.retriever = (
            retriever
            or HybridRetriever(
                embedding_service=self.embedding_service,
                vector_store=self.vector_store,
                candidate_k=15
            )
        )

        # Step 4: Initialize cross-encoder reranker
        self.reranker = (
            reranker or DocumentReranker()
        )

        # Step 5: Initialize Gemini generation service
        self.llm_service = (
            llm_service or GeminiGenerationService()
        )

        print("FinBase RAG Pipeline initialized successfully!")

    def ask(
        self,
        query: str,
        retrieval_k: int = 15,
        final_k: int = 5
    ) -> dict[str, Any]:

        if not query or not query.strip():
            raise ValueError("Question cannot be empty.")

        if retrieval_k <= 0 or final_k <= 0:
            raise ValueError("Retrieval and final k must be positive.")

        query = query.strip()

        # --------------------------------------------------
        # STEP 1: HYBRID RETRIEVAL
        # --------------------------------------------------

        print("\n[1/3] Performing hybrid retrieval...")

        candidates = self.retriever.search(
            query=query,
            top_k=retrieval_k
        )

        print("Retrieved candidates:", len(candidates))

        if not candidates:
            return {
                "question": query,
                "answer": self.llm_service.FALLBACK_MESSAGE,
                "answerable": False,
                "sources": [],
                "retrieved_count": 0,
                "reranked_count": 0,
                "model": self.llm_service.model
            }

        # --------------------------------------------------
        # STEP 2: CROSS-ENCODER RERANKING
        # --------------------------------------------------

        print("\n[2/3] Reranking retrieved documents...")

        reranked_documents = self.reranker.rerank(
            query=query,
            candidates=candidates,
            top_k=final_k
        )

        print("\n--- RERANKED DOCUMENT CONTENT ---")

        for index, document in enumerate(reranked_documents, start=1):

            print(f"\nDocument {index}")
            print("Metadata:", document.get("metadata", {}))
            print("Content:", document.get("content", "")[:1500])

        if not reranked_documents:
            return {
                "question": query,
                "answer": self.llm_service.FALLBACK_MESSAGE,
                "answerable": False,
                "sources": [],
                "retrieved_count": len(candidates),
                "reranked_count": 0,
                "model": self.llm_service.model
            }

        # --------------------------------------------------
        # STEP 3: GEMINI GROUNDED GENERATION
        # --------------------------------------------------

        print("\n[3/3] Generating grounded answer using Gemini...")

        generation_result = self.llm_service.generate_answer(
            query=query,
            documents=reranked_documents
        )

        # --------------------------------------------------
        # STEP 4: FINAL RESPONSE
        # --------------------------------------------------

        return {
            "question": query,
            "answer": generation_result["answer"],
            "answerable": generation_result["answerable"],
            "sources": generation_result["sources"],
            "retrieved_count": len(candidates),
            "reranked_count": len(reranked_documents),
            "model": generation_result["model"]
        }
