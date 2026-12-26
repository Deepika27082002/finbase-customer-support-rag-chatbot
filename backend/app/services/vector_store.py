
from pathlib import Path

import chromadb
from langchain_core.documents import Document


DEFAULT_VECTOR_DIR = (
    Path(__file__).resolve().parents[2] / "vector_store"
)


class VectorStore:
    """
    Stores document chunks and their embeddings in ChromaDB.
    """

    def __init__(
        self,
        persist_directory: str | Path = DEFAULT_VECTOR_DIR,
        collection_name: str = "finbase_knowledge_base"
    ):

        self.persist_directory = Path(persist_directory)

        self.persist_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        # Create persistent ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

        # Create or access the collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        print("ChromaDB initialized successfully!")

    def add_documents(
        self,
        documents: list[Document],
        embeddings: list[list[float]],
        batch_size: int = 100,
        replace_existing: bool = True
    ):
        """
        Store text chunks, vectors, and metadata.
        """

        if len(documents) != len(embeddings):
            raise ValueError(
                "Number of documents and embeddings must match."
            )

        if not documents:
            print("No documents to store.")
            return

        # Remove old records when rebuilding the knowledge base
        if replace_existing:
            existing = self.collection.get()

            if existing["ids"]:
                self.collection.delete(
                    ids=existing["ids"]
                )

        # Process records in batches
        for start in range(0, len(documents), batch_size):

            end = start + batch_size

            batch_documents = documents[start:end]
            batch_embeddings = embeddings[start:end]

            ids = [
                f"{doc.metadata['source']}_"
                f"page_{doc.metadata['page']}_"
                f"chunk_{doc.metadata['chunk_index']}"
                for doc in batch_documents
            ]

            texts = [
                doc.page_content
                for doc in batch_documents
            ]

            metadatas = [
                doc.metadata
                for doc in batch_documents
            ]

            self.collection.add(
                ids=ids,
                documents=texts,
                embeddings=batch_embeddings,
                metadatas=metadatas
            )

            print(
                f"Stored chunks {start + 1} to "
                f"{min(end, len(documents))}"
            )

        print("\nKnowledge base created successfully!")

        print(
            "Total stored chunks:",
            self.collection.count()
        )
    def search(
    self,
    query_embedding: list[float],
    top_k: int = 5
) -> dict:

        count = self.collection.count()

        if count == 0:
            raise ValueError("The knowledge base is empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"]
        )
    

    def get_collection_count(self) -> int:
        return self.collection.count()
