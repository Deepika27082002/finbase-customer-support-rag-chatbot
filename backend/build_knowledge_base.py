
from app.services.document_loader import load_pdfs
from app.services.preprocessing import preprocess_documents
from app.services.chunking import split_documents
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore


def build_knowledge_base():

    print("\n========== STEP 1: PDF INGESTION ==========")

    documents = load_pdfs("data")

    print("\n========== STEP 2: PREPROCESSING ==========")

    cleaned_documents = preprocess_documents(documents)

    print("\n========== STEP 3: CHUNKING ==========")

    chunks = split_documents(
        cleaned_documents,
        chunk_size=1000,
        chunk_overlap=150
    )

    print("\n========== STEP 4: EMBEDDING GENERATION ==========")

    embedding_service = EmbeddingService()

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    embeddings = embedding_service.generate_embeddings(texts)

    print("Total embeddings generated:", len(embeddings))
    print("Embedding dimensions:", len(embeddings[0]))

    print("\n========== STEP 5: CHROMADB STORAGE ==========")

    vector_store = VectorStore()

    vector_store.add_documents(
        documents=chunks,
        embeddings=embeddings,
        batch_size=100,
        replace_existing=True
    )

    print("\n========== KNOWLEDGE BASE SUMMARY ==========")

    print("PDF pages:", len(documents))
    print("Text chunks:", len(chunks))
    print("Embeddings:", len(embeddings))
    print("Stored vectors:", vector_store.get_collection_count())

    print("\nKnowledge base is ready!")


if __name__ == "__main__":
    build_knowledge_base()
