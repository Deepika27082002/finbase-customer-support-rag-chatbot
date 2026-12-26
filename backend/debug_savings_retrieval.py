
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retriever import HybridRetriever
from app.services.reranker import DocumentReranker


query = "How do I open a savings account?"

embedding_service = EmbeddingService()
vector_store = VectorStore()

retriever = HybridRetriever(
    embedding_service=embedding_service,
    vector_store=vector_store,
    candidate_k=50
)

reranker = DocumentReranker()

# Retrieve the original candidate pool.
candidates = retriever.search(
    query=query,
    top_k=30
)

print("\nORIGINAL RETRIEVED CANDIDATES")

for rank, candidate in enumerate(candidates, start=1):

    content = candidate["content"]

    print("\nRank:", rank)
    print("Source:", candidate["metadata"]["source"])
    print("Page:", candidate["metadata"]["page"])
    print("Content:", content[:350])


# Apply deduplication.
unique_candidates = reranker.remove_duplicate_candidates(
    candidates
)

# Calculate cross-encoder scores.
pairs = [
    (query, candidate["content"])
    for candidate in unique_candidates
]

scores = reranker.model.predict(pairs)

ranked = []

for candidate, score in zip(unique_candidates, scores):

    ranked.append({
        "score": float(score),
        "page": candidate["metadata"]["page"],
        "content": candidate["content"]
    })

ranked.sort(
    key=lambda item: item["score"],
    reverse=True
)

print("\nFINAL CROSS-ENCODER RANKING")

for rank, result in enumerate(ranked, start=1):

    print("\nRank:", rank)
    print("Page:", result["page"])
    print("Score:", result["score"])
    print("Content:", result["content"][:500])
