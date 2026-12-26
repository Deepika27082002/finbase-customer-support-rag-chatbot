
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retriever import tokenize

QUERY = "What is the minimum deposit amount for a fixed deposit?"

embedding_service = EmbeddingService()
vector_store = VectorStore()

# Load all stored chunks
data = vector_store.collection.get(
    include=["documents", "metadatas"]
)

documents = data["documents"]
metadatas = data["metadatas"]
ids = data["ids"]

print("Total chunks:", len(documents))

# Find the exact chunk identified in our earlier inspection
# Find target chunk using its actual content
target_index = None

for index, (metadata, content) in enumerate(
    zip(metadatas, documents)
):
    if (
        metadata.get("source") == "sample_1.pdf"
        and metadata.get("page") == 1
        and "minimum deposit" in content.lower()
    ):
        target_index = index
        break

if target_index is None:
    print("Target chunk not found!")
    raise SystemExit

target_id = ids[target_index]

print("\n========== TARGET CHUNK ==========")
print("ID:", target_id)
print("Metadata:", metadatas[target_index])
print("Content:")
print(documents[target_index])

# ---------------------------------------
# BM25 ranking
# ---------------------------------------

from rank_bm25 import BM25Okapi

bm25 = BM25Okapi([
    tokenize(document) for document in documents
])

scores = bm25.get_scores(tokenize(QUERY))

bm25_ranking = sorted(
    range(len(scores)),
    key=lambda i: scores[i],
    reverse=True
)

bm25_rank = bm25_ranking.index(target_index) + 1

print("\n========== BM25 DIAGNOSTICS ==========")
print("Target BM25 rank:", bm25_rank)
print("Target BM25 score:", scores[target_index])

print("\n========== TOP 5 BM25 RESULTS ==========")

for rank, index in enumerate(bm25_ranking[:5], start=1):

    print(f"\nRank: {rank}")
    print("Source:", metadatas[index].get("source"))
    print("Page:", metadatas[index].get("page"))
    print("Chunk:", metadatas[index].get("chunk_index"))
    print("BM25 Score:", round(float(scores[index]), 4))

    print("Content:")
    print(documents[index][:1200])

    print("-" * 70) 
    
print("\n========== TARGET PASSAGE ==========")
print("Target BM25 rank:", bm25_rank)
print(documents[target_index])

# ---------------------------------------
# Semantic ranking
# ---------------------------------------

query_embedding = (
    embedding_service.generate_query_embedding(QUERY)
)

semantic_results = vector_store.collection.query(
    query_embeddings=[query_embedding],
    n_results=30,
    include=["documents", "metadatas", "distances"]
)

semantic_ids = semantic_results["ids"][0]

if target_id in semantic_ids:
    semantic_rank = semantic_ids.index(target_id) + 1
else:
    semantic_rank = "Outside top 30"

print("\n========== SEMANTIC DIAGNOSTICS ==========")
print("Target semantic rank:", semantic_rank)

print("\nTarget chunk ID:", target_id)
print("Target chunk content preview:")
print(documents[target_index][:1000])
