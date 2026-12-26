
from app.services.vector_store import VectorStore

vector_store = VectorStore()

# Get all stored text chunks and their metadata
data = vector_store.collection.get(
    where={"source": "sample_1.pdf"},
    include=["documents", "metadatas"]
)

keywords = [
    "minimum deposit",
    "minimum amount",
    "₹1,000",
    "1000",
    "fixed deposit tenures"
]

print("Total chunks in sample_1.pdf:", len(data["documents"]))

for text, metadata in zip(data["documents"], data["metadatas"]):
    content_lower = text.lower()

    if any(keyword.lower() in content_lower for keyword in keywords):
        print("\n" + "=" * 70)
        print("PAGE:", metadata.get("page"))
        print("CHUNK:", metadata.get("chunk_index"))
        print("CONTENT:")
        print(text)
