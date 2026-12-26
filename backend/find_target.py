
from app.services.vector_store import VectorStore

vector_store = VectorStore()

data = vector_store.collection.get(
    where={"source": "sample_1.pdf"},
    include=["documents", "metadatas"]
)

print("Total FD chunks:", len(data["documents"]))

for content, metadata in zip(
    data["documents"], data["metadatas"]
):
    text = content.lower()

    if "minimum deposit" in text or "fixed deposit tenures" in text:
        print("\n" + "=" * 70)
        print("PAGE:", metadata.get("page"))
        print("CHUNK:", metadata.get("chunk_index"))
        print("CONTENT:")
        print(content)
