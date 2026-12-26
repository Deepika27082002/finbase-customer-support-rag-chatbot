from app.services.vector_store import VectorStore

vector_store = VectorStore()

stored_data = vector_store.collection.get(
    include=["documents", "metadatas"]
)

ids = stored_data["ids"]
documents = stored_data["documents"]
metadatas = stored_data["metadatas"]

target_pages = {
    "sample_2.pdf": [1, 2],  # UPI
    "sample_3.pdf": [1, 2],  # Credit cards
    "sample_4.pdf": [1],     # Savings account
}

for source, pages in target_pages.items():
    print("\n" + "=" * 100)
    print("SOURCE:", source)

    for page in pages:
        print("\n" + "-" * 100)
        print("PAGE:", page)

        for chunk_id, document, metadata in zip(ids, documents, metadatas):
            if (
                metadata.get("source") == source
                and int(metadata.get("page", -1)) == page
            ):
                print("\nCHUNK ID:", chunk_id)
                print("CHUNK TYPE:", metadata.get("chunk_type"))
                print("CONTENT:")
                print(document)