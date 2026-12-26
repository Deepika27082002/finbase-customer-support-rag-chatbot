
from collections import Counter

from app.services.vector_store import VectorStore


def check_duplicates():

    vector_store = VectorStore()

    stored_data = vector_store.collection.get(
        include=["documents", "metadatas"]
    )

    documents = stored_data["documents"]

    # Count exact duplicate document text
    document_counts = Counter(documents)

    duplicates = {
        content: count
        for content, count in document_counts.items()
        if count > 1
    }

    print("\n========== DUPLICATE ANALYSIS ==========")

    print("Total chunks:", len(documents))
    print("Unique chunks:", len(document_counts))
    print("Duplicate text groups:", len(duplicates))

    print("\n========== SAMPLE DUPLICATES ==========")

    for index, (content, count) in enumerate(
        duplicates.items(), start=1
    ):

        print(f"\nDuplicate group {index}")
        print("Occurrences:", count)
        print("Content:")
        print(content[:500])

        if index == 5:
            break


if __name__ == "__main__":
    check_duplicates()
