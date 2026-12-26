import json
from pathlib import Path

from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retriever import HybridRetriever

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BASE_DIR / "evaluation" / "evaluation_dataset.json"
K_VALUES = [1, 3, 5, 10, 15]


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def get_unique_pages(results):
    unique_pages = []
    seen = set()

    for result in results:
        metadata = result.get("metadata", {})
        source = metadata.get("source")
        page = metadata.get("page")

        if source is None or page is None:
            continue

        page_key = (source, int(page))

        if page_key not in seen:
            seen.add(page_key)
            unique_pages.append(page_key)

    return unique_pages


def evaluate_query(retriever, test_case):
    question = test_case["question"]

    relevant_pages = {
        (doc["source"], int(doc["page"]))
        for doc in test_case["relevant_documents"]
    }

    results = retriever.search(query=question, top_k=max(K_VALUES))
    ranked_pages = get_unique_pages(results)

    first_relevant_rank = next(
        (
            rank
            for rank, page in enumerate(ranked_pages, start=1)
            if page in relevant_pages
        ),
        None
    )

    metrics = {}

    for k in K_VALUES:
        top_k_pages = ranked_pages[:k]

        relevant_found = sum(
            1 for page in top_k_pages if page in relevant_pages
        )

        metrics[f"recall@{k}"] = relevant_found / len(relevant_pages)
        metrics[f"precision@{k}"] = (
            relevant_found / len(top_k_pages) if top_k_pages else 0.0
        )

    metrics["mrr"] = (
        1 / first_relevant_rank if first_relevant_rank else 0.0
    )

    return {
        "id": test_case["id"],
        "category": test_case["category"],
        "question": question,
        "relevant_pages": list(relevant_pages),
        "retrieved_pages": ranked_pages,
        "metrics": metrics
    }


def main():
    print("\n========== RAG RETRIEVAL EVALUATION ==========")

    dataset = load_dataset()
    print("Test questions:", len(dataset))

    embedding_service = EmbeddingService()
    vector_store = VectorStore()

    retriever = HybridRetriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
        candidate_k=15
    )

    all_results = []

    for test_case in dataset:
        print("\n-----------------------------------")
        print("Question ID:", test_case["id"])
        print("Category:", test_case["category"])
        print("Question:", test_case["question"])

        result = evaluate_query(retriever, test_case)
        all_results.append(result)

        for metric, value in result["metrics"].items():
            print(f"{metric}: {value:.3f}")

        print("Top retrieved pages:")
        for rank, page in enumerate(result["retrieved_pages"][:5], start=1):
            print(f"{rank}. {page[0]} - Page {page[1]}")

    print("\n========== FINAL AVERAGE METRICS ==========")

    for k in K_VALUES:
        recall_key = f"recall@{k}"
        precision_key = f"precision@{k}"

        avg_recall = sum(
            result["metrics"][recall_key] for result in all_results
        ) / len(all_results)

        avg_precision = sum(
            result["metrics"][precision_key] for result in all_results
        ) / len(all_results)

        print(f"Recall@{k}: {avg_recall:.3f}")
        print(f"Precision@{k}: {avg_precision:.3f}")

    mean_mrr = sum(
        result["metrics"]["mrr"] for result in all_results
    ) / len(all_results)

    print(f"Mean Reciprocal Rank: {mean_mrr:.3f}")

    output_path = BASE_DIR / "evaluation" / "retrieval_results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)

    print("\nDetailed results saved to:", output_path)


if __name__ == "__main__":
    main()
