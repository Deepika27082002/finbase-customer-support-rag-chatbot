
import json
from pathlib import Path

from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retriever import HybridRetriever
from app.services.reranker import DocumentReranker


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


def calculate_metrics(ranked_pages, relevant_pages):
    metrics = {}

    first_relevant_rank = next(
        (
            rank
            for rank, page in enumerate(ranked_pages, start=1)
            if page in relevant_pages
        ),
        None
    )

    for k in K_VALUES:
        top_k_pages = ranked_pages[:k]

        relevant_found = sum(
            1 for page in top_k_pages
            if page in relevant_pages
        )

        metrics[f"recall@{k}"] = (
            relevant_found / len(relevant_pages)
        )

        metrics[f"precision@{k}"] = relevant_found / k

        metrics["mrr"] = (
            1 / first_relevant_rank
            if first_relevant_rank else 0.0
        )

    return metrics


def evaluate_query(retriever, reranker, test_case):
    question = test_case["question"]

    relevant_pages = {
        (doc["source"], int(doc["page"]))
        for doc in test_case["relevant_documents"]
    }

    # Stage 1: Hybrid retrieval
    candidates = retriever.search(
        query=question,
        top_k=15
    )

    hybrid_pages = get_unique_pages(candidates)

    # Stage 2: Cross-encoder reranking
    reranked_candidates = reranker.rerank(
        query=question,
        candidates=candidates,
        top_k=15
    )

    reranked_pages = get_unique_pages(reranked_candidates)

    hybrid_metrics = calculate_metrics(
        hybrid_pages,
        relevant_pages
    )

    reranked_metrics = calculate_metrics(
        reranked_pages,
        relevant_pages
    )

    return {
        "id": test_case["id"],
        "question": question,
        "relevant_pages": list(relevant_pages),
        "hybrid": {
            "retrieved_pages": hybrid_pages,
            "metrics": hybrid_metrics
        },
        "reranked": {
            "retrieved_pages": reranked_pages,
            "metrics": reranked_metrics
        }
    }


def main():
    print("\n========== HYBRID vs RERANKING EVALUATION ==========")

    dataset = load_dataset()
    print("Test questions:", len(dataset))

    embedding_service = EmbeddingService()
    vector_store = VectorStore()

    retriever = HybridRetriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
        candidate_k=15
    )

    reranker = DocumentReranker()

    all_results = []

    for test_case in dataset:
        print("\n-----------------------------------")
        print("Question:", test_case["id"])
        print(test_case["question"])

        result = evaluate_query(
            retriever,
            reranker,
            test_case
        )

        all_results.append(result)

        print("\nHybrid Retrieval:")
        for metric, value in result["hybrid"]["metrics"].items():
            print(f"{metric}: {value:.3f}")

        print("\nAfter Cross-Encoder Reranking:")
        for metric, value in result["reranked"]["metrics"].items():
            print(f"{metric}: {value:.3f}")

        print("\nTop 5 hybrid pages:")
        for rank, page in enumerate(
            result["hybrid"]["retrieved_pages"][:5],
            start=1
        ):
            print(f"{rank}. {page[0]} - Page {page[1]}")

        print("\nTop 5 reranked pages:")
        for rank, page in enumerate(
            result["reranked"]["retrieved_pages"][:5],
            start=1
        ):
            print(f"{rank}. {page[0]} - Page {page[1]}")

    print("\n========== OVERALL COMPARISON ==========")

    for stage in ["hybrid", "reranked"]:
        print(f"\n{stage.upper()}")

        for k in K_VALUES:
            for metric_name in ["recall", "precision"]:
                key = f"{metric_name}@{k}"

                average = sum(
                    result[stage]["metrics"][key]
                    for result in all_results
                ) / len(all_results)

                print(f"Average {key}: {average:.3f}")

        average_mrr = sum(
            result[stage]["metrics"]["mrr"]
            for result in all_results
        ) / len(all_results)

        print(f"Mean Reciprocal Rank: {average_mrr:.3f}")

    output_path = BASE_DIR / "evaluation" / "reranking_results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)

    print("\nDetailed results saved to:", output_path)


if __name__ == "__main__":
    main()
