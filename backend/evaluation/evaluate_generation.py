
import json
import re
from pathlib import Path
from typing import Any

from app.services.rag_pipeline import RAGPipeline


# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

BACKEND_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    BACKEND_DIR / "evaluation" / "generation_evaluation_dataset.json"
)

RESULTS_PATH = (
    BACKEND_DIR / "evaluation" / "generation_results.json"
)


# --------------------------------------------------
# 2. Load evaluation dataset
# --------------------------------------------------

def load_dataset() -> list[dict[str, Any]]:
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# 3. Normalize text for fact matching
# --------------------------------------------------

def normalize_text(text: str) -> str:
    """
    Normalize text to make matching less sensitive
    to punctuation, capitalization and whitespace.
    """

    text = text.lower()

    # Normalize decimal percentages: 2.0% -> 2%
    text = re.sub(
        r"(\d+)\.0%",
        r"\1%",
        text
    )

    # Remove commas inside numbers: 1,000 -> 1000
    text = re.sub(
        r"(?<=\d),(?=\d)",
        "",
        text
    )

    # Normalize punctuation and whitespace
    text = re.sub(r"[^\w₹%]+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --------------------------------------------------
# 4. Evaluate expected facts
# --------------------------------------------------

def evaluate_facts(
    answer: str,
    expected_facts: list
) -> dict:

    if not expected_facts:
        return {
            "matched": 0,
            "total": 0,
            "score": None,
            "matched_facts": [],
            "missing_facts": []
        }

    normalized_answer = normalize_text(answer)

    matched_facts = []
    missing_facts = []

    for fact in expected_facts:

        # Support both old string format and new dictionary format
        if isinstance(fact, str):
            fact_text = fact
            variants = []

        else:
            fact_text = fact["text"]
            variants = fact.get("variants", [])

        accepted_phrases = [fact_text] + variants

        matched = any(
            normalize_text(phrase) in normalized_answer
            for phrase in accepted_phrases
        )

        if matched:
            matched_facts.append(fact_text)
        else:
            missing_facts.append(fact_text)

    score = len(matched_facts) / len(expected_facts)

    return {
        "matched": len(matched_facts),
        "total": len(expected_facts),
        "score": round(score, 3),
        "matched_facts": matched_facts,
        "missing_facts": missing_facts
    }


# --------------------------------------------------
# 5. Evaluate source accuracy
# --------------------------------------------------

def evaluate_sources(
    actual_sources: list[dict],
    expected_sources: list[dict]
) -> dict:

    if not expected_sources:
        return {
            "correct": None,
            "matched_sources": [],
            "missing_sources": []
        }

    actual_pages = {
        (source["source"], int(source["page"]))
        for source in actual_sources
    }

    expected_pages = {
        (source["source"], int(source["page"]))
        for source in expected_sources
    }

    matched = actual_pages.intersection(expected_pages)
    missing = expected_pages.difference(actual_pages)

    return {
        "correct": len(matched) == len(expected_pages),
        "matched_sources": [
            {"source": source, "page": page}
            for source, page in sorted(matched)
        ],
        "missing_sources": [
            {"source": source, "page": page}
            for source, page in sorted(missing)
        ]
    }


# --------------------------------------------------
# 6. Evaluate one question
# --------------------------------------------------

def evaluate_question(
    pipeline: RAGPipeline,
    item: dict
) -> dict:

    print("\n" + "=" * 65)
    print("Question ID:", item["id"])
    print("Question:", item["question"])

    result = pipeline.ask(
        query=item["question"],
        retrieval_k=15,
        final_k=5
    )

    answer = result["answer"]
    answerable = result["answerable"]
    sources = result["sources"]

    expected_answerable = item["answerable"]

    answerability_correct = (
        answerable == expected_answerable
    )

    if expected_answerable and answerable:

        fact_result = evaluate_facts(
            answer=answer,
            expected_facts=item["expected_facts"]
        )

    else:

        fact_result = {
            "matched": 0,
            "total": len(item["expected_facts"]),
            "score": None,
            "matched_facts": [],
            "missing_facts": []
        }

    source_result = evaluate_sources(
        actual_sources=sources,
        expected_sources=(
            item.get("expected_sources")
            or item.get("relevant_documents", [])
        )
    )

    evaluation_result = {
        "id": item["id"],
        "question": item["question"],
        "expected_answerable": expected_answerable,
        "actual_answerable": answerable,
        "answerability_correct": answerability_correct,
        "answer": answer,
        "fact_evaluation": fact_result,
        "source_evaluation": source_result,
        "retrieved_count": result["retrieved_count"],
        "reranked_count": result["reranked_count"],
        "model": result["model"]
    }

    print("\nGenerated Answer:")
    print(answer)

    print("\nAnswerability Correct:", answerability_correct)
    print("Fact Evaluation:", fact_result)
    print("Source Evaluation:", source_result)

    return evaluation_result


# --------------------------------------------------
# 7. Calculate overall metrics
# --------------------------------------------------

def calculate_metrics(results: list[dict]) -> dict:

    total = len(results)

    if total == 0:
        return {}

    correct_answerability = sum(
        result["answerability_correct"]
        for result in results
    )

    answerability_accuracy = correct_answerability / total

    answerable_results = [
        result for result in results
        if result["expected_answerable"]
        and result["actual_answerable"]
    ]

    fact_scores = [
        result["fact_evaluation"]["score"]
        for result in answerable_results
        if result["fact_evaluation"]["score"] is not None
    ]

    average_fact_score = (
        sum(fact_scores) / len(fact_scores)
        if fact_scores else None
    )

    source_results = [
        result["source_evaluation"]["correct"]
        for result in answerable_results
        if result["source_evaluation"]["correct"] is not None
    ]

    source_accuracy = (
        sum(source_results) / len(source_results)
        if source_results else None
    )

    return {
        "total_questions": total,
        "answerability_accuracy": round(
            answerability_accuracy, 3
        ),
        "average_expected_fact_match": (
            round(average_fact_score, 3)
            if average_fact_score is not None else None
        ),
        "source_page_accuracy": (
            round(source_accuracy, 3)
            if source_accuracy is not None else None
        )
    }


# --------------------------------------------------
# 8. Main evaluation
# --------------------------------------------------

def main():

    print("\nInitializing RAG pipeline...")

    pipeline = RAGPipeline()
    dataset = load_dataset()

    print("\nTotal evaluation questions:", len(dataset))

    results = []
    errors = []

    for item in dataset:

        try:
            result = evaluate_question(
                pipeline=pipeline,
                item=item
            )

            results.append(result)

        except Exception as error:

            print(
                f"\nError evaluating {item['id']}: {error}"
            )

            errors.append({
                "id": item["id"],
                "question": item["question"],
                "error": str(error)
            })

    metrics = calculate_metrics(results)

    output = {
        "total_dataset_questions": len(dataset),
        "successfully_evaluated": len(results),
        "failed_questions": len(errors),
        "evaluation_metrics": metrics,
        "question_results": results,
        "errors": errors
    }

    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("FINAL GENERATION EVALUATION")
    print("=" * 65)

    print("Total questions:", len(dataset))
    print("Successfully evaluated:", len(results))
    print("Failed questions:", len(errors))

    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    print("\nDetailed results saved to:")
    print(RESULTS_PATH)


if __name__ == "__main__":
    main()
