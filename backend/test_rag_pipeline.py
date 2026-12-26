
from app.services.rag_pipeline import RAGPipeline


def main():

    rag = RAGPipeline()

    question = (
        "What are the cashback benefits and "
        "airport lounge benefits of the FinBase Luxe Credit Card?"
    )

    result = rag.ask(
        query=question,
        retrieval_k=15,
        final_k=5
    )

    print("\n" + "=" * 60)
    print("FINBASE CUSTOMER SUPPORT ASSISTANT")
    print("=" * 60)

    print("\nQUESTION:")
    print(result["question"])

    print("\nANSWER:")
    print(result["answer"])

    print("\nANSWERABLE:")
    print(result["answerable"])

    print("\nSOURCES:")

    for source in result["sources"]:
        print(
            f"- {source['source']}, "
            f"Page {source['page']}, "
            f"Category: {source['category']}"
        )

    print("\nRETRIEVAL STATISTICS:")
    print("Retrieved:", result["retrieved_count"])
    print("Reranked:", result["reranked_count"])

    print("\nMODEL:")
    print(result["model"])


if __name__ == "__main__":
    main()
