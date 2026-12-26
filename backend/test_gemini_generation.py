
from app.services.llm_service import GeminiGenerationService


# Initialize Gemini
generator = GeminiGenerationService()


# Simulate one retrieved chunk from the Credit Cards PDF
retrieved_documents = [
    {
        "content": """
        The FinBase Luxe Credit Card provides:
        - 2% cashback on online purchases.
        - 1% cashback on offline purchases.
        - Four complimentary domestic airport lounge visits
          per calendar year.
        """,
        "metadata": {
            "source": "sample_3.pdf",
            "page": 2,
            "category": "Credit Cards"
        }
    }
]


# Ask a customer question
query = (
    "Which FinBase credit card offers cashback "
    "and airport lounge access?"
)


# Generate answer
result = generator.generate_answer(
    query=query,
    documents=retrieved_documents
)


# Display result
print("\nANSWER:")
print(result["answer"])

print("\nANSWERABLE:")
print(result["answerable"])

print("\nSOURCES:")
for source in result["sources"]:
    print(
        f'{source["source"]}, '
        f'Page {source["page"]}, '
        f'{source["category"]}'
    )

print("\nMODEL:")
print(result["model"])
