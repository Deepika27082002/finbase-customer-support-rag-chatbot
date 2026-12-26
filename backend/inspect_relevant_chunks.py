
from app.services.vector_store import VectorStore

vector_store = VectorStore()

stored_data = vector_store.collection.get(
    include=["documents", "metadatas"]
)

documents = stored_data["documents"]
metadatas = stored_data["metadatas"]

search_terms = {
    "UPI payment process": [
        "send money",
        "payment process",
        "scan QR",
        "beneficiary",
        "UPI PIN",
        "transfer money"
    ],

    "Credit card benefits": [
        "cashback",
        "reward points",
        "benefits",
        "lifetime free",
        "lounge access",
        "card privileges"
    ],

    "Savings account opening": [
        "digital onboarding",
        "open savings account",
        "Aadhaar OTP",
        "Video KYC",
        "account opening"
    ],

    "Personal loan repayment": [
        "repayment tenures",
        "loan repayment",
        "12, 24, 36",
        "EMI"
    ]
}

for topic, keywords in search_terms.items():

    print("\n" + "=" * 90)
    print("TOPIC:", topic)

    matches = []

    for index, document in enumerate(documents):

        content = document.lower()

        matched_keywords = [
            keyword
            for keyword in keywords
            if keyword.lower() in content
        ]

        if matched_keywords:

            matches.append({
                "content": document,
                "metadata": metadatas[index],
                "keywords": matched_keywords
            })

    print("Matching chunks:", len(matches))

    for result in matches[:5]:

        metadata = result["metadata"]

        print("\nSource:", metadata.get("source"))
        print("Page:", metadata.get("page"))
        print("Matched keywords:", result["keywords"])
        print("Content:")
        print(result["content"][:900])
