
import re
from collections import defaultdict
from typing import Any
from app.services.query_expansion import QueryExpander
from rank_bm25 import BM25Okapi

from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore


def tokenize(text: str) -> list[str]:

    text = text.lower()

    # Normalize common currency extraction issue.
    text = text.replace("i1,000", "1000")
    text = text.replace("i50,00,000", "5000000")

    # Normalize financial number formats.
    text = text.replace(",", "")

    tokens = re.findall(
        r"\d+(?:\.\d+)?|[a-zA-Z]+|₹",
        text
    )

    return tokens


class HybridRetriever:

    CATEGORY_KEYWORDS = {
        "Fixed Deposits": [
            "fixed deposit",
            "fixed deposits",
            "fd",
            "fds"
        ],
        "UPI": [
            "upi",
            "unified payments interface"
        ],
        "Credit Cards": [
            "credit card",
            "credit cards"
        ],
        "Savings Accounts": [
            "savings account",
            "savings accounts",
            "saving account"
        ],
        "Personal Loans": [
            "personal loan",
            "personal loans"
        ],
        "KYC, Compliance and Security": [
    "kyc",
    "know your customer",
    "compliance",
    "security",
    "fraud",
    "account protection",
    "protect my account",
    "secure my account",
    "account security",
    "unauthorized transaction",
    "unauthorized debit",
    "account blocking",
    "block my account",
    "block my card",
    "dormant account"
]
    }

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        candidate_k: int = 15,
        rrf_constant: int = 60
    ):

        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.candidate_k = candidate_k
        self.rrf_constant = rrf_constant
        self.query_expander = QueryExpander()

        print("Loading documents for BM25 search...")

        stored_data = self.vector_store.collection.get(
            include=["documents", "metadatas"]
        )

        self.documents = stored_data["documents"]
        self.metadatas = stored_data["metadatas"]
        self.ids = stored_data["ids"]

        if not self.documents:
            raise ValueError("ChromaDB contains no documents.")

        self.id_to_index = {
            document_id: index
            for index, document_id in enumerate(self.ids)
        }

        # Build BM25 index.
        tokenized_corpus = [
            tokenize(document)
            for document in self.documents
        ]

        self.bm25 = BM25Okapi(tokenized_corpus)

        print("BM25 index created successfully!")
        print("Documents indexed:", len(self.documents))

    # ------------------------------------------------
    # 1. Detect product category from user query
    # ------------------------------------------------

    def detect_category(self, query: str) -> str | None:

        normalized_query = query.lower()

        for category, keywords in self.CATEGORY_KEYWORDS.items():

            for keyword in keywords:

                if re.search(
                    r"\b" + re.escape(keyword) + r"\b",
                    normalized_query
                ):
                    return category

        return None

    # ------------------------------------------------
    # 2. Get indices matching category
    # ------------------------------------------------

    def get_filtered_indices(
        self,
        category: str | None
    ) -> list[int]:

        if category is None:
            return list(range(len(self.documents)))

        return [
            index
            for index, metadata in enumerate(self.metadatas)
            if metadata.get("category") == category
        ]

    # ------------------------------------------------
    # 3. Hybrid search
    # ------------------------------------------------
   
    def search(self, query: str, top_k: int = 5):

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        # Step 1: Detect product category.
        detected_category = self.detect_category(query)

        print(
            "Detected category:",
            detected_category or "All categories"
        )

        allowed_indices = self.get_filtered_indices(
            detected_category
        )

        if not allowed_indices:
            return []

        allowed_ids = {
            self.ids[index]
            for index in allowed_indices
        }

        # Step 2: Expand the original query.
        expanded_queries = self.query_expander.expand_query(query)

        print("\nExpanded queries:")

        for expanded_query in expanded_queries:
            print("-", expanded_query)

        # Step 3: Retrieve results for every query.
        rrf_scores = defaultdict(float)

        semantic_distance_map = {}
        bm25_score_map = {}

        for expanded_query in expanded_queries:

            print("\nSearching:", expanded_query)

            # Generate embedding.
            query_embedding = (
                self.embedding_service.generate_query_embedding(
                    expanded_query
                )
            )

            # Semantic retrieval.
            if detected_category is not None:

                semantic_results = self.vector_store.collection.query(
                    query_embeddings=[query_embedding],
                    n_results=min(
                        self.candidate_k,
                        len(allowed_indices)
                    ),
                    where={"category": detected_category},
                    include=[
                        "documents",
                        "metadatas",
                        "distances"
                    ]
                )

            else:

                semantic_results = self.vector_store.collection.query(
                    query_embeddings=[query_embedding],
                    n_results=min(
                        self.candidate_k,
                        len(self.documents)
                    ),
                    include=[
                        "documents",
                        "metadatas",
                        "distances"
                    ]
                )

            semantic_ids = semantic_results["ids"][0]
            semantic_distances = semantic_results["distances"][0]

            # Add semantic rankings to RRF.
            for rank, document_id in enumerate(
                semantic_ids,
                start=1
            ):

                if document_id not in allowed_ids:
                    continue

                rrf_scores[document_id] += (
                    1 / (self.rrf_constant + rank)
                )

                semantic_distance_map[document_id] = (
                    semantic_distances[rank - 1]
                )

            # BM25 retrieval.
            query_tokens = tokenize(expanded_query)

            all_bm25_scores = self.bm25.get_scores(
                query_tokens
            )

            ranked_bm25_indices = sorted(
                allowed_indices,
                key=lambda index: all_bm25_scores[index],
                reverse=True
            )

            bm25_indices = ranked_bm25_indices[
                :self.candidate_k
            ]

            # Add BM25 rankings to RRF.
            for rank, index in enumerate(
                bm25_indices,
                start=1
            ):

                document_id = self.ids[index]

                rrf_scores[document_id] += (
                    1 / (self.rrf_constant + rank)
                )

                bm25_score_map[document_id] = float(
                    all_bm25_scores[index]
                )

        # Step 4: Combine and sort candidates.
        ranked_ids = sorted(
            rrf_scores,
            key=lambda document_id: rrf_scores[document_id],
            reverse=True
        )

        # Step 5: Prepare final result objects.
        final_results = []

        for document_id in ranked_ids[:top_k]:

            index = self.id_to_index[document_id]

            final_results.append({
                "id": document_id,
                "content": self.documents[index],
                "metadata": self.metadatas[index],
                "rrf_score": rrf_scores[document_id],
                "semantic_distance": semantic_distance_map.get(
                    document_id
                ),
                "bm25_score": bm25_score_map.get(
                    document_id,
                    0.0
                ),
                "detected_category": detected_category
            })

        return final_results

        