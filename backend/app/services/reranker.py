
import re
from difflib import SequenceMatcher

from sentence_transformers import CrossEncoder


class DocumentReranker:

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        print(f"Loading reranker model: {model_name}")

        self.model = CrossEncoder(model_name)

        print("Cross-encoder reranker loaded successfully!")

    # --------------------------------------------------
    # 1. FAQ SIGNATURE
    # --------------------------------------------------

    def get_faq_signature(self, content: str) -> str | None:

        lines = content.strip().splitlines()

        if not lines:
            return None

        question_match = re.match(
            r"^\s*Q\d{3}:\s*(.*)",
            lines[0]
        )

        if not question_match:
            return None

        question = question_match.group(1)

        question = re.sub(
            r"\([^)]*(?:case|inquiry|query)\s+\d+[^)]*\)",
            "",
            question,
            flags=re.IGNORECASE
        )

        answer = ""

        for line in lines[1:]:

            if line.strip():
                answer = line.strip()
                break

        combined = question + " " + answer

        combined = re.sub(
            r"\b[A-Z]+(?:-[A-Z]+)*-\d+\b",
            "",
            combined
        )

        combined = re.sub(
            r"[^a-zA-Z0-9₹]+",
            " ",
            combined
        )

        combined = re.sub(
            r"\s+",
            " ",
            combined
        )

        return combined.strip().lower()

    # --------------------------------------------------
    # 2. NORMALIZATION
    # --------------------------------------------------
    def has_positive_lounge_access(self, content: str) -> bool:
        content = content.lower()

        negative_patterns = [
            r"no complimentary airport lounge access",
            r"no airport lounge access",
            r"does not include.*lounge access",
            r"doesn't include.*lounge access",
            r"not eligible for.*lounge access",
        ]

        if any(re.search(pattern, content) for pattern in negative_patterns):
            return False

        positive_patterns = [
            r"complimentary domestic airport lounge visits",
            r"complimentary domestic airport lounge access",
            r"unlimited complimentary domestic airport lounge access",
            r"complimentary international lounge visits",
            r"lounge privileges",
        ]

        return any(
            re.search(pattern, content)
            for pattern in positive_patterns
        )
    def calculate_card_match_adjustment(
        self,
        query: str,
        content: str
    ) -> float:

        query = query.lower()
        content = content.lower()

        asks_cashback = (
            "cashback" in query
            or "cash back" in query
        )

        asks_lounge = "lounge" in query

        if not (asks_cashback and asks_lounge):
            return 0.0

        has_cashback = (
            "cashback" in content
            or "cash back" in content
        )

        has_lounge = self.has_positive_lounge_access(content)

        if has_cashback and has_lounge:
            return 12.0

        if has_cashback or has_lounge:
            return -3.0

        return -8.0

    def normalize_for_deduplication(
        self,
        content: str
    ) -> str:

        text = content.lower()

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()

    # --------------------------------------------------
    # 3. REMOVE DUPLICATES
    # --------------------------------------------------

    def remove_duplicate_candidates(
        self,
        candidates: list[dict],
        similarity_threshold: float = 0.92
    ) -> list[dict]:

        unique_candidates = []

        seen_faq_signatures = set()

        normalized_contents = []

        for candidate in candidates:

            content = candidate["content"]

            faq_signature = self.get_faq_signature(
                content
            )

            # FAQ duplicate detection
            if faq_signature is not None:

                if faq_signature in seen_faq_signatures:
                    continue

                seen_faq_signatures.add(
                    faq_signature
                )

                unique_candidates.append(candidate)

                continue

            # Non-FAQ duplicate detection
            normalized = self.normalize_for_deduplication(
                content
            )

            is_duplicate = False

            for existing in normalized_contents:

                similarity = SequenceMatcher(
                    None,
                    normalized,
                    existing
                ).ratio()

                if similarity >= similarity_threshold:

                    is_duplicate = True

                    break

            if not is_duplicate:

                unique_candidates.append(candidate)

                normalized_contents.append(normalized)

        print(
            "Candidates before deduplication:",
            len(candidates)
        )

        print(
            "Candidates after deduplication:",
            len(unique_candidates)
        )

        return unique_candidates

    # --------------------------------------------------
    # 4. DETECT QUERY INTENT
    # --------------------------------------------------

    def get_intent(self, query: str) -> dict:

        query = query.lower()

        intent = {}

        if any(word in query for word in [
            "minimum", "min", "least", "lowest"
        ]):

            intent["amount"] = "minimum"

        elif any(word in query for word in [
            "maximum", "max", "highest"
        ]):

            intent["amount"] = "maximum"

        if any(word in query for word in [
            "open", "opening", "onboarding",
            "create", "account creation"
        ]):

            intent["account"] = "opening"

        elif any(word in query for word in [
            "balance", "zero balance"
        ]):

            intent["account"] = "balance"

        if any(word in query for word in [
            "benefit", "benefits",
            "feature", "features",
            "reward", "rewards",
            "cashback", "cash back",
            "lounge", "privilege"
        ]):

            intent["card"] = "benefits"

        if "cashback" in query or "cash back" in query:
            intent["cashback"] = True

        if "lounge" in query:
            intent["lounge"] = True

        return intent

    # --------------------------------------------------
    # 5. AMOUNT INTENT PENALTY
    # --------------------------------------------------

    def calculate_intent_penalty(
        self,
        query: str,
        content: str
    ) -> float:

        intent = self.get_intent(query)

        content = content.lower()

        if intent.get("amount") == "minimum":

            if (
                re.search(r"\bmaximum\b", content)
                and not re.search(r"\bminimum\b", content)
            ):

                return 10.0

        elif intent.get("amount") == "maximum":

            if (
                re.search(r"\bminimum\b", content)
                and not re.search(r"\bmaximum\b", content)
            ):

                return 10.0

        return 0.0

    # --------------------------------------------------
    # 6. DOMAIN-SPECIFIC RELEVANCE ADJUSTMENT
    # --------------------------------------------------

    def calculate_relevance_adjustment(
        self,
        query: str,
        content: str
    ) -> float:

        query = query.lower()

        content = content.lower()

        intent = self.get_intent(query)

        adjustment = 0.0

        # ----------------------------------------------
        # Savings account opening
        # ----------------------------------------------

        if intent.get("account") == "opening":

            opening_keywords = [
                "account opening",
                "digital onboarding",
                "aadhaar otp",
                "video kyc",
                "paperless",
                "account creation"
            ]

            matched = sum(
                1 for keyword in opening_keywords
                if keyword in content
            )

            if matched > 0:

                adjustment += min(
                    6.0,
                    3.0 + matched * 0.8
                )

            elif (
                "operational standards" in content
                or "account maintenance" in content
            ):

                adjustment -= 2.0

        # ----------------------------------------------
        # Credit card benefits
        # ----------------------------------------------

        if intent.get("card") == "benefits":

            benefit_keywords = [
    "cashback",
    "reward points",
    "rewards",
    "concierge",
    "privileges"
]

            matched_benefits = [
                keyword
                for keyword in benefit_keywords
                if keyword in content
            ]

            # Give credit to chunks that actually describe
            # credit-card features and benefits.
            if matched_benefits:

                adjustment += min(
                    4.0,
                    1.5 + len(set(matched_benefits)) * 0.8
                )

            # Combined cashback + lounge intent
            has_cashback = (
                "cashback" in content
                or "cash back" in content
            )

            has_lounge = (
                "lounge" in content
                or "airport access" in content
            )

            if intent.get("cashback") and has_cashback:
                adjustment += 2.0

            if intent.get("lounge") and has_lounge:
                adjustment += 2.0

            # Strongly prefer documents satisfying both conditions.
            if intent.get("cashback") and intent.get("lounge"):

                if has_cashback and has_lounge:
                    adjustment += 5.0

            # Penalize unrelated financial/fee passages
            # only when they contain no benefit information.
            unrelated_keywords = [
                "atm cash advance",
                "cash withdrawal fee",
                "grace period",
                "late payment fee",
                "finance charge"
            ]

            has_unrelated_content = any(
                keyword in content
                for keyword in unrelated_keywords
            )

            if has_unrelated_content and not matched_benefits:

                adjustment -= 2.5

        return adjustment

    # --------------------------------------------------
    # 7. MAIN RERANKING
    # --------------------------------------------------

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = 5
    ) -> list[dict]:

        if not candidates:
            return []

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive."
            )

        # Step 1: Remove duplicate candidates
        candidates = self.remove_duplicate_candidates(
            candidates
        )

        # Step 2: Prepare query-document pairs
        pairs = [
            (query, candidate["content"])
            for candidate in candidates
        ]

        # Step 3: Cross-encoder scoring
        scores = self.model.predict(pairs)

        reranked_results = []

        for candidate, score in zip(candidates, scores):

            result = candidate.copy()

            original_score = float(score)

            # Step 4: Intent penalty
            intent_penalty = self.calculate_intent_penalty(
                query,
                candidate["content"]
            )

            # Step 5: Domain relevance adjustment
            relevance_adjustment = (
                self.calculate_relevance_adjustment(
                    query,
                    candidate["content"]
                )
            )
            card_match_adjustment = (
    self.calculate_card_match_adjustment(
        query,
        candidate["content"]
    )
)
            # Step 6: Calculate final score
            final_score = (
    original_score
    - intent_penalty
    + relevance_adjustment
    + card_match_adjustment
)

            result["reranker_score"] = original_score

            result["intent_penalty"] = intent_penalty

            result["relevance_adjustment"] = relevance_adjustment

            result["final_score"] = final_score
            result["card_match_adjustment"] = card_match_adjustment

            reranked_results.append(result)

        # Step 7: Sort by final score
        reranked_results.sort(
            key=lambda item: item["final_score"],
            reverse=True
        )

        return reranked_results[:top_k]
