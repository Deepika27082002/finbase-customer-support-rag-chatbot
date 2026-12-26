
class QueryExpander:

    QUERY_EXPANSIONS = {

        "savings account": {
            "opening": [
                "How do I open a savings account?",
                "What are the steps for savings account opening?",
                "How does digital savings account onboarding work?",
                "What is the Aadhaar OTP and Video KYC process?",
                "What is required to create a FinBase digital savings account?"
            ],

            "balance": [
                "What is the minimum balance requirement?",
                "Does the savings account have a zero balance facility?"
            ]
        },

        "fixed deposit": {
            "minimum": [
                "What is the minimum deposit amount for a fixed deposit?",
                "What is the minimum amount required to book an FD?"
            ],

            "maximum": [
                "What is the maximum amount allowed in a fixed deposit?",
                "What is the maximum FD booking amount?"
            ],

            "tenure": [
                "What are the available fixed deposit tenures?",
                "What are the FD duration options?"
            ]
        },

        "upi": {
            "payment": [
                "How can I make a UPI payment?",
                "What are the steps to send money using UPI?"
            ],

            "registration": [
                "How do I register for UPI?",
                "How do I link my bank account to UPI?"
            ]
        },

        "credit card": {
            "benefits": [
                "What are the benefits of FinBase credit cards?",
                "What rewards and cashback are offered?",
                "What are the features and privileges of credit cards?",
                "Which FinBase cards offer cashback?",
                "Which FinBase cards provide airport lounge access?",
                "What are the benefits of Neo, Luxe and Metal cards?"
            ]
        },

        "personal loan": {
            "tenure": [
                "What are the personal loan repayment tenures?",
                "What are the available loan repayment periods?"
            ],

            "eligibility": [
                "What are the personal loan eligibility requirements?",
                "What documents are required for a personal loan?"
            ]
        }
    }

    def detect_intent(self, query: str) -> str | None:

        query = query.lower()

        # Fixed deposit amount intent
        if any(word in query for word in [
            "minimum", "min", "least", "lowest"
        ]):
            return "minimum"

        if any(word in query for word in [
            "maximum", "max", "highest"
        ]):
            return "maximum"

        # Tenure intent
        if any(word in query for word in [
            "tenure", "tenures", "duration", "repayment period"
        ]):
            return "tenure"

        # Savings account opening intent
        if any(word in query for word in [
            "open", "opening", "onboarding",
            "create", "account creation"
        ]):
            return "opening"

        # Savings balance intent
        if any(word in query for word in [
            "balance", "zero balance", "minimum balance"
        ]):
            return "balance"

        # UPI intent
        if any(word in query for word in [
            "payment", "send money", "transfer money"
        ]):
            return "payment"

        if any(word in query for word in [
            "register", "registration", "link bank account"
        ]):
            return "registration"

        # Credit card benefits intent
        if any(word in query for word in [
            "benefit", "benefits",
            "feature", "features",
            "reward", "rewards",
            "cashback", "cash back",
            "lounge", "privilege",
            "airport access"
        ]):
            return "benefits"

        # Personal loan eligibility
        if "eligibility" in query or "eligible" in query:
            return "eligibility"

        return None

    def expand_query(self, query: str) -> list[str]:

        normalized_query = query.lower()

        for keyword, intent_groups in self.QUERY_EXPANSIONS.items():

            if keyword not in normalized_query:
                continue

            selected_intent = self.detect_intent(
                normalized_query
            )

            if selected_intent in intent_groups:

                expanded_queries = [
                    query
                ] + intent_groups[selected_intent]

                return list(dict.fromkeys(expanded_queries))

            return [query]

        return [query]
