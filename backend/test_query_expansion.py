from app.services.query_expansion import QueryExpander

expander = QueryExpander()

queries = [
    "How do I open a savings account?",
    "What are the fixed deposit tenures?",
    "How can I make a UPI payment?",
    "What are the benefits of credit cards?"
]

for query in queries:

    print("\nOriginal query:", query)

    expanded = expander.expand_query(query)

    for index, item in enumerate(expanded, start=1):
        print(index, item)