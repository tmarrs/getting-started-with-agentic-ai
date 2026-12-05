from demo02_embeddings.semantic_search import (
    generate_query_embedding,
    search_policies,
    display_results
)


def test_return_policy_search():
    query = "Can I send back the coffee I bought last week?"

    print(f"\nQuery: {query}")

    embedding = generate_query_embedding(query)
    results = search_policies(embedding)
    display_results(results)

    assert len(results) == 3
    assert results[0]["policy_id"] == "POL-001"


def test_delivery_policy_search():
    query = "Will I have to pay for delivery?"

    print(f"\nQuery: {query}")

    embedding = generate_query_embedding(query)
    results = search_policies(embedding)
    display_results(results)

    assert len(results) == 3
    assert results[0]["policy_id"] == "POL-005"


def test_inventory_policy_search():
    query = "When will my favorite coffee be available again?"

    print(f"\nQuery: {query}")

    embedding = generate_query_embedding(query)
    results = search_policies(embedding)
    display_results(results)

    assert len(results) == 3
    assert results[0]["policy_id"] == "POL-001"


def test_unrelated_question_search():
    query = "Why did the Denver Broncos lose yesterday?"

    print(f"\nQuery: {query}")

    embedding = generate_query_embedding(query)
    results = search_policies(embedding)
    display_results(results)

    assert len(results) == 3
    assert results[0]["policy_id"] == "POL-005"