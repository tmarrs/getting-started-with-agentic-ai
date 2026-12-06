import pytest

from langchain_ollama import ChatOllama

from demo02_embeddings.semantic_search import (
    generate_query_embedding,
    search_policies
)
from demo03_rag.basic_rag import build_context
from demo03_rag.grounded_rag import generate_answer


QUERY = "How much does standard shipping cost for a $25 order?"
CORRECT_ANSWER = "$5.99"


@pytest.fixture(scope="module")
def without_rag():
    client = ChatOllama(
        model="granite4:3b",
        base_url="http://localhost:11434",
        temperature=0
    )

    context = ""

    response = client.invoke(
        "You are a customer service representative "
        "for The Caffeinated Moose. "
        f"{QUERY} "
        "Answer in no more than two sentences."
    )

    return context, response.content


@pytest.fixture(scope="module")
def with_rag():
    embedding = generate_query_embedding(QUERY)
    policies = search_policies(embedding)
    context = build_context(policies)
    answer = generate_answer(QUERY, context)

    return context, answer


def test_business_knowledge(without_rag, with_rag):
    """Verify the business knowledge supplied."""

    print("\nBUSINESS KNOWLEDGE")

    assert without_rag[0] == ""
    print("Without RAG: None supplied")

    assert "POL-002" in with_rag[0]
    assert "$5.99" in with_rag[0]
    print("With RAG: Shipping Policy (POL-002)")


def test_generated_answer(without_rag, with_rag):
    """Verify that both scenarios generate answers."""

    print("\nGENERATED ANSWER")

    assert without_rag[1].strip()
    print(f"Without RAG: {without_rag[1]}")

    assert with_rag[1].strip()
    print(f"With RAG: {with_rag[1]}")


def test_correct_answer(without_rag, with_rag):
    """Compare generated answers with the correct answer."""

    print("\nCORRECT ANSWER")

    print(f"Without RAG: {CORRECT_ANSWER}")
    print(f"With RAG: {CORRECT_ANSWER}")

    print(
        "Without RAG result: "
        f"{'Correct' if CORRECT_ANSWER in without_rag[1] else 'Incorrect'}"
    )

    assert CORRECT_ANSWER in with_rag[1]
    print("With RAG result: Correct")

RETURN_QUERY = "Can I return an unopened bag of coffee after 40 days?"


@pytest.fixture(scope="module")
def return_rag():
    embedding = generate_query_embedding(RETURN_QUERY)
    policies = search_policies(embedding)
    context = build_context(policies)
    answer = generate_answer(RETURN_QUERY, context)

    return policies, context, answer


def test_return_business_knowledge(return_rag):
    """Verify that the applicable return policy is supplied."""

    policies, context, _ = return_rag

    print("\nBUSINESS KNOWLEDGE")
    print(f"Customer question: {RETURN_QUERY}")

    assert policies[0]["policy_id"] == "POL-001"
    assert "within 30 days" in context

    print("Return Policy (POL-001)")
    print(policies[0]["content"])


def test_return_generated_answer(return_rag):
    """Verify that the application generates an answer."""

    _, _, answer = return_rag

    print("\nGENERATED ANSWER")
    print(answer)

    assert isinstance(answer, str)
    assert answer.strip()


@pytest.mark.xfail(
    reason="D3-BUG-01: Incorrect return eligibility determination"
)
def test_return_correct_answer(return_rag):
    """Verify correct return eligibility determination."""

    _, _, answer = return_rag

    print("\nCORRECT ANSWER")
    print("Expected: Ineligible")
    print(f"Actual: {answer}")

    assert "insufficient information" not in answer.lower()
    assert any(
        phrase in answer.lower()
        for phrase in (
            "not eligible",
            "ineligible",
            "cannot return",
            "can't return"
        )
    )