
"""Answer customer questions using retrieval-augmented generation (RAG).

Retrieve relevant business policies using semantic search,
augment the prompt with the retrieved knowledge, and
generate a grounded response using an LLM.
"""

import sys
from time import perf_counter

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from demo02_embeddings.semantic_search import (
    display_results,
    generate_query_embedding,
    search_policies
)


def build_context(policies: list[dict]) -> str:
    """Build textual context from retrieved business policies.

    Args:
        policies: Retrieved business policy documents.

    Returns:
        Formatted policy context for the LLM.
    """

    sections = []

    for policy in policies:
        sections.append(
            f"Policy: {policy['policy_id']} | "
            f"{policy['title']}\n"
            f"{policy['content']}"
        )

    context = "\n\n".join(sections)

    return context


def generate_answer(query: str, context: str) -> str:
    """Generate an answer using retrieved business knowledge.

    Args:
        query: Customer question.
        context: Retrieved business policy context.

    Returns:
        Generated customer-facing answer.
    """

    client = ChatOllama(
        model="granite4:3b",
        base_url="http://localhost:11434",
        temperature=0
    )

    messages = [
        SystemMessage(
            content=(
                "You are a customer service representative "
                "for The Caffeinated Moose. "
                "Answer the customer's question using "
                "only the provided business policies. "
                "Answer in no more than two sentences."
            )
        ),
        HumanMessage(
            content=(
                f"Business policies:\n{context}\n\n"
                f"Customer question:\n{query}"
            )
        )
    ]

    response = client.invoke(messages)
    answer = response.content

    return answer


def main() -> None:
    """Orchestrate and measure the RAG workflow."""

    if len(sys.argv) != 2:
        raise SystemExit(
            'Usage: python -m demo03_rag.basic_rag '
            '"customer question"'
        )

    query = sys.argv[1]

    print(f"Customer question: {query}")

    start_time = perf_counter()

    embedding = generate_query_embedding(query)
    policies = search_policies(embedding)
    context = build_context(policies)

    retrieval_ms = (perf_counter() - start_time) * 1000

    display_results(policies)

    print("\nGenerating answer...")

    inference_start = perf_counter()

    answer = generate_answer(query, context)

    inference_ms = (perf_counter() - inference_start) * 1000
    total_ms = (perf_counter() - start_time) * 1000

    print(f"\nAnswer: {answer}")
    print(f"\nPolicies retrieved: {len(policies)}")
    print(f"Retrieval time: {retrieval_ms:.2f} ms")
    print(f"Inference time: {inference_ms:.2f} ms")
    print(f"Total elapsed time: {total_ms:.2f} ms")


if __name__ == "__main__":
    main()
