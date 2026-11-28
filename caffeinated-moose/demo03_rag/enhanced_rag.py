
"""Demonstrate enhanced retrieval-augmented generation (RAG).

Reuse existing semantic search and context construction.
Enhance the system prompt with explicit instructions for
evaluating business policy conditions and reasoning about
numerical values.

Compare the results with the basic RAG demonstration to
illustrate the impact of prompt engineering on answer quality.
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
from demo03_rag.basic_rag import build_context


def generate_answer(query: str, context: str) -> str:
    """Generate an answer using enhanced behavioral instructions.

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
                "Identify the applicable policy and evaluate "
                "its conditions against the customer's situation. "
                "Explicitly compare numerical values when applicable. "
                "Ensure your conclusion is consistent with the policy. "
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
    """Orchestrate and measure the enhanced RAG workflow."""

    if len(sys.argv) != 2:
        raise SystemExit(
            'Usage: python -m demo03_rag.enhanced_rag '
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
