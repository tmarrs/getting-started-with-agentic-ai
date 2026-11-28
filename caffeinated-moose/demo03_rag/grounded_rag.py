
"""Demonstrate grounded retrieval-augmented generation (RAG).

Build upon the enhanced RAG demonstration by introducing
explicit behavioral instructions for handling insufficient
knowledge and irrelevant policy information.

Compare the results with the basic and enhanced RAG
demonstrations to illustrate the impact of grounding
instructions on answer quality.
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
    """Generate an answer using explicit grounding instructions.

    Args:
        query: Customer question.
        context: Retrieved business policy context.

    Returns:
        Generated customer-facing answer or an acknowledgment
        of insufficient information.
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
                "If the provided policies do not contain enough "
                "information to answer the question, explicitly "
                "state that you have insufficient information. "
                "Do not infer that a policy or benefit does not "
                "exist simply because it is not mentioned. "
                "Do not include irrelevant policy information. "
                "When numerical conditions apply, explicitly compare "
                "the customer's values with the policy limits before "
                "stating your conclusion. "
                "Ensure your conclusion follows from that comparison "
                "and is consistent with the applicable policy. "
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
    """Orchestrate and measure the grounded RAG workflow."""

    if len(sys.argv) != 2:
        raise SystemExit(
            'Usage: python -m demo03_rag.grounded_rag '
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
