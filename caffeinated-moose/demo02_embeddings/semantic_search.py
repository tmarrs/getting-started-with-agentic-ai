
"""Retrieve business policies using semantic vector search."""

import os
import sys
from time import perf_counter

from langchain_ollama import OllamaEmbeddings
from pymongo import MongoClient


def generate_query_embedding(query: str) -> list[float]:
    """Generate a semantic embedding for a customer question.

    Args:
        query: Customer question or search text.

    Returns:
        Semantic embedding vector.
    """

    client = OllamaEmbeddings(
        model="nomic-embed-text:v1.5",
        base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434"
        )
    )

    embedding = client.embed_query(query)

    return embedding


def search_policies(
    embedding: list[float],
    limit: int = 3
) -> list[dict]:
    """Retrieve business policies ranked by semantic similarity.

    Args:
        embedding: Query embedding vector.
        limit: Maximum number of policies to retrieve.

    Returns:
        Matching business policies with similarity scores.
    """

    mongodb_uri = os.getenv(
        "MONGODB_URI",
        "mongodb://127.0.0.1:27017/?directConnection=true"
    )

    pipeline = [
        {
            "$vectorSearch": {
                "index": "policy_vector_index",
                "path": "embedding",
                "queryVector": embedding,
                "exact": True,
                "limit": limit
            }
        },
        {
            "$project": {
                "_id": 0,
                "policy_id": 1,
                "title": 1,
                "category": 1,
                "content": 1,
                "score": {
                    "$meta": "vectorSearchScore"
                }
            }
        }
    ]

    with MongoClient(
        mongodb_uri,
        serverSelectionTimeoutMS=5000
    ) as client:

        collection = client["caffeinated_moose"]["policies"]

        # Execute the search and materialize the results
        # before closing the database connection.
        results = list(collection.aggregate(pipeline))

    return results


def display_results(results: list[dict]) -> None:
    """Display retrieved business policies and similarity scores.

    Args:
        results: Ranked business policy search results.
    """

    for result in results:
        print(
            f"\n{result['policy_id']} | "
            f"{result['title']}"
        )
        print(f"Similarity: {result['score']:.4f}")
        print(f"Content: {result['content']}")


def main() -> None:
    """Orchestrate and measure the semantic search workflow."""

    if len(sys.argv) != 2:
        raise SystemExit(
            'Usage: python semantic_search.py "customer question"'
        )

    query = sys.argv[1]
    start_time = perf_counter()

    print(f"Query: {query}")

    embedding = generate_query_embedding(query)
    results = search_policies(embedding)
    display_results(results)

    elapsed_ms = (perf_counter() - start_time) * 1000

    print(f"\nPolicies retrieved: {len(results)}")
    print(f"Elapsed time: {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    main()
