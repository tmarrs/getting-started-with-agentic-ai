
"""Generate and persist semantic embeddings for business policies."""

import json
from pathlib import Path
from time import perf_counter, sleep

from langchain_ollama import OllamaEmbeddings
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.operations import SearchIndexModel


def load_policies() -> list[dict]:
    """Load business policies from the JSON data file."""

    # Resolve the data file relative to this module, not the
    # current working directory.
    data_file = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "policies.json"
    )

    with data_file.open(encoding="utf-8") as file:
        policies = json.load(file)

    return policies


def generate_embeddings(
    policies: list[dict]
) -> list[list[float]]:
    """Generate semantic embeddings for the business policies.

    Args:
        policies: Business policy documents.

    Returns:
        Embedding vectors in the same order as the policies.
    """

    client = OllamaEmbeddings(
        model="nomic-embed-text:v1.5",
        base_url="http://localhost:11434"
    )

    # Extract policy content for batch embedding generation.
    texts = [policy["content"] for policy in policies]
    embeddings = client.embed_documents(texts)

    return embeddings


def ensure_vector_index(collection: Collection) -> None:
    """Create the vector search index if it does not exist.

    Wait for the index to become queryable before continuing.

    Args:
        collection: MongoDB policy collection.

    Raises:
        TimeoutError: If the index is not queryable within 60 seconds.
    """

    index_name = "policy_vector_index"

    existing_indexes = list(
        collection.list_search_indexes(name=index_name)
    )

    if not existing_indexes:
        index_model = SearchIndexModel(
            name=index_name,
            type="vectorSearch",
            definition={
                "fields": [
                    {
                        "type": "vector",
                        "path": "embedding",
                        "numDimensions": 768,
                        "similarity": "cosine"
                    }
                ]
            }
        )

        collection.create_search_index(model=index_model)
        print(f"Created vector index: {index_name}")
    else:
        print(f"Vector index already exists: {index_name}")

    # Index creation is asynchronous.
    deadline = perf_counter() + 60
    queryable = False

    while not queryable and perf_counter() < deadline:
        indexes = list(
            collection.list_search_indexes(name=index_name)
        )

        queryable = bool(
            indexes and indexes[0].get("queryable")
        )

        if not queryable:
            sleep(1)

    if not queryable:
        raise TimeoutError(
            f"Vector index {index_name} is not queryable"
        )

    print(f"Vector index ready: {index_name}")


def persist_policies(
    policies: list[dict],
    embeddings: list[list[float]]
) -> None:
    """Persist business policies and their embeddings in MongoDB.

    Existing policies are replaced to support repeatable ingestion.

    Args:
        policies: Business policy documents.
        embeddings: Corresponding semantic embedding vectors.

    Raises:
        ValueError: If policy and embedding counts differ.
    """

    # Validate counts before performing any database writes.
    if len(policies) != len(embeddings):
        raise ValueError(
            "Policy and embedding counts do not match"
        )

    # Direct connection avoids replica set hostname discovery
    # issues with MongoDB running inside local Docker.
    mongodb_uri = (
        "mongodb://127.0.0.1:27017/"
        "?directConnection=true"
    )

    with MongoClient(
        mongodb_uri,
        serverSelectionTimeoutMS=5000
    ) as client:

        collection = client["caffeinated_moose"]["policies"]

        # Enforce uniqueness of the business identifier.
        collection.create_index(
            "policy_id",
            unique=True
        )

        # Pair each policy with its corresponding embedding.
        for policy, embedding in zip(
            policies, embeddings, strict=True
        ):
            document = {
                **policy,
                "embedding": embedding
            }

            # Replace existing policies or insert new ones
            # to support idempotent ingestion.
            collection.replace_one(
                {"policy_id": policy["policy_id"]},
                document,
                upsert=True
            )

            print(
                f"Ingested: {policy['policy_id']} | "
                f"{policy['title']} | "
                f"Dimensions: {len(embedding)}"
            )

        print(f"\nTotal documents: {collection.count_documents({})}")
        ensure_vector_index(collection)


def main() -> None:
    """Orchestrate and measure the policy ingestion workflow."""

    start_time = perf_counter()

    policies = load_policies()
    embeddings = generate_embeddings(policies)
    persist_policies(policies, embeddings)

    elapsed_ms = (perf_counter() - start_time) * 1000

    print(f"Elapsed time: {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    main()
