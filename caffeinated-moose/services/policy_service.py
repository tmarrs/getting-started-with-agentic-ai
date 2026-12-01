# ============================================================
# Business Policy Service
#
# The Caffeinated Moose
#
# Retrieves relevant business policies using semantic search
# and assembles policy context for grounded AI responses.
#
# Reuses existing embedding, semantic search and context
# building capabilities.
# ============================================================

import os

from pymongo import MongoClient

from time import perf_counter

from demo02_embeddings.semantic_search import (
    generate_query_embedding,
    search_policies,
    display_results,
)
from demo03_rag.basic_rag import build_context


class PolicyService:
    """Provide access to relevant business policy knowledge."""

    # --------------------------------------------------------
    # Retrieve relevant business policies
    # --------------------------------------------------------
    def retrieve_business_policies(self, query: str) -> str:
        """Retrieve and assemble relevant business policies.

        Args:
            query: Customer question about business policies.

        Returns:
            Formatted business policy context.
        """

        print("\nRETRIEVE BUSINESS POLICIES")
        print(f"Input - Customer question: {query}")

        start = perf_counter()

        # 1. Generate the query embedding.
        embedding = generate_query_embedding(query)

        print("\nSTEP 1: Generate query embedding")
        print(f"Input - Query: {query}")
        print(f"Output - Embedding dimensions: {len(embedding)}")

        # 2. Retrieve relevant business policies.
        print("\nSTEP 2: Search business policies")
        print(f"Input - Embedding dimensions: {len(embedding)}")

        policies = search_policies(embedding)

        print(f"Output - Policies retrieved: {len(policies)}")
        display_results(policies)

        # 3. Assemble business policy context.
        print("\nSTEP 3: Build business policy context")
        print(f"Input - Retrieved policies: {len(policies)}")

        context = build_context(policies)

        print(f"Output - Business policy context:\n{context}")

        elapsed = perf_counter() - start

        print(f"\nPolicy retrieval time: {elapsed:.2f} seconds")

        return context

    # --------------------------------------------------------
    # Retrieve authoritative eligibility criteria
    # --------------------------------------------------------
    def get_eligibility_criteria(self, policy_id: str) -> dict:
        """Retrieve structured eligibility criteria by policy ID.

        Args:
            policy_id: Unique business policy identifier.

        Returns:
            Authoritative business eligibility criteria.

        Raises:
            ValueError: If the policy or eligibility criteria
                cannot be found.
        """

        mongodb_uri = os.getenv(
            "MONGODB_URI",
            "mongodb://127.0.0.1:27017/?directConnection=true"
        )

        with MongoClient(
            mongodb_uri,
            serverSelectionTimeoutMS=5000
        ) as client:

            collection = client["caffeinated_moose"]["policies"]

            policy = collection.find_one(
                {"policy_id": policy_id},
                {"_id": 0, "eligibility": 1}
            )

        if policy is None:
            raise ValueError(f"Policy not found: {policy_id}")

        criteria = policy.get("eligibility")

        if not isinstance(criteria, dict) or not criteria:
            raise ValueError(
                f"Eligibility criteria not found: {policy_id}"
            )

        return criteria