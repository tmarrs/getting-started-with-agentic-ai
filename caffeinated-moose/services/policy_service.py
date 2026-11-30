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