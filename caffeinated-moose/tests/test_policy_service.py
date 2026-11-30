# ============================================================
# Business Policy Service Tests
#
# The Caffeinated Moose
#
# Verifies business policy retrieval and context construction
# independently of MCP and agent orchestration.
# ============================================================

import pytest

from services.policy_service import PolicyService


# ------------------------------------------------------------
# Verify business policy retrieval
# ------------------------------------------------------------
@pytest.mark.parametrize(
    "query, expected_policy, expected_content",
    [
        (
            "What is your return policy for unopened coffee?",
            "POL-001 | Return Policy",
            "within 30 days of purchase",
        ),
        (
            "How much does standard shipping cost?",
            "POL-002 | Shipping Policy",
            "Standard shipping costs $5.99",
        ),
    ],
    ids=[
        "return-policy",
        "shipping-policy",
    ],
)
def test_retrieve_business_policies(
    query: str,
    expected_policy: str,
    expected_content: str,
) -> None:
    """Verify retrieval and assembly of business policy context."""

    service = PolicyService()

    # 1. Retrieve relevant business policies.
    context = service.retrieve_business_policies(query)

    # 2. Verify the retrieved business policy context.
    print("\nVERIFY POLICY RETRIEVAL")
    print(f"Customer query: {query}")
    print(f"Expected policy: {expected_policy}")
    print(f"Expected content: {expected_content}")

    assert expected_policy in context
    print("PASS - Correct business policy retrieved")

    assert expected_content in context
    print("PASS - Correct business policy content retrieved")