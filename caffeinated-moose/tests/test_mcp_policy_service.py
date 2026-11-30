# ============================================================
# MCP Business Policy Service Tests
#
# The Caffeinated Moose
#
# Verifies discovery and invocation of business policy
# retrieval through MCP, independently of agent orchestration.
# ============================================================

import asyncio

import pytest
from langchain_mcp_adapters.client import MultiServerMCPClient


# ------------------------------------------------------------
# Discover and invoke the business policy tool
# ------------------------------------------------------------
async def invoke_policy_tool(query: str) -> str:
    """Retrieve business policies through MCP."""

    client = MultiServerMCPClient(
        {
            "caffeinated-moose": {
                "url": "http://127.0.0.1:8000/mcp",
                "transport": "streamable_http",
            }
        }
    )

    # 1. Discover MCP tools.
    print("\nSTEP 1: Discover MCP tools")
    tools = await client.get_tools()

    for tool in tools:
        print(f"Discovered tool: {tool.name}")

    # 2. Locate the business policy tool.
    print("\nSTEP 2: Locate business policy tool")

    policy_tool = next(
        (
            tool for tool in tools
            if tool.name == "retrieve_business_policies"
        ),
        None,
    )

    assert policy_tool is not None
    print(f"Located tool: {policy_tool.name}")

    # 3. Invoke the business policy tool.
    print("\nSTEP 3: Invoke business policy tool")
    print(f"Input - Customer query: {query}")

    result = await policy_tool.ainvoke({"query": query})
    context = str(result)

    print(f"Output - Policy context:\n{context}")

    return context


# ------------------------------------------------------------
# Verify business policy retrieval through MCP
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
def test_mcp_policy_service(
    query: str,
    expected_policy: str,
    expected_content: str,
) -> None:
    """Verify business policy retrieval through MCP."""

    context = asyncio.run(invoke_policy_tool(query))

    # 4. Verify the retrieved business policy context.
    print("\nSTEP 4: Verify policy context")

    assert expected_policy in context
    print("PASS - Correct business policy retrieved")

    assert expected_content in context
    print("PASS - Correct business policy content retrieved")