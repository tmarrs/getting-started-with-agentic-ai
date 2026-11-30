# ============================================================
# Agent Tool Discovery Tests
#
# The Caffeinated Moose
#
# Verifies dynamic discovery of MCP business capabilities
# independently of inference and tool execution.
# ============================================================

import asyncio

from demo05_agents.fulfillment_agent import FulfillmentAgent


# ------------------------------------------------------------
# Verify dynamic MCP tool discovery
# ------------------------------------------------------------
def test_agent_tool_discovery() -> None:
    """Verify the agent discovers all expected MCP tools."""

    agent = FulfillmentAgent()

    # 1. Discover available MCP tools.
    print("\nSTEP 1: Discover MCP tools")

    tools = asyncio.run(agent.discover_tools())

    discovered_tools = {tool.name for tool in tools}

    for tool in tools:
        print(f"Discovered tool: {tool.name}")

    # 2. Define the expected business capabilities.
    expected_tools = {
        "get_product",
        "get_order",
        "get_shipment",
        "retrieve_business_policies",
    }

    # 3. Verify the expected capabilities are available.
    print("\nSTEP 2: Verify discovered tools")

    assert expected_tools.issubset(discovered_tools)

    print("PASS - All expected MCP tools discovered")
    print("PASS - New business policy capability discovered")