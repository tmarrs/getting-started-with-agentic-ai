# ============================================================
# AI Fulfillment Agent Scenario Tests
#
# The Caffeinated Moose
#
# Verifies agent-driven business inquiries using existing
# MCP tools and LangGraph orchestration.
#
# Includes single-tool and multiple-tool scenarios.
# ============================================================

import asyncio

import pytest

from langchain_core.messages import AIMessage, ToolMessage

from demo05_agents.fulfillment_agent import FulfillmentAgent


# ------------------------------------------------------------
# Verify agent-driven business scenarios
# ------------------------------------------------------------
@pytest.mark.parametrize(
    "query, expected_results",
    [
        (
            "What is the status of order ORD-1001?",
            {
                "get_order": "SHIPPED",
            },
        ),
        (
            "Where is the shipment for order ORD-1001?",
            {
                "get_shipment": "IN_TRANSIT",
            },
        ),
        (
            "What is the status of order ORD-1001 "
            "and where is its shipment?",
            {
                "get_order": "SHIPPED",
                "get_shipment": "IN_TRANSIT",
            },
        ),
    ],
    ids=[
        "order-inquiry",
        "shipment-inquiry",
        "combined-inquiry",
    ],
)
def test_fulfillment_agent_scenarios(
    query: str,
    expected_results: dict[str, str],
) -> None:
    """Verify agent-driven business inquiries."""

    asyncio.run(
        verify_agent_scenario(query, expected_results)
    )


# ------------------------------------------------------------
# Execute and verify the asynchronous agent workflow
# ------------------------------------------------------------
async def verify_agent_scenario(
    query: str,
    expected_results: dict[str, str],
) -> None:
    """Verify tool selection, business data and final response."""

    # 1. Construct and compile the agent.
    agent = FulfillmentAgent()
    await agent.create_agent()

    # 2. Submit the customer query.
    result = await agent.invoke_agent(query)

    # 3. Extract the execution results from the graph state.
    messages = result["messages"]

    tool_calls = [
        tool_call
        for message in messages
        if isinstance(message, AIMessage)
        for tool_call in message.tool_calls
    ]

    tool_messages = [
        message
        for message in messages
        if isinstance(message, ToolMessage)
    ]

    final_response = messages[-1]

    # 4. Verify the agent execution results.
    print("\nVERIFY AGENT SCENARIO")
    print(f"Customer query: {query}")

    for tool_name, expected_result in expected_results.items():

        # Verify that the expected tool was selected.
        assert any(
            call["name"] == tool_name
            for call in tool_calls
        )

        print(f"PASS - Correct tool selected: {tool_name}")

        # Verify the business data returned by the tool.
        assert any(
            message.name == tool_name
            and expected_result in str(message.content)
            for message in tool_messages
        )

        print(
            f"PASS - Correct business data retrieved: "
            f"{expected_result}"
        )

    # Verify that the agent generated a final response.
    assert isinstance(final_response, AIMessage)
    assert not final_response.tool_calls
    assert final_response.content.strip()

    print("PASS - Final customer response generated")