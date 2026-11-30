# ============================================================
# AI Fulfillment Agent Integration Test
#
# The Caffeinated Moose
#
# Verifies LangGraph agent orchestration using AI inference
# and existing MCP business capabilities.
#
# Uses the same customer query as the Day 4 integrated
# MCP tool calling test for direct comparison.
# ============================================================

import asyncio

from langchain_core.messages import AIMessage, ToolMessage

from demo05_agents.fulfillment_agent import FulfillmentAgent


# ------------------------------------------------------------
# Verify agent-driven product inquiry
# ------------------------------------------------------------
def test_agent_product_inquiry() -> None:
    """Verify agent orchestration of a product inquiry."""

    asyncio.run(verify_product_inquiry())


# ------------------------------------------------------------
# Execute and verify the asynchronous agent workflow
# ------------------------------------------------------------
async def verify_product_inquiry() -> None:
    """Verify tool selection, business data and final response."""

    query = (
        "Do you have five pounds of dark roast coffee in stock?"
    )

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
    print("\nVERIFY AGENT EXECUTION")

    assert any(
        call["name"] == "get_product"
        for call in tool_calls
    )
    print("PASS - Correct business tool selected")

    assert any(
        message.name == "get_product"
        and "PRD-001" in str(message.content)
        for message in tool_messages
    )
    print("PASS - Correct business data retrieved")

    assert isinstance(final_response, AIMessage)
    assert not final_response.tool_calls
    assert final_response.content.strip()

    print("PASS - Final customer response generated")