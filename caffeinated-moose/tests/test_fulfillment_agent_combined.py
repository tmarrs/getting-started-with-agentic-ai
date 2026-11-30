# ============================================================
# Fulfillment Agent Combined Business Capability Tests
#
# The Caffeinated Moose
#
# Verifies the agent combines operational business data
# and business knowledge to answer customer questions.
# ============================================================

import asyncio

from langchain_core.messages import AIMessage, ToolMessage

from demo05_agents.fulfillment_agent import FulfillmentAgent


# ------------------------------------------------------------
# Execute the agent with a combined business question
# ------------------------------------------------------------
async def invoke_combined_agent(query: str) -> dict:
    """Initialize and invoke the fulfillment agent."""

    agent = FulfillmentAgent()

    await agent.create_agent()
    result = await agent.invoke_agent(query)

    return result


# ------------------------------------------------------------
# Verify combined business data and knowledge retrieval
# ------------------------------------------------------------
def test_agent_combined_business_capabilities() -> None:
    """Verify the agent combines business data and knowledge."""

    query = (
        "Has my order ORD-1001 shipped, "
        "and can I still cancel it?"
    )

    result = asyncio.run(invoke_combined_agent(query))
    messages = result["messages"]

    # 1. Verify tool selection.
    print("\nVERIFY AGENT TOOL SELECTION")

    selected_tools = {
        tool_call["name"]
        for message in messages
        if isinstance(message, AIMessage)
        for tool_call in message.tool_calls
    }

    assert "get_order" in selected_tools
    print("PASS - Agent selected the order tool")

    assert "retrieve_business_policies" in selected_tools
    print("PASS - Agent selected the policy tool")

    # 2. Verify operational business data.
    print("\nVERIFY OPERATIONAL BUSINESS DATA")

    assert any(
        isinstance(message, ToolMessage)
        and message.name == "get_order"
        and "ORD-1001" in str(message.content)
        and "SHIPPED" in str(message.content)
        for message in messages
    )

    print("PASS - Correct order information retrieved")

    # 3. Verify business knowledge.
    print("\nVERIFY BUSINESS KNOWLEDGE")

    assert any(
        isinstance(message, ToolMessage)
        and message.name == "retrieve_business_policies"
        and "POL-003" in str(message.content)
        and "before it has shipped" in str(message.content)
        for message in messages
    )

    print("PASS - Correct cancellation policy retrieved")

    # 4. Verify final response generation.
    print("\nVERIFY COMBINED AGENT RESPONSE")

    final_message = messages[-1]

    assert isinstance(final_message, AIMessage)
    assert not final_message.tool_calls
    assert final_message.content

    print(f"Final response: {final_message.content}")
    print("PASS - Agent generated a final response")