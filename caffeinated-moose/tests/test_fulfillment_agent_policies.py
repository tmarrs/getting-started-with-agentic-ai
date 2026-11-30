# ============================================================
# Fulfillment Agent Business Policy Tests
#
# The Caffeinated Moose
#
# Verifies agent-driven retrieval and use of business
# knowledge through MCP.
# ============================================================

import asyncio

from langchain_core.messages import AIMessage, ToolMessage

from demo05_agents.fulfillment_agent import FulfillmentAgent


# ------------------------------------------------------------
# Execute the agent with a business policy question
# ------------------------------------------------------------
async def invoke_policy_agent(query: str) -> dict:
    """Initialize and invoke the fulfillment agent."""

    agent = FulfillmentAgent()

    # 1. Initialize the agent and discover available tools.
    await agent.create_agent()

    # 2. Invoke the agent.
    result = await agent.invoke_agent(query)

    return result


# ------------------------------------------------------------
# Verify agent-driven business policy retrieval
# ------------------------------------------------------------
def test_agent_policy_retrieval() -> None:
    """Verify the agent retrieves and uses business knowledge."""

    query = "Can I return an unopened bag of coffee after 20 days?"

    result = asyncio.run(invoke_policy_agent(query))
    messages = result["messages"]

    # 3. Verify that the agent selected the policy tool.
    print("\nVERIFY AGENT TOOL SELECTION")

    tool_calls = [
        tool_call
        for message in messages
        if isinstance(message, AIMessage)
        for tool_call in message.tool_calls
    ]

    assert any(
        tool_call["name"] == "retrieve_business_policies"
        for tool_call in tool_calls
    )

    print("PASS - Agent selected the business policy tool")

    # 4. Verify that the tool returned the applicable policy.
    print("\nVERIFY TOOL RESPONSE")

    policy_messages = [
        message
        for message in messages
        if isinstance(message, ToolMessage)
        and message.name == "retrieve_business_policies"
    ]

    assert policy_messages

    assert any(
        "POL-001 | Return Policy" in str(message.content)
        and "within 30 days of purchase" in str(message.content)
        for message in policy_messages
    )

    print("PASS - Correct business policy retrieved")

    # 5. Verify that the agent generated a final response.
    print("\nVERIFY AGENT RESPONSE")

    final_message = messages[-1]

    assert isinstance(final_message, AIMessage)
    assert not final_message.tool_calls
    assert final_message.content

    print(f"Final response: {final_message.content}")
    print("PASS - Agent generated a final response")