import asyncio

import pytest
from langchain_core.messages import HumanMessage

from demo06_guardrails.fulfillment_agent import FulfillmentAgent


def test_authoritative_tool_mapping() -> None:
    """Verify deterministic mapping of intents to MCP tools."""

    async def run_test() -> None:
        agent = FulfillmentAgent()

        tools = await agent.discover_tools()

        authoritative_tools = agent.identify_authoritative_tools(
            tools
        )

        assert authoritative_tools == {
            "return_eligibility": "evaluate_return_eligibility",
            "damage_eligibility": "evaluate_damage_eligibility",
        }

    asyncio.run(run_test())


@pytest.mark.parametrize(
    "query, expected_tools, expected_unsupported",
    [
        (
            "Can I return unopened coffee that I purchased "
            "40 days ago?",
            ["evaluate_return_eligibility"],
            False,
        ),
        (
            "My coffee arrived damaged 10 days ago. "
            "Can I get a replacement?",
            ["evaluate_damage_eligibility"],
            False,
        ),
        (
            "Can I return my coffee?",
            ["evaluate_return_eligibility"],
            False,
        ),
        (
            "What is your return policy?",
            [],
            False,
        ),
        (
            "What is the status of order ORD-1001?",
            [],
            False,
        ),
        (
            "What is the status of order ORD-1001 "
            "and what is your shipping policy?",
            [],
            False,
        ),
        (
            "Can I return unopened coffee purchased 20 days ago "
            "and what is the status of order ORD-1001?",
            ["evaluate_return_eligibility"],
            True,
        ),
    ],
    ids=[
        "return-eligibility",
        "damage-eligibility",
        "missing-customer-facts",
        "general-policy-question",
        "order-status",
        "combined-informational-request",
        "mixed-eligibility-request",
    ],
)
def test_intent_recognition(
    query: str,
    expected_tools: list[str],
    expected_unsupported: bool,
) -> None:
    """Verify customer intent and mandatory tool obligations."""

    async def run_test() -> None:
        agent = FulfillmentAgent()

        agent.tools = await agent.discover_tools()

        agent.authoritative_tools = (
            agent.identify_authoritative_tools(agent.tools)
        )

        agent.intent_llm = agent.create_intent_llm()

        state = {
            "messages": [HumanMessage(content=query)],
            "required_tools": [],
            "unsupported_request": False,
            "guardrail_attempts": 0,
        }

        result = await agent.recognize_intent(state)

        assert result["required_tools"] == expected_tools
        assert result["unsupported_request"] == expected_unsupported
        assert result["guardrail_attempts"] == 0

    asyncio.run(run_test())
