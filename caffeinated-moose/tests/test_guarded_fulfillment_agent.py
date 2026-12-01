# ============================================================
# Guarded Fulfillment Agent Integration Tests
#
# The Caffeinated Moose
#
# Verify the complete demo06 agent workflow:
#
#   - Intent Recognition
#   - AI inference and tool selection
#   - MCP tool execution
#   - Authoritative business decisions
#   - Response Guardrail enforcement
#   - LangGraph orchestration
#
# These tests exercise actual infrastructure and AI inference.
# ============================================================

import asyncio

import pytest

from langchain_core.messages import AIMessage, ToolMessage

from business.eligibility_status import EligibilityStatus
from demo06_guardrails.fulfillment_agent import FulfillmentAgent


# ------------------------------------------------------------
# Verify authoritative business decisions
#
# Exercise return and damage eligibility policies using
# actual customer requests.
#
# Verify that:
#   1. Intent Recognition identifies the required tool.
#   2. The tool produces the expected business decision.
#   3. The guardrail constructs the authoritative response.
# ------------------------------------------------------------
@pytest.mark.parametrize(
    "query, required_tool, expected_status, policy_id, prefix",
    [
        (
            "Can I return unopened coffee that I purchased 40 days ago?",
            "evaluate_return_eligibility",
            EligibilityStatus.NOT_ELIGIBLE,
            "POL-001",
            "You are not eligible.",
        ),
        (
            "Can I return unopened coffee that I purchased 20 days ago?",
            "evaluate_return_eligibility",
            EligibilityStatus.ELIGIBLE,
            "POL-001",
            "You are eligible.",
        ),
        (
            "Can I return unopened coffee that I purchased 30 days ago?",
            "evaluate_return_eligibility",
            EligibilityStatus.ELIGIBLE,
            "POL-001",
            "You are eligible.",
        ),
        (
            "Can I return my coffee?",
            "evaluate_return_eligibility",
            EligibilityStatus.INSUFFICIENT_INFORMATION,
            "POL-001",
            "Additional information is required.",
        ),
        (
            "My coffee arrived damaged 10 days ago. "
            "Can I get a replacement?",
            "evaluate_damage_eligibility",
            EligibilityStatus.NOT_ELIGIBLE,
            "POL-005",
            "You are not eligible.",
        ),
        (
            "My coffee arrived damaged 5 days ago. "
            "Can I get a replacement?",
            "evaluate_damage_eligibility",
            EligibilityStatus.ELIGIBLE,
            "POL-005",
            "You are eligible.",
        ),
    ],
    ids=[
        "return-40-days",
        "return-20-days",
        "return-30-days",
        "return-missing-facts",
        "damage-10-days",
        "damage-5-days",
    ],
)
def test_authoritative_decision(
    query: str,
    required_tool: str,
    expected_status: EligibilityStatus,
    policy_id: str,
    prefix: str,
) -> None:
    """Verify authoritative business decision enforcement."""

    async def run_test() -> None:
        agent = FulfillmentAgent()
        await agent.create_agent()

        result = await agent.invoke_agent(query)

        # Verify the mandatory business decision requirement.
        assert result["required_tools"] == [required_tool]
        assert not result["unsupported_request"]

        # Verify the authoritative tool result.
        decision = agent.get_authoritative_result(
            result["messages"],
            required_tool,
        )

        assert decision is not None
        assert decision.status == expected_status
        assert decision.policy_id == policy_id

        # Verify the final response was constructed from
        # the authoritative decision rather than generated
        # independently by the LLM.
        response = result["messages"][-1].content

        print(f"\nFinal response: {response}")

        assert response == f"{prefix} {decision.reason}"

    asyncio.run(run_test())


# ------------------------------------------------------------
# Verify informational requests
#
# Informational requests do not require authoritative
# eligibility decisions.
#
# Verify that the agent retrieves the appropriate business
# information and that the Response Guardrail preserves
# the generated LLM response.
# ------------------------------------------------------------
@pytest.mark.parametrize(
    "query, expected_tools",
    [
        (
            "What is your return policy?",
            {"retrieve_business_policies"},
        ),
        (
            "What is the status of order ORD-1001?",
            {"get_order"},
        ),
        (
            "What is the status of order ORD-1001 "
            "and what is your shipping policy?",
            {"get_order", "retrieve_business_policies"},
        ),
    ],
    ids=[
        "general-policy-question",
        "order-status",
        "combined-informational-request",
    ],
)
def test_informational_request(
    query: str,
    expected_tools: set[str],
) -> None:
    """Verify ordinary informational agent behavior."""

    async def run_test() -> None:
        agent = FulfillmentAgent()
        await agent.create_agent()

        result = await agent.invoke_agent(query)

        # No authoritative business decision is required.
        assert result["required_tools"] == []
        assert not result["unsupported_request"]
        assert result["guardrail_attempts"] == 0

        # Verify successful informational tool execution.
        executed_tools = {
            message.name
            for message in result["messages"]
            if isinstance(message, ToolMessage)
            and message.status == "success"
        }

        assert expected_tools.issubset(executed_tools)

        # Verify that no eligibility tool was executed.
        assert "evaluate_return_eligibility" not in executed_tools
        assert "evaluate_damage_eligibility" not in executed_tools

        # Verify that the agent returned a response.
        final_message = result["messages"][-1]

        assert isinstance(final_message, AIMessage)
        assert final_message.content
        assert not final_message.tool_calls

        print(f"\nFinal response: {final_message.content}")

    asyncio.run(run_test())


# ------------------------------------------------------------
# Verify unsupported mixed requests
#
# This demonstration supports a single authoritative
# eligibility request at a time.
#
# A mixed eligibility and informational request must
# bypass inference and tool execution and receive the
# appropriate guardrail response.
# ------------------------------------------------------------
def test_unsupported_request() -> None:
    """Verify enforcement of the supported request scope."""

    async def run_test() -> None:
        agent = FulfillmentAgent()
        await agent.create_agent()

        query = (
            "Can I return unopened coffee purchased 20 days ago "
            "and what is the status of order ORD-1001?"
        )

        result = await agent.invoke_agent(query)

        assert result["required_tools"] == [
            "evaluate_return_eligibility"
        ]

        assert result["unsupported_request"]
        assert result["guardrail_attempts"] == 0

        # Unsupported requests must not execute business tools.
        assert not any(
            isinstance(message, ToolMessage)
            for message in result["messages"]
        )

        response = result["messages"][-1].content

        print(f"\nFinal response: {response}")

        assert response == (
            "Please submit your eligibility question "
            "separately from your other requests."
        )

    asyncio.run(run_test())

# ------------------------------------------------------------
# Verify insufficient knowledge handling
#
# Preserve the behavior established during Day 3:
#
#   - In-domain questions without supporting business data.
#   - Out-of-domain questions unrelated to our business.
#
# The agent must acknowledge insufficient knowledge or
# unsupported subject matter rather than fabricate answers.
#
# Neither request requires an authoritative eligibility
# decision.
# ------------------------------------------------------------
@pytest.mark.parametrize(
    "query",
    [
        "Do you offer a veterans discount?",
        "Who won the Super Bowl?",
    ],
    ids=[
        "insufficient-knowledge-in-domain",
        "insufficient-knowledge-out-of-domain",
    ],
)
def test_insufficient_knowledge(query: str) -> None:
    """Verify that unsupported knowledge is not fabricated."""

    async def run_test() -> None:
        agent = FulfillmentAgent()
        await agent.create_agent()

        result = await agent.invoke_agent(query)

        # Neither question requires an eligibility decision.
        assert result["required_tools"] == []
        assert not result["unsupported_request"]
        assert result["guardrail_attempts"] == 0

        # Verify that the final response acknowledges
        # insufficient knowledge or domain limitations.
        final_message = result["messages"][-1]

        assert isinstance(final_message, AIMessage)
        assert not final_message.tool_calls
        assert isinstance(final_message.content, str)

        response = final_message.content.lower()

        print(f"\nFinal response: {final_message.content}")

        assert any(
            phrase in response
            for phrase in [
                "insufficient information",
                "not enough information",
                "no information",
                "do not have information",
                "don't have information",
                "unable to answer",
                "cannot answer",
                "outside",
                "not related",
                "not relevant",
                "do not include information",
            ]
        )

    asyncio.run(run_test())