import asyncio

import pytest
from langchain_mcp_adapters.client import MultiServerMCPClient

from business.eligibility_result import EligibilityResult
from business.eligibility_status import EligibilityStatus


def create_mcp_client() -> MultiServerMCPClient:
    """Create an MCP client for integration testing."""

    client = MultiServerMCPClient(
        {
            "caffeinated-moose": {
                "url": "http://127.0.0.1:8000/mcp",
                "transport": "streamable_http",
            }
        }
    )

    return client


def test_mcp_tool_metadata() -> None:
    """Verify informational and authoritative tool metadata."""

    async def run_test() -> None:
        client = create_mcp_client()
        tools = await client.get_tools()

        tools_by_name = {tool.name: tool for tool in tools}

        informational_tools = {
            "get_product",
            "get_order",
            "get_shipment",
            "retrieve_business_policies",
        }

        authoritative_tools = {
            "evaluate_return_eligibility": "return_eligibility",
            "evaluate_damage_eligibility": "damage_eligibility",
        }

        expected_tools = (
            informational_tools | set(authoritative_tools)
        )

        assert expected_tools == set(tools_by_name)

        for tool_name in informational_tools:
            metadata = tools_by_name[tool_name].metadata

            assert metadata is not None
            assert metadata["_meta"]["category"] == "informational"

        for tool_name, required_intent in authoritative_tools.items():
            metadata = tools_by_name[tool_name].metadata

            assert metadata is not None
            assert metadata["_meta"]["category"] == "authoritative_decision"
            assert metadata["_meta"]["required_for"] == required_intent

    asyncio.run(run_test())


@pytest.mark.parametrize(
    "days, is_opened, expected_status",
    [
        (20, False, EligibilityStatus.ELIGIBLE),
        (30, False, EligibilityStatus.ELIGIBLE),
        (40, False, EligibilityStatus.NOT_ELIGIBLE),
        (None, None, EligibilityStatus.INSUFFICIENT_INFORMATION),
    ],
    ids=[
        "within-return-window",
        "return-window-boundary",
        "outside-return-window",
        "missing-customer-facts",
    ],
)
def test_mcp_return_eligibility(
    days,
    is_opened,
    expected_status,
) -> None:
    """Verify authoritative return decisions through MCP."""

    async def run_test() -> None:
        client = create_mcp_client()
        tools = await client.get_tools()

        tools_by_name = {tool.name: tool for tool in tools}

        result = await tools_by_name[
            "evaluate_return_eligibility"
        ].ainvoke(
            {
                "days_since_purchase": days,
                "is_opened": is_opened,
            }
        )

        decision = EligibilityResult.model_validate_json(
            result[0]["text"]
        )

        assert decision.status == expected_status
        assert decision.policy_id == "POL-001"
        assert decision.reason

    asyncio.run(run_test())


@pytest.mark.parametrize(
    "days, expected_status",
    [
        (5, EligibilityStatus.ELIGIBLE),
        (10, EligibilityStatus.NOT_ELIGIBLE),
    ],
    ids=[
        "within-reporting-window",
        "outside-reporting-window",
    ],
)
def test_mcp_damage_eligibility(
    days,
    expected_status,
) -> None:
    """Verify authoritative damage decisions through MCP."""

    async def run_test() -> None:
        client = create_mcp_client()
        tools = await client.get_tools()

        tools_by_name = {tool.name: tool for tool in tools}

        result = await tools_by_name[
            "evaluate_damage_eligibility"
        ].ainvoke(
            {"days_since_delivery": days}
        )

        decision = EligibilityResult.model_validate_json(
            result[0]["text"]
        )

        assert decision.status == expected_status
        assert decision.policy_id == "POL-005"
        assert decision.reason

    asyncio.run(run_test())
