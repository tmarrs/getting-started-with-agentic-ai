import asyncio

import pytest

from langchain_mcp_adapters.client import MultiServerMCPClient


@pytest.mark.parametrize(
    "tool_name, args, expected_result",
    [
        (
            "get_order",
            {"order_id": "ORD-1001"},
            "SHIPPED",
        ),
        (
            "get_shipment",
            {"order_id": "ORD-1001"},
            "IN_TRANSIT",
        ),
        (
            "get_product",
            {"product_name": "Unknown Coffee"},
            "Product not found.",
        ),
        (
            "get_order",
            {"order_id": "ORD-9999"},
            "Order not found.",
        ),
        (
            "get_shipment",
            {"order_id": "ORD-1002"},
            "No shipment found for this order.",
        ),
    ],
    ids=[
        "order-found",
        "shipment-found",
        "product-not-found",
        "order-not-found",
        "shipment-not-found",
    ],
)
def test_mcp_tool_scenarios(
    tool_name: str,
    args: dict,
    expected_result: str,
) -> None:
    """Verify successful and unsuccessful MCP business lookups."""

    async def run_test() -> None:
        client = MultiServerMCPClient(
            {
                "caffeinated-moose": {
                    "url": "http://127.0.0.1:8000/mcp",
                    "transport": "streamable_http",
                }
            }
        )

        # 1. Discover available tools through MCP
        tools = await client.get_tools()
        tools_by_name = {tool.name: tool for tool in tools}

        # 2. Retrieve business data by explicitly invoking
        #    a discovered tool (through MCP).
        print(f"\nSelected tool: {tool_name}")
        print(f"Input arguments: {args}")

        result = await tools_by_name[tool_name].ainvoke(args)

        print(f"Business data: {result}")

        assert expected_result in str(result)

    asyncio.run(run_test())