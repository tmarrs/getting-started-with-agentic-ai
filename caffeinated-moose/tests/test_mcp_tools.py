import asyncio

from langchain_mcp_adapters.client import MultiServerMCPClient


def test_mcp_tools() -> None:
    """Verify MCP tool discovery and invocation."""

    async def run_test() -> None:
        client = MultiServerMCPClient(
            {
                "caffeinated-moose": {
                    "url": "http://127.0.0.1:8000/mcp",
                    "transport": "streamable_http",
                }
            }
        )

        # 1. Discover available tools through MCP.
        tools = await client.get_tools()

        print("\nSTEP 1: Discover available tools")

        for tool in tools:
            print(f"\nName: {tool.name}")
            print(f"Description: {tool.description}")
            print(f"Arguments: {tool.args}")
            print(f"Metadata: {tool.metadata}")

        tools_by_name = {tool.name: tool for tool in tools}

        metadata = tools_by_name["get_product"].metadata
        assert metadata is not None
        assert metadata["_meta"]["category"] == "informational"

        expected_tools = {
            "get_product",
            "get_order",
            "get_shipment",
        }

        assert expected_tools.issubset(set(tools_by_name))

        # 2. Retrieve business data by explicitly invoking
        #    a discovered tool (through MCP).
        print("\nSTEP 2: Retrieve business data")
        print("Selected tool: get_product")
        print("Input arguments: {'product_name': 'Dark Roast Coffee'}")

        result = await tools_by_name["get_product"].ainvoke(
            {"product_name": "Dark Roast Coffee"}
        )

        print(f"Business data: {result}")

        assert "PRD-001" in str(result)

    asyncio.run(run_test())