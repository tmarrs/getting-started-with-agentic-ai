import asyncio
from time import perf_counter

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_ollama import ChatOllama
from langchain_mcp_adapters.client import MultiServerMCPClient


def test_integrated_mcp_tool_calling() -> None:
    """Verify LLM-driven MCP tool calling."""

    async def run_test() -> None:
        client = MultiServerMCPClient(
            {
                "caffeinated-moose": {
                    "url": "http://127.0.0.1:8000/mcp",
                    "transport": "streamable_http",
                }
            }
        )

        start = perf_counter()

        # 1. Discover available business tools through MCP
        tools = await client.get_tools()
        tools_by_name = {tool.name: tool for tool in tools}

        print("\nSTEP 1: Discover available tools")
        print(f"Available tools: {list(tools_by_name)}")

        llm = ChatOllama(
            model="granite4:3b",
            base_url="http://localhost:11434",
            temperature=0,
        )

        llm_with_tools = llm.bind_tools(tools)

        query = (
            "Do you have five pounds of dark roast coffee in stock?"
        )

        messages = [
            SystemMessage(
                content=(
                    "You are the AI Fulfillment Assistant for "
                    "The Caffeinated Moose. Use the available "
                    "tools to obtain business information. "
                    "Never invent business data. "
                    "Answer in no more than two sentences."
                )
            ),
            HumanMessage(content=query),
        ]

        # 2. Use Granite to infer the tool and extract its arguments (Probabilistic tool selection).
        print("\nSTEP 2: Probabilistic tool selection")
        print(f"Customer question: {query}")
        response = await llm_with_tools.ainvoke(messages)

        assert len(response.tool_calls) == 1

        tool_call = response.tool_calls[0]

        print(f"Selected tool: {tool_call['name']}")
        print(f"Extracted arguments: {tool_call['args']}")

        # 3. Retrieve business data by invoking the selected tool
        #    with the inferred arguments (through MCP).

        print("\nSTEP 3: Retrieve business data")

        selected_tool = tools_by_name[tool_call["name"]]
        result = await selected_tool.ainvoke(tool_call["args"])

        print(f"Business data: {result}")

        # 4. Provide the retrieved business data and conversation
        #    to Granite to generate a natural-language answer.
        print("\nSTEP 4: Generate customer answer")

        messages.append(response)

        messages.append(
            ToolMessage(
                content=result,
                name=tool_call["name"],
                tool_call_id=tool_call["id"],
            )
        )

        final_response = await llm.ainvoke(messages)

        print(f"Final answer: {final_response.content}")

        elapsed = perf_counter() - start

        print(f"\nCustomer question: {query}")
        print(f"Selected tool: {tool_call['name']}")
        print(f"Tool arguments: {tool_call['args']}")
        print(f"Business data: {result}")
        print(f"Final answer: {final_response.content}")
        print(f"Total elapsed: {elapsed:.2f} seconds")

        assert tool_call["name"] == "get_product"
        assert "PRD-001" in str(result)
        assert final_response.content.strip()

    asyncio.run(run_test())