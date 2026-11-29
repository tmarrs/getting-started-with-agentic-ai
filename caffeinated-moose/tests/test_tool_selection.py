import json
from time import perf_counter

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_ollama import ChatOllama

from demo04_tools.business_tools import (
    get_product,
    get_order,
    get_shipment,
)


def test_product_tool_selection():
    """Verify LLM selection of the product tool."""
    query = "Do you have five pounds of dark roast coffee in stock?"

    tools = [get_product, get_order, get_shipment]

    llm = ChatOllama(
        model="granite4:3b",
        base_url="http://localhost:11434",
        temperature=0,
    )

    llm_with_tools = llm.bind_tools(tools)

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

    start = perf_counter()
    response = llm_with_tools.invoke(messages)
    elapsed = perf_counter() - start

    print(f"\nCustomer question: {query}")
    print(f"Response content: {response.content}")
    print("\nTool calls:")
    print(json.dumps(response.tool_calls, indent=2))
    print(f"\nElapsed: {elapsed:.2f} seconds")

    assert len(response.tool_calls) == 1

    tool_call = response.tool_calls[0]

    assert tool_call["name"] == "get_product"
    assert (
        tool_call["args"]["product_name"].casefold()
        == "dark roast coffee"
    )