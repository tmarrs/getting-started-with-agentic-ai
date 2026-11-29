import json
from time import perf_counter

import pytest

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_ollama import ChatOllama

from demo04_tools.business_tools import (
    get_product,
    get_order,
    get_shipment,
)


@pytest.mark.parametrize(
    "query, expected_tool, expected_argument, expected_value",
    [
        (
            "Do you have five pounds of dark roast coffee in stock?",
            "get_product",
            "product_name",
            "dark roast coffee",
        ),
        (
            "What is the status of order ORD-1001?",
            "get_order",
            "order_id",
            "ORD-1001",
        ),
        (
            "Where is my shipment for order ORD-1001?",
            "get_shipment",
            "order_id",
            "ORD-1001",
        ),
    ],
    ids=["product", "order", "shipment"],
)
def test_parameterized_tool_selection(
    query: str,
    expected_tool: str,
    expected_argument: str,
    expected_value: str,
) -> None:
    """Verify probabilistic tool selection and argument extraction."""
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

    assert tool_call["name"] == expected_tool
    assert (
        tool_call["args"][expected_argument].casefold()
        == expected_value.casefold()
    )