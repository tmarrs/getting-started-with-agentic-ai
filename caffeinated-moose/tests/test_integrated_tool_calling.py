from time import perf_counter

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_ollama import ChatOllama

from demo04_tools.business_tools import (
    get_product,
    get_order,
    get_shipment,
)


def test_integrated_tool_calling() -> None:
    """Verify LLM-driven tool calling and response generation."""
    tools = [get_product, get_order, get_shipment]
    tools_by_name = {tool.name: tool for tool in tools}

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

    start = perf_counter()

    # 1. Probabilistic tool selection
    response = llm_with_tools.invoke(messages)

    assert len(response.tool_calls) == 1

    tool_call = response.tool_calls[0]

    # 2. Deterministic tool invocation
    selected_tool = tools_by_name[tool_call["name"]]
    result = selected_tool.invoke(tool_call["args"])

    # 3. Provide business data to Granite
    messages.append(response)

    messages.append(
        ToolMessage(
            content=result,
            name=tool_call["name"],
            tool_call_id=tool_call["id"],
        )
    )

    # 4. Generate the customer response
    final_response = llm.invoke(messages)

    elapsed = perf_counter() - start

    print(f"\nCustomer question: {query}")
    print(f"Selected tool: {tool_call['name']}")
    print(f"Tool arguments: {tool_call['args']}")
    print(f"Business data: {result}")
    print(f"Final answer: {final_response.content}")
    print(f"Total elapsed: {elapsed:.2f} seconds")

    assert tool_call["name"] == "get_product"
    assert "PRD-001" in result
    assert final_response.content.strip()