# ============================================================
# AI Fulfillment Agent
#
# The Caffeinated Moose
#
# Demonstrates agent orchestration using LangGraph,
# LangChain, Ollama and MCP.
#
# LangGraph orchestrates AI inference and business tool
# execution to generate a customer response.
#
# Reuses existing MCP tools and business services.
# ============================================================

from time import perf_counter
from typing import Literal

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool
from langchain_ollama import ChatOllama
from langchain_mcp_adapters.client import MultiServerMCPClient

from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition


class FulfillmentAgent:
    """Orchestrate AI inference and business capabilities."""

    # --------------------------------------------------------
    # Initialize agent dependencies
    # --------------------------------------------------------
    def __init__(self) -> None:
        """Initialize the AI Fulfillment Agent."""

        self.tools: list[BaseTool] = []
        self.llm_with_tools: Runnable | None = None
        self.tool_node: ToolNode | None = None
        self.agent: CompiledStateGraph | None = None

    # --------------------------------------------------------
    # Discover available business tools through MCP
    # --------------------------------------------------------
    async def discover_tools(self) -> list[BaseTool]:
        """Discover available business capabilities."""

        url = "http://127.0.0.1:8000/mcp"

        print("\nSTEP 1: Discover available MCP tools")
        print(f"Input - MCP server: {url}")

        client = MultiServerMCPClient(
            {
                "caffeinated-moose": {
                    "url": url,
                    "transport": "streamable_http",
                }
            }
        )

        tools = await client.get_tools()

        # Restrict discovery to demo05_agents business capabilities.
        supported_tools = {
            "get_product",
            "get_order",
            "get_shipment",
            "retrieve_business_policies",
        }

        tools = [
            tool for tool in tools
            if tool.name in supported_tools
        ]

        print(
            f"Output - Available tools: "
            f"{[tool.name for tool in tools]}"
        )

        return tools

    # --------------------------------------------------------
    # Configure the LLM and bind available tools
    # --------------------------------------------------------
    def create_llm(
        self,
        tools: list[BaseTool],
    ) -> Runnable:
        """Configure Granite with available business tools."""

        print("\nSTEP 2: Configure LLM")
        print("Input - Model: granite4:3b")
        print(f"Input - Tools: {[tool.name for tool in tools]}")

        llm = ChatOllama(
            model="granite4:3b",
            base_url="http://localhost:11434",
            temperature=0,
        )

        llm_with_tools = llm.bind_tools(tools)

        print("Output - LLM configured with business tools")

        return llm_with_tools

    # --------------------------------------------------------
    # Construct and compile the agent orchestration graph
    # --------------------------------------------------------
    async def create_agent(self) -> None:
        """Initialize dependencies and compile the graph."""

        self.tools = await self.discover_tools()
        self.llm_with_tools = self.create_llm(self.tools)
        self.tool_node = ToolNode(self.tools)

        print("\nSTEP 3: Construct and compile agent graph")
        print("Input - State: MessagesState")
        print("Input - Nodes: inference, tools")
        print("Input - Edges:")
        print("  START -> inference")
        print("  inference -> tools (conditional)")
        print("  inference -> END (conditional)")
        print("  tools -> inference")

        # Define the shared graph state.
        graph = StateGraph(MessagesState)

        # Register the executable nodes.
        graph.add_node("inference", self.invoke_llm)
        graph.add_node("tools", self.invoke_tools)

        # Define the execution entry point.
        graph.add_edge(START, "inference")

        # Determine whether tool execution is required.
        graph.add_conditional_edges(
            "inference",
            self.route_next,
            {
                "tools": "tools",
                END: END,
            },
        )

        # Return to inference after executing tools.
        graph.add_edge("tools", "inference")

        # Compile the executable graph.
        self.agent = graph.compile()

        print("Output - Compiled agent graph")

    # --------------------------------------------------------
    # Inference node
    #
    # Probabilistic:
    # Infer the tools and extract their arguments, or
    # generate a natural-language customer response.
    # --------------------------------------------------------
    async def invoke_llm(
        self,
        state: MessagesState,
    ) -> MessagesState:
        """Execute AI inference using the current state."""

        if self.llm_with_tools is None:
            raise RuntimeError("LLM has not been initialized.")

        print("\nINFERENCE NODE")

        # Display the current conversation state.
        for message in state["messages"]:
            print(f"Input - {message.type}: {message.content}")

            if isinstance(message, AIMessage) and message.tool_calls:
                print(
                    f"Input - Prior tool calls: "
                    f"{message.tool_calls}"
                )

        # Invoke Granite using the accumulated messages.
        response = await self.llm_with_tools.ainvoke(
            state["messages"]
        )

        # Display the inference results.
        if response.tool_calls:
            for tool_call in response.tool_calls:
                print(
                    f"Output - Selected tool: "
                    f"{tool_call['name']}"
                )
                print(
                    f"Output - Extracted arguments: "
                    f"{tool_call['args']}"
                )
        else:
            print(
                f"Output - Generated response: "
                f"{response.content}"
            )

        # LangGraph incorporates the response into shared state.
        result: MessagesState = {
            "messages": [response]
        }

        return result

    # --------------------------------------------------------
    # Tools node
    #
    # Deterministic:
    # Retrieve business data by invoking the requested tools
    # with the inferred arguments through MCP.
    # --------------------------------------------------------
    async def invoke_tools(
        self,
        state: MessagesState,
        config: RunnableConfig,
    ) -> MessagesState:
        """Execute requested business tools through MCP."""

        if self.tool_node is None:
            raise RuntimeError("ToolNode has not been initialized.")

        print("\nTOOLS NODE")

        last_message = state["messages"][-1]

        if not isinstance(last_message, AIMessage):
            raise RuntimeError("Expected an AI message.")

        # Display the requested tools and arguments.
        for tool_call in last_message.tool_calls:
            print(f"Input - Tool: {tool_call['name']}")
            print(f"Input - Arguments: {tool_call['args']}")

        # Delegate tool execution to LangGraph.
        result = await self.tool_node.ainvoke(
            state,
            config,
        )

        # Display the retrieved business data.
        for message in result["messages"]:
            print(f"Output - Tool: {message.name}")
            print(f"Output - Business data: {message.content}")

        return result

    # --------------------------------------------------------
    # Conditional routing
    #
    # Deterministic:
    # Determine whether to execute tools or terminate
    # based on the results of AI inference.
    # --------------------------------------------------------
    def route_next(
        self,
        state: MessagesState,
    ) -> Literal["tools", "__end__"]:
        """Determine the next node in the graph."""

        print("\nCONDITIONAL ROUTING")

        last_message = state["messages"][-1]

        if not isinstance(last_message, AIMessage):
            raise RuntimeError("Expected an AI message.")

        print(f"Input - Tool calls: {last_message.tool_calls}")

        # Delegate conditional routing to LangGraph.
        next_node = tools_condition(state)

        print(f"Output - Next node: {next_node}")

        return next_node

    # --------------------------------------------------------
    # Execute the agent for a customer query
    # --------------------------------------------------------
    async def invoke_agent(
        self,
        query: str,
    ) -> MessagesState:
        """Execute the compiled agent and return its state."""

        if self.agent is None:
            raise RuntimeError("Agent has not been initialized.")

        print("\nSTEP 4: Invoke agent")
        print(f"Input - Customer query: {query}")

        messages: list[BaseMessage] = [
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

        # Initialize the graph state.
        initial_state: MessagesState = {
            "messages": messages
        }

        start = perf_counter()

        # Execute the graph with a bounded execution limit.
        result = await self.agent.ainvoke(
            initial_state,
            config={"recursion_limit": 10},
        )

        elapsed = perf_counter() - start

        # Display the final customer response.
        print("\nAGENT COMPLETE")
        print(f"Customer query: {query}")
        print(
            f"Output - Final answer: "
            f"{result['messages'][-1].content}"
        )
        print(f"Total execution time: {elapsed:.2f} seconds")

        return result