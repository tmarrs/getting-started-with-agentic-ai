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
    ToolMessage,
)
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool
from langchain_ollama import ChatOllama
from langchain_mcp_adapters.client import MultiServerMCPClient

from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from demo06_guardrails.intent_result import IntentResult
from demo06_guardrails.fulfillment_state import FulfillmentState
from demo06_guardrails.eligibility_input_validator import EligibilityInputValidator

from pydantic import ValidationError

from business.eligibility_result import EligibilityResult
from business.eligibility_status import EligibilityStatus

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

        self.authoritative_tools: dict[str, str] = {}
        self.intent_llm: Runnable | None = None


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
    #
    # Purpose:
    #   Assemble the AI Fulfillment Agent by connecting
    #   its executable nodes and conditional routing methods.
    #
    # Dependency Initialization:
    #   - Discover available business tools through MCP.
    #   - Identify authoritative business decision tools.
    #   - Configure the LLM for inference and tool calling.
    #   - Configure the LLM for intent recognition.
    #   - Initialize the business tool execution node.
    #
    # Executable Nodes:
    #   Intent Recognition (recognize_intent)
    #     Identify customer intent and establish authoritative
    #     business decision requirements.
    #
    #   Inference (invoke_llm)
    #     Determine which business tools to invoke or
    #     generate a natural-language customer response.
    #
    #   Tools (invoke_tools)
    #     Execute requested business tools through MCP.
    #
    #   Response Guardrail (enforce_response_guardrail)
    #     Enforce authoritative decision requirements and
    #     prepare or accept the final customer response.
    #
    # Execution Flow:
    #   1. Begin with Intent Recognition.
    #   2. Route supported requests to Inference and
    #      unsupported requests to the Response Guardrail.
    #   3. Repeat Inference and Tools as needed to obtain
    #      business information and authoritative decisions.
    #   4. Route completed inference to the Response
    #      Guardrail before returning a customer response.
    #   5. Return to Inference if corrective action is
    #      required, or terminate the workflow.
    #
    # Shared State:
    #   FulfillmentState maintains the message history,
    #   authoritative tool requirements, request limitations,
    #   and guardrail retry information throughout execution.
    #
    # Inversion of Control:
    #   This method defines and compiles the workflow.
    #   It does not execute the individual nodes.
    #
    #   When invoke_agent() executes the compiled graph,
    #   LangGraph invokes the registered node methods,
    #   incorporates their results into the shared state,
    #   and invokes conditional routing methods to
    #   determine the next execution destination.
    # --------------------------------------------------------
    async def create_agent(self) -> None:
        """Initialize dependencies and compile the graph."""

        # ----------------------------------------------------
        # Initialize dependencies
        # ----------------------------------------------------

        # Discover business capabilities through MCP.
        self.tools = await self.discover_tools()

        # Identify which tools provide authoritative business
        # decisions using their MCP metadata.
        self.authoritative_tools = (
            self.identify_authoritative_tools(self.tools)
        )

        # Configure the LLM for inference and tool calling.
        self.llm_with_tools = self.create_llm(self.tools)

        # Configure the LLM for structured intent recognition.
        self.intent_llm = self.create_intent_llm()

        # Initialize the LangGraph tool execution component.
        self.tool_node = ToolNode(self.tools)

        print("\nSTEP 3: Construct and compile agent graph")
        print("Input - State: FulfillmentState")
        print("Input - Nodes: intent, inference, tools, guardrail")
        print("Input - Edges:")
        print("  START -> intent")
        print("  intent -> inference (conditional)")
        print("  intent -> guardrail (conditional)")
        print("  inference -> tools (conditional)")
        print("  inference -> guardrail (conditional)")
        print("  tools -> inference")
        print("  guardrail -> inference (conditional)")
        print("  guardrail -> END (conditional)")

        # ----------------------------------------------------
        # Define the shared graph state
        #
        # LangGraph maintains this state throughout each
        # invocation and incorporates updates returned
        # by the executable nodes.
        # ----------------------------------------------------
        graph = StateGraph(FulfillmentState)

        # ----------------------------------------------------
        # Register the executable nodes
        #
        # Associate each logical node name with the method
        # LangGraph will invoke when that node is executed.
        #
        # We register method references rather than invoke
        # the methods directly.
        # ----------------------------------------------------
        graph.add_node("intent", self.recognize_intent)
        graph.add_node("inference", self.invoke_llm)
        graph.add_node("tools", self.invoke_tools)
        graph.add_node("guardrail", self.enforce_response_guardrail)

        # ----------------------------------------------------
        # Define the workflow entry point
        #
        # Every customer request begins with Intent
        # Recognition to establish decision requirements
        # before entering the Agent Loop.
        # ----------------------------------------------------
        graph.add_edge(START, "intent")

        # ----------------------------------------------------
        # Define conditional routing after Intent Recognition
        #
        # Supported requests proceed to Inference.
        # Unsupported requests bypass the Agent Loop and
        # proceed directly to the Response Guardrail.
        # ----------------------------------------------------
        graph.add_conditional_edges(
            "intent",
            self.route_after_intent,
            {
                "inference": "inference",
                "guardrail": "guardrail",
            },
        )

        # ----------------------------------------------------
        # Define conditional routing after Inference
        #
        # If the LLM requests business tool execution,
        # proceed to the Tools Node.
        #
        # Otherwise, proceed to the Response Guardrail.
        # Unlike the Day 5 agent, completed inference
        # does not directly terminate the workflow.
        # ----------------------------------------------------
        graph.add_conditional_edges(
            "inference",
            self.route_next,
            {
                "tools": "tools",
                END: "guardrail",
            },
        )

        # ----------------------------------------------------
        # Define the Agent Loop
        #
        # After executing the requested business tools,
        # return to Inference so the LLM can reason using
        # the newly obtained tool results.
        #
        # This cycle may repeat as the LLM determines
        # that additional business information is needed.
        # ----------------------------------------------------
        graph.add_edge("tools", "inference")

        # ----------------------------------------------------
        # Define conditional routing after Response Guardrail
        #
        # If corrective inference is required, return to
        # the Inference Node with corrective instructions.
        #
        # Otherwise, terminate the workflow and return
        # the response prepared or accepted by the guardrail.
        # ----------------------------------------------------
        graph.add_conditional_edges(
            "guardrail",
            self.route_after_guardrail,
            {
                "inference": "inference",
                END: END,
            },
        )

        # ----------------------------------------------------
        # Compile the executable graph
        #
        # LangGraph prepares the configured nodes, edges,
        # state definition, and conditional routing methods
        # for execution.
        #
        # The compiled graph will be executed subsequently
        # by invoke_agent().
        # ----------------------------------------------------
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
    # Tools Node
    #
    # Previous Node:
    #   Inference (invoke_llm)
    #
    # Responsibilities:
    #   1. Validate authoritative eligibility tool arguments
    #      against the original customer request.
    #   2. Execute the requested business tools through MCP.
    #   3. Return the tool results and any corrected tool
    #      arguments to the shared graph state.
    #
    # Input Guardrail:
    #   Missing or unrecognized customer facts remain None.
    #   Informational tool arguments remain unchanged.
    #
    # Next Node:
    #   Inference (invoke_llm)
    #
    # Deterministic: No AI inference occurs in this method.
    # --------------------------------------------------------
    async def invoke_tools(
        self,
        state: FulfillmentState,
        config: RunnableConfig,
    ) -> MessagesState:
        """Validate inputs and execute business tools."""

        if self.tool_node is None:
            raise RuntimeError("ToolNode has not been initialized.")

        print("\nTOOLS NODE")

        last_message = state["messages"][-1]

        if not isinstance(last_message, AIMessage):
            raise RuntimeError("Expected an AI message.")

        # Obtain the original customer request, not any
        # subsequent corrective guardrail instructions.
        customer_message = next(
            message
            for message in state["messages"]
            if isinstance(message, HumanMessage)
        )

        validator = EligibilityInputValidator()
        validated_calls = []

        # Validate arguments before executing business tools.
        for tool_call in last_message.tool_calls:
            print(f"Input - Tool: {tool_call['name']}")
            print(f"Input - Arguments: {tool_call['args']}")

            validated_arguments = validator.validate(
                customer_message.content,
                tool_call["name"],
                tool_call["args"],
            )

            print(
                f"Input Guardrail - Validated arguments: "
                f"{validated_arguments}"
            )

            validated_calls.append({
                **tool_call,
                "args": validated_arguments,
            })

        # Preserve tool call IDs while replacing the
        # unverified arguments with validated arguments.
        validated_message = last_message.model_copy(
            update={"tool_calls": validated_calls}
        )

        # Execute tools using the validated message.
        validated_state = {
            **state,
            "messages": [
                *state["messages"][:-1],
                validated_message,
            ],
        }

        result = await self.tool_node.ainvoke(
            validated_state,
            config,
        )

        # Display the retrieved business data.
        for message in result["messages"]:
            print(f"Output - Tool: {message.name}")
            print(f"Output - Business data: {message.content}")

        # LangGraph replaces the original AI message using
        # its existing message ID and adds the tool results.
        result["messages"] = [
            validated_message,
            *result["messages"],
        ]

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
    ) -> FulfillmentState:
        """Execute the compiled agent and return its state."""

        if self.agent is None:
            raise RuntimeError("Agent has not been initialized.")

        print("\nSTEP 4: Invoke agent")
        print(f"Input - Customer query: {query}")

        messages = [
            SystemMessage(
                content=(
                    "You are the AI Fulfillment Assistant for "
                    "The Caffeinated Moose. "
                    "Use the available tools to obtain business information. "
                    "Never invent business data. "
                    "Use authoritative eligibility tools when the customer "
                    "requests an eligibility decision. "
                    "Supply only known customer facts. "
                    "Do not invent missing facts. "
                    "Do not independently evaluate eligibility using "
                    "retrieved policy descriptions. "

                    # Knowledge grounding instructions.
                    "Base business answers on information obtained "
                    "from the available tools. "
                    "If the retrieved business information does not "
                    "explicitly answer the customer's question, respond "
                    "exactly: 'I have insufficient information to answer "
                    "your question.' "
                    "Do not infer that a benefit or service is unavailable "
                    "because it is not mentioned in the retrieved information. "
                    "If the question is outside the company's business "
                    "domain, respond exactly: 'I have insufficient "
                    "information to answer your question.' "
                    "Answer in no more than two sentences."
                ),
            ),
            HumanMessage(content=query),
        ]

        # Initialize the graph state.
        # Initialize the graph state.
        initial_state: FulfillmentState = {
            "messages": messages,
            "required_tools": [],
            "unsupported_request": False,
            "guardrail_attempts": 0,
            "retry_required": False,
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

    # --------------------------------------------------------
    # Identify authoritative tools from MCP metadata
    # --------------------------------------------------------
    def identify_authoritative_tools(
        self,
        tools: list[BaseTool],
    ) -> dict[str, str]:
        """Map authoritative decision intents to required tools."""

        authoritative_tools = {}

        for tool in tools:
            metadata = (tool.metadata or {}).get("_meta", {})

            if metadata.get("category") == "authoritative_decision":
                intent = metadata.get("required_for")

                if not isinstance(intent, str) or not intent.strip():
                    raise ValueError(
                        f"Missing required intent: {tool.name}"
                    )

                if intent in authoritative_tools:
                    raise ValueError(
                        f"Duplicate authoritative intent: {intent}"
                    )

                authoritative_tools[intent] = tool.name

        return authoritative_tools

    # --------------------------------------------------------
    # Configure structured intent recognition
    # --------------------------------------------------------
    def create_intent_llm(self) -> Runnable:
        """Configure the LLM for structured intent recognition."""

        llm = ChatOllama(
            model="granite4:3b",
            base_url="http://localhost:11434",
            temperature=0,
        )

        intent_llm = llm.with_structured_output(IntentResult)

        return intent_llm

    # --------------------------------------------------------
    # Recognize customer intent and establish tool obligations
    # --------------------------------------------------------
    async def recognize_intent(
        self,
        state: FulfillmentState,
    ) -> dict:
        """Recognize intents and establish mandatory tool obligations."""

        print("\nINTENT RECOGNITION NODE")

        if self.intent_llm is None:
            raise RuntimeError("Intent recognition LLM not initialized.")

        intent_descriptions = []

        for intent, tool_name in self.authoritative_tools.items():
            for tool in self.tools:
                if tool.name == tool_name:
                    intent_descriptions.append(
                        f"{intent}: {tool.description}"
                    )

        supported_intents = "\n".join(intent_descriptions)

        prompt = (
            "You are an intent classifier, not a customer assistant.\n"
            "Classify the customer request using these supported "
            "authoritative decision intents:\n\n"
            f"{supported_intents}\n\n"
            "An authoritative decision is required only when the "
            "customer asks whether they qualify for a specific "
            "business outcome.\n"
            "Asking about a policy is not asking for an "
            "eligibility decision.\n"
            "Multiple informational questions do not require "
            "an authoritative decision.\n"
            "Missing customer facts do not prevent recognizing "
            "an eligibility request.\n\n"

            "Classification examples:\n\n"

            "Request: Explain your refund policy.\n"
            'Result: {"intents": [], '
            '"includes_other_request": true}\n\n'

            "Request: Where is my shipment and how long "
            "does delivery take?\n"
            'Result: {"intents": [], '
            '"includes_other_request": true}\n\n'

            "Request: Can I return coffee I bought two weeks ago?\n"
            'Result: {"intents": ["return_eligibility"], '
            '"includes_other_request": false}\n\n'

            "Request: My merchandise arrived damaged. "
            "Do I qualify for a replacement?\n"
            'Result: {"intents": ["damage_eligibility"], '
            '"includes_other_request": false}\n\n'

            "Request: Am I eligible for a return and "
            "how much does Dark Roast Coffee cost?\n"
            'Result: {"intents": ["return_eligibility"], '
            '"includes_other_request": true}\n\n'

            "Use only supported intent names.\n"
            "Return an empty intent list when no authoritative "
            "decision is requested.\n"
            "Do not answer the customer or evaluate business rules."
        )

        customer_message = next(
            message
            for message in reversed(state["messages"])
            if isinstance(message, HumanMessage)
        )

        print(f"Input - Customer request: {customer_message.content}")

        result = await self.intent_llm.ainvoke(
            [
                SystemMessage(content=prompt),
                customer_message,
            ]
        )

        required_tools = []

        for intent in dict.fromkeys(result.intents):
            if intent not in self.authoritative_tools:
                raise ValueError(f"Unrecognized intent: {intent}")

            required_tools.append(
                self.authoritative_tools[intent]
            )

        unsupported_request = (
            len(required_tools) > 1
            or (
                bool(required_tools)
                and result.includes_other_request
            )
        )

        print(f"Output - Recognized intents: {result.intents}")
        print(f"Output - Required tools: {required_tools}")
        print(f"Output - Unsupported request: {unsupported_request}")

        return {
            "required_tools": required_tools,
            "unsupported_request": unsupported_request,
            "guardrail_attempts": 0,
        }

    # ------------------------------------------------------------
    # Verify that an authoritative business obligation was met.
    #
    # Intent Recognition has already identified the required tool.
    # This method does NOT determine which tools are authoritative.
    #
    # Examine the agent's message history to determine:
    #
    # 1. AIMessage:
    #    Did the LLM request execution of the required tool?
    #
    # 2. ToolMessage:
    #    Did the corresponding tool execute successfully?
    #    Correlate the messages using their tool call IDs.
    #
    # 3. EligibilityResult:
    #    Did the tool return a valid business decision?
    #
    # Return the authoritative decision if all checks succeed.
    # Otherwise, return None.
    # ------------------------------------------------------------
    def get_authoritative_result(
        self,
        messages: list[BaseMessage],
        required_tool: str,
    ) -> EligibilityResult | None:
        """Retrieve the latest authoritative tool result."""

        tool_call_id = None
        tool_result = None
        decision = None

        for message in messages:
            if isinstance(message, AIMessage):
                for tool_call in message.tool_calls:
                    if tool_call["name"] == required_tool:
                        tool_call_id = tool_call.get("id")
                        tool_result = None

            elif isinstance(message, ToolMessage):
                if (
                    tool_call_id is not None
                    and message.tool_call_id == tool_call_id
                    and message.name in (None, required_tool)
                ):
                    tool_result = message

        if (
            tool_result is not None
            and tool_result.status == "success"
        ):
            content = tool_result.content
            payload = None

            if isinstance(content, str):
                payload = content

            elif isinstance(content, list) and len(content) == 1:
                block = content[0]

                if isinstance(block, dict):
                    if block.get("type") == "text":
                        payload = block.get("text")

            if isinstance(payload, str):
                try:
                    candidate = EligibilityResult.model_validate_json(
                        payload
                    )

                    if (
                        candidate.reason.strip()
                        and candidate.policy_id.strip()
                    ):
                        decision = candidate

                except ValidationError:
                    print("Invalid authoritative tool result.")

        return decision

    # --------------------------------------------------------
    # Construct the final customer response.
    #
    # There are three response paths:
    #
    # 1. No authoritative decision required:
    #    Preserve the response generated by the Agent Loop.
    #    This method is not called.
    #
    # 2. Authoritative decision required and obtained:
    #    The required authoritative tool executed without
    #    technical errors and returned a valid EligibilityResult.
    #
    #    A valid business outcome can be:
    #      - ELIGIBLE
    #      - NOT_ELIGIBLE
    #      - INSUFFICIENT_INFORMATION
    #      - INVALID_INFORMATION
    #
    #    This method formats and returns the business outcome
    #    using deterministic logic, without LLM inference.
    #
    # 3. Authoritative decision required but not obtained:
    #    - The required tool was not executed.
    #    - The tool encountered a technical error.
    #    - The tool returned an invalid or malformed result.
    #
    #    The Response Guardrail handles the failure through
    #    a corrective retry or a safe failure response.
    #    This method is not called.
    #
    # A negative business outcome is not an execution failure.
    #
    # This approach prevents the LLM from contradicting
    # an authoritative business decision.
    # --------------------------------------------------------
    def compose_eligibility_response(
        self,
        decision: EligibilityResult,
    ) -> str:
        """Construct a deterministic eligibility response."""

        match decision.status:
            case EligibilityStatus.ELIGIBLE:
                response = (
                    f"You are eligible. {decision.reason}"
                )

            case EligibilityStatus.NOT_ELIGIBLE:
                response = (
                    f"You are not eligible. {decision.reason}"
                )

            case EligibilityStatus.INSUFFICIENT_INFORMATION:
                response = (
                    f"Additional information is required. "
                    f"{decision.reason}"
                )

            case EligibilityStatus.INVALID_INFORMATION:
                response = (
                    f"The supplied information is invalid. "
                    f"{decision.reason}"
                )

            case _:
                raise ValueError("Unsupported eligibility status.")

        return response

    # ============================================================
    # Response Guardrail Node
    #
    # Intent Recognition establishes the obligation.
    # The Response Guardrail enforces the obligation.
    #
    # Three fundamental questions:
    #
    # 1. Does the customer request require an authoritative
    #    business decision?
    #    - Already determined by Intent Recognition.
    #    - Communicated through the shared agent state.
    #
    # 2. Did the authoritative tool execute successfully
    #    and return a valid business decision?
    #    - Verified using the agent's message history.
    #
    # 3. What response should we give the customer?
    #    - Informational: Preserve the LLM response.
    #    - Authoritative: Format the business decision.
    #    - Failure: Retry or return a safe failure response.
    #
    # All guardrail processing is deterministic.
    # No additional LLM inference is required.
    # ============================================================
    def enforce_response_guardrail(
        self,
        state: FulfillmentState,
    ) -> dict:
        """Enforce authoritative decisions before responding."""

        print("\nRESPONSE GUARDRAIL NODE")

        required_tools = state["required_tools"]
        attempts = state["guardrail_attempts"]

        print(f"Input - Required tools: {required_tools}")
        print(f"Input - Corrective attempts: {attempts}")

        updates = {
            "retry_required": False,
        }

        if state["unsupported_request"]:
            response = (
                "Please submit your eligibility question "
                "separately from your other requests."
            )

            updates["messages"] = [
                AIMessage(content=response)
            ]

            print("Output - Unsupported mixed request")

        elif not required_tools:
            print("Output - Informational response preserved")

        else:
            required_tool = required_tools[0]

            decision = self.get_authoritative_result(
                state["messages"],
                required_tool,
            )

            if decision is not None:
                response = self.compose_eligibility_response(
                    decision
                )

                updates["messages"] = [
                    AIMessage(content=response)
                ]

                print(
                    f"Output - Authoritative decision: "
                    f"{decision.status}"
                )

            elif attempts == 0:
                instruction = (
                    f"Internal corrective instruction: "
                    f"You must successfully execute "
                    f"{required_tool} using the original "
                    f"customer facts before answering. "
                    f"Do not invent missing facts."
                )

                updates["messages"] = [
                    HumanMessage(content=instruction)
                ]

                updates["guardrail_attempts"] = attempts + 1
                updates["retry_required"] = True

                print("Output - Corrective retry required")

            else:
                response = (
                    "I could not obtain an authoritative "
                    "eligibility decision. Please try again "
                    "or contact customer support."
                )

                updates["messages"] = [
                    AIMessage(content=response)
                ]

                print("Output - Safe failure response")

        return updates

    # --------------------------------------------------------
    # Conditional routing after Intent Recognition
    #
    # Previous Node:
    #   Intent Recognition (recognize_intent)
    #
    # LangGraph invokes this routing method immediately
    # after the Intent Recognition Node has completed and
    # its results have been incorporated into the shared
    # state.
    #
    # Intent Recognition determines whether the customer
    # request requires an authoritative business decision
    # and whether the request is supported by this agent.
    #
    # Possible Next Nodes:
    #   Inference (invoke_llm)
    #     The request is supported. Proceed with normal
    #     AI inference and business tool selection.
    #
    #   Response Guardrail (enforce_response_guardrail)
    #     The request is unsupported. Bypass inference
    #     and tool execution and generate a response
    #     explaining the request limitations.
    #
    # This routing decision is deterministic and is based
    # on the unsupported_request flag in the shared state.
    #
    # This method identifies the next node. LangGraph
    # is responsible for executing that node.
    # --------------------------------------------------------
    def route_after_intent(
        self,
        state: FulfillmentState,
    ) -> Literal["inference", "guardrail"]:
        """Route the request after intent recognition."""

        next_node = "inference"

        if state["unsupported_request"]:
            next_node = "guardrail"

        print(f"Output - Next node: {next_node}")

        return next_node

    # --------------------------------------------------------
    # Conditional routing after Response Guardrail
    #
    # Previous Node:
    #   Response Guardrail (enforce_response_guardrail)
    #
    # LangGraph invokes this routing method immediately
    # after the Response Guardrail Node has completed and
    # its results have been incorporated into the shared
    # state.
    #
    # The Response Guardrail determines whether the agent
    # has satisfied its authoritative decision requirements
    # and whether the response can be returned to the
    # customer.
    #
    # Possible Next Destinations:
    #   Inference (invoke_llm)
    #     A required authoritative decision is missing
    #     or invalid. Return to inference with corrective
    #     instructions for one additional attempt.
    #
    #   END
    #     Terminate the workflow and return the response
    #     prepared or accepted by the guardrail:
    #
    #       - Original LLM response for informational
    #         requests.
    #       - Authoritative business decision.
    #       - Unsupported request response.
    #       - Safe failure response after an unsuccessful
    #         corrective attempt.
    #
    # This routing decision is deterministic and is based
    # on the retry_required flag in the shared state.
    #
    # The Response Guardrail, rather than this routing
    # method, determines whether a retry is permitted.
    #
    # This method identifies the next destination.
    # LangGraph is responsible for continuing or
    # terminating the workflow.
    # --------------------------------------------------------
    def route_after_guardrail(
        self,
        state: FulfillmentState,
    ) -> Literal["inference", "__end__"]:
        """Route the request after guardrail enforcement."""

        next_node = END

        if state["retry_required"]:
            next_node = "inference"

        print(f"Output - Next node: {next_node}")

        return next_node