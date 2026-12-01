from langgraph.graph import MessagesState


class FulfillmentState(MessagesState):
    """Shared state for the AI Fulfillment Agent."""

    required_tools: list[str]
    unsupported_request: bool
    guardrail_attempts: int
    retry_required: bool
