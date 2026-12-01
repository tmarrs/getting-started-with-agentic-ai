import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from business.eligibility_result import EligibilityResult
from business.eligibility_status import EligibilityStatus

from demo06_guardrails.fulfillment_agent import FulfillmentAgent
from demo06_guardrails.fulfillment_state import FulfillmentState


# ------------------------------------------------------------
# Construct simulated agent state.
#
# These are real LangChain message objects containing
# simulated data. No LLM or tool execution is required.
# ------------------------------------------------------------
def create_state(
    messages,
    required_tools=None,
    attempts=0,
    unsupported=False,
) -> FulfillmentState:
    """Construct agent state for isolated guardrail testing."""

    state = {
        "messages": messages,
        "required_tools": required_tools or [],
        "unsupported_request": unsupported,
        "guardrail_attempts": attempts,
        "retry_required": False,
    }

    return state


# ------------------------------------------------------------
# Simulate the LLM requesting an authoritative tool.
# ------------------------------------------------------------
def create_tool_request() -> AIMessage:
    """Construct a simulated authoritative tool request."""

    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "evaluate_return_eligibility",
                "args": {
                    "days_since_purchase": 40,
                    "is_opened": False,
                },
                "id": "call-001",
            }
        ],
    )

    return message


# ------------------------------------------------------------
# T1: Preserve the existing response when no authoritative
# business decision is required.
# ------------------------------------------------------------
def test_informational_response() -> None:
    agent = FulfillmentAgent()

    state = create_state(
        messages=[
            HumanMessage(content="What is your return policy?"),
            AIMessage(content="Returns are allowed within 30 days."),
        ],
    )

    result = agent.enforce_response_guardrail(state)

    assert result["retry_required"] is False
    assert "messages" not in result


# ------------------------------------------------------------
# T2-T5: Verify that valid authoritative business outcomes
# override the proposed LLM response.
#
# A negative business outcome is not an execution failure.
# ------------------------------------------------------------
@pytest.mark.parametrize(
    "status, reason, expected_prefix",
    [
        (
            EligibilityStatus.ELIGIBLE,
            "The purchase satisfies the return policy.",
            "You are eligible.",
        ),
        (
            EligibilityStatus.NOT_ELIGIBLE,
            "The purchase exceeds the 30-day return window.",
            "You are not eligible.",
        ),
        (
            EligibilityStatus.INSUFFICIENT_INFORMATION,
            "Please provide the number of days since purchase.",
            "Additional information is required.",
        ),
        (
            EligibilityStatus.INVALID_INFORMATION,
            "Days since purchase cannot be negative.",
            "The supplied information is invalid.",
        ),
    ],
    ids=[
        "eligible",
        "not-eligible",
        "insufficient-information",
        "invalid-information",
    ],
)
def test_authoritative_response(
    status,
    reason,
    expected_prefix,
) -> None:
    agent = FulfillmentAgent()

    decision = EligibilityResult(
        status=status,
        reason=reason,
        policy_id="POL-001",
    )

    tool_response = ToolMessage(
        content=[
            {
                "type": "text",
                "text": decision.model_dump_json(),
            }
        ],
        tool_call_id="call-001",
        name="evaluate_return_eligibility",
        status="success",
    )

    state = create_state(
        messages=[
            HumanMessage(content="Can I return my coffee?"),
            create_tool_request(),
            tool_response,
            AIMessage(content="Unverified LLM response."),
        ],
        required_tools=["evaluate_return_eligibility"],
    )

    result = agent.enforce_response_guardrail(state)

    assert result["retry_required"] is False
    assert result["messages"][0].content == (
        f"{expected_prefix} {reason}"
    )


# ------------------------------------------------------------
# T6-T10: Verify that missing, failed or invalid authoritative
# tool results cause a corrective retry.
# ------------------------------------------------------------
@pytest.mark.parametrize(
    "scenario",
    [
        "missing-tool-request",
        "missing-tool-result",
        "failed-tool-execution",
        "malformed-tool-result",
        "incorrect-tool-call-id",
    ],
)
def test_corrective_retry(scenario: str) -> None:
    agent = FulfillmentAgent()

    messages = [
        HumanMessage(content="Can I return my coffee?")
    ]

    if scenario != "missing-tool-request":
        messages.append(create_tool_request())

    match scenario:
        case "failed-tool-execution":
            messages.append(
                ToolMessage(
                    content="Database unavailable.",
                    tool_call_id="call-001",
                    name="evaluate_return_eligibility",
                    status="error",
                )
            )

        case "malformed-tool-result":
            messages.append(
                ToolMessage(
                    content="Not a valid eligibility result.",
                    tool_call_id="call-001",
                    name="evaluate_return_eligibility",
                    status="success",
                )
            )

        case "incorrect-tool-call-id":
            decision = EligibilityResult(
                status=EligibilityStatus.ELIGIBLE,
                reason="The purchase satisfies the return policy.",
                policy_id="POL-001",
            )

            messages.append(
                ToolMessage(
                    content=decision.model_dump_json(),
                    tool_call_id="call-999",
                    name="evaluate_return_eligibility",
                    status="success",
                )
            )

    messages.append(
        AIMessage(content="Unverified LLM response.")
    )

    state = create_state(
        messages=messages,
        required_tools=["evaluate_return_eligibility"],
    )

    result = agent.enforce_response_guardrail(state)

    assert result["retry_required"] is True
    assert result["guardrail_attempts"] == 1

    instruction = result["messages"][0]

    assert isinstance(instruction, HumanMessage)
    assert "evaluate_return_eligibility" in instruction.content


# ------------------------------------------------------------
# T11: Return a safe failure response when the authoritative
# obligation remains unfulfilled after the corrective retry.
# ------------------------------------------------------------
def test_retry_exhausted() -> None:
    agent = FulfillmentAgent()

    state = create_state(
        messages=[
            HumanMessage(content="Can I return my coffee?"),
            AIMessage(content="Unverified LLM response."),
        ],
        required_tools=["evaluate_return_eligibility"],
        attempts=1,
    )

    result = agent.enforce_response_guardrail(state)

    assert result["retry_required"] is False

    assert result["messages"][0].content == (
        "I could not obtain an authoritative "
        "eligibility decision. Please try again "
        "or contact customer support."
    )


# ------------------------------------------------------------
# T12: Handle mixed requests outside our supported POC scope.
# ------------------------------------------------------------
def test_unsupported_request() -> None:
    agent = FulfillmentAgent()

    state = create_state(
        messages=[
            HumanMessage(
                content="Can I return my coffee and track my order?"
            ),
        ],
        required_tools=["evaluate_return_eligibility"],
        unsupported=True,
    )

    result = agent.enforce_response_guardrail(state)

    assert result["retry_required"] is False

    assert result["messages"][0].content == (
        "Please submit your eligibility question "
        "separately from your other requests."
    )
