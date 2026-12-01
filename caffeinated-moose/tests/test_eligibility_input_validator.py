import pytest

from demo06_guardrails.eligibility_input_validator import (
    EligibilityInputValidator,
)


@pytest.mark.parametrize(
    "query, tool_name, arguments, expected",
    [
        (
            "Can I return my coffee?",
            "evaluate_return_eligibility",
            {"days_since_purchase": 15, "is_opened": False},
            {"days_since_purchase": None, "is_opened": None},
        ),
        (
            "Can I return unopened coffee purchased 20 days ago?",
            "evaluate_return_eligibility",
            {"days_since_purchase": 20, "is_opened": False},
            {"days_since_purchase": 20, "is_opened": False},
        ),
        (
            "Can I return unopened coffee purchased 40 days ago?",
            "evaluate_return_eligibility",
            {"days_since_purchase": 15, "is_opened": True},
            {"days_since_purchase": 40, "is_opened": False},
        ),
        (
            "Can I return opened coffee purchased 10 days ago?",
            "evaluate_return_eligibility",
            {"days_since_purchase": 10, "is_opened": False},
            {"days_since_purchase": 10, "is_opened": True},
        ),
        (
            "My coffee arrived damaged 5 days ago.",
            "evaluate_damage_eligibility",
            {"days_since_delivery": 5},
            {"days_since_delivery": 5},
        ),
        (
            "My coffee arrived damaged.",
            "evaluate_damage_eligibility",
            {"days_since_delivery": 3},
            {"days_since_delivery": None},
        ),
        (
            "What is your return policy?",
            "retrieve_business_policies",
            {"query": "return policy"},
            {"query": "return policy"},
        ),
    ],
    ids=[
        "fabricated-facts",
        "valid-facts",
        "incorrect-facts",
        "opened-coffee",
        "damage-eligibility",
        "missing-delivery-date",
        "informational-tool",
    ],
)
def test_validate(
    query: str,
    tool_name: str,
    arguments: dict,
    expected: dict,
) -> None:
    """Verify deterministic eligibility input validation."""

    validator = EligibilityInputValidator()

    assert validator.validate(
        query,
        tool_name,
        arguments,
    ) == expected