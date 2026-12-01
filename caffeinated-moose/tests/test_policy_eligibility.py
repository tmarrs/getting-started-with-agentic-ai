import pytest

from services.policy_service import PolicyService


@pytest.mark.parametrize(
    "policy_id, expected_criteria",
    [
        (
            "POL-001",
            {
                "return_window_days": 30,
                "allow_opened_merchandise": False,
            },
        ),
        (
            "POL-005",
            {
                "reporting_window_days": 7,
            },
        ),
    ],
    ids=[
        "return-criteria",
        "damage-criteria",
    ],
)
def test_get_eligibility_criteria(policy_id, expected_criteria):
    """Verify authoritative eligibility criteria retrieval."""
    service = PolicyService()

    criteria = service.get_eligibility_criteria(policy_id)

    assert criteria == expected_criteria


def test_eligibility_policy_not_found():
    """Verify handling of an unknown policy."""
    service = PolicyService()

    with pytest.raises(ValueError, match="Policy not found"):
        service.get_eligibility_criteria("POL-999")


def test_policy_without_eligibility_criteria():
    """Verify handling of a policy without eligibility criteria."""
    service = PolicyService()

    with pytest.raises(
        ValueError,
        match="Eligibility criteria not found",
    ):
        service.get_eligibility_criteria("POL-002")
