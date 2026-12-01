import pytest

from business.eligibility_status import EligibilityStatus
from services.eligibility_service import EligibilityService
from services.policy_service import PolicyService


@pytest.mark.parametrize(
    "days, expected_status",
    [
        (20, EligibilityStatus.ELIGIBLE),
        (30, EligibilityStatus.ELIGIBLE),
        (40, EligibilityStatus.NOT_ELIGIBLE),
    ],
    ids=[
        "within-return-window",
        "return-window-boundary",
        "outside-return-window",
    ],
)
def test_integrated_return_eligibility(days, expected_status):
    """Verify return eligibility using actual business policy data."""
    policy_service = PolicyService()
    eligibility_service = EligibilityService()

    criteria = policy_service.get_eligibility_criteria("POL-001")

    result = eligibility_service.evaluate_return_eligibility(
        days_since_purchase=days,
        is_opened=False,
        return_window_days=criteria["return_window_days"],
        allow_opened_merchandise=criteria["allow_opened_merchandise"],
    )

    assert result.status == expected_status
    assert result.policy_id == "POL-001"


@pytest.mark.parametrize(
    "days, expected_status",
    [
        (5, EligibilityStatus.ELIGIBLE),
        (7, EligibilityStatus.ELIGIBLE),
        (10, EligibilityStatus.NOT_ELIGIBLE),
    ],
    ids=[
        "within-reporting-window",
        "reporting-window-boundary",
        "outside-reporting-window",
    ],
)
def test_integrated_damage_eligibility(days, expected_status):
    """Verify damage eligibility using actual business policy data."""
    policy_service = PolicyService()
    eligibility_service = EligibilityService()

    criteria = policy_service.get_eligibility_criteria("POL-005")

    result = eligibility_service.evaluate_damage_eligibility(
        days_since_delivery=days,
        reporting_window_days=criteria["reporting_window_days"],
    )

    assert result.status == expected_status
    assert result.policy_id == "POL-005"
