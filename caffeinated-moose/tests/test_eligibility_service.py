import pytest

from business.eligibility_status import EligibilityStatus
from services.eligibility_service import EligibilityService


@pytest.mark.parametrize(
    "days, is_opened, expected_status",
    [
        (20, False, EligibilityStatus.ELIGIBLE),
        (30, False, EligibilityStatus.ELIGIBLE),
        (40, False, EligibilityStatus.NOT_ELIGIBLE),
        (20, True, EligibilityStatus.NOT_ELIGIBLE),
        (40, None, EligibilityStatus.NOT_ELIGIBLE),
        (None, True, EligibilityStatus.NOT_ELIGIBLE),
        (None, False, EligibilityStatus.INSUFFICIENT_INFORMATION),
        (20, None, EligibilityStatus.INSUFFICIENT_INFORMATION),
        (-5, False, EligibilityStatus.INVALID_INFORMATION),
    ],
    ids=[
        "within-return-window",
        "return-window-boundary",
        "outside-return-window",
        "opened-merchandise",
        "outside-window-condition-unknown",
        "opened-purchase-date-unknown",
        "missing-elapsed-days",
        "missing-product-condition",
        "invalid-elapsed-days",
    ],
)
def test_return_eligibility(days, is_opened, expected_status):
    """Verify standard return eligibility and information sufficiency."""
    service = EligibilityService()

    result = service.evaluate_return_eligibility(
        days_since_purchase=days,
        is_opened=is_opened,
        return_window_days=30,
        allow_opened_merchandise=False,
    )

    assert result.status == expected_status
    assert result.policy_id == "POL-001"
    assert result.reason


@pytest.mark.parametrize(
    "days, expected_status",
    [
        (5, EligibilityStatus.ELIGIBLE),
        (7, EligibilityStatus.ELIGIBLE),
        (10, EligibilityStatus.NOT_ELIGIBLE),
        (None, EligibilityStatus.INSUFFICIENT_INFORMATION),
        (-5, EligibilityStatus.INVALID_INFORMATION),
    ],
    ids=[
        "within-reporting-window",
        "reporting-window-boundary",
        "outside-reporting-window",
        "missing-elapsed-days",
        "invalid-elapsed-days",
    ],
)
def test_damage_eligibility(days, expected_status):
    """Verify damaged merchandise eligibility."""
    service = EligibilityService()

    result = service.evaluate_damage_eligibility(
        days_since_delivery=days,
        reporting_window_days=7,
    )

    assert result.status == expected_status
    assert result.policy_id == "POL-005"
    assert result.reason


def test_extended_return_window():
    """Verify that return policy values are configurable."""
    service = EligibilityService()

    result = service.evaluate_return_eligibility(
        days_since_purchase=40,
        is_opened=False,
        return_window_days=45,
        allow_opened_merchandise=False,
    )

    assert result.status == EligibilityStatus.ELIGIBLE


def test_extended_damage_reporting_window():
    """Verify that damage reporting policy values are configurable."""
    service = EligibilityService()

    result = service.evaluate_damage_eligibility(
        days_since_delivery=10,
        reporting_window_days=14,
    )

    assert result.status == EligibilityStatus.ELIGIBLE


def test_opened_merchandise_permitted():
    """Verify configurable merchandise condition requirements."""
    service = EligibilityService()

    result = service.evaluate_return_eligibility(
        days_since_purchase=20,
        is_opened=True,
        return_window_days=30,
        allow_opened_merchandise=True,
    )

    assert result.status == EligibilityStatus.ELIGIBLE


def test_invalid_return_policy():
    """Verify rejection of invalid return policy configuration."""
    service = EligibilityService()

    with pytest.raises(ValueError, match="Invalid return policy window"):
        service.evaluate_return_eligibility(
            days_since_purchase=20,
            is_opened=False,
            return_window_days=-1,
            allow_opened_merchandise=False,
        )


def test_invalid_damage_policy():
    """Verify rejection of invalid damage policy configuration."""
    service = EligibilityService()

    with pytest.raises(
        ValueError,
        match="Invalid damage reporting policy window",
    ):
        service.evaluate_damage_eligibility(
            days_since_delivery=5,
            reporting_window_days=-1,
        )
