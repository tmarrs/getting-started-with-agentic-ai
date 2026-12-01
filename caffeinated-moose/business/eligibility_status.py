from enum import StrEnum


class EligibilityStatus(StrEnum):
    """Possible business eligibility decisions."""

    ELIGIBLE = "ELIGIBLE"
    NOT_ELIGIBLE = "NOT_ELIGIBLE"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"
    INVALID_INFORMATION = "INVALID_INFORMATION"