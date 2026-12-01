from business.eligibility_result import EligibilityResult
from business.eligibility_status import EligibilityStatus


class EligibilityService:
    """Evaluate customer eligibility against business policies."""

    # --------------------------------------------------------
    # Evaluate standard return eligibility
    # --------------------------------------------------------
    def evaluate_return_eligibility(
        self,
        days_since_purchase: int | None,
        is_opened: bool | None,
        return_window_days: int,
        allow_opened_merchandise: bool,
    ) -> EligibilityResult:
        """Evaluate eligibility under the standard return policy.

        Args:
            days_since_purchase: Days elapsed since purchase.
            is_opened: Whether the merchandise has been opened.
            return_window_days: Maximum permitted return period.
            allow_opened_merchandise: Whether opened merchandise
                may be returned.

        Returns:
            Authoritative return eligibility decision.
        """

        if return_window_days < 0:
            raise ValueError("Invalid return policy window.")

        if (
            days_since_purchase is not None
            and days_since_purchase < 0
        ):
            status = EligibilityStatus.INVALID_INFORMATION
            reason = "Days since purchase cannot be negative."

        elif (
            days_since_purchase is not None
            and days_since_purchase > return_window_days
        ):
            status = EligibilityStatus.NOT_ELIGIBLE
            reason = (
                f"The purchase exceeds the "
                f"{return_window_days}-day return window."
            )

        elif is_opened is True and not allow_opened_merchandise:
            status = EligibilityStatus.NOT_ELIGIBLE
            reason = "Opened merchandise cannot be returned."

        elif days_since_purchase is None:
            status = EligibilityStatus.INSUFFICIENT_INFORMATION
            reason = "Please provide the number of days since purchase."

        elif is_opened is None and not allow_opened_merchandise:
            status = EligibilityStatus.INSUFFICIENT_INFORMATION
            reason = "Please indicate whether the merchandise is opened."

        else:
            status = EligibilityStatus.ELIGIBLE
            reason = "The merchandise satisfies the return policy."

        result = EligibilityResult(
            status=status,
            reason=reason,
            policy_id="POL-001",
        )

        return result

    # --------------------------------------------------------
    # Evaluate damaged merchandise eligibility
    # --------------------------------------------------------
    def evaluate_damage_eligibility(
        self,
        days_since_delivery: int | None,
        reporting_window_days: int,
    ) -> EligibilityResult:
        """Evaluate eligibility under the damaged merchandise policy.

        Args:
            days_since_delivery: Days elapsed since delivery.
            reporting_window_days: Maximum permitted reporting period.

        Returns:
            Authoritative damaged merchandise eligibility decision.
        """

        if reporting_window_days < 0:
            raise ValueError("Invalid damage reporting policy window.")

        if days_since_delivery is None:
            status = EligibilityStatus.INSUFFICIENT_INFORMATION
            reason = "Please provide the number of days since delivery."

        elif days_since_delivery < 0:
            status = EligibilityStatus.INVALID_INFORMATION
            reason = "Days since delivery cannot be negative."

        elif days_since_delivery > reporting_window_days:
            status = EligibilityStatus.NOT_ELIGIBLE
            reason = (
                f"The damage report exceeds the "
                f"{reporting_window_days}-day reporting window."
            )

        else:
            status = EligibilityStatus.ELIGIBLE
            reason = (
                "The damaged merchandise is eligible for "
                "a replacement or full refund."
            )

        result = EligibilityResult(
            status=status,
            reason=reason,
            policy_id="POL-005",
        )

        return result
