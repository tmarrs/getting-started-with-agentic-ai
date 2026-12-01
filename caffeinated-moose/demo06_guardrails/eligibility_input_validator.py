# ============================================================
# Eligibility Input Validator
#
# The Caffeinated Moose
#
# Prevent fabricated customer facts from reaching
# authoritative eligibility tools.
#
# This POC recognizes a limited set of explicit customer
# expressions. Missing or unrecognized facts remain None.
#
# No AI inference or business policy evaluation occurs here.
# ============================================================

import re


class EligibilityInputValidator:
    """Validate customer facts for eligibility tools."""

    # --------------------------------------------------------
    # Validate authoritative tool arguments against the
    # original customer request.
    #
    # Informational tool arguments remain unchanged.
    #
    # Eligibility arguments are derived from explicitly
    # recognized customer facts rather than trusting
    # potentially fabricated LLM-generated arguments.
    # --------------------------------------------------------
    def validate(
        self,
        query: str,
        tool_name: str,
        arguments: dict,
    ) -> dict:
        """Return validated tool arguments."""

        validated = arguments.copy()
        query = query.lower()

        if tool_name == "evaluate_return_eligibility":

            purchase = re.search(
                r"\b(?:purchased|bought)\s+(-?\d+)\s+days?\s+ago\b",
                query,
            )

            days = int(purchase.group(1)) if purchase else None

            is_opened = None

            if re.search(r"\bunopened\s+coffee\b", query):
                is_opened = False
            elif re.search(r"\bopened\s+coffee\b", query):
                is_opened = True

            validated = {
                "days_since_purchase": days,
                "is_opened": is_opened,
            }

        elif tool_name == "evaluate_damage_eligibility":

            delivery = re.search(
                r"\b(?:arrived|delivered)(?:\s+damaged)?"
                r"\s+(-?\d+)\s+days?\s+ago\b",
                query,
            )

            days = int(delivery.group(1)) if delivery else None

            validated = {
                "days_since_delivery": days,
            }

        return validated