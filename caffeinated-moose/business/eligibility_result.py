from pydantic import BaseModel

from business.eligibility_status import EligibilityStatus


class EligibilityResult(BaseModel):
    """Authoritative business eligibility result."""

    status: EligibilityStatus
    reason: str
    policy_id: str