from pydantic import BaseModel, Field


class IntentResult(BaseModel):
    """Structured customer intent classification."""

    intents: list[str] = Field(
        description="Recognized authoritative decision intents."
    )

    includes_other_request: bool = Field(
        description=(
            "Whether the customer also requests information "
            "or actions unrelated to the recognized intents."
        )
    )
