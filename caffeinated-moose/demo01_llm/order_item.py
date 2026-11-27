from typing import Literal

from pydantic import BaseModel, Field


class OrderItem(BaseModel):
    product: str = Field(
        description="Complete product description as specified by the customer"
    )
    quantity: float = Field(gt=0)
    unit: Literal["lb", "each", "unknown"]