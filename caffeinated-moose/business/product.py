from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field


class Product(BaseModel):
    """A product in the retailer's product catalog."""

    product_id: str
    name: str
    unit_price: Decimal = Field(ge=0)
    available_quantity: float = Field(ge=0)
    unit: Literal["lb", "each"]