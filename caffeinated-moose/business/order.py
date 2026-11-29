from typing import Literal

from pydantic import BaseModel, Field

from business.order_item import OrderItem


class Order(BaseModel):
    """An existing customer order."""

    order_id: str
    status: Literal["PROCESSING", "SHIPPED", "DELIVERED"]
    items: list[OrderItem] = Field(min_length=1)