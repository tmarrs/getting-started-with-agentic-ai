from typing import Literal

from pydantic import BaseModel

from order_item import OrderItem


class Order(BaseModel):
    items: list[OrderItem]