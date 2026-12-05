from typing import Literal

from pydantic import BaseModel

from demo01_llm.order_item import OrderItem


class Order(BaseModel):
    items: list[OrderItem]