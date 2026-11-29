from pydantic import BaseModel, Field


class OrderItem(BaseModel):
    """A line item in an existing customer order."""

    product_id: str
    quantity: float = Field(gt=0)