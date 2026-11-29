from typing import Literal

from pydantic import BaseModel


class Shipment(BaseModel):
    """Shipment information for a customer order."""

    shipment_id: str
    order_id: str
    carrier: str
    tracking_number: str
    status: Literal["IN_TRANSIT", "DELIVERED"]