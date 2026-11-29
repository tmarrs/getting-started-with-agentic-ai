from pathlib import Path

from pydantic import TypeAdapter

from business.shipment import Shipment


class ShipmentService:
    """Provides access to order shipment information."""

    def __init__(self) -> None:
        data_file = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "shipments.json"
        )

        self._shipments = TypeAdapter(list[Shipment]).validate_json(
            data_file.read_text(encoding="utf-8")
        )

    def get_shipment(self, order_id: str) -> Shipment | None:
        """Retrieve shipment information for an order.

        Args:
            order_id: Unique order identifier.

        Returns:
            Matching shipment, or None if not found.
        """
        normalized_id = order_id.strip().upper()

        shipment = next(
            (
                item for item in self._shipments
                if item.order_id == normalized_id
            ),
            None
        )

        return shipment