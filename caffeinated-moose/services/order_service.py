from pathlib import Path

from pydantic import TypeAdapter

from business.order import Order


class OrderService:
    """Provides access to customer orders."""

    def __init__(self) -> None:
        data_file = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "orders.json"
        )

        self._orders = TypeAdapter(list[Order]).validate_json(
            data_file.read_text(encoding="utf-8")
        )

    def get_order(self, order_id: str) -> Order | None:
        """Retrieve a customer order by its identifier.

        Args:
            order_id: Unique order identifier.

        Returns:
            Matching order, or None if not found.
        """
        normalized_id = order_id.strip().upper()

        order = next(
            (
                item for item in self._orders
                if item.order_id == normalized_id
            ),
            None
        )

        return order