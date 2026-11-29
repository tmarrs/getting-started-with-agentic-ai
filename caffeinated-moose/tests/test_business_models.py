from pathlib import Path

from pydantic import TypeAdapter

from business.product import Product
from business.order import Order
from business.shipment import Shipment


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_products():
    """Verify product data conforms to the business model."""
    products = TypeAdapter(list[Product]).validate_json(
        (DATA_DIR / "products.json").read_text()
    )

    assert len(products) == 5


def test_orders():
    """Verify order data conforms to the business model."""
    orders = TypeAdapter(list[Order]).validate_json(
        (DATA_DIR / "orders.json").read_text()
    )

    assert len(orders) == 3


def test_shipments():
    """Verify shipment data conforms to the business model."""
    shipments = TypeAdapter(list[Shipment]).validate_json(
        (DATA_DIR / "shipments.json").read_text()
    )

    assert len(shipments) == 2