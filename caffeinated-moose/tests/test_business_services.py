from decimal import Decimal

from services.product_service import ProductService
from services.order_service import OrderService
from services.shipment_service import ShipmentService


def test_product_available():
    """Verify available product information."""
    service = ProductService()

    product = service.get_product("Dark Roast Coffee")

    assert product is not None
    assert product.product_id == "PRD-001"
    assert product.name == "Dark Roast Coffee"
    assert product.unit_price == Decimal("16.99")
    assert product.available_quantity == 25
    assert product.unit == "lb"


def test_product_out_of_stock():
    """Verify an out-of-stock product."""
    service = ProductService()

    product = service.get_product("Light Roast Coffee")

    assert product is not None
    assert product.available_quantity == 0


def test_product_not_found():
    """Verify handling of an unknown product."""
    service = ProductService()

    assert service.get_product("Green Tea") is None


def test_product_case_insensitive():
    """Verify case-insensitive product lookup."""
    service = ProductService()

    product = service.get_product("dark roast coffee")

    assert product is not None
    assert product.product_id == "PRD-001"


def test_order_found():
    """Verify order details and associated items."""
    service = OrderService()

    order = service.get_order("ORD-1001")

    assert order is not None
    assert order.status == "SHIPPED"
    assert len(order.items) == 2
    assert order.items[0].product_id == "PRD-001"
    assert order.items[0].quantity == 5
    assert order.items[1].product_id == "PRD-004"
    assert order.items[1].quantity == 2


def test_order_not_found():
    """Verify handling of an unknown order."""
    service = OrderService()

    assert service.get_order("ORD-9999") is None


def test_shipment_found():
    """Verify shipment and tracking information."""
    service = ShipmentService()

    shipment = service.get_shipment("ORD-1001")

    assert shipment is not None
    assert shipment.shipment_id == "SHP-001"
    assert shipment.carrier == "UPS"
    assert shipment.tracking_number == "TRACK-1001"
    assert shipment.status == "IN_TRANSIT"


def test_shipment_not_found():
    """Verify handling of an order without a shipment."""
    service = ShipmentService()

    assert service.get_shipment("ORD-1002") is None