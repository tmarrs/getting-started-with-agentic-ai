from langchain_core.tools import tool

from services.product_service import ProductService
from services.order_service import OrderService
from services.shipment_service import ShipmentService


@tool
def get_product(product_name: str) -> str:
    """Retrieve product details, price and inventory availability.

    Args:
        product_name: Name of the requested product.
    """
    service = ProductService()
    product = service.get_product(product_name)

    result = (
        product.model_dump_json()
        if product is not None
        else "Product not found."
    )

    return result


@tool
def get_order(order_id: str) -> str:
    """Retrieve customer order details and order status.

    Args:
        order_id: Order identifier, such as ORD-1001.
    """
    service = OrderService()
    order = service.get_order(order_id)

    result = (
        order.model_dump_json()
        if order is not None
        else "Order not found."
    )

    return result


@tool
def get_shipment(order_id: str) -> str:
    """Retrieve shipment status, carrier and tracking information.

    Args:
        order_id: Order identifier, such as ORD-1001.
    """
    service = ShipmentService()
    shipment = service.get_shipment(order_id)

    result = (
        shipment.model_dump_json()
        if shipment is not None
        else "No shipment found for this order."
    )

    return result