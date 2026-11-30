from mcp.server.fastmcp import FastMCP

from services.product_service import ProductService
from services.order_service import OrderService
from services.shipment_service import ShipmentService
from services.policy_service import PolicyService


mcp = FastMCP(
    "Caffeinated Moose",
    host="0.0.0.0",
    port=8000,
    stateless_http=True,
    json_response=True,
)


@mcp.tool()
def get_product(product_name: str) -> str:
    """Retrieve product details, price and inventory availability.

    Args:
        product_name: Name of the product.
    """
    service = ProductService()
    product = service.get_product(product_name)

    result = (
        product.model_dump_json()
        if product is not None
        else "Product not found."
    )

    return result


@mcp.tool()
def get_order(order_id: str) -> str:
    """Retrieve customer order details and order status.

    Args:
        order_id: Unique customer order identifier.
    """
    service = OrderService()
    order = service.get_order(order_id)

    result = (
        order.model_dump_json()
        if order is not None
        else "Order not found."
    )

    return result


@mcp.tool()
def get_shipment(order_id: str) -> str:
    """Retrieve shipment status, carrier and tracking information.

    Args:
        order_id: Unique customer order identifier.
    """
    service = ShipmentService()
    shipment = service.get_shipment(order_id)

    result = (
        shipment.model_dump_json()
        if shipment is not None
        else "No shipment found for this order."
    )

    return result


# ------------------------------------------------------------
# Retrieve relevant business policies
# ------------------------------------------------------------
@mcp.tool()
def retrieve_business_policies(query: str) -> str:
    """Retrieve relevant company policies for a customer question.

    Use this tool for questions about returns, refunds,
    shipping policies, order cancellations, damaged
    merchandise, inventory policies and payment policies.

    Args:
        query: Customer question about business policies.

    Returns:
        Relevant business policy context.
    """

    service = PolicyService()
    result = service.retrieve_business_policies(query)

    return result

if __name__ == "__main__":
    mcp.run(transport="streamable-http")