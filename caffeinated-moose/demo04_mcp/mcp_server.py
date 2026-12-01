from mcp.server.fastmcp import FastMCP

from services.product_service import ProductService
from services.order_service import OrderService
from services.shipment_service import ShipmentService
from services.policy_service import PolicyService
from services.eligibility_service import EligibilityService


mcp = FastMCP(
    "Caffeinated Moose",
    host="0.0.0.0",
    port=8000,
    stateless_http=True,
    json_response=True,
)


@mcp.tool(meta={"category": "informational"})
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


@mcp.tool(meta={"category": "informational"})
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


@mcp.tool(meta={"category": "informational"})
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
@mcp.tool(meta={"category": "informational"})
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


@mcp.tool(
    meta={
        "category": "authoritative_decision",
        "required_for": "return_eligibility",
    }
)
def evaluate_return_eligibility(
    days_since_purchase: int | None = None,
    is_opened: bool | None = None,
) -> str:
    """Evaluate whether merchandise is eligible for return.

    Use this tool when a customer asks whether they can
    return merchandise or qualify for a return.

    Supply only known customer facts. Use None for
    unknown information. Never invent customer facts.
    """

    policy_service = PolicyService()
    eligibility_service = EligibilityService()

    criteria = policy_service.get_eligibility_criteria("POL-001")

    return_window = criteria["return_window_days"]
    allow_opened = criteria["allow_opened_merchandise"]

    if type(return_window) is not int:
        raise ValueError("Invalid return policy window.")

    if type(allow_opened) is not bool:
        raise ValueError("Invalid merchandise condition policy.")

    result = eligibility_service.evaluate_return_eligibility(
        days_since_purchase=days_since_purchase,
        is_opened=is_opened,
        return_window_days=return_window,
        allow_opened_merchandise=allow_opened,
    )

    return result.model_dump_json()


@mcp.tool(
    meta={
        "category": "authoritative_decision",
        "required_for": "damage_eligibility",
    }
)
def evaluate_damage_eligibility(
    days_since_delivery: int | None = None,
) -> str:
    """Evaluate eligibility for a damaged merchandise claim.

    Use this tool when a customer asks whether damaged
    merchandise qualifies for a replacement or refund.

    Supply only known customer facts. Use None for
    unknown information. Never invent customer facts.
    """

    policy_service = PolicyService()
    eligibility_service = EligibilityService()

    criteria = policy_service.get_eligibility_criteria("POL-005")

    reporting_window = criteria["reporting_window_days"]

    if type(reporting_window) is not int:
        raise ValueError("Invalid damage reporting window.")

    result = eligibility_service.evaluate_damage_eligibility(
        days_since_delivery=days_since_delivery,
        reporting_window_days=reporting_window,
    )

    return result.model_dump_json()


if __name__ == "__main__":
    mcp.run(transport="streamable-http")