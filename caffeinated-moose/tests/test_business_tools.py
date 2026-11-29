from demo04_tools.business_tools import (
    get_product,
    get_order,
    get_shipment,
)


def test_product_tool():
    """Verify the product tool contract and invocation."""
    assert get_product.name == "get_product"

    result = get_product.invoke(
        {"product_name": "Dark Roast Coffee"}
    )

    assert "PRD-001" in result


def test_order_tool():
    """Verify the order tool contract and invocation."""
    assert get_order.name == "get_order"

    result = get_order.invoke(
        {"order_id": "ORD-1001"}
    )

    assert "SHIPPED" in result


def test_shipment_tool():
    """Verify the shipment tool contract and invocation."""
    assert get_shipment.name == "get_shipment"

    result = get_shipment.invoke(
        {"order_id": "ORD-1001"}
    )

    assert "IN_TRANSIT" in result