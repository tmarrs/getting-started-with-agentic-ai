# ============================================================
# Order Validation Tests
#
# The Caffeinated Moose
#
# Demonstrates deterministic validation of business data
# using Pydantic.
# ============================================================

import pytest

from demo01_llm.order_item import OrderItem


@pytest.mark.parametrize(
    "quantity, unit",
    [
        (-5.0, "lb"),
        (5.0, "gallon"),
        (0.0, "lb"),
        (5.0, "lb"),
        (-5.0, "gallons"),
    ],
    ids=[
        "negative-quantity",
        "invalid-unit",
        "zero-quantity",
        "valid-order-item",
        "multiple-validation-errors",
    ],
)
def test_order_validation(
    quantity: float,
    unit: str,
) -> None:
    """Demonstrate deterministic order item validation."""

    product = "dark roast coffee"

    print("\nVERIFY ORDER VALIDATION")
    print(f"Product: {product}")
    print(f"Quantity: {quantity}")
    print(f"Unit: {unit}")

    item = OrderItem(
        product=product,
        quantity=quantity,
        unit=unit,
    )

    print("\nValidated order item:")
    print(item.model_dump_json(indent=2))
    print("PASS - Valid order item accepted")