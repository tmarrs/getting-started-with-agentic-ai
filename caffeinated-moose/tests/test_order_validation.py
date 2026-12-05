# ============================================================
# Order Validation Tests
#
# The Caffeinated Moose
#
# Verifies deterministic validation of structured
# business data using Pydantic.
# ============================================================

import pytest

from pydantic import ValidationError

from demo01_llm.order_item import OrderItem


# ------------------------------------------------------------
# Verify deterministic order item validation
# ------------------------------------------------------------
@pytest.mark.parametrize(
    "quantity, unit, expected_errors",
    [
        (
            -5.0,
            "lb",
            {"quantity": "greater_than"},
        ),
        (
            5.0,
            "gallon",
            {"unit": "literal_error"},
        ),
        (
            0.0,
            "lb",
            {"quantity": "greater_than"},
        ),
        (
            5.0,
            "lb",
            {},
        ),
        (
            -5.0,
            "gallons",
            {
                "quantity": "greater_than",
                "unit": "literal_error",
            },
        ),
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
    expected_errors: dict[str, str],
) -> None:
    """Verify deterministic order item validation."""

    product = "dark roast coffee"

    print("\nVERIFY ORDER VALIDATION")
    print(f"Product: {product}")
    print(f"Quantity: {quantity}")
    print(f"Unit: {unit}")

    if expected_errors:
        print("Expected result: Reject order item")

        with pytest.raises(ValidationError) as error:
            OrderItem(
                product=product,
                quantity=quantity,
                unit=unit,
            )

        print("\nValidation response:")
        print(error.value)

        actual_errors = {
            entry["loc"][0]: entry["type"]
            for entry in error.value.errors()
        }

        assert actual_errors == expected_errors

        for field, error_type in actual_errors.items():
            print(
                f"PASS - Correct validation error: "
                f"{field} ({error_type})"
            )

    else:
        print("Expected result: Accept order item")

        item = OrderItem(
            product=product,
            quantity=quantity,
            unit=unit,
        )

        assert item.product == product
        assert item.quantity == quantity
        assert item.unit == unit

        print("\nValidated order item:")
        print(item.model_dump_json(indent=2))

        print("PASS - Valid order item accepted")