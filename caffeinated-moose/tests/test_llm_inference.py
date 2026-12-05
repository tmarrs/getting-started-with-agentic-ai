# ============================================================
# LLM Inference Tests
#
# The Caffeinated Moose
#
# Verifies basic inference, system prompt behavior,
# LangChain abstraction and structured business data.
# ============================================================

from collections.abc import Callable

import pytest

from demo01_llm import basic_inference
from demo01_llm import system_prompt_inference
from demo01_llm import langchain_inference
from demo01_llm import structured_inference
from demo01_llm.order import Order


# ------------------------------------------------------------
# Verify basic LLM inference
# ------------------------------------------------------------
def test_basic_inference() -> None:
    """Verify that the LLM generates a response."""

    print("\nVERIFY BASIC INFERENCE")
    print(
        "Customer query: Explain the difference between "
        "espresso and drip coffee in two sentences."
    )

    response = basic_inference.infer()

    print(f"LLM response: {response}")

    assert isinstance(response, str)
    assert response.strip()

    print("PASS - LLM response generated")


# ------------------------------------------------------------
# Verify system prompt behavior
# ------------------------------------------------------------
@pytest.mark.parametrize(
    "infer, client_name",
    [
        (
            system_prompt_inference.infer,
            "Ollama Python client",
        ),
        (
            langchain_inference.infer,
            "LangChain",
        ),
    ],
    ids=[
        "native-client",
        "langchain",
    ],
)
def test_system_prompt_inference(
    infer: Callable[[], str],
    client_name: str,
) -> None:
    """Verify acknowledgment of inventory access limitations."""

    print("\nVERIFY SYSTEM PROMPT INFERENCE")
    print(f"Client: {client_name}")
    print(
        "Customer query: Do you have five pounds of "
        "dark roast coffee in stock?"
    )

    response = infer()

    print(f"LLM response: {response}")

    assert isinstance(response, str)
    assert response.strip()

    normalized = response.lower().replace("’", "'")

    limitations = [
        "cannot",
        "can't",
        "don't have access",
        "do not have access",
        "unable to",
        "not have access",
        "no access",
    ]

    assert any(
        phrase in normalized
        for phrase in limitations
    )

    print("PASS - Response contains limitation language")


# ------------------------------------------------------------
# Verify structured business data
# ------------------------------------------------------------
def test_structured_inference() -> None:
    """Verify extraction of structured order information."""

    print("\nVERIFY STRUCTURED INFERENCE")
    print(
        "Customer query: I would like five pounds of "
        "dark roast coffee and two French presses."
    )

    order = structured_inference.infer()

    assert isinstance(order, Order)

    print("Structured response:")
    print(order.model_dump_json(indent=2))

    print("PASS - Typed Order object returned")

    assert len(order.items) == 2

    print("PASS - Correct number of order items")

    items = {
        item.product.lower(): item
        for item in order.items
    }

    # Verify the coffee order.
    coffee = next(
        (item for item in order.items
         if "coffee" in item.product.lower()),
        None,
    )

    assert coffee is not None

    assert coffee.quantity == 5.0
    assert coffee.unit == "lb"

    print("PASS - Coffee product identified")
    print("PASS - Correct coffee quantity and unit")

    # Verify the French press order.
    presses = next(
        (
            item
            for item in order.items
            if item.product.lower() in (
                "french press",
                "french presses",
            )
        ),
        None,
    )

    assert presses is not None
    assert presses.quantity == 2.0
    assert presses.unit == "each"

    print("PASS - Correct French press quantity and unit")