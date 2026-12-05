from pydantic import ValidationError

from demo01_llm.order_item import OrderItem


def main() -> None:
    try:
        item = OrderItem(
            product="dark roast coffee",
            quantity=-5.0,
            unit="gallons",
        )

        print(item.model_dump_json(indent=2))

    except ValidationError as error:
        print(error)


if __name__ == "__main__":
    main()