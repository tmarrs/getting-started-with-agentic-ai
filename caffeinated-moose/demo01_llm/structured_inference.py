from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from order import Order


def main() -> None:
    llm = ChatOllama(
        model="granite4:3b",
        base_url="http://localhost:11434",
        temperature=0.1
    )

    structured_llm = llm.with_structured_output(
        Order,
        method="json_schema"
    )

    messages = [
        SystemMessage(
            content=(
                "Extract order information from the customer request. "
                "Preserve all product descriptions and characteristics "
                "exactly as specified by the customer. "
                "Do not generalize product names. "
                "Do not invent missing information."
            )
        ),
        HumanMessage(
            content=(
                "I would like five pounds of dark roast coffee "
                "and two French presses."
            )
        )
    ]

    order = structured_llm.invoke(messages)

    print(order.model_dump_json(indent=2))


if __name__ == "__main__":
    main()