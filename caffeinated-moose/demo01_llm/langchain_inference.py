from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage


def infer() -> str:
    """Perform inference using LangChain."""

    llm = ChatOllama(
        model="granite4:3b",
        base_url="http://localhost:11434",
        temperature=0.1
    )

    messages = [
        SystemMessage(
            content=(
                "You are the AI Fulfillment Assistant "
                "for The Caffeinated Moose. "
                "Be professional, friendly and concise. "
                "You do not have access to inventory, "
                "pricing or shipping systems. "
                "If asked about these systems, explain "
                "that you cannot verify the information."
            )
        ),
        HumanMessage(
            content=(
                "Do you have five pounds of "
                "dark roast coffee in stock?"
            )
        )
    ]

    response = llm.invoke(messages)

    return response.content


def main() -> None:
    print(infer())


if __name__ == "__main__":
    main()