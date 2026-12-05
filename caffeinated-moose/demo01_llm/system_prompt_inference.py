from ollama import Client


def infer() -> str:
    """Perform inference using system and user prompts."""

    client = Client(host="http://localhost:11434")

    response = client.chat(
        model="granite4:3b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are the AI Fulfillment Assistant "
                    "for The Caffeinated Moose. "
                    "Be professional, friendly and concise. "
                    "You do not have access to inventory, "
                    "pricing or shipping systems. "
                    "If asked about these systems, explain "
                    "that you cannot verify the information."
                )
            },
            {
                "role": "user",
                "content": (
                    "Do you have five pounds of "
                    "dark roast coffee in stock?"
                )
            }
        ],
        options={"temperature": 0.1}
    )

    return response.message.content


def main() -> None:
    print(infer())


if __name__ == "__main__":
    main()