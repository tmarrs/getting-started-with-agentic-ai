from ollama import Client


def infer() -> str:
    """Perform basic LLM inference."""

    client = Client(host="http://localhost:11434")

    response = client.chat(
        model="granite4:3b",
        messages=[
            {
                "role": "user",
                "content": "Explain the difference between espresso "
                           "and drip coffee in two sentences."
            }
        ]
    )

    return response.message.content


def main() -> None:
    print(infer())


if __name__ == "__main__":
    main()