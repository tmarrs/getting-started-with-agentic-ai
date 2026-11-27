from ollama import Client


def main() -> None:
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

    print(response.message.content)


if __name__ == "__main__":
    main()