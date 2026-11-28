from time import perf_counter

from langchain_ollama import OllamaEmbeddings


def main() -> None:
    model = "nomic-embed-text:v1.5"

    client = OllamaEmbeddings(
        model=model,
        base_url="http://localhost:11434"
    )

    text = "Customers may return unopened bags of coffee within 30 days."

    start_time = perf_counter()

    embedding = client.embed_documents([text])[0]

    elapsed_ms = (perf_counter() - start_time) * 1000

    print(f"Input: {text}")
    print(f"Model: {model}")
    print(f"Dimensions: {len(embedding)}")
    print(f"Sample: {embedding[:5]}")
    print(f"Elapsed time: {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    main()