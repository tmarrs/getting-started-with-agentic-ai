from math import sqrt

from langchain_ollama import OllamaEmbeddings


def cosine_similarity(
    a: list[float],
    b: list[float]
) -> float:
    dot_product = sum(x * y for x, y in zip(a, b, strict=True))
    magnitude_a = sqrt(sum(x * x for x in a))
    magnitude_b = sqrt(sum(y * y for y in b))

    return dot_product / (magnitude_a * magnitude_b)


def main() -> None:
    client = OllamaEmbeddings(
        model="nomic-embed-text:v1.5",
        base_url="http://localhost:11434"
    )

    texts = [
        "Customers may return unopened bags of coffee within 30 days.",
        "Can I send back the coffee I bought last week?",
        "How much does it cost to ship my order?",
        "The Denver Broncos lost yesterday."
    ]

    embeddings = client.embed_documents(texts)

    reference = embeddings[0]

    print(f"Reference: {texts[0]}\n")

    for text, embedding in zip(texts, embeddings, strict=True):
        similarity = cosine_similarity(reference, embedding)

        print(f"Similarity: {similarity:.4f} | {text}")


if __name__ == "__main__":
    main()