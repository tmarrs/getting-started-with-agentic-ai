import pytest

from langchain_ollama import OllamaEmbeddings

from demo02_embeddings.semantic_similarity import cosine_similarity


def test_semantic_similarity():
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

    scores = [
        cosine_similarity(reference, embedding)
        for embedding in embeddings
    ]

    print(f"\nReference: {texts[0]}\n")

    for text, score in zip(texts, scores, strict=True):
        print(f"Similarity: {score:.4f} | {text}")

    assert scores[0] == pytest.approx(1.0)
    assert scores[1] > scores[2]
    assert scores[1] > scores[3]