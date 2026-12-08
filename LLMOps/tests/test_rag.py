from types import SimpleNamespace

from rag import get_context, get_context_details, retieve_documents


class FakeVectorStore:
    def __init__(self, documents):
        self.documents = documents
        self.last_query = None
        self.last_k = None

    def similarity_search(self, query, k):
        self.last_query = query
        self.last_k = k
        return self.documents[:k]


def make_document(content, source):
    return SimpleNamespace(
        page_content=content,
        metadata={"source": source},
    )


def test_retrieve_documents_passes_query_and_top_k():
    documents = [
        make_document("Refunds take five business days.", "refund_policy.txt"),
        make_document("Standard shipping takes 3–7 days.", "shipping_policy.txt"),
    ]
    vector_store = FakeVectorStore(documents)

    result = retieve_documents(vector_store, "shipping time", top_k=1)

    assert result == documents[:1]
    assert vector_store.last_query == "shipping time"
    assert vector_store.last_k == 1


def test_get_context_formats_context_and_source_names():
    vector_store = FakeVectorStore(
        [make_document("Returns are accepted within 30 days.", "data/return_policy.txt")]
    )

    context, sources = get_context(vector_store, "return window")

    assert context == (
        "Source: return_policy.txt\n"
        "Content: Returns are accepted within 30 days."
    )
    assert sources == ["return_policy.txt"]


def test_get_context_details_preserves_individual_retrieved_contexts():
    vector_store = FakeVectorStore(
        [
            make_document("Standard delivery takes 3–7 days.", "shipping_policy.txt"),
            make_document("Returns are accepted within 30 days.", "return_policy.txt"),
        ]
    )

    _, sources, retrieved_contexts = get_context_details(
        vector_store, "shipping and return"
    )

    assert sources == ["shipping_policy.txt", "return_policy.txt"]
    assert retrieved_contexts == [
        "Standard delivery takes 3–7 days.",
        "Returns are accepted within 30 days.",
    ]
