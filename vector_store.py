# vector_store.py
# Text-only RAG store (Embeddings completely disabled)

class VectorStore:
    def __init__(self):
        self.documents = []

    def add(self, text: str, metadata: dict | None = None):
        self.documents.append({
            "text": text,
            "metadata": metadata or {}
        })

    def get_recent(self, limit: int = 5):
        return self.documents[-limit:]


# -------------------------------------------------
# Global store (simple & safe)
# -------------------------------------------------
_VECTOR_STORE = VectorStore()


def add_document(text: str, metadata: dict | None = None):
    """Add document text to store"""
    _VECTOR_STORE.add(text, metadata)


def get_relevant_context_for_prompt(
    query: str,
    max_chunks: int = 5
) -> str:
    """
    Text-only RAG:
    Returns recent document chunks as context.
    No embeddings, no OpenAI, no Ollama embeddings.
    """

    docs = _VECTOR_STORE.get_recent(max_chunks)

    if not docs:
        return ""

    context_blocks = []
    for doc in docs:
        context_blocks.append(doc["text"])

    return "\n\n".join(context_blocks)
