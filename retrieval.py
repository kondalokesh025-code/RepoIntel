from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder
from tokenization import bm25_preprocess

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATE_K = 20
TOP_K = 5
MAX_PER_SOURCE = 2
HYBRID_WEIGHTS = [0.5, 0.5]
RRF_C = 60


def create_base_retrievers(chunked_documents, vector_store, k=CANDIDATE_K):
    if not chunked_documents:
        raise ValueError("chunked_documents cannot be empty.")

    chroma_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
    bm25_retriever = BM25Retriever.from_documents(
        chunked_documents,
        preprocess_func=bm25_preprocess,
        k=k,
    )
    ensemble = EnsembleRetriever(
        retrievers=[bm25_retriever, chroma_retriever],
        weights=HYBRID_WEIGHTS,
        c=RRF_C,
    )
    return chroma_retriever, bm25_retriever, ensemble


def build_retrievers(chunked_documents, vector_store):
    _, _, ensemble = create_base_retrievers(
        chunked_documents, vector_store, k=CANDIDATE_K
    )
    reranker = CrossEncoder(RERANKER_MODEL)

    def rerank(query):
        if not isinstance(query, str) or not query.strip():
            return []

        documents = ensemble.invoke(query)[:CANDIDATE_K]
        if not documents:
            return []

        scores = reranker.predict([(query, doc.page_content) for doc in documents])
        ranked = sorted(zip(documents, scores), key=lambda item: item[1], reverse=True)

        selected = []
        source_counts = {}
        for doc, _ in ranked:
            source = doc.metadata.get("source", "Unknown")
            if source_counts.get(source, 0) >= MAX_PER_SOURCE:
                continue
            selected.append(doc)
            source_counts[source] = source_counts.get(source, 0) + 1
            if len(selected) == TOP_K:
                break

        return selected

    return rerank