import math
import statistics
import time
from retrieval import build_aider_retriever
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from tokenization import bm25_preprocess


def evaluate_retrieval(chunked_documents, vector_store, rerank , aider_index=None):
    K = 5

    # Test queries and their expected source files
        
    
    queries = [
        {
            "input": "Where is the Session class implemented?",
            "expected_sources": ["src/requests/sessions.py"]
        },
        {
            "input": "How does a Session prepare a request before sending it?",
            "expected_sources": [
                "src/requests/sessions.py",
                "src/requests/models.py"
            ]
        },
        {
            "input": "How does a Session combine request-specific settings with session defaults?",
            "expected_sources": ["src/requests/sessions.py"]
        },
        {
            "input": "How does Requests follow redirects and enforce the redirect limit?",
            "expected_sources": [
                "src/requests/sessions.py",
                "src/requests/exceptions.py"
            ]
        },
        {
            "input": "How does a Session select the HTTP adapter for a URL?",
            "expected_sources": [
                "src/requests/sessions.py",
                "src/requests/adapters.py"
            ]
        },
        {
            "input": "How does HTTPAdapter send a PreparedRequest using urllib3?",
            "expected_sources": [
                "src/requests/adapters.py",
                "src/requests/models.py"
            ]
        },
        {
            "input": "How does Requests reuse HTTP connections across multiple requests?",
            "expected_sources": [
                "src/requests/adapters.py",
                "src/requests/sessions.py"
            ]
        },
        {
            "input": "How does Requests verify TLS certificates and configure client certificates?",
            "expected_sources": ["src/requests/adapters.py"]
        },
        {
            "input": "How is a Request converted into a PreparedRequest?",
            "expected_sources": ["src/requests/models.py"]
        },
        {
            "input": "How are query parameters encoded into a request URL?",
            "expected_sources": ["src/requests/models.py"]
        },
        {
            "input": "How does Requests construct multipart request bodies for file uploads?",
            "expected_sources": ["src/requests/models.py"]
        },
        {
            "input": "How does a Response expose raw content, decoded text and JSON?",
            "expected_sources": ["src/requests/models.py"]
        },
        {
            "input": "How does HTTPBasicAuth generate the Authorization header?",
            "expected_sources": ["src/requests/auth.py"]
        },
        {
            "input": "How does HTTPDigestAuth handle authentication challenges and nonce counts?",
            "expected_sources": ["src/requests/auth.py"]
        },
        {
            "input": "How are cookies extracted from responses and persisted in a Session?",
            "expected_sources": [
                "src/requests/cookies.py",
                "src/requests/sessions.py"
            ]
        },
        {
            "input": "How does RequestsCookieJar provide a dictionary-like interface?",
            "expected_sources": ["src/requests/cookies.py"]
        },
        {
            "input": "How are HTTP header names handled without case sensitivity?",
            "expected_sources": [
                "src/requests/structures.py",
                "src/requests/models.py"
            ]
        },
        {
            "input": "How do the top-level requests.get and requests.post functions use Session?",
            "expected_sources": [
                "src/requests/api.py",
                "src/requests/sessions.py"
            ]
        },
        {
            "input": "Where are RequestException, InvalidURL and InvalidHeader defined?",
            "expected_sources": ["src/requests/exceptions.py"]
        },
        {
            "input": "How are response hooks registered and dispatched?",
            "expected_sources": [
                "src/requests/hooks.py",
                "src/requests/models.py",
                "src/requests/sessions.py"
            ]
        },
        {
            "input": "How does Requests resolve proxy settings from environment variables?",
            "expected_sources": [
                "src/requests/utils.py",
                "src/requests/sessions.py"
            ]
        },
        {
            "input": "How does Requests normalize and requote URLs before sending them?",
            "expected_sources": [
                "src/requests/utils.py",
                "src/requests/models.py"
            ]
        },
        {
            "input": "Where is the HTTP status-code lookup table defined?",
            "expected_sources": ["src/requests/status_codes.py"]
        }
    ]



    def normalize_source(source):
        return str(source).replace("\\\\", "/")

    def matches_source(source, expected):
        return source == expected or source.endswith("/" + expected)

    # Build standalone and hybrid retrievers for comparison.
    chroma = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": K}
    )

    bm25 = BM25Retriever.from_documents(
        chunked_documents,
        preprocess_func=bm25_preprocess,
        k=K
    )

    hybrid = EnsembleRetriever(
        retrievers=[chroma, bm25],
        weights=[0.5, 0.5],
        c=60
    )

    methods = [
        ("Chroma", chroma.invoke),
        ("BM25", bm25.invoke),
        ("Hybrid", hybrid.invoke),
        ("Hybrid + Reranker", rerank),
    ]

    if aider_index is not None:
        hybrid_aider = build_aider_retriever(
            hybrid.invoke,
            chunked_documents,
            aider_index,
            k=K,
        )

        methods.append(("Hybrid + Aider", hybrid_aider))

    summaries = {}
    reranker_details = []

    for name, retrieve in methods:
        hits = 0
        recall_sum = 0.0
        rr_sum = 0.0
        latencies = []

        failed_queries = 0
        empty_queries = 0
        total_documents = 0
        documents_without_source = 0
        duplicate_source_documents = 0
        documents_with_source = 0
        total_unique_sources = 0
        too_many_results = 0

        for item in queries:
            query = item["input"]
            expected = [
                normalize_source(source)
                for source in item["expected_sources"]
            ]

            start_time = time.perf_counter()

            try:
                results = retrieve(query)
                results = list(results) if results is not None else []

                if len(results) > K:
                    too_many_results += 1

                results = results[:K]

                if any(not hasattr(doc, "metadata") for doc in results):
                    raise TypeError("Retriever returned an invalid document.")

            except Exception as error:
                failed_queries += 1
                results = []
                print(
                    f"\nERROR [{name}] query: {query}\n"
                    f"{type(error).__name__}: {error}"
                )

            latency = time.perf_counter() - start_time
            latencies.append(latency)

            if not results:
                empty_queries += 1

            sources = []

            for doc in results:
                source = normalize_source(doc.metadata.get("source", ""))

                if source:
                    sources.append(source)
                else:
                    documents_without_source += 1

            total_documents += len(results)
            documents_with_source += len(sources)

            unique_sources = set(sources)
            total_unique_sources += len(unique_sources)
            duplicate_source_documents += len(sources) - len(unique_sources)

            ranks = [
                rank
                for rank, source in enumerate(sources, start=1)
                if any(matches_source(source, path) for path in expected)
            ]

            matched_sources = {
                path
                for path in expected
                if any(matches_source(source, path) for source in sources)
            }

            hit = int(bool(ranks))
            recall = len(matched_sources) / len(expected) if expected else 0
            reciprocal_rank = 1 / ranks[0] if ranks else 0

            hits += hit
            recall_sum += recall
            rr_sum += reciprocal_rank

            if name == "Hybrid + Reranker":
                reranker_details.append({
                    "query": query,
                    "hit": hit,
                    "recall": recall,
                    "mrr": reciprocal_rank,
                    "rank": ranks[0] if ranks else None,
                    "latency_ms": latency * 1000,
                    "sources": sources
                })

        count = len(queries)
        p95_index = max(0, math.ceil(0.95 * len(latencies)) - 1)
        sorted_latencies = sorted(latencies)

        duplicate_rate = (
            duplicate_source_documents / documents_with_source
            if documents_with_source else 0
        )

        summaries[name] = {
            "hit_rate": hits / count,
            "source_recall": recall_sum / count,
            "mrr": rr_sum / count,
            "avg_latency_ms": statistics.mean(latencies) * 1000,
            "median_latency_ms": statistics.median(latencies) * 1000,
            "p95_latency_ms": sorted_latencies[p95_index] * 1000,
            "max_latency_ms": max(latencies) * 1000,
            "failed_queries": failed_queries,
            "empty_queries": empty_queries,
            "too_many_results": too_many_results,
            "duplicate_source_rate": duplicate_rate,
            "missing_source_documents": documents_without_source,
            "average_unique_sources": total_unique_sources / count
        }

    print(f"\n{'Method':<22}{'Hit@5':>10}{'SourceRecall@5':>20}{'MRR@5':>10}{'Latency ms':>13}")
    print("-" * 75)

    for name, result in summaries.items():
        print(
            f"{name:<22}"
            f"{result['hit_rate']:>10.4f}"
            f"{result['source_recall']:>20.4f}"
            f"{result['mrr']:>10.4f}"
            f"{result['avg_latency_ms']:>13.2f}"
        )

    rerank_summary = summaries["Hybrid + Reranker"]

    print("\n========== RERANKER DIAGNOSTICS ==========")
    print(f"Queries tested: {len(queries)}")
    print(f"Failed queries: {rerank_summary['failed_queries']}")
    print(f"Empty results: {rerank_summary['empty_queries']}")
    print(f"Queries returning more than {K} documents: {rerank_summary['too_many_results']}")
    print(f"Median query latency: {rerank_summary['median_latency_ms']:.2f} ms")
    print(f"95th-percentile query latency: {rerank_summary['p95_latency_ms']:.2f} ms")
    print(f"Maximum query latency: {rerank_summary['max_latency_ms']:.2f} ms")
    print(f"Average unique source files per query: {rerank_summary['average_unique_sources']:.2f}")
    print(f"Duplicate-source document rate: {rerank_summary['duplicate_source_rate']:.2%}")
    print(f"Documents missing source metadata: {rerank_summary['missing_source_documents']}")

    print("\n========== RERANKER QUERY DETAILS ==========")
    for detail in reranker_details:
        rank = detail["rank"] if detail["rank"] is not None else "Not found"
        print(f"\nQuery: {detail['query']}")
        print(f"Hit@5: {detail['hit']}")
        print(f"SourceRecall@5: {detail['recall']:.4f}")
        print(f"MRR contribution: {detail['mrr']:.4f}")
        print(f"First relevant rank: {rank}")
        print(f"Latency: {detail['latency_ms']:.2f} ms")
        for source in detail["sources"]:
            print(f"  Source: {source}")

        print("\n========== RETRIEVAL EVALUATION ==========")
    print(f"Queries evaluated: {len(queries)}")
    print(f"Results cutoff: {K}")

    headers = (
        f"{'Method':<22}"
        f"{'Hit@5':>9}"
        f"{'Recall@5':>11}"
        f"{'MRR@5':>9}"
        f"{'Avg ms':>10}"
        f"{'P95 ms':>10}"
        f"{'Dup %':>9}"
    )

    print("\n" + headers)
    print("-" * len(headers))

    for name, result in summaries.items():
        print(
            f"{name:<22}"
            f"{result['hit_rate']:>9.4f}"
            f"{result['source_recall']:>11.4f}"
            f"{result['mrr']:>9.4f}"
            f"{result['avg_latency_ms']:>10.2f}"
            f"{result['p95_latency_ms']:>10.2f}"
            f"{result['duplicate_source_rate']:>8.2%}"
        )

    print("\n========== RERANKER DIAGNOSTICS ==========")

    result = summaries["Hybrid + Reranker"]

    print(f"Failed queries: {result['failed_queries']}")
    print(f"Empty results: {result['empty_queries']}")
    print(f"Queries returning more than {K} documents: {result['too_many_results']}")
    print(f"Median latency: {result['median_latency_ms']:.2f} ms")
    print(f"Maximum latency: {result['max_latency_ms']:.2f} ms")
    print(f"Average unique source files per query: {result['average_unique_sources']:.2f}")
    print(f"Duplicate-source document rate: {result['duplicate_source_rate']:.2%}")
    print(f"Documents missing source metadata: {result['missing_source_documents']}")

    print("\n========== RERANKER QUERY DETAILS ==========")

    for detail in reranker_details:
        rank = detail["rank"] if detail["rank"] is not None else "Not found"

        print(f"\nQuery: {detail['query']}")
        print(f"Hit@5: {detail['hit']}")
        print(f"SourceRecall@5: {detail['recall']:.4f}")
        print(f"MRR contribution: {detail['mrr']:.4f}")
        print(f"First relevant rank: {rank}")
        print(f"Latency: {detail['latency_ms']:.2f} ms")

        for source in detail["sources"]:
            print(f"  Source: {source}")

    return summaries