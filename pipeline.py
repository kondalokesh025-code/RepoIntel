import time
from time import perf_counter 
from pathlib import Path
from collections import Counter
from urllib.parse import urlsplit
from context_builder import build_context
from ingestion import CACHE_ROOT, prepare_repository, ingest_snapshot
from repository_tree import build_repository_inventory, save_repository_inventory
from structural_analysis import extract_file_structure
from chunking import chunk_documents
from embedding import get_embedding_model
from vector_store import create_vector_store
from retrieval import build_retrievers
from code_graph import build_code_graph, graph_summary

from cache import (
    build_processing_fingerprint,
    build_index_fingerprint,
    load_processed_artifacts,
    save_processed_artifacts
)


def parse_repository_url(url):
    parsed = urlsplit(url.strip())

    if parsed.scheme not in {"https", "http"} or parsed.netloc.lower() != "github.com":
        raise ValueError("Provide a valid GitHub repository URL.")

    if parsed.query or parsed.fragment:
        raise ValueError("Provide the repository URL without query parameters.")

    parts = parsed.path.strip("/").split("/")

    if len(parts) != 2 or not all(parts):
        raise ValueError("Expected URL format: https://github.com/owner/repository")

    owner, repo = parts
    return owner, repo.removesuffix(".git")


def report_status(status, message):
    if status is not None:
        status(message)


def prepare_repo(url, ref=None, status=None):
    owner, repo = parse_repository_url(url)
    timings = {}

    report_status(status, "Preparing repository snapshot")

    start = time.perf_counter()
    snapshot = prepare_repository(owner, repo, ref=ref)
    timings["snapshot"] = time.perf_counter() - start

    commit_sha = snapshot["commit_sha"]

    report_status(status, "Building repository inventory")

    start = time.perf_counter()
    inventory = build_repository_inventory(snapshot)

    tree_dir = CACHE_ROOT / "analysis" / owner.lower() / repo.lower() / commit_sha
    inventory_paths = save_repository_inventory(inventory, tree_dir)

    timings["inventory"] = time.perf_counter() - start

    return {
        "snapshot": snapshot,
        "inventory": inventory,
        "inventory_paths": inventory_paths,
        "tree_dir": tree_dir,
        "timings": timings
    }


def prepare_intelligence(repository, status=None, embed_model=None):
    snapshot = repository["snapshot"]
    inventory = repository["inventory"]
    tree_dir = repository["tree_dir"]
    timings = dict(repository["timings"])
    warnings = []

    owner = snapshot["owner"]
    repo = snapshot["repo"]
    commit_sha = snapshot["commit_sha"]

    report_status(status, "Checking processed artifact cache")

    start = time.perf_counter()
    processing_fingerprint = build_processing_fingerprint(owner, repo, commit_sha)

    cached = load_processed_artifacts(owner, repo, commit_sha, processing_fingerprint, CACHE_ROOT)

    timings["processed_cache_load"] = time.perf_counter() - start
    processed_cache_hit = cached is not None
    ingestion_stats = None

    if processed_cache_hit:
        documents = cached["documents"]
        structure_records = cached["structure_records"]
        chunked_documents = cached["chunks"]

        timings["ingestion"] = None
        timings["structural_analysis"] = None
        timings["chunking"] = None

        report_status(status, "Processed artifacts loaded from cache")

    else:
        report_status(status, "Ingesting repository files")

        start = time.perf_counter()
        documents, ingestion_stats = ingest_snapshot(snapshot, return_stats=True)
        timings["ingestion"] = time.perf_counter() - start

        if not documents:
            raise RuntimeError("No supported documents found in repository.")

        report_status(status, "Performing structural analysis")

        start = time.perf_counter()
        code_docs = [doc for doc in documents if doc.metadata.get("category") == "code"]

        if not code_docs:
            raise RuntimeError("No supported Python source files found.")

        structure_records = []

        for doc in code_docs:
            record = extract_file_structure(doc)
            structure_records.append(record)

        timings["structural_analysis"] = time.perf_counter() - start

        report_status(status, "Performing AST-aware chunking")

        start = time.perf_counter()
        chunked_documents = chunk_documents(documents)
        timings["chunking"] = time.perf_counter() - start

        if not chunked_documents:
            raise RuntimeError("No chunks were created.")

        report_status(status, "Saving processed artifacts")

        start = time.perf_counter()

        save_processed_artifacts(owner, repo, commit_sha, processing_fingerprint, CACHE_ROOT, documents, structure_records, chunked_documents)

        timings["processed_cache_save"] = time.perf_counter() - start

    if not chunked_documents:
        raise RuntimeError("No chunks were created.")

    if not any(doc.metadata.get("category") == "code" for doc in documents):
        raise RuntimeError("No supported Python source files found.")

    report_status(status, "Generating Aider repository map")

    repo_map_result = None
    repo_map = ""

    start = time.perf_counter()

    try:
        from aider_repomap import build_aider_repo_map

        repo_map_result = build_aider_repo_map(snapshot, tree_dir, map_tokens=2048, verbose=False)
        repo_map = Path(repo_map_result.markdown_path).read_text(encoding="utf-8")

    except Exception as exc:
        warnings.append(f"Repository map unavailable: {exc}")

    timings["repository_map"] = time.perf_counter() - start

    report_status(status, "Matching Aider and Tree-sitter symbols")

    aider_index = {}
    start = time.perf_counter()

    if repo_map_result is not None and repo_map:
        try:
            from aider_symbol_index import build_aider_symbol_index

            aider_index = build_aider_symbol_index(
                repo_map_result.markdown_path,
                structure_records,
                chunked_documents
            )

        except Exception as exc:
            warnings.append(f"Aider symbol matching unavailable: {exc}")

    timings["symbol_matching"] = time.perf_counter() - start

    report_status(status, "Loading embedding model")

    start = time.perf_counter()

    if embed_model is None:
        embed_model = get_embedding_model()

    timings["embedding_model"] = time.perf_counter() - start

    report_status(status, "Loading or building vector index")

    start = time.perf_counter()
    index_fingerprint = build_index_fingerprint(processing_fingerprint, embed_model)

    vector_store = create_vector_store(
        chunked_documents, embed_model, owner, repo,
        commit_sha=commit_sha, fingerprint=index_fingerprint
    )

    timings["vector_index"] = time.perf_counter() - start

    report_status(status, "Initializing hybrid retrieval and reranker")

    start = time.perf_counter()
    rerank = build_retrievers(chunked_documents, vector_store)
    timings["retriever"] = time.perf_counter() - start

    summary = {
        "documents": len(documents),
        "source_files": len({doc.metadata.get("source") for doc in documents}),
        "structural_records": len(structure_records),
        "definitions": sum(len(r.get("definitions", [])) for r in structure_records),
        "references": sum(len(r.get("references", [])) for r in structure_records),
        "chunks": len(chunked_documents),
        "chunks_by_category": dict(Counter(doc.metadata.get("category", "unknown") for doc in chunked_documents)),
        "analysis_statuses": dict(Counter(record.get("status", "unknown") for record in structure_records)),
        "aider_symbols": aider_index.get("aider_symbol_count", 0),
        "matched_symbols": aider_index.get("matched_symbol_count", 0),
        "ambiguous_symbols": aider_index.get("ambiguous_symbol_count", 0),
        "unmatched_symbols": aider_index.get("unmatched_symbol_count", 0)
    }

    report_status(status, "Repository intelligence ready")
    if status:
        status("Building repository code graph...")

    start = perf_counter()

    code_graph = build_code_graph(documents)
    graph_stats = graph_summary(code_graph)

    timings["code_graph"] = perf_counter() - start

    return {
        **repository,
        "documents": documents,
        "structure_records": structure_records,
        "chunks": chunked_documents,
        "repo_map": repo_map,
        "repo_map_result": repo_map_result,
        "aider_index": aider_index,
        "embed_model": embed_model,
        "vector_store": vector_store,
        "rerank": rerank,
        "processed_cache_hit": processed_cache_hit,
        "processing_fingerprint": processing_fingerprint,
        "index_fingerprint": index_fingerprint,
        "ingestion_stats": ingestion_stats,
        "summary": summary,
        "timings": timings,
        "warnings": warnings,
        "code_graph": code_graph,
        "graph_summary": graph_stats }


def process_repository(url, ref=None, status=None, embed_model=None):
    start = time.perf_counter()

    repository = prepare_repo(url, ref, status)
    repository = prepare_intelligence(repository, status, embed_model)

    repository["timings"]["total_initialization"] = time.perf_counter() - start

    return repository


def retrieve_context(query, repository):
    if not query.strip():
        return []

    context = build_context(query, repository)

    print("\n===== CONTEXT BUILDER =====")
    print("Intent:", context["intent"])
    print("Hybrid chunks:", context["hybrid_count"])
    print("Structural chunks:", context["structural_count"])
    print("Selected chunks:", context["selected_count"])
    print("Context characters:", context["context_chars"])

    return context["chunks"]