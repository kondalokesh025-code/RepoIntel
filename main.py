import time, argparse
from pipeline import process_repository
from context_builder import build_context
from generation import stream_generate, format_sources


DEFAULT_REPO = "https://github.com/psf/requests.git"


def display_repository(repository):
    snapshot = repository["snapshot"]
    summary = repository["summary"]

    print("\n===== REPOSITORY DETAILS =====")
    print("Repository:", snapshot["repo_identity"])
    print("Commit:", snapshot["commit_sha"])
    print("Ref:", snapshot["ref"])
    print("Snapshot cache:", "HIT" if snapshot["cache_hit"] else "MISS")
    print("Processed cache:", "HIT" if repository["processed_cache_hit"] else "MISS")

    print("\n===== REPOSITORY TREE =====")
    print(repository["inventory"]["tree"])

    print("\n===== REPOSITORY INTELLIGENCE =====")

    for key, value in summary.items():
        print(f"{key.replace('_', ' ').title()}: {value}")

    print("\n===== INITIALIZATION TIMINGS =====")

    for stage, duration in repository["timings"].items():
        label = stage.replace("_", " ").title()
        print(f"{label}: {duration:.2f}s" if duration is not None else f"{label}: Cache hit")

    if repository["warnings"]:
        print("\n===== WARNINGS =====")

        for warning in repository["warnings"]:
            print(warning)


def display_chunks(chunks):
    print("\n===== RETRIEVED CONTEXT =====")

    for i, doc in enumerate(chunks, 1):
        metadata = doc.metadata

        print(f"\n[S{i}]")
        print("Source:", metadata.get("source"))
        print("Lines:", metadata.get("start_line"), "-", metadata.get("end_line"))
        print("Context:", metadata.get("context_path"))
        print("Chunker:", metadata.get("chunker"))
        print("Content:")
        print(doc.page_content[:1500])


def answer_question(query, repository):
    total_start = time.perf_counter()

    print("\n===== CONTEXT BUILDER =====")

    start = time.perf_counter()
    context = build_context(query, repository)
    retrieval_time = time.perf_counter() - start

    print("Intent:", context["intent"])
    print("Hybrid chunks:", context["hybrid_count"])
    print("Structural chunks:", context["structural_count"])
    print("Selected chunks:", context["selected_count"])
    print("Context characters:", context["context_chars"])
    print(f"Retrieval time: {retrieval_time:.2f}s")

    if not context["chunks"]:
        print("No relevant repository context found.")
        return

    display_chunks(context["chunks"])

    print("\n===== GENERATED ANSWER =====\n")

    start = time.perf_counter()
    first_token_time = None
    answer_parts = []

    try:
        for token in stream_generate(query, context):
            if first_token_time is None:
                first_token_time = time.perf_counter() - start

            print(token, end="", flush=True)
            answer_parts.append(token)

    except Exception as exc:
        print(f"\nGeneration failed: {exc}")
        return

    generation_time = time.perf_counter() - start
    answer = "".join(answer_parts).strip()

    print("\n\n" + format_sources(answer, context))

    print("\n===== QUERY PERFORMANCE =====")

    print(f"Retrieval time: {retrieval_time:.2f}s")

    if first_token_time is not None:
        print(f"Time to first streamed text: {first_token_time:.2f}s")

    print(f"Generation time: {generation_time:.2f}s")
    print(f"Total query time: {time.perf_counter() - total_start:.2f}s")


def main():
    parser = argparse.ArgumentParser(description="Python Repository Intelligence System")

    parser.add_argument("url", nargs="?", default=DEFAULT_REPO)
    parser.add_argument("--ref", default=None)
    parser.add_argument("--query", default=None)

    args = parser.parse_args()

    print("\n===== REPOSITORY INTELLIGENCE PIPELINE =====")

    try:
        repository = process_repository(
            args.url, ref=args.ref,
            status=lambda message: print(f"[STATUS] {message}", flush=True)
        )

    except Exception as exc:
        print(f"Repository initialization failed: {exc}")
        return

    display_repository(repository)

    if args.query:
        answer_question(args.query, repository)
        return

    print(f"\nNow querying: {repository['snapshot']['repo_identity']}")
    print("Type 'exit' or 'quit' to stop.")

    while True:
        try:
            query = input("\nAsk a question about the repository: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nExiting repository assistant.")
            break

        if query.lower() in {"exit", "quit"}:
            break

        if not query:
            continue

        answer_question(query, repository)


if __name__ == "__main__":
    main()