import time
import streamlit as st
from urllib.parse import quote

from pipeline import process_repository
from context_builder import build_context
from generation import stream_generate, get_cited_sources


st.set_page_config(page_title="RepoIntel", layout="wide", initial_sidebar_state="expanded")


def initialize_session():
    defaults = {
        "repository": None,
        "embed_model": None,
        "messages": [],
        "page": "Ask AI"
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def source_url(repository, source, start=None, end=None):
    snapshot = repository["snapshot"]
    identity = snapshot["repo_identity"]
    commit = snapshot["commit_sha"]

    url = f"https://github.com/{identity}/blob/{commit}/{quote(source, safe='/')}"

    if isinstance(start, int) and isinstance(end, int):
        url += f"#L{start}-L{end}"

    return url


def display_language(language):
    supported = {
        "python", "markdown", "json", "yaml", "toml",
        "ini", "html", "xml", "dockerfile", "makefile"
    }

    return language if language in supported else None


def analyze_repository(url, ref):
    with st.status("Preparing repository...", expanded=True) as status:

        def update_status(message):
            status.update(label=message)
            status.write(message)

        try:
            repository = process_repository(
                url, ref=ref or None,
                status=update_status,
                embed_model=st.session_state.embed_model
            )

            st.session_state.repository = repository
            st.session_state.embed_model = repository["embed_model"]
            st.session_state.messages = []
            st.session_state.page = "Ask AI"

            st.session_state.pop("explorer_file", None)
            st.session_state.pop("file_search", None)

            status.update(label="Repository ready", state="complete", expanded=False)
            return True

        except Exception as exc:
            status.update(label="Repository initialization failed", state="error")
            st.error(str(exc))

            if st.session_state.repository is not None:
                st.caption("The previous repository is still active.")

            return False


def render_sidebar():
    with st.sidebar:
        st.title("RepoIntel")

        repository = st.session_state.repository

        with st.expander("Repository settings", expanded=repository is None):
            with st.form("repository_form" ,  enter_to_submit= False , border = False ):
                url = st.text_input("GitHub repository URL", placeholder="https://github.com/owner/repository")
                ref = st.text_input("Branch, tag or commit", placeholder="Default branch")

                submitted = st.form_submit_button("Analyze repository", width="stretch")

            if submitted:
                if not url.strip():
                    st.error("Enter a GitHub repository URL.")
                elif analyze_repository(url.strip(), ref.strip()):
                    st.rerun()

        repository = st.session_state.repository

        if repository is None:
            st.caption("Supports public Python repositories.")
            return

        snapshot = repository["snapshot"]
        summary = repository["summary"]

        st.markdown(f"**{snapshot['repo_identity']}**")
        st.caption(f"Commit: {snapshot['commit_sha'][:12]}")
        st.caption("Repository ready")

        st.divider()

        st.radio(
            "Workspace",
            ["Ask AI", "Overview", "Explorer"],
            key="page",
            label_visibility="collapsed"
        )

        if st.button("New conversation", width="stretch"):
            st.session_state.messages = []

        st.divider()

        st.markdown("**Repository structure**")
        st.caption(f"{summary['source_files']} files · {summary['chunks']} chunks")

        st.code(
            repository["inventory"]["tree"],
            language=None, height=350
        )

        github_url = f"https://github.com/{snapshot['repo_identity']}/tree/{snapshot['commit_sha']}"

        st.markdown(f"[View repository on GitHub]({github_url})")

        st.divider()
        st.caption("Repository workspace")


def render_landing():
    st.title("Understand your codebase")

    st.write("Explore Python repositories and ask questions about their implementation.")

    st.caption("Enter a GitHub repository URL in the sidebar to begin.")

    st.divider()

    st.markdown("### What you can do")

    st.write("Explore repository structure and source code.")
    st.write("Understand functions, classes and their relationships.")
    st.write("Ask questions with source-level citations.")


def render_overview(repository):
    snapshot = repository["snapshot"]
    summary = repository["summary"]
    inventory = repository["inventory"]["summary"]
    timings = repository["timings"]

    st.title("Repository overview")
    st.caption(snapshot["repo_identity"])

    cols = st.columns(4)

    cols[0].metric("Indexed files", summary["source_files"])
    cols[1].metric("Chunks", summary["chunks"])
    cols[2].metric("Definitions", summary["definitions"])
    cols[3].metric("References", summary["references"])

    st.divider()

    left, right = st.columns(2)

    with left:
        st.markdown("**Chunk distribution**")

        distribution = [
            {"Category": category.title(), "Chunks": count}
            for category, count in summary["chunks_by_category"].items()
        ]

        st.bar_chart(
            distribution, x="Category", y="Chunks",
            color="#737373"
        )

    with right:
        st.markdown("**Structural analysis**")

        st.dataframe([
            {"Metric": "Analyzed source files", "Count": summary["structural_records"]},
            {"Metric": "Aider symbols", "Count": summary["aider_symbols"]},
            {"Metric": "Matched symbols", "Count": summary["matched_symbols"]},
            {"Metric": "Ambiguous symbols", "Count": summary["ambiguous_symbols"]},
            {"Metric": "Unmatched symbols", "Count": summary["unmatched_symbols"]}
        ], hide_index=True, width="stretch")

    st.divider()

    st.subheader("Initialization")

    cols = st.columns(3)

    cols[0].metric("Total time", f"{timings.get('total_initialization', 0):.2f}s")
    cols[1].metric("Vector index", f"{timings.get('vector_index', 0):.2f}s")
    cols[2].metric("Retriever setup", f"{timings.get('retriever', 0):.2f}s")

    snapshot_status = "Hit" if snapshot["cache_hit"] else "Miss"
    processed_status = "Hit" if repository["processed_cache_hit"] else "Miss"

    st.caption(f"Snapshot cache: {snapshot_status} · Processed cache: {processed_status}")

    with st.expander("Detailed initialization timings"):
        rows = [
            {
                "Stage": stage.replace("_", " ").title(),
                "Time": f"{duration:.2f}s" if duration is not None else "Cache hit"
            }
            for stage, duration in timings.items()
        ]

        st.dataframe(rows, hide_index=True, width="stretch")

    with st.expander("Repository map"):
        if repository["repo_map"]:
            st.code(repository["repo_map"], language=None, height=400)
        else:
            st.caption("Repository map unavailable.")

    with st.expander("Entry points and configuration"):
        st.markdown("**Entry-point candidates**")

        for path in inventory.get("entry_point_candidates", []):
            st.text(path)

        st.markdown("**Configuration files**")

        for path in inventory.get("config_files", []):
            st.text(path)

    for warning in repository["warnings"]:
        st.warning(warning)


def render_symbols(record, role):
    symbols = record.get(role, [])

    if not symbols:
        st.caption(f"No {role} found.")
        return

    rows = [
        {
            "Name": symbol.get("name", ""),
            "Kind": symbol.get("kind", ""),
            "Line": symbol.get("line"),
            "End line": symbol.get("end_line")
        }
        for symbol in symbols
    ]

    st.dataframe(rows, hide_index=True, width="stretch")


def render_explorer(repository):
    st.title("Source explorer")

    documents = {
        doc.metadata["source"]: doc
        for doc in repository["documents"]
    }

    records = {
        record["source"]: record
        for record in repository["structure_records"]
    }

    with st.sidebar:
        st.divider()
        st.markdown("**Find a file**")

        search = st.text_input("Search files", placeholder="core.py", key="file_search")
        category = st.selectbox("Category", ["All", "code", "markup", "config"])

        paths = sorted([
            path for path, doc in documents.items()
            if search.lower() in path.lower()
            and (category == "All" or doc.metadata.get("category") == category)
        ])

        st.caption(f"{len(paths)} matching files")

        source = st.selectbox("Select file", paths, key="explorer_file") if paths else None

    if source is None:
        st.caption("No matching files.")
        return

    doc = documents[source]
    record = records.get(source, {})

    st.subheader(source)

    st.caption(
        f"{doc.metadata.get('language')} · "
        f"{len(doc.page_content.splitlines())} lines"
    )

    st.markdown(f"[View on GitHub]({source_url(repository, source)})")

    st.code(
        doc.page_content,
        language=display_language(doc.metadata.get("language")),
        line_numbers=True, height=520
    )

    if record:
        definitions, references, diagnostics = st.tabs([
            f"Definitions ({len(record.get('definitions', []))})",
            f"References ({len(record.get('references', []))})",
            "Diagnostics"
        ])

        with definitions:
            render_symbols(record, "definitions")

        with references:
            render_symbols(record, "references")

        with diagnostics:
            if record.get("diagnostics"):
                st.json(record["diagnostics"])
            else:
                st.caption("No parser diagnostics reported.")


def render_sources(sources, invalid, repository):
    if sources:
        with st.expander(f"Sources ({len(sources)})"):

            for source in sources:
                path = source["source"]
                start = source["start_line"]
                end = source["end_line"]

                location = f":{start}-{end}" if start is not None and end is not None else ""
                url = source_url(repository, path, start, end)

                st.markdown(f"[{source['id']} — `{path}{location}`]({url})")

    else:
        st.caption("No evidence citations returned.")

    if invalid:
        st.warning(f"Invalid citation identifiers: {', '.join(invalid)}")


def render_evidence(chunks):
    with st.expander(f"Retrieved evidence ({len(chunks)} chunks)"):
        for i, doc in enumerate(chunks, 1):
            metadata = doc.metadata

            st.markdown(f"**S{i} — {metadata.get('source')}**")

            st.caption(
                f"Lines {metadata.get('start_line')}–{metadata.get('end_line')} · "
                f"{metadata.get('context_path') or 'File scope'} · "
                f"{metadata.get('chunker')}"
            )

            st.code(
                doc.page_content,
                language=display_language(metadata.get("language")),
                height=240
            )


def render_performance(message):
    with st.expander("Query details"):
        st.caption(
            f"Retrieval: {message['retrieval_time']:.2f}s · "
            f"Generation: {message['generation_time']:.2f}s · "
            f"Total: {message['total_time']:.2f}s"
        )

        if message.get("first_text_time") is not None:
            st.caption(f"Time to first streamed text: {message['first_text_time']:.2f}s")

        st.caption(f"Intent: {message['intent']}")
        st.caption(f"Hybrid candidates: {message['hybrid_count']}")
        st.caption(f"Structural candidates: {message['structural_count']}")
        st.caption(f"Selected evidence: {len(message['chunks'])}")
        st.caption(f"Graph evidence: {message.get('graph_count', 0)}")

        if message.get("graph_relationships"):
            st.markdown("**Identified relationships**")

            for relation in message["graph_relationships"]:
                st.text(relation)


def render_assistant_details(message, repository):
    if message.get("error"):
        st.error(message["error"])
        return

    if "chunks" not in message:
        return

    render_sources(message["sources"], message["invalid_citations"], repository)
    render_evidence(message["chunks"])
    render_performance(message)


def answer_question(query, repository):
    total_start = time.perf_counter()
    answer_parts = []

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant", avatar=":material/code:"):

        try:
            with st.spinner("Searching repository..."):
                start = time.perf_counter()
                context = build_context(query, repository)
                retrieval_time = time.perf_counter() - start

            if not context["chunks"]:
                answer = "No relevant repository evidence was found."

                st.markdown(answer)

                st.session_state.messages.append({
                    "query": query,
                    "answer": answer
                })

                return

            start = time.perf_counter()
            first_text_time = None

            def answer_stream():
                nonlocal first_text_time

                for token in stream_generate(query, context):
                    if first_text_time is None:
                        first_text_time = time.perf_counter() - start

                    answer_parts.append(token)
                    yield token

            with st.spinner("Generating answer..."):
                st.write_stream(answer_stream())

            answer = "".join(answer_parts).strip()
            generation_time = time.perf_counter() - start

            sources, invalid = get_cited_sources(answer, context)

            message = {
                "query": query,
                "answer": answer,
                "sources": sources,
                "invalid_citations": invalid,
                "chunks": context["chunks"],
                "intent": context["intent"],
                "hybrid_count": context["hybrid_count"],
                "structural_count": context["structural_count"],
                "retrieval_time": retrieval_time,
                "first_text_time": first_text_time,
                "generation_time": generation_time,
                "total_time": time.perf_counter() - total_start, 
                "graph_count": context.get("graph_count", 0),
                "graph_relationships": context.get("graph_relationships", []),
            }

        except Exception as exc:
            message = {
                "query": query,
                "answer": "".join(answer_parts),
                "error": f"Question answering failed: {exc}"
            }

        st.session_state.messages.append(message)
        render_assistant_details(message, repository)


def render_chat(repository):
    snapshot = repository["snapshot"]

    st.title("Repository assistant")
    st.caption(snapshot["repo_identity"])

    messages = st.container(height=500, border=False, autoscroll=True, key="chat_history")

    with messages:
        if not st.session_state.messages:
            st.subheader("What would you like to understand?")

            st.caption("Ask about the repository's architecture, implementation or specific functions.")

            st.markdown("""
**Try asking**

- How is this repository structured?
- Where is the core functionality implemented?
- How do the main modules interact?
- What are the important classes and functions?
""")

        for message in st.session_state.messages:

            with st.chat_message("user"):
                st.markdown(message["query"])

            with st.chat_message("assistant", avatar=":material/code:"):
                if message["answer"]:
                    st.markdown(message["answer"])

                render_assistant_details(message, repository)

    query = st.chat_input("Ask about this repository...", key="repository_question")

    if query and query.strip():
        with messages:
            answer_question(query.strip(), repository)


def main():
    initialize_session()
    render_sidebar()

    repository = st.session_state.repository

    if repository is None:
        render_landing()
        return

    page = st.session_state.page

    if page == "Ask AI":
        render_chat(repository)

    elif page == "Overview":
        render_overview(repository)

    elif page == "Explorer":
        render_explorer(repository)


if __name__ == "__main__":
    main()