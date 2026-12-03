import re
from collections import defaultdict
from pathlib import PurePosixPath
from collections import Counter
from langchain_core.documents import Document
from code_graph import find_seed_nodes, overview_seed_nodes, expand_graph, is_support_file

MAX_CONTEXT_CHUNKS = 7
MAX_CONTEXT_CHARS = 8500
MAX_STRUCTURAL_CHUNKS = 3

STOP_WORDS = {
    "how", "what", "why", "where", "when", "does", "do", "did",
    "the", "this", "that", "these", "those", "with", "from",
    "into", "about", "using", "used", "work", "works",
    "internally", "implementation", "implement", "explain",
    "repository", "project", "code", "function", "functions",
    "is", "are", "was", "were", "can", "for", "and", "of",
    "to", "in", "it", "a", "an", "be", "by"
}


def normalize_source(source):
    return str(source or "").replace("\\", "/")


def tokenize(text):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text))
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9]*", text.lower())

    return {
        word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word
        for word in words if word not in STOP_WORDS
    }


def classify_query(query):
    query = query.lower()

    if re.search(r"\b(install|installation|dependencies|requirements|setup|configure|configuration|version)\b", query):
        return "configuration"

    if re.search(r"\b(overview|architecture|purpose)\b", query) or "what does this repository do" in query:
        return "overview"

    if re.search(r"\b(review|vulnerability|vulnerabilities|bugs|security issues)\b", query):
        return "review"

    return "implementation"


def extract_qualified_names(query, repo_name):
    names = set()

    for name in re.findall(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b", query):
        parts = name.lower().split(".")

        if parts[0] == repo_name.lower():
            parts = parts[1:]

        if parts:
            names.add(".".join(parts))

    return names


def chunk_identity(doc):
    metadata = doc.metadata

    return (
        normalize_source(metadata.get("source")),
        metadata.get("source_start"),
        metadata.get("source_end"),
        metadata.get("chunk_index")
    )


def is_implementation_file(source):
    parts = normalize_source(source).lower().split("/")

    return not any(part in {"tests", "test", "examples", "docs", "benchmarks"} for part in parts)


def get_qualified_matches(query, repository):
    repo_name = repository["snapshot"]["repo"]
    qualified_names = extract_qualified_names(query, repo_name)
    matches = defaultdict(list)

    for symbol in repository.get("aider_index", {}).get("symbols", []):
        name = str(symbol.get("qualified_name", "")).lower()

        if not symbol.get("scope_verified"):
            continue

        if any(name == target or name.endswith("." + target) for target in qualified_names):
            source = normalize_source(symbol.get("source"))
            line = symbol.get("line")

            if isinstance(line, int):
                matches[source].append(line)

    return qualified_names, matches


def find_relevant_symbols(query, repository):
    query_terms = tokenize(query)
    definitions = defaultdict(list)
    references = defaultdict(list)

    for record in repository.get("structure_records", []):
        source = normalize_source(record.get("source"))

        for symbol in record.get("definitions", []):
            name = symbol.get("name", "")
            name_terms = tokenize(name)
            line = symbol.get("line")

            overlap = query_terms & name_terms

            if overlap and isinstance(line, int):
                score = 3 * len(overlap)

                if name_terms and name_terms <= query_terms:
                    score += 3

                definitions[source].append((line, score, name))

        for symbol in record.get("references", []):
            name = symbol.get("name", "")
            name_terms = tokenize(name)
            line = symbol.get("line")

            if name_terms & query_terms and isinstance(line, int):
                references[source].append(line)

    return definitions, references


def score_structural_chunk(doc, query_terms, definitions, references, qualified_names, verified_matches):
    metadata = doc.metadata

    source = normalize_source(metadata.get("source"))
    start = metadata.get("start_line")
    end = metadata.get("end_line")

    if not isinstance(start, int) or not isinstance(end, int):
        return 0

    context = str(metadata.get("context_path") or "").lower()
    symbol = str(metadata.get("symbol_name") or "")

    path_terms = tokenize(PurePosixPath(source).stem)
    symbol_terms = tokenize(context + " " + symbol)

    path_score = 4 * len(query_terms & path_terms)
    symbol_score = 3 * len(query_terms & symbol_terms)

    definition_score = max(
        (score for line, score, name in definitions.get(source, []) if start <= line <= end),
        default=0
    )

    reference_score = min(
        sum(start <= line <= end for line in references.get(source, [])),
        2
    )

    qualified_score = 0

    if any(context == name or context.endswith("." + name) for name in qualified_names):
        qualified_score = 15

    if any(start <= line <= end for line in verified_matches.get(source, [])):
        qualified_score += 15

    score = path_score + symbol_score + definition_score + reference_score + qualified_score

    if score and not is_implementation_file(source):
        score -= 5

    return max(score, 0)


def retrieve_structural_chunks(query, repository):
    query_terms = tokenize(query)

    definitions, references = find_relevant_symbols(query, repository)
    qualified_names, verified_matches = get_qualified_matches(query, repository)

    ranked = []

    for doc in repository["chunks"]:
        if doc.metadata.get("category") != "code":
            continue

        score = score_structural_chunk(
            doc, query_terms, definitions, references,
            qualified_names, verified_matches
        )

        if score >= 5:
            ranked.append((score, doc))

    ranked.sort(key=lambda item: item[0], reverse=True)

    selected = []
    source_counts = defaultdict(int)

    for score, doc in ranked:
        source = normalize_source(doc.metadata.get("source"))

        if source_counts[source] >= 2:
            continue

        selected.append(doc)
        source_counts[source] += 1

        if len(selected) >= MAX_STRUCTURAL_CHUNKS:
            break

    return selected


def merge_chunks(hybrid_chunks, structural_chunks, intent):
    if intent in {"implementation", "review"}:
        candidates = structural_chunks + hybrid_chunks
    else:
        candidates = hybrid_chunks

    selected = []
    seen = set()
    total_chars = 0
    source_counts = defaultdict(int)

    for doc in candidates:
        identity = chunk_identity(doc)
        source = normalize_source(doc.metadata.get("source"))
        size = len(doc.page_content)

        if identity in seen or source_counts[source] >= 3:
            continue

        if total_chars + size > MAX_CONTEXT_CHARS:
            continue

        selected.append(doc)
        seen.add(identity)
        source_counts[source] += 1
        total_chars += size

        if len(selected) >= MAX_CONTEXT_CHUNKS:
            break

    return selected


def get_repository_context(repository):
    snapshot = repository["snapshot"]
    inventory = repository["inventory"]["summary"]

    return {
        "repository": snapshot["repo_identity"],
        "commit_sha": snapshot["commit_sha"],
        "entry_points": inventory.get("entry_point_candidates", [])[:15],
        "config_files": inventory.get("config_files", [])[:15],
        "repo_map": repository.get("repo_map", "")[:4000]
    }


def build_base_context(query, repository):
    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    intent = classify_query(query)
    hybrid_chunks = repository["rerank"](query)

    structural_chunks = []

    if intent in {"implementation", "review"}:
        structural_chunks = retrieve_structural_chunks(query, repository)

    selected_chunks = merge_chunks(hybrid_chunks, structural_chunks, intent)

    return {
        "query": query,
        "intent": intent,
        "chunks": selected_chunks,
        "repository_context": get_repository_context(repository),
        "hybrid_count": len(hybrid_chunks),
        "structural_count": len(structural_chunks),
        "selected_count": len(selected_chunks),
        "context_chars": sum(len(doc.page_content) for doc in selected_chunks)
    }
def is_overview_question(query, intent):
    phrases = (
        "core functionality",
        "core technology",
        "core technologies",
        "technology stack",
        "tech stack",
        "main modules",
        "overall architecture",
        "repository structure",
        "execution flow",
        "overall workflow",
        "workflow of this repo",
        "repository workflow",
        "workflow of the repository",
        "main modules interact",
        "important classes and functions",
        "purpose of this repository",
        "what does this repository do",
        "how does this repository work"
    )

    query = query.lower()

    return intent == "overview" or (
        intent == "implementation" and
        any(p in query for p in phrases)
    )


def graph_evidence(graph, nodes, documents, max_chars=1800):
    by_source = {
        doc.metadata['source'].replace('\\', '/'): doc
        for doc in documents
        if doc.metadata.get('cell_index') is None
        and doc.metadata.get('source')
    }

    evidence = []

    for node in nodes:
        data = graph.nodes[node]
        doc = by_source.get(data['source'])

        if doc is None:
            continue

        lines = doc.page_content.splitlines(keepends=True)
        start, end = data['start_line'], data['end_line']

        if not 1 <= start <= end <= len(lines):
            continue

        selected, size = [], 0

        for line in lines[start-1:end]:
            if size + len(line) > max_chars:
                break

            selected.append(line)
            size += len(line)

        if not selected or not ''.join(selected).strip():
            continue

        content = ''.join(selected)
        offset = sum(map(len, lines[:start-1]))
        name = data.get('qualified_name', data['name'])

        metadata = {
            **doc.metadata,
            'start_line': start,
            'end_line': start + len(selected)-1,
            'source_start': offset,
            'source_end': offset + len(content),
            'chunker': 'graph',
            'chunk_index': -1,
            'symbol_name': name,
            'context_path': name,
            'location_scope': 'file',
            'prefix_length': 0
        }

        evidence.append(Document(page_content=content, metadata=metadata))

    return evidence


def select_graph_context(candidates, max_chunks=7, max_chars=8500, max_graph_chunks=3, max_per_source=3):
    selected, counts, size, graph_count = [], Counter(), 0, 0

    for doc in candidates:
        m = doc.metadata
        source = m.get('source')
        start, end = m.get('start_line'), m.get('end_line')
        is_graph = m.get('chunker') == 'graph'

        if is_graph and graph_count >= max_graph_chunks:
            continue

        if counts[source] >= max_per_source or size + len(doc.page_content) > max_chars:
            continue

        duplicate = False

        for old in selected:
            other = old.metadata

            if other.get('source') != source:
                continue

            a, b = other.get('start_line'), other.get('end_line')

            if doc.page_content == old.page_content:
                duplicate = True

            elif all(isinstance(x, int) for x in (start, end, a, b)):
                overlap = min(end, b) - max(start, a) + 1

                if overlap > 0 and overlap >= 0.7 * min(end-start+1, b-a+1):
                    duplicate = True

        if duplicate:
            continue

        selected.append(doc)
        counts[source] += 1
        size += len(doc.page_content)
        graph_count += int(is_graph)

        if len(selected) >= max_chunks:
            break

    return selected


def diversify_sources(candidates):
    groups = {}

    for doc in candidates:
        source = doc.metadata.get('source')
        groups.setdefault(source, []).append(doc)

    result = []
    depth = max((len(group) for group in groups.values()), default=0)

    for i in range(depth):
        for group in groups.values():
            if i < len(group):
                result.append(group[i])

    return result

def get_graph_relationships(graph, chunks, limit=8):
    locations = {}

    for i, doc in enumerate(chunks, 1):
        meta = doc.metadata
        source = meta.get('source', '').replace('\\', '/')
        start, end = meta.get('start_line'), meta.get('end_line')

        if meta.get('cell_index') is not None:
            continue

        if isinstance(start, int) and isinstance(end, int):
            locations.setdefault(source, []).append((start, end, i))

    def find_citation(source, line):
        for start, end, i in locations.get(source, []):
            if start <= line <= end:
                return i
        return None

    relationships, seen = [], set()

    for u, v, edge in graph.edges(data=True):
        if edge.get('relation') != 'CALLS' or edge.get('resolution') != 'resolved':
            continue

        caller = graph.nodes[u]
        callee = graph.nodes[v]

        caller_id = find_citation(caller['source'], edge['line'])
        callee_id = find_citation(callee['source'], callee['start_line'])

        if caller_id is None or callee_id is None:
            continue

        key = (u, v)

        if key in seen:
            continue

        seen.add(key)

        caller_name = caller.get('qualified_name', caller['name'])
        callee_name = callee.get('qualified_name', callee['name'])

        relation = (
            f"[S{caller_id}] {caller['source']}::{caller_name} "
            f"calls {callee['source']}::{callee_name} "
            f"[S{callee_id}] at line {edge['line']}"
        )

        cross_file = caller['source'] != callee['source']

        relationships.append((not cross_file, caller_id, relation))

    relationships.sort()

    return [relation for _, _, relation in relationships[:limit]]


def build_context(query, repository):
    context = build_base_context(query, repository)

    graph = repository.get('code_graph')
    base_chunks = context['chunks']

    context['graph_count'] = 0
    context['graph_relationships'] = []

    if graph is None or not graph.number_of_nodes() or context['intent'] == 'configuration':
        return context

    overview = is_overview_question(query, context['intent'])

    if overview:
        context['intent'] = 'overview'

        entries = repository['inventory']['summary'].get('entry_point_candidates', [])
        seeds = overview_seed_nodes(graph, entries)

    else:
        seeds = find_seed_nodes(graph, base_chunks)

    if not seeds:
        return context

    nodes = expand_graph(graph, seeds, overview=overview)

    if overview:
        related = graph_evidence(graph, nodes, repository['documents'])

        readme = [
            d for d in base_chunks
            if d.metadata.get('source', '').split('/')[-1].lower().startswith('readme')
        ]

        candidates = readme[:1] + related + [
            d for d in base_chunks
            if not is_support_file(d.metadata.get('source', ''))
        ]

        candidates = diversify_sources(candidates)

    else:
        neighbors = [n for n in nodes if n not in seeds]

        related = graph_evidence(
            graph, neighbors + seeds, repository['documents']
        )

        candidates = base_chunks[:2] + related + base_chunks[2:]

    selected = select_graph_context(
        candidates,
        max_graph_chunks=7 if overview else 3,
        max_per_source=2 if overview else 3
    )

    if not selected:
        return context

    context['chunks'] = selected

    context['graph_count'] = sum(
        d.metadata.get('chunker') == 'graph' for d in selected
    )

    context['selected_count'] = len(selected)
    context['context_chars'] = sum(len(d.page_content) for d in selected)
    context['graph_relationships'] = get_graph_relationships(graph, selected)

    return context