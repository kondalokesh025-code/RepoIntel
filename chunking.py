from bisect import bisect_right
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_core.documents import Document
from tree_sitter_language_pack import process, ProcessConfig
from language_utils import normalize_language, TREE_SITTER_LANGUAGES


CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
AST_CHUNK_SIZE = 1000

CHUNKER_REGISTRY = {
    ("code", "python"): Language.PYTHON,
    ("markup", "markdown"): Language.MARKDOWN,
    ("markup", "rst"): Language.RST,
    ("markup", "html"): Language.HTML
}


def get_line_offsets(content):
    return [0] + [i + 1 for i, char in enumerate(content) if char == "\n"]


def get_source_lines(line_offsets, start, end):
    start_line = bisect_right(line_offsets, start)
    end_line = bisect_right(line_offsets, max(start, end - 1))
    return start_line, end_line


def create_chunk(doc, line_offsets, start, end, chunk_index, chunker, context_path="", prefix=""):
    start_line, end_line = get_source_lines(line_offsets, start, end)
    content = doc.page_content[start:end]

    metadata = {
        **doc.metadata,
        "chunker": chunker,
        "chunk_index": chunk_index,
        "start_line": start_line,
        "end_line": end_line,
        "source_start": start,
        "source_end": end,
        "context_path": context_path,
        "symbol_name": context_path.split(".")[-1] if context_path else "",
        "prefix_length": len(prefix),
        "location_scope": "file"
    }

    return Document(page_content=prefix + content, metadata=metadata)


def locate_ast_chunk(content, raw, reported_line, line_offsets, previous_start):
    if not raw:
        return None

    # Check both common line-number conventions.
    for row in (reported_line, reported_line - 1):
        if row < 0 or row >= len(line_offsets):
            continue

        lower = max(line_offsets[row], previous_start + 1)
        upper = line_offsets[row + 1] if row + 1 < len(line_offsets) else len(content)

        if lower >= upper:
            continue

        search_end = min(len(content), upper + len(raw) - 1)
        start = content.find(raw, lower, search_end)

        if start == -1 or start >= upper:
            continue

        duplicate = content.find(raw, start + 1, search_end)

        if duplicate != -1 and duplicate < upper:
            continue

        return start

    return None


def get_enclosing_context(result, context_path, content):
    structures = result.structure or []
    headers = []

    for name in context_path:
        symbol = next((item for item in structures if item.name == name), None)

        if symbol is None:
            break

        signature = getattr(symbol, "signature", None)

        if signature and signature not in content:
            headers.append(f"Enclosing symbol: {signature}")

        structures = symbol.children or []

    return "\n".join(headers) + "\n\n" if headers else ""


def tree_sitter_chunk(doc):
    language = normalize_language(doc.metadata.get("language"))
    parser_language = TREE_SITTER_LANGUAGES.get(language)

    if parser_language is None:
        return []

    content = doc.page_content
    line_offsets = get_line_offsets(content)
    chunked_documents = []
    previous_start = -1

    try:
        result = process(content, ProcessConfig(language=parser_language, chunk_max_size=AST_CHUNK_SIZE))

        if not result.chunks:
            return []

        if any(chunk.metadata.has_error_nodes for chunk in result.chunks):
            return []

        for chunk in result.chunks:
            raw = chunk.content

            if not raw.strip():
                continue

            start = locate_ast_chunk(content, raw, chunk.start_line, line_offsets, previous_start)

            if start is None:
                return []

            end = start + len(raw)
            previous_start = start

            context_path = list(chunk.metadata.context_path or [])
            prefix = get_enclosing_context(result, context_path, raw)

            chunked_documents.append(create_chunk(
                doc, line_offsets, start, end,
                len(chunked_documents), "tree_sitter",
                ".".join(context_path), prefix
            ))

    except Exception:
        return []

    return chunked_documents


def character_chunk(doc):
    content = doc.page_content
    line_offsets = get_line_offsets(content)
    chunks = []

    start = 0

    while start < len(content):
        end = min(start + CHUNK_SIZE, len(content))

        if content[start:end].strip():
            chunks.append(create_chunk(doc, line_offsets, start, end, len(chunks), "character"))

        if end == len(content):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def recursive_chunk(doc):
    category = doc.metadata.get("category")
    language = normalize_language(doc.metadata.get("language"))
    splitter_language = CHUNKER_REGISTRY.get((category, language))

    if splitter_language is not None:
        splitter = RecursiveCharacterTextSplitter.from_language(
            language=splitter_language, chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP, add_start_index=True
        )
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
            add_start_index=True
        )

    content = doc.page_content
    line_offsets = get_line_offsets(content)
    chunks = []
    previous_start = -1

    try:
        documents = splitter.split_documents([doc])

        for item in documents:
            raw = item.page_content
            start = item.metadata.get("start_index", -1)
            end = start + len(raw)

            if start < 0 or start <= previous_start or content[start:end] != raw:
                return character_chunk(doc)

            chunks.append(create_chunk(doc, line_offsets, start, end, len(chunks), "recursive"))
            previous_start = start

    except Exception:
        return character_chunk(doc)

    return chunks if chunks else character_chunk(doc)


def chunk_documents(documents):
    chunked_documents = []

    for doc in documents:
        if not doc.page_content.strip():
            continue

        category = doc.metadata.get("category")
        language = normalize_language(doc.metadata.get("language"))

        if category == "code" and language in TREE_SITTER_LANGUAGES:
            ast_chunks = tree_sitter_chunk(doc)

            if ast_chunks:
                chunked_documents.extend(ast_chunks)
                continue

        chunked_documents.extend(recursive_chunk(doc))

    return chunked_documents