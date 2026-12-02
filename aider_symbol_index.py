
import re
from collections import defaultdict


def normalize_path(path):
    return str(path).replace("\\", "/").strip().casefold()


def _clean_code_line(line):
    """Remove Aider tree decoration and Markdown escaping."""

    line = line.lstrip()

    if line.startswith("│"):
        line = line[1:]
    elif line.startswith("|"):
        line = line[1:]
    else:
        return None, None

    indent = len(line) - len(line.lstrip(" "))
    code = line.lstrip(" ")

    code = re.sub(r"\\([_*`])", r"\1", code)
    code = re.sub(r"\*\*(.*?)\*\*", r"\1", code)

    return indent, code


def parse_aider_repo_map(map_path):
    """
    Extract selected Aider symbols while preserving
    their enclosing class/function scopes.
    """

    symbols = []
    current_file = None
    scope_stack = []

    declaration_pattern = re.compile(
        r"^(?:async\s+)?(class|def)\s+([A-Za-z_]\w*)\b"
    )

    with open(map_path, "r", encoding="utf-8") as file:
        for raw_line in file:

            stripped = raw_line.strip()

            if not stripped or stripped == "⋮":
                continue

            # Aider file headers are not tree-prefixed.
            if not raw_line.lstrip().startswith(("│", "|")):

                if stripped.endswith(":"):
                    candidate = stripped[:-1].strip()

                    if candidate and not any(c.isspace() for c in candidate):
                        current_file = candidate
                        scope_stack = []

                continue

            if current_file is None:
                continue

            indent, code = _clean_code_line(raw_line)

            if code is None:
                continue

            match = declaration_pattern.match(code)

            if not match:
                continue

            declaration, name = match.groups()

            kind = "class" if declaration == "class" else "function"

            # Remove scopes at the same or deeper indentation.
            while scope_stack and scope_stack[-1]["indent"] >= indent:
                scope_stack.pop()

            parent_scope = ".".join(
                item["name"] for item in scope_stack
            )

            parent_classes = [
                item for item in scope_stack
                if item["kind"] == "class"
            ]

            parent_class = (
                parent_classes[-1]["qualified_name"]
                if parent_classes
                else None
            )

            qualified_name = (
                f"{parent_scope}.{name}"
                if parent_scope
                else name
            )

            symbol = {
                "source": current_file,
                "name": name,
                "kind": kind,
                "parent_scope": parent_scope or None,
                "parent_class": parent_class,
                "qualified_name": qualified_name,
            }

            symbols.append(symbol)

            # Keep definitions on the stack so nested declarations
            # retain their enclosing scope.
            scope_stack.append({
                "name": name,
                "kind": kind,
                "indent": indent,
                "qualified_name": qualified_name,
            })

    # Collapse repeated declarations in Aider's map.
    unique = {}

    for symbol in symbols:
        key = (
            normalize_path(symbol["source"]),
            symbol["qualified_name"],
            symbol["kind"],
        )
        unique[key] = symbol

    return list(unique.values())


def _normalize_kind(kind):
    kind = str(kind or "").lower()

    if any(value in kind for value in (
        "class", "struct", "interface", "trait", "enum"
    )):
        return "class"

    if any(value in kind for value in (
        "function", "method", "constructor"
    )):
        return "function"

    return kind


def _context_parts(context):
    if isinstance(context, (list, tuple)):
        context = ".".join(str(part) for part in context)

    return [
        part for part in re.split(r"[./:]+", str(context or ""))
        if part
    ]


def _contains_sequence(context_parts, expected_parts):
    if not expected_parts:
        return True

    size = len(expected_parts)

    return any(
        context_parts[index:index + size] == expected_parts
        for index in range(len(context_parts) - size + 1)
    )


def _chunk_confirms_scope(source, definition, parent_scope, parent_class,
                          chunked_documents):
    """
    Check whether the chunk containing this definition
    has the expected enclosing scope.
    """

    definition_line = definition.get("line")

    if definition_line is None:
        return False

    expected_scope = (
        parent_scope.split(".")
        if parent_scope
        else []
    )

    expected_class = (
        parent_class.split(".")
        if parent_class
        else []
    )

    for chunk in chunked_documents:

        metadata = chunk.metadata

        if normalize_path(metadata.get("source", "")) != source:
            continue

        try:
            start_line = int(metadata.get("start_line", 0))
            end_line = int(metadata.get("end_line", 0))
        except (TypeError, ValueError):
            continue

        if not start_line <= int(definition_line) <= end_line:
            continue

        context = _context_parts(metadata.get("context_path"))

        if (
            expected_scope
            and _contains_sequence(context, expected_scope)
        ):
            return True

        if (
            expected_class
            and _contains_sequence(context, expected_class)
        ):
            return True

    return False


def match_aider_with_treesitter(
    aider_symbols,
    structure_records,
    chunked_documents,
):
    """
    Match Aider-selected symbols against Tree-sitter definitions.

    Duplicate symbol names are disambiguated using
    enclosing scopes and chunk metadata.
    """

    definitions_by_file = defaultdict(list)

    for record in structure_records:

        source = normalize_path(record.get("source", ""))

        for definition in record.get("definitions", []):

            definitions_by_file[source].append(definition)

    matched = []
    ambiguous = []
    unmatched = []

    matched_symbol_count = 0

    for symbol in aider_symbols:

        source = normalize_path(symbol["source"])
        name = symbol["name"]

        expected_kind = _normalize_kind(symbol["kind"])

        candidates = [
            definition
            for definition in definitions_by_file.get(source, [])
            if (
                definition.get("name") == name
                and _normalize_kind(definition.get("kind")) == expected_kind
            )
        ]

        if not candidates:

            unmatched.append(symbol)
            continue

        original_count = len(candidates)

        scope_verified = False

        if symbol["parent_scope"]:

            scoped_candidates = [
                definition
                for definition in candidates
                if _chunk_confirms_scope(
                    source,
                    definition,
                    symbol["parent_scope"],
                    symbol["parent_class"],
                    chunked_documents,
                )
            ]

            if scoped_candidates:
                candidates = scoped_candidates
                scope_verified = True

        # Multiple candidates without scope evidence must not
        # be silently treated as a correct match.
        if len(candidates) > 1 and not scope_verified:

            ambiguous.append({
                "symbol": symbol,
                "candidate_lines": [
                    definition.get("line")
                    for definition in candidates
                ],
                "candidate_count": len(candidates),
            })

            continue

        matched_symbol_count += 1

        for definition in candidates:

            matched.append({
                **symbol,
                "line": definition.get("line"),
                "end_line": definition.get("end_line"),
                "tree_sitter_kind": definition.get("kind"),
                "scope_verified": (
                    scope_verified
                    or not symbol["parent_scope"]
                ),
                "candidate_count_before_scope": original_count,
            })

    return matched, ambiguous, unmatched


def build_aider_symbol_index(
    map_path,
    structure_records,
    chunked_documents,
):
    aider_symbols = parse_aider_repo_map(map_path)

    matched, ambiguous, unmatched = match_aider_with_treesitter(
        aider_symbols,
        structure_records,
        chunked_documents,
    )

    return {
        "aider_symbol_count": len(aider_symbols),
        "matched_symbol_count": len({
            (item["source"], item["qualified_name"])
            for item in matched
        }),
        "matched_definition_count": len(matched),
        "ambiguous_symbol_count": len(ambiguous),
        "unmatched_symbol_count": len(unmatched),
        "symbols": matched,
        "ambiguous_symbols": ambiguous,
        "unmatched_symbols": unmatched,
    }
