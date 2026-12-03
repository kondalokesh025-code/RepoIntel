import ast
import symtable
from collections import Counter, defaultdict
from pathlib import PurePosixPath
import networkx as nx


FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
DEFINITIONS = FUNCTIONS + (ast.ClassDef,)
SCOPE_BOUNDARIES = DEFINITIONS + (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
MAX_SOURCE_BYTES = 1_000_000


def module_name(source):
    parts = list(PurePosixPath(source).with_suffix('').parts)
    if len(parts) > 1 and parts[0] == 'src':
        parts = parts[1:]
    if parts and parts[-1] == '__init__':
        parts.pop()
    return '.'.join(parts)


def scope_nodes(body):
    stack = list(reversed(body))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, SCOPE_BOUNDARIES):
            stack.extend(reversed(list(ast.iter_child_nodes(node))))


def dotted_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = dotted_name(node.value)
        return f'{parent}.{node.attr}' if parent else None
    return None


def import_bindings(node, module, source):
    if isinstance(node, ast.Import):
        for alias in node.names:
            local = alias.asname or alias.name.split('.')[0]
            prefix = alias.asname or alias.name
            yield local, prefix, alias.name, alias.name

    elif isinstance(node, ast.ImportFrom):
        if node.level:
            package = module.split('.') if source.endswith('/__init__.py') else module.split('.')[:-1]

            if node.level > len(package):
                return

            base = '.'.join(package[:len(package) - node.level + 1])

            if node.module:
                base = f'{base}.{node.module}'
        else:
            base = node.module or ''

        for alias in node.names:
            if alias.name == '*':
                continue

            local = alias.asname or alias.name
            target = '.'.join(filter(None, [base, alias.name]))
            yield local, local, target, base


def module_bindings(tree):
    counts = Counter()

    for node in scope_nodes(tree.body):
        if isinstance(node, DEFINITIONS):
            counts[node.name] += 1

        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                counts[alias.asname or alias.name.split('.')[0]] += 1

        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            counts[node.id] += 1

        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            counts[node.name] += 1

        elif isinstance(node, ast.MatchMapping) and node.rest:
            counts[node.rest] += 1

    # Nested global declarations may change module bindings.
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            counts.update(node.names)

    return counts


def child_scope(table, node):
    matches = [
        child for child in table.get_children()
        if child.get_name() == node.name and child.get_lineno() == node.lineno
    ]

    return matches[0] if len(matches) == 1 else None


def build_code_graph(documents):
    graph = nx.MultiDiGraph()

    modules, symbols = defaultdict(list), defaultdict(list)
    parsed, errors = {}, []
    unresolved = 0

    # Pass 1: discover files and definitions.

    for doc in documents:
        meta = doc.metadata
        source = meta.get('source', '').replace('\\', '/')

        if meta.get('category') != 'code' or not source.endswith('.py') or meta.get('cell_index') is not None:
            continue

        if source in parsed:
            continue

        if len(doc.page_content.encode('utf-8')) > MAX_SOURCE_BYTES:
            errors.append({'source': source, 'reason': 'source_too_large'})
            continue

        try:
            tree = ast.parse(doc.page_content, filename=source)
            table = symtable.symtable(doc.page_content, source, 'exec')

        except (SyntaxError, ValueError, RecursionError) as exc:
            errors.append({'source': source, 'reason': str(exc)})
            continue

        module = module_name(source)
        file_id = f'file:{source}'

        modules[module].append(file_id)

        graph.add_node(
            file_id,
            kind='file',
            source=source,
            module=module,
            name=module,
            start_line=1,
            end_line=max(1, len(doc.page_content.splitlines()))
        )

        scopes = [(file_id, tree.body, table)]
        counts = module_bindings(tree)

        star_import = any(
            isinstance(n, ast.ImportFrom) and any(a.name == '*' for a in n.names)
            for n in scope_nodes(tree.body)
        )

        def add_definitions(body, parent, parent_name, scope_table):
            for node in body:
                if not isinstance(node, DEFINITIONS):
                    continue

                name = f'{parent_name}.{node.name}' if parent_name else node.name
                node_id = f'symbol:{source}::{name}@{node.lineno}'

                kind = 'class' if isinstance(node, ast.ClassDef) else 'method' if parent_name else 'function'

                graph.add_node(
                    node_id,
                    kind=kind,
                    source=source,
                    module=module,
                    name=node.name,
                    qualified_name=name,
                    start_line=min([node.lineno] + [d.lineno for d in node.decorator_list]),
                    end_line=node.end_lineno
                )

                graph.add_edge(
                    parent, node_id,
                    relation='CONTAINS' if parent_name else 'DEFINES',
                    source=source,
                    line=node.lineno,
                    resolution='resolved'
                )

                subtable = child_scope(scope_table, node) if scope_table is not None else None

                if not parent_name and not star_import and counts[node.name] == 1:
                    symbols[f'{module}.{name}'].append(node_id)

                if isinstance(node, ast.ClassDef):
                    add_definitions(node.body, node_id, name, subtable)

                elif subtable is not None:
                    scopes.append((node_id, node.body, subtable))

        add_definitions(tree.body, file_id, '', table)

        parsed[source] = (module, file_id, tree, scopes, counts)

    def unique_module(name):
        ids = modules.get(name, [])
        return ids[0] if len(ids) == 1 else None

    def unique_symbol(name):
        ids = symbols.get(name, [])

        if len(ids) != 1:
            return None

        return ids[0] if unique_module(graph.nodes[ids[0]]['module']) else None

    # Pass 2: resolve imports and function calls.

    for source, (module, file_id, tree, scopes, counts) in parsed.items():

        bindings = {}

        if any(
            isinstance(n, ast.ImportFrom) and any(a.name == '*' for a in n.names)
            for n in scope_nodes(tree.body)
        ):
            allow_bindings = False
        else:
            allow_bindings = True

        for node in tree.body:

            if isinstance(node, DEFINITIONS) and counts[node.name] == 1:
                bindings[node.name] = (node.name, f'{module}.{node.name}')

            elif isinstance(node, (ast.Import, ast.ImportFrom)):

                for local, prefix, target, base in import_bindings(node, module, source):

                    target_file = unique_module(target)
                    target_symbol = unique_symbol(target)

                    if target_file and target_symbol:
                        continue

                    if target_symbol:
                        target_file = f"file:{graph.nodes[target_symbol]['source']}"

                    target_file = target_file or unique_module(base)

                    if target_file and target_file != file_id:
                        graph.add_edge(
                            file_id, target_file,
                            relation='IMPORTS',
                            source=source,
                            line=node.lineno,
                            resolution='resolved'
                        )

                    if counts[local] == 1:
                        bindings[local] = (prefix, target)

        for caller, body, table in scopes:

            for node in scope_nodes(body):

                if not isinstance(node, ast.Call):
                    continue

                name = dotted_name(node.func)
                root = name.split('.')[0] if name else ''
                callee = None

                if allow_bindings and root in bindings:

                    try:
                        is_global = caller == file_id or table.lookup(root).is_global()

                    except KeyError:
                        is_global = False

                    prefix, target = bindings[root]

                    if is_global and name == prefix and not modules.get(target):
                        callee = unique_symbol(target)

                    elif is_global and name.startswith(prefix + '.') and unique_module(target):

                        suffix = name[len(prefix) + 1:]

                        if '.' not in suffix and not modules.get(f'{target}.{suffix}'):
                            callee = unique_symbol(f'{target}.{suffix}')

                if callee:
                    graph.add_edge(
                        caller, callee,
                        relation='CALLS',
                        source=source,
                        line=node.lineno,
                        resolution='resolved'
                    )

                else:
                    unresolved += 1

    graph.graph['parse_errors'] = errors
    graph.graph['unresolved_calls'] = unresolved

    return graph


def graph_summary(graph):
    return {
        'nodes': graph.number_of_nodes(),
        'edges': graph.number_of_edges(),
        'node_types': dict(Counter(data['kind'] for _, data in graph.nodes(data=True))),
        'edge_types': dict(Counter(data['relation'] for _, _, data in graph.edges(data=True))),
        'unresolved_calls': graph.graph['unresolved_calls'],
        'parse_errors': graph.graph['parse_errors']
    }
def is_support_file(source):
    parts = source.lower().split('/')
    name = parts[-1]

    return (
        any(p in {'test', 'tests', 'examples', 'docs', 'benchmarks'} for p in parts[:-1])
        or name.startswith(('test_', 'eval_', 'debug_'))
        or name.endswith('_test.py')
    )


def find_seed_nodes(graph, chunks, limit=3):
    by_source = defaultdict(list)

    for node, data in graph.nodes(data=True):
        if data['kind'] != 'file':
            by_source[data['source']].append(node)

    seeds = []

    for chunk in chunks:
        meta = chunk.metadata
        source = meta.get('source', '').replace('\\', '/')
        start, end = meta.get('start_line'), meta.get('end_line')

        if meta.get('cell_index') is not None or not isinstance(start, int) or not isinstance(end, int) or not 1 <= start <= end:
            continue

        matches = []

        for node in by_source.get(source, []):
            data = graph.nodes[node]
            a, b = data['start_line'], data['end_line']
            overlap = min(end, b) - max(start, a) + 1

            if overlap > 0:
                matches.append((overlap, -(b-a), node))

        if not matches:
            continue

        node = max(matches)[2]

        if node not in seeds:
            seeds.append(node)

        if len(seeds) >= limit:
            break

    return seeds


def overview_seed_nodes(graph, entry_points, limit=3):
    entry_points = {p.replace('\\', '/') for p in entry_points if isinstance(p, str)}
    candidates = []

    for node, data in graph.nodes(data=True):
        source = data['source']

        if is_support_file(source):
            continue

        if data['kind'] not in {'file', 'function', 'method'}:
            continue

        outgoing = {
            v for _, v, e in graph.out_edges(node, data=True)
            if e['relation'] == 'CALLS' and e.get('resolution') == 'resolved'
        }

        incoming = {
            u for u, _, e in graph.in_edges(node, data=True)
            if e['relation'] == 'CALLS' and e.get('resolution') == 'resolved'
        }

        entry = source in entry_points or source.split('/')[-1] in {'main.py', '__main__.py'}

        score = 3 * len(outgoing) + 2 * len(incoming)

        if entry and (data['name'] == 'main' or bool(outgoing)):
            score += 20

        if entry and data['kind'] == 'file' and not outgoing:
            score += 3

        if score:
            priority = int(entry and (data['name'] == 'main' or bool(outgoing) or data['kind'] == 'file'))
            candidates.append((priority, score, node))

    seeds, sources = [], set()

    for _, _, node in sorted(candidates, key=lambda x: (-x[0], -x[1], x[2])):
        source = graph.nodes[node]['source']

        if source not in sources:
            seeds.append(node)
            sources.add(source)

        if len(seeds) >= limit:
            break

    return seeds


def expand_graph(graph, seeds, max_depth=2, max_nodes=16, overview=False):
    from collections import deque

    queue = deque()
    seen, result = set(), []

    for node in seeds:
        if node in graph and node not in seen and len(seen) < max_nodes:
            seen.add(node)
            queue.append((node, 0))

    while queue:
        node, depth = queue.popleft()
        result.append(node)

        if depth >= max_depth:
            continue

        neighbors = []

        for _, target, edge in graph.out_edges(node, data=True):
            relation = edge['relation']

            if edge.get('resolution') == 'resolved' and relation in {'CALLS', 'CONTAINS', 'IMPORTS', 'DEFINES'}:
                priority = {'CALLS': 0, 'CONTAINS': 2, 'IMPORTS': 3, 'DEFINES': 4}[relation]
                neighbors.append((priority, edge['line'], target))

        for caller, _, edge in graph.in_edges(node, data=True):
            if edge['relation'] == 'CALLS' and edge.get('resolution') == 'resolved':
                neighbors.append((1, edge['line'], caller))

        for _, _, target in sorted(neighbors):
            if len(seen) >= max_nodes:
                break

            if target in seen or (overview and is_support_file(graph.nodes[target]['source'])):
                continue

            seen.add(target)
            queue.append((target, depth + 1))

    return result