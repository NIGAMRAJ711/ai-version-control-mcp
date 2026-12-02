import ast
from typing import List, Dict, Any


def extract_chunks(code: str) -> List[Dict[str, Any]]:
    """
    Parses source code using Python's AST module.
    Extracts top-level functions, classes, and top-level block code ('module_level').
    If ast.parse raises SyntaxError, falls back to treating entire file as one 'block' chunk.
    """
    lines = code.splitlines(keepends=True)
    total_lines = len(lines)

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [{
            "chunk_type": "block",
            "name": "entire_file",
            "line_start": 1,
            "line_end": total_lines if total_lines > 0 else 1,
            "content": code
        }]

    chunks: List[Dict[str, Any]] = []
    function_class_line_ranges = set()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start_line = getattr(node, 'lineno', 1)
            end_line = getattr(node, 'end_lineno', start_line)

            chunk_type = "class" if isinstance(node, ast.ClassDef) else "function"
            name = node.name

            # Slice line range (1-indexed)
            content = "".join(lines[start_line - 1 : end_line])

            chunks.append({
                "chunk_type": chunk_type,
                "name": name,
                "line_start": start_line,
                "line_end": end_line,
                "content": content
            })

            for line_no in range(start_line, end_line + 1):
                function_class_line_ranges.add(line_no)

    # Collect module-level statements (imports, top-level assignments/expressions)
    module_lines = []
    module_start = None
    module_end = None

    for i, line in enumerate(lines, start=1):
        if i not in function_class_line_ranges:
            if module_start is None:
                module_start = i
            module_end = i
            module_lines.append(line)

    if module_lines and "".join(module_lines).strip():
        chunks.append({
            "chunk_type": "block",
            "name": "module_level",
            "line_start": module_start or 1,
            "line_end": module_end or total_lines,
            "content": "".join(module_lines)
        })

    return chunks


def compare_chunks(chunks_a: List[Dict[str, Any]], chunks_b: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """
    Diffs two sets of chunks by matching chunk names.
    Returns dict with keys: 'added', 'removed', 'changed', 'unchanged'.
    Each key maps to a list of chunk names.
    """
    map_a = {c["name"]: c["content"].strip() for c in chunks_a if c.get("name")}
    map_b = {c["name"]: c["content"].strip() for c in chunks_b if c.get("name")}

    names_a = set(map_a.keys())
    names_b = set(map_b.keys())

    added = sorted(list(names_b - names_a))
    removed = sorted(list(names_a - names_b))

    common = names_a & names_b
    changed = []
    unchanged = []

    for name in sorted(list(common)):
        if map_a[name] == map_b[name]:
            unchanged.append(name)
        else:
            changed.append(name)

    return {
        "added": added,
        "removed": removed,
        "changed": changed,
        "unchanged": unchanged
    }
