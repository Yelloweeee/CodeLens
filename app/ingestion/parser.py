import ast
import tokenize

from pathlib import Path


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MAX_TOKENS = 400
OVERLAP_TOKENS = 50

# Approximate token count if tiktoken is unavailable
CHARS_PER_TOKEN = 4


# --------------------------------------------------
# Token counting
# --------------------------------------------------

try:
    import tiktoken

    tokenizer = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text))

except ImportError:

    def count_tokens(text: str) -> int:
        return len(text) // CHARS_PER_TOKEN

#helper functions
def extract_signature(node):

    if not isinstance(
        node,
        (ast.FunctionDef, ast.AsyncFunctionDef)
    ):
        return ""

    prefix = (
        "async def"
        if isinstance(node, ast.AsyncFunctionDef)
        else "def"
    )

    signature = (
        f"{prefix} {node.name}"
        f"({ast.unparse(node.args)})"
    )

    if node.returns:
        signature += f" -> {ast.unparse(node.returns)}"

    return signature

def extract_calls(node):

    calls = []

    class CallVisitor(ast.NodeVisitor):

        def visit_Call(self, call_node):

            call_name = ast.unparse(call_node.func)

            calls.append(call_name)

            self.generic_visit(call_node)

        def visit_FunctionDef(self, child):
            pass

        def visit_AsyncFunctionDef(self, child):
            pass

        def visit_ClassDef(self, child):
            pass

        def visit_Lambda(self, child):
            pass

    visitor = CallVisitor()

    for statement in node.body:
        visitor.visit(statement)

    return list(dict.fromkeys(calls))

def extract_imports(node):

    imports = []

    class ImportVisitor(ast.NodeVisitor):

        def visit_Import(self, child):
            imports.append(ast.unparse(child))

        def visit_ImportFrom(self, child):
            imports.append(ast.unparse(child))

        def visit_FunctionDef(self, child):
            pass

        def visit_AsyncFunctionDef(self, child):
            pass

        def visit_ClassDef(self, child):
            pass

    visitor = ImportVisitor()

    for statement in node.body:
        visitor.visit(statement)

    return list(dict.fromkeys(imports))

def extract_symbol_metadata(
    node,
    qualified_name,
    parent_class=None
):

    is_function = isinstance(
        node,
        (ast.FunctionDef, ast.AsyncFunctionDef)
    )

    return {
        "symbol_name": node.name,

        "qualified_name": qualified_name,

        "parent_class": parent_class,

        "signature": (
            extract_signature(node)
            if is_function
            else ""
        ),

        "docstring": ast.get_docstring(node) or "",

        "calls": (
            extract_calls(node)
            if is_function
            else []
        ),

        "local_imports": extract_imports(node),

        "symbol_start_line": min(
            [node.lineno] +
            [d.lineno for d in node.decorator_list]
        ),

        "symbol_end_line": node.end_lineno
    }


# --------------------------------------------------
# Main parser
# --------------------------------------------------

def parse_python_file(
        
    file_path: Path,
    repo_path: Path,
) -> list[dict]:

    try:
        with tokenize.open(file_path) as file:
            source = file.read()

        relative_path = file_path.relative_to(
            repo_path
        ).as_posix()

    except (UnicodeDecodeError, OSError, ValueError):
        return []

    lines = source.splitlines()

    # --------------------------------------------------
    # Fallback for files that cannot be parsed
    # --------------------------------------------------

    def fallback_parser():

        chunks = []

        window_size = 40
        overlap = 5

        step = window_size - overlap

        for start in range(0, len(lines), step):

            end = min(start + window_size, len(lines))

            code = "\n".join(lines[start:end])

            if not code.strip():
                continue

            chunks.append({

                "name": "<fallback>",

                "type": "fallback",

                "file_path": relative_path,

                "start_line": start + 1,

                "end_line": end,

                "parent_class": None,

                "code": code,

                "embedding_text": code,

            })

        return chunks

    try:
        tree = ast.parse(source, filename=str(file_path))

    except SyntaxError:
        return fallback_parser()

    chunks = []
    file_imports = extract_imports(tree)

    # --------------------------------------------------
    # Source extraction
    # --------------------------------------------------

    def get_source(node):

        start = node.lineno

        if hasattr(node, "decorator_list") and node.decorator_list:

            start = min(
                decorator.lineno
                for decorator in node.decorator_list
            )

        end = node.end_lineno

        code = "\n".join(lines[start - 1:end])

        return start, end, code

    # --------------------------------------------------
    # Split oversized chunks
    # --------------------------------------------------

    def split_large_chunk(chunk):

        code_lines = chunk["code"].splitlines()

        result = []

        start = 0

        while start < len(code_lines):

            end = start
            current_lines = []

            while end < len(code_lines):

                candidate = current_lines + [code_lines[end]]

                candidate_text = "\n".join(candidate)

                if (
                    count_tokens(candidate_text) > MAX_TOKENS
                    and current_lines
                ):
                    break

                current_lines.append(code_lines[end])
                end += 1

                # Avoid infinite loops on exceptionally long lines
                if count_tokens(
                    "\n".join(current_lines)
                ) >= MAX_TOKENS:
                    break

            code = "\n".join(current_lines)

            new_chunk = chunk.copy()

            new_chunk["code"] = code
            new_chunk["embedding_text"] = code

            new_chunk["start_line"] = (
                chunk["start_line"] + start
            )

            new_chunk["end_line"] = (
                new_chunk["start_line"]
                + len(current_lines) - 1
            )

            result.append(new_chunk)

            if end >= len(code_lines):
                break

            # Approximate overlap using token count
            overlap_start = end

            overlap_count = 0

            while overlap_start > start:

                previous_line = code_lines[overlap_start - 1]

                overlap_count += count_tokens(previous_line)

                if overlap_count >= OVERLAP_TOKENS:
                    break

                overlap_start -= 1

            start = max(overlap_start, start + 1)

        # Add subchunk metadata
        for index, item in enumerate(result):

            item["subchunk_index"] = index

            item["total_subchunks"] = len(result)

        return result

    # --------------------------------------------------
    # Add chunk with size management
    # --------------------------------------------------

    def add_chunk(
        name,
        chunk_type,
        start_line,
        end_line,
        code,
        parent_class=None,
        imports_context="",
        metadata=None,
    ):

        if not code or not code.strip():
            return

        chunk = {

            "name": name,

            "type": chunk_type,

            "file_path": relative_path,

            "start_line": start_line,

            "end_line": end_line,

            "parent_class": parent_class,

            "code": code,

        }

        if metadata:
            chunk.update(metadata)

        chunk["imports"] = list(dict.fromkeys(
            file_imports +
            chunk.get("local_imports", [])
        ))        

        # Imports are available as retrieval context
        embedding_text = code

        if imports_context and chunk_type != "imports":

            embedding_text = (
                f"File imports:\n{imports_context}\n\n"
                f"Code:\n{code}"
            )

        chunk["embedding_text"] = embedding_text

        if count_tokens(embedding_text) > MAX_TOKENS:

            chunks.extend(split_large_chunk(chunk))

        else:

            chunks.append(chunk)

    # --------------------------------------------------
    # Extract imports
    # --------------------------------------------------

    import_nodes = [
        node for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]

    imports_context = "\n".join(
        get_source(node)[2]
        for node in import_nodes
    )

    if import_nodes:

        start = min(node.lineno for node in import_nodes)

        end = max(node.end_lineno for node in import_nodes)

        import_code = "\n".join(
            get_source(node)[2]
            for node in import_nodes
        )

        add_chunk(
            name="<imports>",
            chunk_type="imports",
            start_line=start,
            end_line=end,
            code=import_code,
        )

    # --------------------------------------------------
    # Module-level statements
    # --------------------------------------------------

    def parse_module_group(nodes):

        if not nodes:
            return

        start = nodes[0].lineno

        end = nodes[-1].end_lineno

        code = "\n".join(
            lines[start - 1:end]
        )

        add_chunk(
            name="<module>",
            chunk_type="module_level",
            start_line=start,
            end_line=end,
            code=code,
            imports_context=imports_context,
        )

    # --------------------------------------------------
    # Class parsing
    # --------------------------------------------------

    def parse_class(node, parent_class=None):

        class_name = node.name

        qualified_name = (
            f"{parent_class}.{class_name}"
            if parent_class
            else class_name
        )

        # Class decorators and signature
        class_start = node.lineno

        if node.decorator_list:

            class_start = min(
                d.lineno for d in node.decorator_list
            )

        first_body_line = node.body[0].lineno

        header = "\n".join(
            lines[class_start - 1:first_body_line - 1]
        )

        class_parts = [header] if header.strip() else []

        methods = []

        nested_classes = []

        # Extract docstring
        docstring = ast.get_docstring(node)

        if docstring:

            doc_node = node.body[0]

            class_parts.append(
                get_source(doc_node)[2]
            )

        # Extract class-level attributes and statements
        for child in node.body:

            if isinstance(
                child,
                (ast.FunctionDef, ast.AsyncFunctionDef),
            ):

                methods.append(child)

            elif isinstance(child, ast.ClassDef):

                nested_classes.append(child)

            elif (
                isinstance(child, ast.Expr)
                and isinstance(child.value, ast.Constant)
                and isinstance(child.value.value, str)
                and child is node.body[0]
            ):

                # Already extracted as docstring
                continue

            else:

                class_parts.append(
                    get_source(child)[2]
                )

        # Create class chunk without method bodies
        class_code = "\n\n".join(class_parts)

        if class_code.strip():

            add_chunk(
                name=qualified_name,
                chunk_type="class",
                start_line=class_start,
                end_line=node.end_lineno,
                code=class_code,
                parent_class=parent_class,
                imports_context=imports_context,
            )

        # Extract individual methods
        for method in methods:

            method_type = (
                "async_method"
                if isinstance(method, ast.AsyncFunctionDef)
                else "method"
            )

            start, end, code = get_source(method)

            add_chunk(
                name=f"{qualified_name}.{method.name}",
                chunk_type=method_type,
                start_line=start,
                end_line=end,
                code=code,
                parent_class=qualified_name,
                imports_context=imports_context,
            )

        # Recursively parse nested classes
        for nested in nested_classes:

            parse_class(
                nested,
                qualified_name,
            )

    # --------------------------------------------------
    # Main module traversal
    # --------------------------------------------------

    module_group = []

    for node in tree.body:

        # Imports already have their own chunk
        if isinstance(node, (ast.Import, ast.ImportFrom)):

            parse_module_group(module_group)

            module_group = []

            continue

        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        ):

            parse_module_group(module_group)

            module_group = []

            if isinstance(node, ast.ClassDef):

                parse_class(node)

            else:

                chunk_type = (
                    "async_function"
                    if isinstance(node, ast.AsyncFunctionDef)
                    else "function"
                )

                start, end, code = get_source(node)

                add_chunk(
                    name=node.name,
                    chunk_type=chunk_type,
                    start_line=start,
                    end_line=end,
                    code=code,
                    imports_context=imports_context,
                )

        else:

            module_group.append(node)

    # Remaining module-level statements
    parse_module_group(module_group)

    return chunks