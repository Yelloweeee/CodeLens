import ast
import hashlib
import tokenize
from pathlib import Path
from typing import Iterable


def module_name_from_path(file_path: Path, repo_path: Path) -> str:
    relative = file_path.relative_to(repo_path).with_suffix("")
    parts = list(relative.parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(part for part in parts if part)


def _decorators(node: ast.AST) -> list[str]:
    return [ast.unparse(decorator) for decorator in getattr(node, "decorator_list", [])]


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    signature = f"{prefix} {node.name}({ast.unparse(node.args)})"
    if node.returns:
        signature += f" -> {ast.unparse(node.returns)}"
    return signature


class _CallVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append(ast.unparse(node))
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return


def _calls_for_function(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    visitor = _CallVisitor()
    for statement in node.body:
        visitor.visit(statement)
    return list(dict.fromkeys(visitor.calls))


def _imports(tree: ast.Module) -> list[str]:
    imports = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(ast.unparse(node))
    return imports


def _parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    return [arg.arg for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs]


def _symbol_id(repo_id: str, file_path: str, qualified_name: str, start: int, end: int) -> str:
    raw = f"{repo_id}\0{file_path}\0{qualified_name}\0{start}\0{end}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _method_type(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    decorators: list[str],
) -> str:
    if node.name == "__init__":
        return "constructor"
    decorator_names = {decorator.split(".")[-1].split("(")[0] for decorator in decorators}
    if "classmethod" in decorator_names:
        return "class_method"
    if "staticmethod" in decorator_names:
        return "static_method"
    if isinstance(node, ast.AsyncFunctionDef):
        return "async_method"
    return "instance_method"


def _associated_chunks(
    file_path: str,
    start_line: int,
    end_line: int,
    chunks: Iterable[dict],
) -> list[str]:
    matches = []
    for chunk in chunks:
        metadata = chunk.get("metadata", chunk)
        if metadata.get("file_path") != file_path:
            continue
        chunk_start = int(metadata.get("start_line", 0))
        chunk_end = int(metadata.get("end_line", 0))
        if start_line <= chunk_end and end_line >= chunk_start:
            chunk_id = chunk.get("chunk_id") or chunk.get("id")
            if chunk_id:
                matches.append(str(chunk_id))
    return list(dict.fromkeys(matches))


def extract_symbols_from_file(
    file_path: Path,
    repo_path: Path,
    repo_id: str,
    chunks: Iterable[dict] = (),
) -> list[dict]:
    try:
        with tokenize.open(file_path) as source_file:
            source = source_file.read()
        tree = ast.parse(source, filename=str(file_path))
    except (UnicodeDecodeError, OSError, SyntaxError, ValueError):
        return []

    relative_path = file_path.relative_to(repo_path).as_posix()
    module_name = module_name_from_path(file_path, repo_path)
    file_imports = _imports(tree)
    lines = source.splitlines()
    symbols: list[dict] = []

    def make_symbol(
        node: ast.AST,
        name: str,
        qualified_name: str,
        symbol_type: str,
        parent: str | None = None,
        parent_class: str | None = None,
        signature: str = "",
        parameters: list[str] | None = None,
        return_type: str = "",
        decorators: list[str] | None = None,
        calls: list[str] | None = None,
        import_refs: list[str] | None = None,
    ) -> dict:
        start = getattr(node, "lineno", 1)
        if decorators:
            start = min([start] + [
                decorator.lineno
                for decorator in getattr(node, "decorator_list", [])
            ])
        end = getattr(node, "end_lineno", start)
        docstring = (
            ast.get_docstring(node, clean=False) or ""
            if isinstance(
                node,
                (
                    ast.Module,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                ),
            )
            else ""
        )
        return {
            "symbol_id": _symbol_id(repo_id, relative_path, qualified_name, start, end),
            "repository_id": repo_id,
            "file_path": relative_path,
            "module_name": module_name,
            "symbol_name": name,
            "qualified_name": qualified_name,
            "symbol_type": symbol_type,
            "parent": parent,
            "parent_class": parent_class,
            "start_line": start,
            "end_line": end,
            "signature": signature,
            "parameters": parameters or [],
            "return_type": return_type,
            "docstring": docstring,
            "decorators": decorators or [],
            "inheritance": [
                ast.unparse(base)
                for base in getattr(node, "bases", [])
            ] if isinstance(node, ast.ClassDef) else [],
            "relevant_imports": import_refs or file_imports,
            "outgoing_calls": calls or [],
            "associated_chunk_ids": _associated_chunks(
                relative_path, start, end, chunks
            ),
        }

    def extract_function(
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        qualified_name: str,
        parent: str | None,
        parent_class: str | None,
        nested: bool = False,
    ) -> dict:
        decorators = _decorators(node)
        if parent_class:
            symbol_type = _method_type(node, decorators)
        else:
            symbol_type = "nested_function" if nested else (
                "async_function"
                if isinstance(node, ast.AsyncFunctionDef)
                else "function"
            )
        return make_symbol(
            node=node,
            name=node.name,
            qualified_name=qualified_name,
            symbol_type=symbol_type,
            parent=parent,
            parent_class=parent_class,
            signature=_signature(node),
            parameters=_parameters(node),
            return_type=ast.unparse(node.returns) if node.returns else "",
            decorators=decorators,
            calls=_calls_for_function(node),
        )

    def extract_nested_functions(
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        function_qualified_name: str,
        parent_class: str | None,
    ) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nested_name = f"{function_qualified_name}.{child.name}"
                symbols.append(extract_function(
                    child, nested_name, function_qualified_name, parent_class, nested=True
                ))
                extract_nested_functions(child, nested_name, parent_class)

    def extract_class(node: ast.ClassDef, parent_qualified: str | None = None) -> None:
        class_name = node.name
        if parent_qualified:
            qualified_name = f"{parent_qualified}.{class_name}"
        elif module_name:
            qualified_name = f"{module_name}.{class_name}"
        else:
            qualified_name = class_name
        decorators = _decorators(node)
        symbols.append(make_symbol(
            node=node,
            name=class_name,
            qualified_name=qualified_name,
            symbol_type="class",
            parent=parent_qualified,
            signature=f"class {class_name}",
            return_type="",
            decorators=decorators,
        ))
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                method_name = f"{qualified_name}.{child.name}"
                symbols.append(extract_function(
                    child, method_name, qualified_name, qualified_name
                ))
                extract_nested_functions(child, method_name, qualified_name)
            elif isinstance(child, ast.ClassDef):
                extract_class(child, qualified_name)

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            extract_class(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qualified_name = f"{module_name}.{node.name}" if module_name else node.name
            symbols.append(extract_function(node, qualified_name, None, None))
            extract_nested_functions(node, qualified_name, None)

    module_nodes = [
        node for node in tree.body
        if not isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef,
                                 ast.AsyncFunctionDef, ast.ClassDef))
        and not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
    ]
    if module_nodes:
        start = min(node.lineno for node in module_nodes)
        end = max(getattr(node, "end_lineno", node.lineno) for node in module_nodes)
        module_qualified_name = f"{module_name}.<module>" if module_name else "<module>"
        class ModuleNode(ast.AST):
            lineno = start
            end_lineno = end
        module_node = ModuleNode()
        module_calls = []
        visitor = _CallVisitor()
        for node in module_nodes:
            visitor.visit(node)
        module_calls = list(dict.fromkeys(visitor.calls))
        symbols.append(make_symbol(
            node=module_node,
            name="<module>",
            qualified_name=module_qualified_name,
            symbol_type="module_level",
            calls=module_calls,
        ))

    return symbols


def extract_symbols(
    repo_path: Path,
    repo_id: str,
    python_files: Iterable[Path],
    chunks: Iterable[dict] = (),
) -> list[dict]:
    symbols = []
    for file_path in python_files:
        symbols.extend(
            extract_symbols_from_file(file_path, repo_path, repo_id, chunks)
        )
    return symbols
