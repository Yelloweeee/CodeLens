import json
import re
from pathlib import Path
from typing import Iterable

from app.analysis.symbol_extractor import extract_symbols


SCHEMA_VERSION = 1


def _safe_repo_id(repo_id: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in repo_id
    ).strip("_") or "repository"


def symbol_index_dir(repo_id: str) -> Path:
    return Path("data") / ".indices" / _safe_repo_id(repo_id)


def build_symbol_index(
    repo_path: Path,
    repo_id: str,
    python_files: Iterable[Path],
    chunks: Iterable[dict] = (),
    commit_hash: str = "",
) -> "SymbolIndex":
    python_files = list(python_files)
    symbols = extract_symbols(
        repo_path=repo_path,
        repo_id=repo_id,
        python_files=python_files,
        chunks=chunks,
    )
    symbol_index = SymbolIndex(repo_id, symbols)
    symbol_index.save(
        commit_hash=commit_hash,
        python_files=len(list(python_files)),
    )
    return symbol_index


class SymbolIndex:
    def __init__(
        self,
        repo_id: str,
        symbols: Iterable[dict] | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.symbols = list(symbols or [])
        self._exact: dict[str, list[dict]] = {}
        self._qualified: dict[str, list[dict]] = {}
        self._files: dict[str, list[dict]] = {}
        self._modules: dict[str, list[dict]] = {}
        self._methods: dict[str, list[dict]] = {}
        self._build_lookups()

    def _build_lookups(self) -> None:
        for symbol in self.symbols:
            name = symbol["symbol_name"].lower()
            qualified = symbol["qualified_name"].lower()
            file_path = symbol["file_path"].lower()
            module_name = symbol["module_name"].lower()
            self._exact.setdefault(name, []).append(symbol)
            self._qualified.setdefault(qualified, []).append(symbol)
            self._files.setdefault(file_path, []).append(symbol)
            self._modules.setdefault(module_name, []).append(symbol)
            if symbol["symbol_type"] in {
                "instance_method", "class_method", "static_method",
                "async_method", "constructor",
            }:
                parent_class = (symbol.get("parent_class") or "").lower()
                self._methods.setdefault(parent_class, []).append(symbol)

    def exact_lookup(self, name: str) -> list[dict]:
        return list(self._exact.get(name.lower(), []))

    def qualified_lookup(self, qualified_name: str) -> list[dict]:
        return list(self._qualified.get(qualified_name.lower(), []))

    def partial_lookup(self, query: str) -> list[dict]:
        needle = query.lower()
        return [
            symbol for symbol in self.symbols
            if needle in symbol["symbol_name"].lower()
            or needle in symbol["qualified_name"].lower()
        ]

    def lookup(self, query: str) -> list[dict]:
        exact = self.qualified_lookup(query)
        if exact:
            return exact
        exact = self.exact_lookup(query)
        if exact:
            return exact

        matches: dict[str, dict] = {}
        text = query.lower()
        code_marked = {
            value.lower()
            for value in re.findall(r"[`\"']([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)[`\"']", query)
        }
        call_names = {
            value.lower()
            for value in re.findall(r"(?<![A-Za-z0-9_])([A-Za-z_]\w*)\s*\(", query)
        }

        qualified_names = sorted(
            {symbol["qualified_name"].lower() for symbol in self.symbols},
            key=len,
            reverse=True,
        )
        for qualified_name in qualified_names:
            if len(qualified_name) < 3:
                continue
            pattern = (
                r"(?<![A-Za-z0-9_])"
                + re.escape(qualified_name)
                + r"(?![A-Za-z0-9_])"
            )
            if re.search(pattern, text):
                for symbol in self.qualified_lookup(qualified_name):
                    matches[symbol["symbol_id"]] = symbol

        names = sorted(
            {symbol["symbol_name"].lower() for symbol in self.symbols},
            key=len,
            reverse=True,
        )
        for name in names:
            if name.startswith("<"):
                continue
            pattern = (
                r"(?<![A-Za-z0-9_])"
                + re.escape(name)
                + r"(?![A-Za-z0-9_])"
            )
            identifier_style = "_" in name or any(
                character.isupper()
                for character in name[1:]
            )
            mentioned = (
                (bool(re.search(pattern, text)) and identifier_style)
                or name in code_marked
                or name in call_names
            )
            if mentioned:
                for symbol in self.exact_lookup(name):
                    matches[symbol["symbol_id"]] = symbol

        return list(matches.values())

    def file_lookup(self, file_path: str) -> list[dict]:
        return list(self._files.get(file_path.lower(), []))

    def module_lookup(self, module_name: str) -> list[dict]:
        return list(self._modules.get(module_name.lower(), []))

    def methods_for_class(self, class_name: str) -> list[dict]:
        needle = class_name.lower()
        direct = self._methods.get(needle, [])
        if direct:
            return list(direct)
        matches = [
            symbol for symbol in self.symbols
            if symbol["symbol_type"] in {
                "instance_method", "class_method", "static_method",
                "async_method", "constructor",
            }
            and (
                needle in (symbol.get("parent_class") or "").lower()
                or needle in symbol["qualified_name"].lower()
            )
        ]
        return matches

    def save(self, commit_hash: str = "", python_files: int = 0) -> Path:
        index_dir = symbol_index_dir(self.repo_id)
        index_dir.mkdir(parents=True, exist_ok=True)
        path = index_dir / "symbols.json"
        payload = {
            "repository_id": self.repo_id,
            "schema_version": SCHEMA_VERSION,
            "git_commit_hash": commit_hash,
            "python_files": python_files,
            "symbol_count": len(self.symbols),
            "symbols": self.symbols,
        }
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        temporary.replace(path)
        return path

    @classmethod
    def load(cls, repo_id: str) -> "SymbolIndex | None":
        path = symbol_index_dir(repo_id) / "symbols.json"
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        if payload.get("schema_version") != SCHEMA_VERSION:
            return None
        if payload.get("repository_id") != repo_id:
            return None
        return cls(repo_id, payload.get("symbols", []))
