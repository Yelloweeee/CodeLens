import json
from pathlib import Path

import networkx as nx

from app.analysis.symbol_index import SymbolIndex, symbol_index_dir


SCHEMA_VERSION = 1


class CallGraph:
    def __init__(self, repo_id: str, symbols: list[dict] | None = None) -> None:
        self.repo_id = repo_id
        self.graph = nx.DiGraph()
        self.symbols = symbols or []
        self.unresolved_calls: list[dict] = []
        self._by_id = {
            symbol["symbol_id"]: symbol
            for symbol in self.symbols
        }
        for symbol in self.symbols:
            self.graph.add_node(
                symbol["symbol_id"],
                **symbol,
            )

    def _resolve_call(
        self,
        caller: dict,
        call_text: str,
    ) -> list[dict]:
        base = call_text.strip().split("(")[0].strip()
        final_name = base.rsplit(".", 1)[-1]
        candidates = []

        for symbol in self.symbols:
            qualified = symbol["qualified_name"].lower()
            name = symbol["symbol_name"].lower()
            if base.lower() == qualified:
                candidates.append(symbol)
            elif final_name.lower() == name:
                candidates.append(symbol)

        unique = {}
        for candidate in candidates:
            unique[candidate["symbol_id"]] = candidate
        candidates = list(unique.values())

        if len(candidates) == 1:
            return candidates
        if len(candidates) > 1:
            caller_parent = (caller.get("parent_class") or caller["qualified_name"]).lower()
            same_parent = [
                candidate for candidate in candidates
                if caller_parent in candidate["qualified_name"].lower()
            ]
            if len(same_parent) == 1:
                return same_parent
        return []

    def build(self) -> "CallGraph":
        for caller in self.symbols:
            caller_id = caller["symbol_id"]
            for call_text in caller.get("outgoing_calls", []):
                candidates = self._resolve_call(caller, call_text)
                if len(candidates) != 1:
                    self.unresolved_calls.append({
                        "caller_symbol_id": caller_id,
                        "caller_qualified_name": caller["qualified_name"],
                        "call": call_text,
                    })
                    continue

                callee = candidates[0]
                if callee["symbol_id"] == caller_id:
                    continue
                self.graph.add_edge(
                    caller_id,
                    callee["symbol_id"],
                    call_text=call_text,
                    resolved=True,
                )
        return self

    def save(self) -> Path:
        index_dir = symbol_index_dir(self.repo_id)
        index_dir.mkdir(parents=True, exist_ok=True)
        path = index_dir / "call_graph.json"
        payload = {
            "schema_version": SCHEMA_VERSION,
            "repository_id": self.repo_id,
            "nodes": [
                {
                    "symbol_id": node,
                    **dict(self.graph.nodes[node]),
                }
                for node in self.graph.nodes
            ],
            "edges": [
                {
                    "caller_symbol_id": source,
                    "callee_symbol_id": target,
                    **dict(data),
                }
                for source, target, data in self.graph.edges(data=True)
            ],
            "unresolved_calls": self.unresolved_calls,
        }
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        temporary.replace(path)
        return path

    @classmethod
    def load(cls, repo_id: str) -> "CallGraph | None":
        path = symbol_index_dir(repo_id) / "call_graph.json"
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        if payload.get("schema_version") != SCHEMA_VERSION:
            return None
        graph = cls(repo_id, payload.get("nodes", []))
        graph.graph.clear()
        for node in payload.get("nodes", []):
            attributes = dict(node)
            symbol_id = attributes.pop("symbol_id")
            graph.graph.add_node(symbol_id, **attributes)
        for edge in payload.get("edges", []):
            graph.graph.add_edge(
                edge["caller_symbol_id"],
                edge["callee_symbol_id"],
                call_text=edge.get("call_text", ""),
                resolved=edge.get("resolved", True),
            )
        graph.unresolved_calls = payload.get("unresolved_calls", [])
        return graph

    def callers(self, symbol_id: str) -> list[dict]:
        if symbol_id not in self.graph:
            return []
        return [
            dict(self.graph.nodes[node])
            for node in self.graph.predecessors(symbol_id)
        ]

    def callees(self, symbol_id: str) -> list[dict]:
        if symbol_id not in self.graph:
            return []
        return [
            dict(self.graph.nodes[node])
            for node in self.graph.successors(symbol_id)
        ]

    def descendants(self, symbol_id: str, depth: int = 2) -> list[dict]:
        if symbol_id not in self.graph:
            return []
        visited = {symbol_id}
        frontier = {symbol_id}
        for _ in range(depth):
            next_frontier = set()
            for node in frontier:
                next_frontier.update(self.graph.successors(node))
            visited.update(next_frontier)
            frontier = next_frontier
        return [dict(self.graph.nodes[node]) for node in visited if node != symbol_id]

    def impact(self, symbol_id: str, depth: int = 3) -> list[dict]:
        if symbol_id not in self.graph:
            return []
        visited = {symbol_id}
        frontier = {symbol_id}
        for _ in range(depth):
            next_frontier = set()
            for node in frontier:
                next_frontier.update(self.graph.predecessors(node))
            visited.update(next_frontier)
            frontier = next_frontier
        return [dict(self.graph.nodes[node]) for node in visited if node != symbol_id]

    def path(self, start_id: str, end_id: str) -> list[dict] | None:
        if start_id not in self.graph or end_id not in self.graph:
            return None
        try:
            ids = nx.shortest_path(self.graph, start_id, end_id)
        except nx.NetworkXNoPath:
            return None
        return [dict(self.graph.nodes[node]) for node in ids]
