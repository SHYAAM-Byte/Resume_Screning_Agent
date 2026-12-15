from __future__ import annotations
import html
import os
import re
import struct
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator
import graphviz

import Utils

__all__ = ["FlowchartError", "GraphvizNotInstalledError", "generate_flowcharts"]

logger = Utils.get_logger(__name__)

class FlowchartError(RuntimeError):
    """Diagrams could not be produced."""


class GraphvizNotInstalledError(FlowchartError):
    """The Graphviz `dot` executable is missing."""

MAX_DIAGRAMS = 28
MAX_NODES = 32                 
MAX_EDGES = 80
MAX_UNITS = 24                  
MAX_DEPENDENCY_DIAGRAMS = 6
MAX_EXECUTION_DIAGRAMS = 3
MAX_FUNCTION_FLOWS = 6
MAX_FLOW_NODES = 45
MAX_DATA_DIAGRAMS = 3
MAX_DATA_FUNCTIONS = 22
MAX_CLASS_DIAGRAMS = 6
MAX_CLASSES_PER_DIAGRAM = 14
PNG_DPI = "130"
MAX_PNG_SIDE = 16000          

FONT = "Helvetica"
INK = "#2B3A4A"
MUTED = "#5F6B7A"
DANGER = "#C0392B"

STYLES: dict[str, dict[str, str]] = {
    "package": {"shape": "folder", "style": "filled", "fillcolor": "#E3EEF9", "color": "#2F6DA3"},
    "module": {"shape": "note", "style": "filled", "fillcolor": "#E8F1FB", "color": "#2F6DA3"},
    "class": {"shape": "box", "style": "filled", "fillcolor": "#FFF4D6", "color": "#B7791F", "peripheries": "2"},
    "function": {"shape": "ellipse", "style": "filled", "fillcolor": "#E6F4EA", "color": "#2E7D4F"},
    "decision": {"shape": "diamond", "style": "filled", "fillcolor": "#FDEBD0", "color": "#C77700"},
    "process": {"shape": "box", "style": "filled", "fillcolor": "#FFFFFF", "color": MUTED},
    "unresolved": {"shape": "box", "style": "filled,dashed", "fillcolor": "#FFFFFF", "color": "#9AA5B1"},
    "terminator": {"shape": "box", "style": "rounded,filled", "fillcolor": INK, "color": INK, "fontcolor": "white"},
    "error": {"shape": "box", "style": "rounded,filled", "fillcolor": "#F9E0DD", "color": DANGER},
    "external": {"shape": "hexagon", "style": "filled", "fillcolor": "#F1E8F8", "color": "#7B4FA0"},
    "entry": {"shape": "invhouse", "style": "filled", "fillcolor": "#DCE8FF", "color": "#1F4E9E"},
    "data": {"shape": "parallelogram", "style": "filled", "fillcolor": "#E4F6F7", "color": "#23868C"},
    "store": {"shape": "cylinder", "style": "filled", "fillcolor": "#E4F6F7", "color": "#23868C"},
    "stub": {"shape": "box", "style": "filled,dashed", "fillcolor": "#F4F5F7", "color": "#9AA5B1"},
}
GROUP_COLORS = [
    ("#E3EEF9", "#2F6DA3"), ("#E6F4EA", "#2E7D4F"), ("#FFF4D6", "#B7791F"), ("#F1E8F8", "#7B4FA0"),
    ("#E4F6F7", "#23868C"), ("#FBE9E7", "#BF5B3D"), ("#EEF0F3", "#5F6B7A"), ("#EAF3D9", "#5B8C1F"),
]
ENTRY_LABELS = {
    "main_guard": "Script entry", "package_main": "Package entry", "streamlit_app": "Streamlit app",
    "web_application": "Web application", "setup_script": "Setup script", "django_manage": "Django manage",
    "wsgi_application": "WSGI app", "asgi_application": "ASGI app", "cli_command": "CLI command",
    "main_function": "Main function", "http_route": "HTTP route",
}

# Data-handling libraries by kind of operation: (category, node kind, top-level package names).
DATA_CATEGORIES: list[tuple[str, str, frozenset[str]]] = [
    ("File system and archives", "store", frozenset({"os", "pathlib", "shutil", "tempfile", "glob", "zipfile", "tarfile", "gzip", "bz2", "lzma", "fileinput", "io"})),
    ("Parsing and serialization", "data", frozenset({"json", "csv", "yaml", "toml", "tomllib", "pickle", "marshal", "configparser", "xml", "ast", "base64", "struct", "codecs", "html", "tokenize", "email"})),
    ("Text processing", "data", frozenset({"re", "textwrap", "string", "unicodedata", "difflib"})),
    ("Network and external APIs", "external", frozenset({"requests", "httpx", "urllib", "http", "socket", "aiohttp", "smtplib", "ftplib", "websockets", "google", "openai", "anthropic", "boto3"})),
    ("Databases", "store", frozenset({"sqlite3", "sqlalchemy", "psycopg2", "pymongo", "redis", "mysql", "pymysql", "peewee"})),
    ("Data frames and numerics", "data", frozenset({"pandas", "numpy", "scipy", "polars", "pyarrow", "sklearn", "statistics", "math"})),
    ("Document and image generation", "data", frozenset({"docx", "reportlab", "openpyxl", "PIL", "fpdf", "graphviz", "matplotlib", "lxml", "bs4", "jinja2"})),
]
PACKAGE_CATEGORY = {pkg: (name, kind) for name, kind, pkgs in DATA_CATEGORIES for pkg in pkgs}

_CHAIN_KINDS = {"elif", "else", "except", "finally", "case"}

def _esc(line: str) -> str:
    """Makes text safe for a Graphviz label (no escapes, no accidental HTML labels)."""
    return str(line).replace("\\", "/").replace("<", "\u2039").replace(">", "\u203a").replace('"', "'")


def _label(*lines: str) -> str:
    return "\\n".join(_esc(line) for line in lines if line)


def _name_lines(name: str, width: int = 24) -> list[str]:
    """Splits a long dotted or slashed name into lines at its separators."""
    if len(name) <= width:
        return [name]
    pieces = re.split(r"(?<=[._/:])", name)
    lines: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > width:
            lines.append(current)
            current = piece
        else:
            current += piece
    if current:
        lines.append(current)
    result: list[str] = []
    for line in lines:                                   # Hard-split any piece that is still too long.
        while len(line) > width + 8:
            result.append(line[:width])
            line = line[width:]
        result.append(line)
    return result


def _short(text: Any, limit: int) -> str:
    return Utils.truncate_text(" ".join(str(text or "").split()), limit)


def _pretty_function(function: dict[str, Any]) -> list[str]:
    return _name_lines(f"{function.get('qualified_name') or function.get('name') or '?'}()", 26)


def _group_assignments(modules: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Package of each module: the first directory, or the second when everything shares one."""
    def key(path: str, depth: int) -> str:
        parts = path.split("/")[:-1]
        return "/".join(parts[:depth]) if parts else "(project root)"

    paths = {name: str(m.get("path") or name.replace(".", "/") + ".py") for name, m in modules.items()}
    groups = {name: key(path, 1) for name, path in paths.items()}
    if len(set(groups.values())) == 1 and any(len(p.split("/")) >= 3 for p in paths.values()):
        groups = {name: key(path, 2) for name, path in paths.items()}
    return groups

class _Graph:
    def __init__(self, rankdir: str = "TB", *, nodesep: float = 0.35, ranksep: float = 0.55) -> None:
        self.dot = graphviz.Digraph(engine="dot")
        self.dot.attr("graph", rankdir=rankdir, fontname=FONT, fontsize="12", pad="0.3", nodesep=str(nodesep),
                      ranksep=str(ranksep), bgcolor="white", newrank="true", splines="spline")
        self.dot.attr("node", fontname=FONT, fontsize="11", margin="0.14,0.07", penwidth="1.2", fontcolor=INK)
        self.dot.attr("edge", fontname=FONT, fontsize="9", color=MUTED, fontcolor=MUTED, arrowsize="0.8", penwidth="1.1")
        self._ids: dict[str, str] = {}
        self._stack: list[Any] = [self.dot]
        self.node_count = 0
        self.edge_count = 0

    def _id(self, key: str) -> str:
        return self._ids.setdefault(key, f"n{len(self._ids)}")

    def has(self, key: str) -> bool:
        return key in self._ids

    def node(self, key: str, label: str, kind: str, **extra: str) -> str:
        if key in self._ids:
            return self._ids[key]
        attrs = {**STYLES[kind], **extra}
        self._stack[-1].node(self._id(key), label=label, **attrs)
        self.node_count += 1
        return self._ids[key]

    def html_node(self, key: str, table: str, **extra: str) -> None:
        if key in self._ids:
            return
        self._stack[-1].node(self._id(key), label=f"<{table}>", shape="plain", **extra)
        self.node_count += 1

    def edge(self, tail: str, head: str, label: str | None = None, **attrs: str) -> None:
        if tail not in self._ids or head not in self._ids:
            return                                       # Never draw an arrow to something that is not shown.
        if label:
            attrs["label"] = label
        self.dot.edge(self._ids[tail], self._ids[head], **attrs)
        self.edge_count += 1

    @contextmanager
    def cluster(self, key: str, label: str, fill: str = "#F7F9FB", border: str = "#C5CED8") -> Iterator[None]:
        with self._stack[-1].subgraph(name=f"cluster_{self._id('cluster:' + key)}") as sub:
            sub.attr(label=label, style="rounded,filled", fillcolor=fill, color=border, fontname=FONT,
                     fontsize="12", fontcolor=INK, labeljust="l", margin="14")
            self._stack.append(sub)
            try:
                yield
            finally:
                self._stack.pop()


@dataclass
class _Spec:
    name: str
    kind: str
    description: str
    graph: _Graph
    notes: list[str] = field(default_factory=list)

class _Builder:
    def __init__(self, analysis: dict[str, Any]) -> None:
        self.a = analysis
        self.modules: dict[str, dict[str, Any]] = {m["name"]: m for m in analysis.get("modules", []) if isinstance(m, dict) and m.get("name")}
        self.functions: dict[str, dict[str, Any]] = {f["id"]: f for f in analysis.get("functions", []) if isinstance(f, dict) and f.get("id")}
        self.classes: dict[str, dict[str, Any]] = {c["id"]: c for c in analysis.get("classes", []) if isinstance(c, dict) and c.get("id")}
        internal = analysis.get("internal_dependencies") or {}
        self.dep_edges = [e for e in internal.get("edges", []) if e.get("source") in self.modules and e.get("target") in self.modules]
        self.cycles = [c for c in internal.get("circular_dependencies", []) if c.get("modules")]
        self.external = (analysis.get("external_dependencies") or {}).get("third_party", [])
        self.calls = [e for e in analysis.get("call_relationships", []) if isinstance(e, dict)]
        self.entries = [e for e in analysis.get("execution_entry_points", []) if isinstance(e, dict)]
        self.group_of = _group_assignments(self.modules)
        self.cycle_modules = {m for c in self.cycles for m in c.get("modules", [])}
        self.cycle_pairs = {(a, b) for c in self.cycles for a in c["modules"] for b in c["modules"] if a != b}

        self.calls_by_caller: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.callers_of: dict[str, set[str]] = defaultdict(set)
        for edge in self.calls:
            self.calls_by_caller[edge.get("caller", "")].append(edge)
            if edge.get("target_type") in ("function", "method", "class") and edge.get("resolved"):
                self.callers_of[edge["resolved"]].add(edge.get("caller", ""))

    def _colors(self, group: str, groups: list[str]) -> tuple[str, str]:
        return GROUP_COLORS[groups.index(group) % len(GROUP_COLORS)] if group in groups else GROUP_COLORS[6]

    def architecture(self) -> list[_Spec]:
        if not self.modules:
            return []
        groups = sorted(set(self.group_of.values()))
        by_group_size = {g: sum(m.get("line_count", 0) for n, m in self.modules.items() if self.group_of[n] == g) for g in groups}
        use_packages = len(groups) >= 2 and len(self.modules) > 12
        graph = _Graph("TB", ranksep=0.7)
        notes: list[str] = []

        if use_packages:
            shown = sorted(groups, key=lambda g: (-by_group_size[g], g))[:MAX_UNITS]
            hidden = [g for g in groups if g not in shown]
            if hidden:
                notes.append(f"{len(hidden)} smaller package(s) are grouped as '(other packages)'.")

            def unit_of(module: str) -> str:
                group = self.group_of.get(module, "")
                return group if group in shown else "(other packages)"

            units = shown + (["(other packages)"] if hidden else [])
            for unit in units:
                members = [n for n in self.modules if unit_of(n) == unit]
                lines = sum(self.modules[n].get("line_count", 0) for n in members)
                classes = sum(len(self.modules[n].get("classes", [])) for n in members)
                functions = sum(len(self.modules[n].get("functions", [])) for n in members)
                fill, border = self._colors(unit, shown)
                in_cycle = any(n in self.cycle_modules for n in members)
                graph.node(f"u:{unit}", _label(*_name_lines(unit + "/", 24), f"{len(members)} modules, {lines:,} lines", f"{classes} classes, {functions} functions"),
                           "package", fillcolor=fill, color=DANGER if in_cycle else border, penwidth="2.4" if in_cycle else "1.2")
            description = (f"Overview of {len(self.modules)} modules in {len(groups)} packages. Arrows point from a package to the "
                           "packages it imports; labels give the number of import relationships. ")
        else:
            ranked = sorted(self.modules, key=lambda n: (-sum(1 for e in self.dep_edges if n in (e["source"], e["target"])), n))
            shown_modules = set(ranked[:MAX_NODES])
            if len(ranked) > MAX_NODES:
                notes.append(f"Showing the {MAX_NODES} most connected of {len(ranked)} modules.")

            def unit_of(module: str) -> str:
                return module if module in shown_modules else ""

            units = [n for n in sorted(self.modules) if n in shown_modules]
            for unit in units:
                module = self.modules[unit]
                graph.node(f"u:{unit}", _label(*_name_lines(unit, 24), f"{module.get('line_count', 0):,} lines"), "module",
                           color=DANGER if unit in self.cycle_modules else "#2F6DA3", penwidth="2.4" if unit in self.cycle_modules else "1.2")
            description = f"Overview of the {len(units)} modules shown. Arrows point from a module to the modules it imports. "

        weights: dict[tuple[str, str], dict[str, Any]] = {}
        for edge in self.dep_edges:
            a, b = unit_of(edge["source"]), unit_of(edge["target"])
            if not a or not b or a == b:
                continue
            info = weights.setdefault((a, b), {"n": 0, "import_time": False, "type_only": True})
            info["n"] += 1
            info["import_time"] = info["import_time"] or edge.get("kind") == "import_time"
            info["type_only"] = info["type_only"] and edge.get("kind") == "type_checking"
        for (a, b), info in sorted(weights.items()):
            style = "solid" if info["import_time"] else ("dotted" if info["type_only"] else "dashed")
            cyc = any(x in self.cycle_modules for x in (a, b)) and (a, b) in self.cycle_pairs
            graph.edge(f"u:{a}", f"u:{b}", f"x{info['n']}" if info["n"] > 1 else None, style=style, color=DANGER if cyc else MUTED)
        seen: set[tuple[str, str]] = set()
        for entry in self.entries:
            module, kind = entry.get("module", ""), entry.get("type", "")
            if (module, kind) in seen or len(seen) >= 4 or not unit_of(module):
                continue
            seen.add((module, kind))
            key = f"entry:{module}:{kind}"
            graph.node(key, _label(ENTRY_LABELS.get(kind, kind.replace("_", " ").capitalize()), os.path.basename(str(entry.get("file") or module))), "entry")
            graph.edge(key, f"u:{unit_of(module)}", "starts", color="#1F4E9E")
        libs = [d for d in self.external if d.get("name")][:8]
        for lib in libs:
            key = f"lib:{lib['name']}"
            graph.node(key, _label(lib["name"], f"{lib.get('import_count', 0)} imports"), "external")
            for unit in sorted({unit_of(m) for m in lib.get("modules", []) if unit_of(m)}):
                graph.edge(f"u:{unit}", key, style="dotted", color="#7B4FA0")
        if libs:
            description += "Hexagons are the most-imported third-party libraries."
        if not weights and not libs:
            notes.append("No import relationships between the shown elements were found.")
        return [_Spec("Overall application architecture", "architecture", description.strip(), graph, notes)]

    # -- dependencies ---------------------------------------------------------------- #

    def _edge_style(self, edge: dict[str, Any]) -> dict[str, str]:
        kind = edge.get("kind")
        style = {"import_time": "solid", "lazy": "dashed", "type_checking": "dotted"}.get(kind, "solid")
        in_cycle = (edge["source"], edge["target"]) in self.cycle_pairs
        return {"style": style, "color": DANGER if in_cycle else MUTED, "penwidth": "2" if in_cycle else "1.1"}

    def _dependency_graph(self, members: set[str], edges: list[dict[str, Any]], title: str, omitted: int = 0) -> _Spec | None:
        inside = [e for e in edges if e["source"] in members and e["target"] in members]
        outgoing: Counter[str] = Counter()
        incoming: Counter[str] = Counter()
        for e in edges:
            if e["source"] in members and e["target"] not in members:
                outgoing[self.group_of.get(e["target"], "?")] += 1
            elif e["target"] in members and e["source"] not in members:
                incoming[self.group_of.get(e["source"], "?")] += 1
        if not inside and not outgoing and not incoming:
            return None
        inside = sorted(inside, key=lambda e: (e.get("kind") != "import_time", -int(e.get("count", 1)), e["source"]))[:MAX_EDGES]
        graph = _Graph("LR", nodesep=0.3, ranksep=0.8)
        groups = sorted({self.group_of[m] for m in members})
        multi = len(groups) > 1
        for group in groups:
            def draw() -> None:
                for module in sorted(m for m in members if self.group_of[m] == group):
                    cyc = module in self.cycle_modules
                    graph.node(f"m:{module}", _label(*_name_lines(module, 26)), "module",
                               fillcolor=self._colors(group, groups)[0], color=DANGER if cyc else self._colors(group, groups)[1],
                               penwidth="2.4" if cyc else "1.2")
            if multi:
                with graph.cluster(group, group + "/", *(self._colors(group, groups))):
                    draw()
            else:
                draw()
        for e in inside:
            graph.edge(f"m:{e['source']}", f"m:{e['target']}", f"x{e['count']}" if e.get("count", 1) > 1 else None, **self._edge_style(e))
        for direction, counter in (("imports", outgoing), ("imported by", incoming)):
            for other, count in counter.most_common(6):
                key = f"g:{direction}:{other}"
                graph.node(key, _label(*_name_lines(other + "/", 22), f"{direction.replace('imports', 'imported')} ({count})"), "package")
        for e in edges:
            if e["source"] in members and e["target"] not in members and f"g:imports:{self.group_of.get(e['target'])}" in graph._ids:
                graph.edge(f"m:{e['source']}", f"g:imports:{self.group_of[e['target']]}", style="dashed", color="#9AA5B1")
            elif e["target"] in members and e["source"] not in members and f"g:imported by:{self.group_of.get(e['source'])}" in graph._ids:
                graph.edge(f"g:imported by:{self.group_of[e['source']]}", f"m:{e['target']}", style="dashed", color="#9AA5B1")
        notes = [f"{omitted} less connected module(s) are not shown."] if omitted else []
        description = ("Arrows point from a module to the module it imports. Solid = imported when the module loads, dashed = imported "
                       "inside a function (lazy), dotted = imported for type checking only; red = import cycle. Folder boxes stand for other packages.")
        return _Spec(title, "dependencies", description, graph, notes)

    def dependencies(self) -> list[_Spec]:
        if not self.dep_edges:
            return []
        degree: Counter[str] = Counter()
        for e in self.dep_edges:
            degree[e["source"]] += 1
            degree[e["target"]] += 1
        connected = set(degree)
        if len(connected) <= MAX_NODES and len(self.dep_edges) <= MAX_EDGES:
            spec = self._dependency_graph(connected, self.dep_edges, "Module dependencies")
            return [spec] if spec else []

        specs: list[_Spec] = []
        by_group: dict[str, set[str]] = defaultdict(set)
        for module in connected:
            by_group[self.group_of[module]].add(module)
        if len(by_group) == 1:                                   # One big package: keep the best-connected modules.
            members = set(sorted(connected, key=lambda m: (-degree[m], m))[:MAX_NODES])
            spec = self._dependency_graph(members, self.dep_edges, "Module dependencies: most connected modules", len(connected) - len(members))
            return [spec] if spec else []
        incident = {g: sum(1 for e in self.dep_edges if g in (self.group_of[e["source"]], self.group_of[e["target"]])) for g in by_group}
        for group in sorted(by_group, key=lambda g: (-incident[g], g))[:MAX_DEPENDENCY_DIAGRAMS]:
            members = by_group[group]
            omitted = max(0, len(members) - MAX_NODES)
            if omitted:
                members = set(sorted(members, key=lambda m: (-degree[m], m))[:MAX_NODES])
            spec = self._dependency_graph(members, self.dep_edges, f"Module dependencies: {group}", omitted)
            if spec:
                specs.append(spec)
        skipped = len(by_group) - len(specs)
        if skipped > 0 and specs:
            specs[-1].notes.append(f"{skipped} more package(s) are not drawn; see the dependency tables.")
        return specs

    # -- execution flow --------------------------------------------------------------- #

    def _node_kind(self, element_id: str) -> str:
        if element_id in self.classes:
            return "class"
        return "function" if element_id in self.functions else "process"

    def _element_label(self, element_id: str) -> str:
        if element_id in self.functions:
            return _label(*_pretty_function(self.functions[element_id]))
        if element_id in self.classes:
            return _label(*_name_lines(self.classes[element_id].get("qualified_name") or element_id, 24))
        module = element_id.split(":", 1)[0]
        return _label("Module-level code" if element_id.endswith(":<module>") else "Script block", module)

    def _children(self, element_id: str) -> list[str]:
        """Internal call targets in the order the caller's source first mentions them."""
        edges = [e for e in self.calls_by_caller.get(element_id, []) if e.get("target_type") in ("function", "method", "class") and e.get("resolved")]
        edges.sort(key=lambda e: (e.get("lines") or [10**9])[0])
        return list(dict.fromkeys(e["resolved"] for e in edges))

    def _call_tree(self, root: str, depth: int, max_nodes: int) -> tuple[list[str], list[tuple[str, str, int]]]:
        order = [root]
        edges: list[tuple[str, str, int]] = []
        seen = {root}
        queue: deque[tuple[str, int]] = deque([(root, 0)])
        while queue:
            current, level = queue.popleft()
            if level >= depth:
                continue
            for index, child in enumerate(self._children(current), start=1):
                if len(order) >= max_nodes and child not in seen:
                    continue
                edges.append((current, child, index))
                if child not in seen:
                    seen.add(child)
                    order.append(child)
                    queue.append((child, level + 1))
        return order, edges

    def execution(self) -> list[_Spec]:
        specs: list[_Spec] = []
        covered: set[str] = set()
        for entry in self.entries:
            root = entry.get("id") or ""
            if len(specs) >= MAX_EXECUTION_DIAGRAMS or not root or root in covered or not self._children(root):
                continue
            nodes, edges = [root], []
            for depth in (3, 2, 1):
                nodes, edges = self._call_tree(root, depth, 36)
                if len(nodes) <= 36:
                    break
            kind = entry.get("type", "")
            module = entry.get("module", "")
            graph = _Graph("TB", ranksep=0.6)
            graph.node("start", _label("Start", ENTRY_LABELS.get(kind, kind)), "terminator")
            if kind == "main_guard":
                graph.node(root, _label("__name__ ==", "\"__main__\" ?"), "decision")
                graph.node("end", _label("Module imported:", "nothing runs"), "terminator")
                graph.edge("start", root)
                graph.edge(root, "end", "no", style="dashed")
                first_label = "yes"
            else:
                graph.node(root, self._element_label(root), self._node_kind(root))
                graph.edge("start", root)
                first_label = ""
            for node in nodes[1:]:
                graph.node(node, self._element_label(node), self._node_kind(node))
            for index, (a, b, order) in enumerate(edges):
                graph.edge(a, b, first_label if (a == root and order == 1 and first_label) else str(order))
            # External libraries called directly by the first two levels.
            packages: Counter[str] = Counter()
            for node in nodes[:8]:
                for e in self.calls_by_caller.get(node, []):
                    if e.get("target_type") == "external" and e.get("package"):
                        packages[e["package"]] += int(e.get("count", 1))
            for package, count in packages.most_common(5):
                graph.node(f"lib:{package}", _label(package, f"{count} calls"), "external")
                for node in nodes[:8]:
                    if any(e.get("package") == package for e in self.calls_by_caller.get(node, []) if e.get("target_type") == "external"):
                        graph.edge(node, f"lib:{package}", style="dotted", color="#7B4FA0")
            covered.update(nodes)
            truncated = len(self._call_tree(root, 99, 400)[0]) > len(nodes)
            notes = ["The call tree is cut at a readable depth; deeper calls are not drawn."] if truncated else []
            specs.append(_Spec(
                f"Execution flow: {module} ({ENTRY_LABELS.get(kind, kind)})", "execution_flow",
                "Call tree from this entry point. Arrow numbers give the order in which the caller's source first mentions each call "
                "(not necessarily the run-time order). Ellipses are functions, boxes with a double border are classes that are "
                "instantiated, hexagons are external libraries.", graph, notes))
        return specs

    # -- function control-flow charts ---------------------------------------------------- #

    def _function_candidates(self) -> list[dict[str, Any]]:
        entry_ids = {e.get("id") for e in self.entries}
        scored = []
        for function in self.functions.values():
            outline = (function.get("control_flow") or {}).get("outline") or []
            complexity = function.get("cyclomatic_complexity", 1)
            if len(outline) < 2 or complexity < 3 or any("end_line" not in n for n in outline):
                continue
            score = complexity + 3 * min(len(self.callers_of.get(function["id"], ())), 8) + (30 if function["id"] in entry_ids else 0)
            scored.append((score, function["id"], function))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [f for _, _, f in scored[:MAX_FUNCTION_FLOWS]]

    def function_flows(self) -> list[_Spec]:
        specs = []
        for function in self._function_candidates():
            builder = _FlowBuilder(function, [e for e in self.calls_by_caller.get(function["id"], []) if e.get("lines")], self.functions, self.classes)
            graph = builder.build()
            if graph is None:
                continue
            notes = ["The chart is cut after " + str(MAX_FLOW_NODES) + " steps."] if builder.truncated else []
            specs.append(_Spec(
                f"Flowchart: {function.get('qualified_name') or function.get('name')}()", "function_flow",
                f"Control flow of {function['id']} (lines {function.get('line_start')}-{function.get('line_end')}, cyclomatic complexity "
                f"{function.get('cyclomatic_complexity')}). Diamonds are decisions and loops, rectangles are calls placed in the branch "
                "where they appear in the source, ellipses are project functions, hexagons are library calls, dashed boxes are calls "
                "whose target could not be resolved. Plain statements are not drawn.", graph, notes))
        return specs

    # -- data processing ------------------------------------------------------------------ #

    def _data_operations(self) -> dict[str, dict[str, Counter[str]]]:
        """function id -> category -> Counter of the library calls that put it there."""
        operations: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
        for edge in self.calls:
            if edge.get("target_type") != "external" or not edge.get("package"):
                continue
            category = PACKAGE_CATEGORY.get(edge["package"])
            caller = edge.get("caller", "")
            if category and (caller in self.functions or caller.endswith((":<module>", ":<main>"))):
                operations[caller][category[0]][edge.get("resolved") or edge.get("callee", "")] += int(edge.get("count", 1))
        return operations

    def _data_graph(self, function_ids: list[str], operations: dict[str, dict[str, Counter[str]]], title: str) -> _Spec:
        graph = _Graph("LR", nodesep=0.3, ranksep=1.0)
        kinds = {name: kind for name, kind, _ in DATA_CATEGORIES}
        used: set[str] = set()
        for fid in function_ids:
            graph.node(fid, self._element_label(fid), self._node_kind(fid))
            used.update(operations[fid])
        for category in [name for name, _, _ in DATA_CATEGORIES if name in used]:
            graph.node(f"op:{category}", _label(*_name_lines(category, 20)), kinds[category])
        for fid in function_ids:
            for category, counter in operations[fid].items():
                names = ", ".join(".".join(n.split(".")[-2:]) for n, _ in counter.most_common(2))
                graph.edge(fid, f"op:{category}", _short(names, 34), color="#23868C", fontcolor="#23868C")
        shown = set(function_ids)
        for fid in function_ids:
            for child in self._children(fid):
                if child in shown and child != fid:
                    graph.edge(fid, child, color=MUTED)
        return _Spec(
            title, "data_flow",
            "Functions that call data-handling libraries, linked to the kind of operation (labels name the library calls). Arrows "
            "between functions are call relationships from the analysis. Operations are classified by the library that is called; "
            "the direction of the data (read or write) is not inferred. Cylinders are storage, parallelograms are data operations, "
            "hexagons are external services.", graph)

    def data_flow(self) -> list[_Spec]:
        operations = self._data_operations()
        if not operations:
            return []
        ranked = sorted(operations, key=lambda f: (-sum(sum(c.values()) for c in operations[f].values()), f))
        if len(ranked) <= MAX_DATA_FUNCTIONS:
            return [self._data_graph(ranked, operations, "Data-processing flow")]
        by_group: dict[str, list[str]] = defaultdict(list)
        for fid in ranked:
            module = fid.split(":", 1)[0]
            by_group[self.group_of.get(module, "(project root)")].append(fid)
        specs = []
        for group, members in sorted(by_group.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:MAX_DATA_DIAGRAMS]:
            spec = self._data_graph(members[:MAX_DATA_FUNCTIONS], operations, f"Data-processing flow: {group}")
            if len(members) > MAX_DATA_FUNCTIONS:
                spec.notes.append(f"Showing the {MAX_DATA_FUNCTIONS} functions with the most data operations of {len(members)}.")
            specs.append(spec)
        return specs

    # -- class diagrams --------------------------------------------------------------------- #

    def _owner_class(self, caller_id: str) -> str | None:
        if caller_id in self.classes:
            return caller_id
        function = self.functions.get(caller_id)
        while function and function.get("parent_type") == "function":
            function = self.functions.get(function.get("parent", ""))
        return function.get("parent") if function and function.get("parent_type") == "class" else None

    def _class_table(self, cls: dict[str, Any]) -> str:
        e = html.escape
        stereotype = [s for s in cls.get("stereotypes", []) if s in ("abstract", "dataclass", "enum", "exception", "protocol")]
        header = f'<B>{e(cls.get("name") or "?")}</B>' + (f'<BR/><FONT POINT-SIZE="9">\u00ab{e(", ".join(stereotype))}\u00bb</FONT>' if stereotype else "")
        attrs = [a["name"] + (f": {_short(a.get('annotation'), 18)}" if a.get("annotation") else "") for a in cls.get("class_attributes", [])]
        attrs += [a["name"] + (f": {_short(a.get('type_hint'), 18)}" if a.get("type_hint") else "") for a in cls.get("instance_attributes", [])]
        methods = [self.functions[m]["name"] + "()" for m in cls.get("methods", []) if m in self.functions]
        def rows(items: list[str], limit: int) -> str:
            shown = [e(_short(i, 30)) for i in items[:limit]]
            if len(items) > limit:
                shown.append(f"\u2026 +{len(items) - limit} more")
            return "<BR ALIGN=\"LEFT\"/>".join(shown) + ("<BR ALIGN=\"LEFT\"/>" if shown else "")
        parts = [f'<TR><TD BGCOLOR="#FFF4D6"><FONT FACE="{FONT}">{header}</FONT></TD></TR>']
        if attrs:
            parts.append(f'<TR><TD ALIGN="LEFT" BALIGN="LEFT"><FONT FACE="{FONT}" POINT-SIZE="10">{rows(attrs, 6)}</FONT></TD></TR>')
        if methods:
            parts.append(f'<TR><TD ALIGN="LEFT" BALIGN="LEFT"><FONT FACE="{FONT}" POINT-SIZE="10">{rows(methods, 8)}</FONT></TD></TR>')
        return f'<TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="5" COLOR="#B7791F">{"".join(parts)}</TABLE>'

    def class_diagrams(self) -> list[_Spec]:
        inherits: list[tuple[str, str]] = []
        creates: Counter[tuple[str, str]] = Counter()
        adjacency: dict[str, set[str]] = defaultdict(set)
        for cid, cls in self.classes.items():
            for base in cls.get("bases", []):
                if base.get("type") == "internal" and base.get("resolved") in self.classes:
                    inherits.append((cid, base["resolved"]))
                    adjacency[cid].add(base["resolved"])
                    adjacency[base["resolved"]].add(cid)
        for edge in self.calls:
            if edge.get("target_type") == "class" and edge.get("resolved") in self.classes:
                owner = self._owner_class(edge.get("caller", ""))
                if owner and owner != edge["resolved"] and owner in self.classes:
                    creates[(owner, edge["resolved"])] += int(edge.get("count", 1))
                    adjacency[owner].add(edge["resolved"])
                    adjacency[edge["resolved"]].add(owner)
        components: list[list[str]] = []
        seen: set[str] = set()
        for start in sorted(adjacency):
            if start in seen:
                continue
            component, queue = [], deque([start])
            seen.add(start)
            while queue:
                current = queue.popleft()
                component.append(current)
                for nxt in sorted(adjacency[current]):
                    if nxt not in seen:
                        seen.add(nxt)
                        queue.append(nxt)
            if len(component) >= 2:
                components.append(sorted(component))
        components.sort(key=lambda c: (-len(c), c[0]))

        batches: list[tuple[list[str], str]] = []
        leftovers: list[str] = []
        for component in components:
            if len(component) > MAX_CLASSES_PER_DIAGRAM:
                by_module: dict[str, list[str]] = defaultdict(list)
                for cid in component:
                    by_module[self.classes[cid].get("module", "?")].append(cid)
                for module, members in sorted(by_module.items(), key=lambda kv: (-len(kv[1]), kv[0])):
                    if len(members) >= 2:
                        batches.append((members[:MAX_CLASSES_PER_DIAGRAM], module))
            elif len(component) <= 3:
                leftovers.extend(component)
            else:
                batches.append((component, self.classes[component[0]].get("module", "?")))
        while leftovers:
            batches.append((leftovers[:MAX_CLASSES_PER_DIAGRAM], "other relationships"))
            leftovers = leftovers[MAX_CLASSES_PER_DIAGRAM:]

        specs: list[_Spec] = []
        titles: Counter[str] = Counter()
        for members, label in batches[:MAX_CLASS_DIAGRAMS]:
            inside = set(members)
            graph = _Graph("BT", nodesep=0.45, ranksep=0.7)
            for cid in members:
                graph.html_node(cid, self._class_table(self.classes[cid]))
            external: dict[str, str] = {}
            for child, parent in inherits:
                if child in inside and parent in inside:
                    graph.edge(child, parent, arrowhead="empty", color=INK)
            for cid in members:
                for base in self.classes[cid].get("bases", []):
                    if base.get("type") in ("external", "builtin") and base.get("expression") not in ("object", "ABC") and len(external) < 6:
                        name = base.get("resolved") or base.get("expression")
                        graph.node(f"ext:{name}", _label(*_name_lines(str(name), 22)), "external" if base["type"] == "external" else "stub")
                        graph.edge(cid, f"ext:{name}", arrowhead="empty", style="dashed", color="#9AA5B1")
                        external[name] = name
            for (owner, created), count in sorted(creates.items()):
                if owner in inside and created in inside:
                    graph.edge(owner, created, f"creates x{count}" if count > 1 else "creates", style="dashed", color="#B7791F", fontcolor="#B7791F", arrowhead="vee")
            titles[label] += 1
            suffix = f" ({titles[label]})" if titles[label] > 1 else ""
            specs.append(_Spec(
                f"Class relationships: {label}{suffix}", "class_diagram",
                "UML-style classes (name, attributes, methods). A hollow arrowhead points from a class to its base class; a dashed arrow "
                "'creates' means a method of the first class instantiates the second. Relationships come from class bases and call "
                "analysis; attributes and methods lists are shortened.", graph))
        if len(batches) > MAX_CLASS_DIAGRAMS and specs:
            specs[-1].notes.append(f"{len(batches) - MAX_CLASS_DIAGRAMS} more class group(s) are not drawn.")
        return specs

@dataclass
class _Block:
    kind: str
    line: int
    end: int
    depth: int
    text: str
    children: list["_Block"] = field(default_factory=list)
    chain: list["_Block"] = field(default_factory=list)


@dataclass
class _Call:
    line: int
    callee: str
    target_type: str
    resolved: str | None


class _FlowBuilder:
    """
    Draws the control flow of one function from the analyzer's outline.

    The outline lists every decision, loop, try, with, return and raise with its line range and
    nesting depth, so the block structure is exact. Calls are placed by their line number inside the
    innermost block whose range contains them. Statements that are neither are not drawn.
    """

    def __init__(self, function: dict[str, Any], call_edges: list[dict[str, Any]], functions: dict[str, Any], classes: dict[str, Any]) -> None:
        self.function = function
        self.functions = functions
        self.classes = classes
        self.graph = _Graph("TB", nodesep=0.3, ranksep=0.4)
        self.pending: list[tuple[str, str]] = []
        self.counter = 0
        self.truncated = False
        outline = function["control_flow"]["outline"]
        self.roots = self._parse(outline)
        self.calls = self._collect_calls(call_edges)

    # -- parsing ---------------------------------------------------------------------- #

    @staticmethod
    def _parse(outline: list[dict[str, Any]]) -> list[_Block]:
        roots: list[_Block] = []
        stack: list[_Block] = []
        opener_at: dict[int, _Block] = {}
        for node in outline:
            block = _Block(node["type"], node["line"], node.get("end_line", node["line"]), node["depth"], node.get("text", ""))
            if block.kind in _CHAIN_KINDS:
                depth = block.depth - 1 if block.kind == "case" else block.depth
                opener = opener_at.get(depth)
                if opener is not None:
                    opener.chain.append(block)
                    while stack and stack[-1].depth >= block.depth:
                        stack.pop()
                    stack.append(block)
                    continue
            while stack and (stack[-1].depth >= block.depth or not (stack[-1].line <= block.line <= stack[-1].end)):
                stack.pop()
            (stack[-1].children if stack else roots).append(block)
            opener_at[block.depth] = block
            if block.kind not in ("return", "raise"):
                stack.append(block)
        return roots

    def _collect_calls(self, edges: list[dict[str, Any]]) -> list[_Call]:
        per_callee: Counter[str] = Counter()
        calls: list[_Call] = []
        for edge in sorted(edges, key=lambda e: (e.get("lines") or [0])[0]):
            for line in edge.get("lines", []):
                if per_callee[edge["callee"]] >= 2:
                    break
                per_callee[edge["callee"]] += 1
                calls.append(_Call(line, edge["callee"], edge.get("target_type", "unresolved"), edge.get("resolved")))
        return sorted(calls, key=lambda c: c.line)

    # -- drawing ---------------------------------------------------------------------- #

    def _new(self, prefix: str) -> str:
        self.counter += 1
        return f"{prefix}{self.counter}"

    def _attach(self, key: str) -> None:
        for source, label in self.pending:
            self.graph.edge(source, key, label or None, **({"color": "#2E7D4F" if label == "yes" else "#C0392B"} if label in ("yes", "no") else {}))
        self.pending = []

    def _full(self) -> bool:
        if self.counter >= MAX_FLOW_NODES:
            self.truncated = True
        return self.truncated

    def _step(self, key: str, label: str, kind: str, **extra: str) -> str:
        self.graph.node(key, label, kind, **extra)
        self._attach(key)
        self.pending = [(key, "")]
        return key

    def _items(self, block: _Block | None, lo: int, hi: int, children: list[_Block], parts: list[_Block]) -> list[Any]:
        """Children and calls of a block body, in source order. Calls inside nested ranges belong to those."""
        claimed = [(c.line, max(c.end, *(p.end for p in c.chain))) for c in children if c.chain] + [(c.line, c.end) for c in children if not c.chain]
        free = [call for call in self.calls if lo < call.line <= hi and not any(a <= call.line <= b for a, b in claimed)]
        return sorted([*children, *free], key=lambda item: item.line)

    def _body(self, block: _Block) -> list[Any]:
        return self._items(block, block.line, block.end, block.children, [])

    def _emit(self, items: list[Any]) -> None:
        for item in items:
            if self._full():
                return
            if isinstance(item, _Call):
                self._call(item)
            else:
                getattr(self, f"_block_{item.kind.split()[-1]}", self._block_unknown)(item)

    def _call(self, call: _Call) -> None:
        key = self._new("c")
        text = call.callee + "()"
        label = _label(*_name_lines(text, 26))
        if call.target_type in ("function", "method") and call.resolved in self.functions:
            self._step(key, label, "function")
        elif call.target_type == "class" and call.resolved in self.classes:
            self._step(key, label, "class")
        elif call.target_type == "external":
            self._step(key, label, "external")
        else:
            self._step(key, label, "unresolved")

    def _block_if(self, block: _Block) -> None:
        exits: list[tuple[str, str]] = []
        has_else = False
        for part in [block, *block.chain]:
            if part.kind in ("if", "elif"):
                key = self._new("d")
                self._step(key, _label(*_name_lines(_short(part.text, 46) + " ?", 24)), "decision")
                self.pending = [(key, "yes")]
                self._emit(self._body(part))
                exits += self.pending
                self.pending = [(key, "no")]
            elif part.kind == "else":
                has_else = True
                self._emit(self._body(part))
                exits += self.pending
                self.pending = []
        self.pending = exits if has_else else exits + self.pending

    def _block_loop(self, block: _Block, label: str) -> None:
        key = self._new("l")
        self._step(key, _label(*_name_lines(_short(f"{block.kind} {block.text}", 46) + " ?", 24)), "decision")
        self.pending = [(key, label)]
        self._emit(self._body(block))
        for source, _ in self.pending:
            self.graph.edge(source, key, "next", style="dashed", constraint="false")
        self.pending = [(key, "done")]
        for part in block.chain:
            if part.kind == "else":
                self._emit(self._body(part))

    _block_for = lambda self, block: self._block_loop(block, "each item")    # noqa: E731
    _block_while = lambda self, block: self._block_loop(block, "true")       # noqa: E731

    def _block_try(self, block: _Block) -> None:
        key = self._new("t")
        self._step(key, "try", "process")
        self._emit(self._body(block))
        body_exits = self.pending
        handler_exits: list[tuple[str, str]] = []
        finally_part = None
        for part in block.chain:
            if part.kind == "except":
                hkey = self._new("h")
                self.graph.node(hkey, _label(*_name_lines("except " + _short(part.text, 36), 24)), "error")
                self.graph.edge(key, hkey, "raises", style="dashed", color=DANGER)
                self.pending = [(hkey, "")]
                self._emit(self._body(part))
                handler_exits += self.pending
            elif part.kind == "else":
                self.pending = body_exits
                self._emit(self._body(part))
                body_exits = self.pending
            elif part.kind == "finally":
                finally_part = part
        self.pending = body_exits + handler_exits
        if finally_part is not None:
            self._step(self._new("f"), "finally", "process")
            self._emit(self._body(finally_part))

    def _block_with(self, block: _Block) -> None:
        self._step(self._new("w"), _label(*_name_lines(_short(f"{block.kind} {block.text}", 44), 24)), "process")
        self._emit(self._body(block))

    def _block_match(self, block: _Block) -> None:
        key = self._new("m")
        self._step(key, _label(*_name_lines("match " + _short(block.text, 36) + " ?", 24)), "decision")
        exits: list[tuple[str, str]] = []
        for part in block.chain:
            if part.kind == "case":
                ckey = self._new("k")
                self.graph.node(ckey, _label(*_name_lines("case " + _short(part.text, 36), 24)), "process")
                self.graph.edge(key, ckey)
                self.pending = [(ckey, "")]
                self._emit(self._body(part))
                exits += self.pending
        self.pending = exits + [(key, "no match")]

    def _block_return(self, block: _Block) -> None:
        key = self._step(self._new("r"), _label(*_name_lines("return " + _short(block.text, 36), 24)), "terminator")
        self.graph.edge(key, "end")
        self.pending = []

    def _block_raise(self, block: _Block) -> None:
        key = self._step(self._new("x"), _label(*_name_lines("raise " + _short(block.text, 34), 24)), "error")
        self.graph.edge(key, "end", style="dashed", color=DANGER)
        self.pending = []

    def _block_unknown(self, block: _Block) -> None:
        self._emit(self._body(block))

    def build(self) -> _Graph | None:
        function = self.function
        self.graph.node("start", _label(*_name_lines((function.get("qualified_name") or function.get("name") or "?") + "()", 26)), "terminator")
        self.graph.node("end", "End", "terminator")
        self.pending = [("start", "")]
        top = self._items(None, function.get("line_start", 0), function.get("line_end", 10**9), self.roots, [])
        top = [item for item in top if not (isinstance(item, _Call) and item.line <= function.get("definition_line", function.get("line_start", 0)))]
        self._emit(top)
        if self.truncated:
            self._step(self._new("o"), "\u2026 further steps not shown", "stub")
        self._attach("end")
        return self.graph if self.counter >= 2 else None


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def _png_pixels(data: bytes) -> tuple[int, int]:
    if len(data) > 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", data[16:24])
    return 0, 0


def _render(spec: _Spec, directory: str, index: int) -> dict[str, Any]:
    """Writes the PNG and SVG files of one diagram. Raises graphviz errors to the caller."""
    slug = Utils.safe_filename(spec.name, default="diagram", max_length=60).rsplit(".", 1)[0].lower().replace(" ", "_")
    base = os.path.join(directory, f"{index:02d}_{slug}")
    dot = spec.graph.dot

    svg = dot.pipe(format="svg")
    png_graph = dot.copy()
    png_graph.attr("graph", dpi=PNG_DPI)
    png = png_graph.pipe(format="png")
    width, height = _png_pixels(png)
    if max(width, height) > MAX_PNG_SIDE:                       # Huge diagram: lower the resolution.
        png_graph.attr("graph", dpi="72")
        png = png_graph.pipe(format="png")

    with open(base + ".svg", "wb") as handle:
        handle.write(svg)
    with open(base + ".png", "wb") as handle:
        handle.write(png)
    description = spec.description + (" " + " ".join(spec.notes) if spec.notes else "")
    return {
        "diagram_name": spec.name,
        "diagram_type": spec.kind,
        "image_path": base + ".png",
        "svg_path": base + ".svg",
        "description": description,
        "node_count": spec.graph.node_count,
        "edge_count": spec.graph.edge_count,
    }


def _check_graphviz() -> None:
    try:
        graphviz.version()
    except graphviz.ExecutableNotFound as exc:
        raise GraphvizNotInstalledError(
            "Graphviz is not installed or the 'dot' command is not on the PATH. Install it "
            "(Debian/Ubuntu: apt install graphviz, macOS: brew install graphviz, Windows: winget install graphviz) and restart the app."
        ) from exc
    except (graphviz.CalledProcessError, OSError) as exc:
        raise FlowchartError(f"Graphviz could not be started: {exc}") from exc


def generate_flowcharts(analysis_data: dict[str, Any], output_dir: str) -> list[dict[str, Any]]:
    """
    Creates the diagrams for a project from its analysis data.

    Args:
        analysis_data: Result of code_analyzer.analyze_project.
        output_dir: Directory for the output; files go into its "diagrams" subfolder.

    Returns:
        A list of dictionaries (diagram_name, diagram_type, image_path, svg_path, description,
        node_count, edge_count), ordered from the overview to the details. An analysis without
        modules gives an empty list.

    Raises:
        GraphvizNotInstalledError if `dot` is missing; FlowchartError if diagrams were planned but
        none could be rendered. A single diagram that fails is skipped and logged.
    """
    if not isinstance(analysis_data, dict):
        raise FlowchartError("analysis_data must be the dictionary returned by code_analyzer.analyze_project.")
    builder = _Builder(analysis_data)
    if not builder.modules:
        return []
    _check_graphviz()
    directory = Utils.ensure_directory(os.path.join(output_dir, "diagrams"))

    specs: list[_Spec] = []
    for label, build in (
        ("architecture", builder.architecture), ("dependencies", builder.dependencies), ("execution flow", builder.execution),
        ("class diagrams", builder.class_diagrams), ("data flow", builder.data_flow), ("function flowcharts", builder.function_flows),
    ):
        try:
            specs.extend(build())
        except Exception:  # noqa: BLE001 - one broken builder must not cost the other diagrams.
            logger.exception("Could not build the %s diagrams", label)
    specs = specs[:MAX_DIAGRAMS]

    results: list[dict[str, Any]] = []
    failures: list[str] = []
    for spec in specs:
        try:
            results.append(_render(spec, directory, len(results) + 1))
        except graphviz.ExecutableNotFound as exc:
            raise GraphvizNotInstalledError("Graphviz stopped being available while drawing diagrams.") from exc
        except (graphviz.CalledProcessError, OSError, ValueError) as exc:
            stderr = getattr(exc, "stderr", None)
            detail = (stderr.decode("utf-8", "replace") if isinstance(stderr, bytes) else str(stderr or exc)).strip().splitlines()[-1:] or [str(exc)]
            logger.warning("Skipping diagram '%s': %s", spec.name, detail[0])
            failures.append(spec.name)
    if specs and not results:
        raise FlowchartError(f"None of the {len(specs)} planned diagrams could be rendered by Graphviz. See the log for details.")
    if failures:
        logger.warning("%d diagram(s) were skipped because Graphviz failed: %s", len(failures), ", ".join(failures))
    return results