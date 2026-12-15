from __future__ import annotations
import datetime as _dt
import os
import re
import textwrap
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any
from xml.sax.saxutils import escape as _xml_escape
from docx import Document as _DocxDocument
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as _canvas
from reportlab.platypus import (BaseDocTemplate, Frame, HRFlowable, Image as RLImage, KeepTogether, NextPageTemplate, PageBreak, PageTemplate, Paragraph, Preformatted, Spacer, Table as RLTable, TableStyle,)
from reportlab.platypus.tableofcontents import TableOfContents

import Utils

__all__ = ["DocumentGenerationError", "generate_document"]

logger = Utils.get_logger(__name__)


class DocumentGenerationError(RuntimeError):
    """Neither the DOCX nor the PDF file could be produced."""



MAX_MODULE_ROWS = 300
MAX_MODULE_DETAILS = 60
MAX_CLASS_ROWS = 200
MAX_CLASS_DETAILS = 60
MAX_FUNCTION_ROWS = 250
MAX_FUNCTION_DETAILS = 120
MAX_EDGE_ROWS = 120
MAX_TREE_LINES = 140
MAX_CELL_CHARS = 700

INK = "1F2A37"
ACCENT = "1F3A5F"
MUTED = "5F6B7A"
RULE = "C9D1DA"
CODE_BG = "EEF1F5"
ZEBRA = "F5F7FA"
DOCUMENT_TYPE = "Technical Design Document"

_BOLD_ON, _BOLD_OFF, _ITALIC_ON, _ITALIC_OFF = "\ue002", "\ue003", "\ue000", "\ue001"
_MARKERS = re.compile("[\ue000-\ue003]")
_XML_ILLEGAL = re.compile("[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")
_TOKEN = re.compile(r"(`[^`\n]+`)|(\ue002.*?\ue003)|(\ue000.*?\ue001)", re.DOTALL)
_ID_PATTERN = re.compile(r"(?<![\w`.])([A-Za-z_][\w.]*:[A-Za-z_][\w.#~]*(?:\(\))?)(?![\w`])")

def _clean(value: Any, limit: int | None = None) -> str:
    """Printable single text with markers and XML-illegal characters removed."""
    text = "" if value is None else str(value)
    text = _MARKERS.sub("", _XML_ILLEGAL.sub("", text)).replace("\r\n", "\n").replace("\r", "\n")
    text = text.strip()
    return Utils.truncate_text(text, limit) if limit else text


def _inline(value: Any, limit: int | None = None) -> str:
    """Single-line text (newlines become spaces)."""
    return " ".join(_clean(value, limit).split())


def B(text: Any) -> str:  # noqa: N802 - tiny markup helpers
    return f"{_BOLD_ON}{_inline(text)}{_BOLD_OFF}"


def I(text: Any) -> str:  # noqa: N802,E743
    return f"{_ITALIC_ON}{_inline(text)}{_ITALIC_OFF}"


def C(text: Any) -> str:  # noqa: N802
    return "`" + _inline(text).replace("`", "'") + "`"


def _runs(text: str) -> list[tuple[str, str]]:
    """Splits marked-up text into (text, style) runs; style is '', 'code', 'bold' or 'italic'."""
    runs: list[tuple[str, str]] = []
    position = 0
    for match in _TOKEN.finditer(text):
        if match.start() > position:
            runs.append((text[position:match.start()], ""))
        token = match.group(0)
        runs.append((token[1:-1], "code" if token[0] == "`" else "bold" if token[0] == _BOLD_ON else "italic"))
        position = match.end()
    if position < len(text):
        runs.append((text[position:], ""))
    return runs


def _plain(text: str) -> str:
    return "".join(part for part, _ in _runs(text))


def _paragraphs(value: Any) -> list[str]:
    text = _clean(value)
    return [" ".join(chunk.split()) for chunk in re.split(r"\n\s*\n", text) if chunk.strip()]


def _first_line(value: Any, limit: int = 140) -> str:
    for line in _clean(value).splitlines():
        if line.strip():
            return _inline(line, limit)
    return ""


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [item for item in _list(value) if isinstance(item, dict)]


def _strings(value: Any, limit: int | None = None) -> list[str]:
    return [text for text in (_inline(item, limit) for item in _list(value)) if text]


def _number(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return "-"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.1f}"
    return _inline(value) or "-"


def _confidence(value: Any) -> str:
    return " " + I("(low confidence)") if str(value).lower() == "low" else ""

@dataclass
class Heading:
    level: int
    text: str
    key: str
    page_break: bool = False


@dataclass
class Para:
    text: str
    style: str = "body"        # body | note | small


@dataclass
class Bullets:
    items: list[str]
    ordered: bool = False


@dataclass
class Table:
    headers: list[str]
    rows: list[list[str]]
    weights: list[float]


@dataclass
class KeyValues:
    rows: list[tuple[str, str]]


@dataclass
class Code:
    text: str


@dataclass
class Figure:
    path: str
    caption: str
    description: str = ""


@dataclass
class Model:
    title: str
    subtitle: str
    meta: list[tuple[str, str]]
    blocks: list[Any] = field(default_factory=list)
    headings: list[Heading] = field(default_factory=list)

_DIAGRAM_SECTIONS = {
    "architecture": "architecture", "class_diagram": "classes", "dependencies": "dependencies",
    "execution_flow": "execution", "function_flow": "execution", "data_flow": "data_flow",
}


class _Composer:
    """Turns the three inputs into the document model. Every section tolerates missing data."""

    def __init__(self, project: str, analysis: dict[str, Any], ai: dict[str, Any], diagrams: list[dict[str, Any]], warnings: list[str]) -> None:
        self.project = _inline(project) or "Project"
        self.a = analysis
        self.ai = ai
        self.warnings = warnings
        self.blocks: list[Any] = []
        self.headings: list[Heading] = []
        self._h1 = self._h2 = self._figure_number = 0
        self.stats = analysis.get("analysis_statistics") if isinstance(analysis.get("analysis_statistics"), dict) else {}
        self.modules = {m["name"]: m for m in _dicts(analysis.get("modules")) if m.get("name")}
        self.functions = {f["id"]: f for f in _dicts(analysis.get("functions")) if f.get("id")}
        self.classes = {c["id"]: c for c in _dicts(analysis.get("classes")) if c.get("id")}
        self.internal = analysis.get("internal_dependencies") if isinstance(analysis.get("internal_dependencies"), dict) else {}
        self.external = analysis.get("external_dependencies") if isinstance(analysis.get("external_dependencies"), dict) else {}
        self.metadata = ai.get("generation_metadata") if isinstance(ai.get("generation_metadata"), dict) else {}
        self.diagrams: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for diagram in diagrams:
            self.diagrams[_DIAGRAM_SECTIONS.get(diagram["type"], "other")].append(diagram)
        names = sorted(self.modules, key=len, reverse=True)[:600]
        self._module_pattern = re.compile(r"(?<![\w`.])(" + "|".join(re.escape(n) for n in names if len(n) > 2 and ("." in n or "_" in n)) + r")(?![\w`])") if any(("." in n or "_" in n) and len(n) > 2 for n in names) else None

    # -- primitives ------------------------------------------------------------------ #

    def auto(self, value: Any, limit: int | None = None) -> str:
        """Text with project identifiers (ids and module names) set as code."""
        text = _inline(value, limit)
        text = _ID_PATTERN.sub(lambda m: C(m.group(1)), text)
        return self._module_pattern.sub(lambda m: C(m.group(1)), text) if self._module_pattern else text

    def h1(self, title: str) -> None:
        self._h1 += 1
        self._h2 = 0
        heading = Heading(1, f"{self._h1}. {title}", f"sec{self._h1}", page_break=True)
        self.headings.append(heading)
        self.blocks.append(heading)

    def h2(self, title: str) -> None:
        self._h2 += 1
        heading = Heading(2, f"{self._h1}.{self._h2} {_inline(title, 90)}", f"sec{self._h1}_{self._h2}")
        self.headings.append(heading)
        self.blocks.append(heading)

    def h3(self, title: str) -> None:
        self.blocks.append(Heading(3, _inline(title, 110), ""))

    def p(self, text: Any, style: str = "body") -> None:
        for paragraph in (_paragraphs(text) if style == "body" else [_inline(text)]):
            self.blocks.append(Para(self.auto(paragraph) if style == "body" else paragraph, style))

    def raw(self, markup: str, style: str = "body") -> None:
        if markup.strip():
            self.blocks.append(Para(markup, style))

    def note(self, text: str) -> None:
        self.blocks.append(Para(I(text), "note"))

    def bullets(self, items: list[Any], limit: int | None = None) -> None:
        cleaned = [self.auto(i, limit) for i in items if _inline(i)]
        if cleaned:
            self.blocks.append(Bullets(cleaned))

    def numbered(self, items: list[str]) -> None:
        if items:
            self.blocks.append(Bullets(items, ordered=True))

    def table(self, headers: list[str], rows: list[list[Any]], weights: list[float], *, code: tuple[int, ...] = (), shown_of: tuple[int, int] | None = None) -> None:
        if not rows:
            return
        cooked = []
        for row in rows:
            cells = []
            for index, cell in enumerate(row):
                text = _inline(cell, MAX_CELL_CHARS) if _plain(str(cell)) == str(cell) else _clean(cell, MAX_CELL_CHARS)
                cells.append(C(text) if index in code and text and text != "-" else self.auto(text))
            cooked.append(cells)
        self.blocks.append(Table(headers, cooked, weights))
        if shown_of and shown_of[1] > shown_of[0]:
            self.note(f"Showing {shown_of[0]:,} of {shown_of[1]:,} entries.")

    def kv(self, rows: list[tuple[str, Any]]) -> None:
        cooked = [(label, self.auto(value)) for label, value in rows if _inline(value) not in ("", "-")]
        if cooked:
            self.blocks.append(KeyValues(cooked))

    def code(self, text: str) -> None:
        if text.strip():
            self.blocks.append(Code(text.rstrip()))

    def figures(self, section: str) -> None:
        for diagram in self.diagrams.pop(section, []):
            self._figure_number += 1
            caption = f"Figure {self._figure_number}. {diagram['name']}"
            self.blocks.append(Figure(diagram["path"], caption, diagram["description"]))

    def source_note(self, section: dict[str, Any], what: str) -> None:
        if not section:
            self.note(f"No AI-written {what} is available; the content below is derived from static analysis.")
        elif section.get("source") == "ast_only":
            self.note(f"The {what} was not written by the AI model; it is derived from static analysis only.")

    def uncertainties(self, section: dict[str, Any], label: str = "Uncertainties") -> None:
        items = _strings(section.get("uncertainties"), 260)
        if items:
            self.p(B(label), "small")
            self.bullets([I(i) for i in items])

    # -- sections ---------------------------------------------------------------------- #

    def overview(self) -> None:
        self.h1("Project overview")
        ov = self.ai.get("project_overview") if isinstance(self.ai.get("project_overview"), dict) else {}
        self.source_note(ov, "overview")
        self.p(ov.get("purpose") or f"{self.project} is a Python project made of {len(self.modules)} analyzed modules.")
        if _inline(ov.get("scope")):
            self.p(B("Scope. ") + self.auto(ov["scope"]), "body")
        if _strings(ov.get("key_capabilities")):
            self.h3("Key capabilities")
            self.bullets(_strings(ov["key_capabilities"]), 220)
        components = _dicts(ov.get("main_components"))
        if components:
            self.h3("Main components")
            self.table(["Component", "Description"], [[c.get("name"), c.get("description")] for c in components], [1, 3], code=(0,))
        if _inline(ov.get("how_it_runs")):
            self.h3("How the application runs")
            self.p(ov["how_it_runs"])
        self.h3("Project at a glance")
        s = self.stats
        self.kv([
            ("Python files analyzed", _number(s.get("files_analyzed", len(self.modules)))), ("Lines of code", _number(s.get("code_lines"))),
            ("Total lines", _number(s.get("total_lines"))), ("Packages", _number(s.get("packages"))),
            ("Classes", _number(s.get("classes", len(self.classes)))), ("Functions and methods", _number(s.get("functions_total", len(self.functions)))),
            ("Async functions", _number(s.get("async_functions"))), ("Third-party packages", _number(s.get("third_party_packages"))),
            ("Entry points", _number(s.get("entry_points"))), ("Docstring coverage", f"{_number(s.get('docstring_coverage_percent'))}%" if "docstring_coverage_percent" in s else "-"),
        ])
        self.uncertainties(ov)

    def tech_stack(self) -> None:
        self.h1("Technology stack")
        roles: dict[str, str] = {}
        ov = self.ai.get("project_overview") if isinstance(self.ai.get("project_overview"), dict) else {}
        for item in _dicts(ov.get("technology_stack")):
            roles.setdefault(_inline(item.get("name")).lower(), _inline(item.get("role"), 200))
        dep = self.ai.get("dependency_explanation") if isinstance(self.ai.get("dependency_explanation"), dict) else {}
        for item in _dicts(dep.get("external_dependencies")):
            roles.setdefault(_inline(item.get("name")).lower(), _inline(item.get("role"), 200))
        arch = self.ai.get("architecture_description") if isinstance(self.ai.get("architecture_description"), dict) else {}
        for item in _dicts(arch.get("external_integrations")):
            roles.setdefault(_inline(item.get("name")).lower(), _inline(item.get("purpose"), 200))
        third_party = _dicts(self.external.get("third_party"))
        stdlib = _dicts(self.external.get("standard_library"))
        self.p("The project is written in Python. The libraries below are taken from the import statements found by static analysis; roles are added only where the analysis could determine them.")
        if third_party:
            self.h3("Third-party libraries")
            self.table(["Library", "Imports", "Modules", "Role"],
                       [[d["name"], d.get("import_count"), d.get("module_count"), roles.get(str(d["name"]).lower(), "-")] for d in third_party[:80]],
                       [1.5, 0.8, 0.8, 3.6], code=(0,), shown_of=(min(80, len(third_party)), len(third_party)))
        else:
            self.note("No third-party libraries were found in the analyzed imports.")
        if stdlib:
            self.h3("Standard library modules")
            self.p(", ".join(C(d["name"]) for d in stdlib[:70]) + (f" and {len(stdlib) - 70} more." if len(stdlib) > 70 else ""))

    def _tree_lines(self) -> list[str]:
        root = (self.a.get("project_structure") or {}).get("tree")
        if not isinstance(root, dict):
            return []
        lines = [_inline(root.get("name"), 60) + "/"]

        def walk(node: dict[str, Any], prefix: str, depth: int) -> None:
            children = _dicts(node.get("children"))
            files = [c for c in children if c.get("type") == "file"]
            dirs = [c for c in children if c.get("type") == "directory"]
            visible = dirs + files[:12]
            hidden = len(files) - 12
            for index, child in enumerate(visible):
                last = index == len(visible) - 1 and hidden <= 0
                if len(lines) >= MAX_TREE_LINES:
                    return
                is_dir = child.get("type") == "directory"
                label = _inline(child.get("name"), 60) + ("/" if is_dir else (f"  ({child.get('lines', 0):,} lines)" if child.get("lines") else ""))
                lines.append(f"{prefix}{'`-- ' if last else '+-- '}{label}")
                if is_dir:
                    if depth >= 5:
                        lines.append(f"{prefix}{'    ' if last else '|   '}`-- ...")
                    else:
                        walk(child, prefix + ("    " if last else "|   "), depth + 1)
            if hidden > 0 and len(lines) < MAX_TREE_LINES:
                lines.append(f"{prefix}`-- ... {hidden} more file(s)")

        walk(root, "", 1)
        if len(lines) >= MAX_TREE_LINES:
            lines.append("... (listing shortened)")
        return lines

    def _group(self, module: dict[str, Any]) -> str:
        parts = str(module.get("path", "")).split("/")[:-1]
        return parts[0] if parts else "(project root)"

    def structure(self) -> None:
        self.h1("Project structure")
        tree = self._tree_lines()
        if tree:
            self.p("The folder layout of the analyzed Python files. Line counts are shown for each file.")
            self.code("\n".join(tree))
        else:
            self.note("No folder structure information is available.")
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for module in self.modules.values():
            groups[self._group(module)].append(module)
        if len(groups) > 1:
            self.h3("Packages")
            rows = [[g, len(ms), sum(m.get("line_count", 0) for m in ms), sum(len(m.get("classes", [])) for m in ms), sum(len(m.get("functions", [])) for m in ms)]
                    for g, ms in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))]
            self.table(["Package", "Modules", "Lines", "Classes", "Functions"], [[_number(c) if i else c for i, c in enumerate(r)] for r in rows[:60]],
                       [2.4, 1, 1, 1, 1], code=(0,), shown_of=(min(60, len(rows)), len(rows)))

    def architecture(self) -> None:
        self.h1("System architecture")
        arch = self.ai.get("architecture_description") if isinstance(self.ai.get("architecture_description"), dict) else {}
        self.source_note(arch, "architecture description")
        if _inline(arch.get("summary")):
            self.p(arch["summary"])
        else:
            self.p(f"The project consists of {len(self.modules)} analyzed modules, {len(self.classes)} classes and {len(self.functions)} functions.")
        style = arch.get("architecture_style") if isinstance(arch.get("architecture_style"), dict) else {}
        if _inline(style.get("label")):
            self.raw(B("Architectural style: ") + self.auto(style["label"]) + _confidence(style.get("confidence")))
            if _inline(style.get("justification")):
                self.p(style["justification"])
        self.figures("architecture")
        components = _dicts(arch.get("components"))
        if components:
            self.h2("Components")
            self.table(["Component", "Responsibility", "Modules"],
                       [[c.get("name"), _inline(c.get("responsibility")) + ("" if str(c.get("confidence")).lower() != "low" else " (low confidence)"),
                         ", ".join(_strings(c.get("modules"))[:8])] for c in components], [1.4, 3, 2])
        layers = _dicts(arch.get("layers"))
        if layers:
            self.h2("Layers")
            self.table(["Layer", "Description", "Components"], [[l.get("name"), l.get("description"), ", ".join(_strings(l.get("components")))] for l in layers], [1.2, 3, 2])
        integrations = _dicts(arch.get("external_integrations"))
        if integrations:
            self.h2("External integrations")
            self.table(["Integration", "Purpose"], [[i.get("name"), _inline(i.get("purpose")) + (" (low confidence)" if str(i.get("confidence")).lower() == "low" else "")] for i in integrations], [1.5, 4], code=(0,))
        patterns = _dicts(arch.get("design_patterns"))
        if patterns:
            self.h2("Design patterns")
            self.table(["Pattern", "Evidence", "Confidence"], [[p.get("pattern"), p.get("evidence"), p.get("confidence")] for p in patterns], [1.5, 4, 1])
        if _strings(arch.get("strengths")):
            self.h2("Structural strengths")
            self.bullets(_strings(arch["strengths"]), 260)
        self.uncertainties(arch)
        if not any(self.diagrams.values()):
            self.note("No diagrams were generated for this project.")

    def _module_rows(self) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
        docs = {d.get("module"): d for d in _dicts(self.ai.get("module_documentation"))}
        names = sorted(set(self.modules) | {n for n in docs if n})
        return [(n, self.modules.get(n, {}), docs.get(n, {})) for n in names]

    def modules_section(self) -> None:
        self.h1("Module descriptions")
        rows = self._module_rows()
        if not rows:
            self.note("No module information is available.")
            return
        self.p(f"The project has {len(rows)} analyzed modules. The table lists them all; detailed descriptions follow for the most significant ones.")
        table_rows = []
        for name, module, doc in rows[:MAX_MODULE_ROWS]:
            facts = doc.get("facts") if isinstance(doc.get("facts"), dict) else {}
            table_rows.append([name, module.get("path") or facts.get("path"), _number(module.get("line_count", facts.get("line_count"))),
                               _number(len(module.get("classes", facts.get("classes", [])))), _number(len(module.get("functions", facts.get("functions", [])))),
                               _inline(doc.get("purpose"), 160) or _first_line(module.get("docstring"), 160) or "-"])
        self.table(["Module", "Path", "Lines", "Cls", "Fn", "Purpose"], table_rows, [1.7, 1.7, 0.6, 0.4, 0.4, 3], code=(0,), shown_of=(len(table_rows), len(rows)))

        detailed = [r for r in rows if r[2].get("source") == "ai"]
        detailed.sort(key=lambda r: (-r[1].get("line_count", 0), r[0]))
        shown = sorted(detailed[:MAX_MODULE_DETAILS], key=lambda r: r[0])
        for name, module, doc in shown:
            self.h2(name)
            self.raw(B("File: ") + C(module.get("path") or "-") + "    " + B("Lines: ") + _number(module.get("line_count")) + _confidence(doc.get("confidence")), "small")
            if _inline(doc.get("purpose")):
                self.p(doc["purpose"])
            if _strings(doc.get("responsibilities")):
                self.p(B("Responsibilities"), "small")
                self.bullets(_strings(doc["responsibilities"]), 240)
            components = _dicts(doc.get("key_components"))
            if components:
                self.table(["Element", "Role"], [[str(c.get("id", "")).split(":", 1)[-1], c.get("role")] for c in components], [2, 4], code=(0,))
            operations = _dicts(doc.get("data_processing"))
            if operations:
                self.p(B("Data processing"), "small")
                self.bullets([f"{_inline(o.get('operation'))}" + (f" ({I(_inline(o.get('evidence'), 140))})" if _inline(o.get("evidence")) else "") for o in operations], 280)
            libraries = _dicts(doc.get("external_libraries"))
            if libraries:
                self.table(["Library", "Used for"], [[l.get("name"), l.get("purpose")] for l in libraries], [1.5, 4.5], code=(0,))
            related = _dicts(doc.get("project_relationships"))
            if related:
                self.table(["Related module", "Relationship", "Certainty"], [[r.get("module"), r.get("relationship"), r.get("certainty")] for r in related], [1.8, 3.5, 0.9], code=(0,))
            if _inline(doc.get("error_handling")):
                self.raw(B("Error handling. ") + self.auto(doc["error_handling"]))
            if _strings(doc.get("observations")):
                self.bullets(_strings(doc["observations"]), 260)
            self.uncertainties(doc, "Open questions")
        if len(detailed) > MAX_MODULE_DETAILS:
            self.note(f"Detailed descriptions are shown for {MAX_MODULE_DETAILS} of {len(detailed)} analyzed modules (the largest ones).")
        elif not detailed:
            self.note("No AI-written module descriptions are available; the table above lists the facts found by static analysis.")

    def classes_section(self) -> None:
        self.h1("Class documentation")
        docs = _dicts(self.ai.get("class_documentation"))
        if not docs and self.classes:
            docs = [{"id": c["id"], "name": c.get("name"), "module": c.get("module"), "methods": c.get("methods", []), "bases": c.get("bases", []),
                     "line_start": c.get("line_start"), "summary": _first_line(c.get("docstring")), "source": "ast_only"} for c in self.classes.values()]
        if not docs:
            self.note("No classes were found in the analyzed code.")
            return
        self.p(f"{len(self.classes) or len(docs)} classes were found. Relationships come from class bases and call analysis.")
        self.figures("classes")
        rows = [[d.get("qualified_name") or d.get("name"), d.get("module"), ", ".join(_inline(b.get("expression") if isinstance(b, dict) else b) for b in _list(d.get("bases")))[:80] or "-",
                 _number(len(_list(d.get("methods")))), _inline(d.get("summary"), 150) or "-"] for d in docs[:MAX_CLASS_ROWS]]
        self.table(["Class", "Module", "Bases", "Methods", "Summary"], rows, [1.6, 1.5, 1.4, 0.7, 3], code=(0, 1), shown_of=(len(rows), len(docs)))
        detailed = [d for d in docs if d.get("source") == "ai"][:MAX_CLASS_DETAILS]
        by_module: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for d in detailed:
            by_module[str(d.get("module", ""))].append(d)
        for module, items in sorted(by_module.items()):
            self.h2(f"Classes in {module}")
            for d in items:
                self.h3(d.get("qualified_name") or d.get("name") or d.get("id"))
                bases = ", ".join(C(b.get("expression")) for b in _dicts(d.get("bases")) if b.get("expression"))
                self.raw(B("Defined at: ") + C(f"{d.get('file', '')}:{d.get('line_start', '')}") + (("    " + B("Bases: ") + bases) if bases else "") + _confidence(d.get("confidence")), "small")
                if _inline(d.get("summary")):
                    self.p(d["summary"])
                if _inline(d.get("responsibility")):
                    self.p(d["responsibility"])
                if _inline(d.get("inheritance")):
                    self.raw(B("Inheritance. ") + self.auto(d["inheritance"]))
                methods = _dicts(d.get("key_methods"))
                if methods:
                    self.table(["Method", "Role"], [[str(m.get("id", "")).split(":", 1)[-1], m.get("role")] for m in methods], [2, 4], code=(0,))
                attributes = _dicts(d.get("attributes"))
                if attributes:
                    self.table(["Attribute", "Description"], [[a.get("name"), a.get("description")] for a in attributes], [2, 4], code=(0,))
                collaborators = _dicts(d.get("collaborators"))
                if collaborators:
                    self.table(["Collaborator", "Relationship", "Certainty"], [[str(c.get("id", "")), c.get("relationship"), c.get("certainty")] for c in collaborators], [2.2, 3.2, 0.9], code=(0,))
                if _strings(d.get("design_patterns")):
                    self.raw(B("Patterns: ") + ", ".join(_strings(d["design_patterns"])))
                self.uncertainties(d, "Open questions")
        if not detailed:
            self.note("No AI-written class descriptions are available; the table above lists the facts found by static analysis.")

    def functions_section(self) -> None:
        self.h1("Function documentation")
        docs = _dicts(self.ai.get("function_documentation"))
        if not docs and self.functions:
            docs = [{"id": f["id"], "name": f.get("name"), "qualified_name": f.get("qualified_name"), "module": f.get("module"), "signature": f.get("signature"),
                     "line_start": f.get("line_start"), "cyclomatic_complexity": f.get("cyclomatic_complexity"), "summary": _first_line(f.get("docstring")), "source": "ast_only"}
                    for f in self.functions.values() if not str(f.get("name", "")).startswith("_")][:MAX_FUNCTION_ROWS]
        if not docs:
            self.note("No functions were found in the analyzed code.")
            return
        explained = [d for d in docs if d.get("source") == "ai"]
        self.p(f"The project defines {len(self.functions) or len(docs):,} functions and methods. {len(explained)} of the most important ones are explained in detail below; "
               "the table lists the documented functions with their facts from static analysis.")
        ranked = sorted(docs, key=lambda d: (d.get("source") != "ai", -(d.get("cyclomatic_complexity") or 0), str(d.get("id"))))[:MAX_FUNCTION_ROWS]
        rows = [[d.get("qualified_name") or d.get("name"), d.get("module"), _number(d.get("line_start")), _number(d.get("cyclomatic_complexity")), _inline(d.get("summary"), 140) or "-"] for d in ranked]
        self.table(["Function", "Module", "Line", "CC", "Summary"], rows, [1.7, 1.5, 0.5, 0.4, 3.2], code=(0, 1), shown_of=(len(rows), len(docs)))
        self.note("CC is the cyclomatic complexity: the number of independent decision paths through the function.")
        detailed = sorted(explained[:MAX_FUNCTION_DETAILS], key=lambda d: (str(d.get("module")), d.get("line_start") or 0))
        by_module: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for d in detailed:
            by_module[str(d.get("module", ""))].append(d)
        for module, items in sorted(by_module.items()):
            self.h2(f"Functions in {module}")
            for d in items:
                self.h3((d.get("qualified_name") or d.get("name") or d.get("id")) + "()")
                self.raw(B("Defined at: ") + C(f"{d.get('file', '')}:{d.get('line_start', '')}") + "    " + B("Complexity: ") + _number(d.get("cyclomatic_complexity"))
                         + ("    " + B("async") if d.get("is_async") else "") + _confidence(d.get("confidence")), "small")
                if _inline(d.get("signature")):
                    self.code("\n".join(textwrap.wrap(_clean(d["signature"]), 92, subsequent_indent="    ", break_long_words=False)) or _clean(d["signature"]))
                if _inline(d.get("summary")):
                    self.p(d["summary"])
                if _inline(d.get("purpose")) and _inline(d.get("purpose")) != _inline(d.get("summary")):
                    self.p(d["purpose"])
                params = _dicts(d.get("parameters"))
                if params:
                    self.table(["Parameter", "Description"], [[p.get("name"), p.get("description")] for p in params], [1.6, 4.4], code=(0,))
                if _inline(d.get("returns")):
                    self.raw(B("Returns. ") + self.auto(d["returns"]))
                if _strings(d.get("side_effects")):
                    self.p(B("Side effects"), "small")
                    self.bullets(_strings(d["side_effects"]), 240)
                calls = _dicts(d.get("calls"))
                if calls:
                    self.table(["Calls", "Purpose", "Certainty"], [[str(c.get("target", "")).split(":", 1)[-1], c.get("description"), c.get("certainty")] for c in calls], [2, 3.5, 0.9], code=(0,))
                if _strings(d.get("data_processing")):
                    self.p(B("Data processing"), "small")
                    self.bullets(_strings(d["data_processing"]), 240)
                raised, handled = _strings(d.get("exceptions_raised"), 200), _strings(d.get("exceptions_handled"), 200)
                if raised:
                    self.raw(B("Raises: ") + "; ".join(raised))
                if handled:
                    self.raw(B("Handles: ") + "; ".join(handled))
                if _strings(d.get("notes")):
                    self.bullets(_strings(d["notes"]), 240)
                self.uncertainties(d, "Open questions")
        if not explained:
            self.note("No AI-written function descriptions are available.")
        elif len(explained) > MAX_FUNCTION_DETAILS:
            self.note(f"Detailed descriptions are shown for {MAX_FUNCTION_DETAILS} of {len(explained)} explained functions.")

    def dependencies(self) -> None:
        self.h1("Module dependencies")
        dep = self.ai.get("dependency_explanation") if isinstance(self.ai.get("dependency_explanation"), dict) else {}
        self.source_note(dep, "dependency explanation")
        edges = _dicts(self.internal.get("edges"))
        if _inline(dep.get("summary")):
            self.p(dep["summary"])
        else:
            self.p(f"The analysis found {len(edges)} import relationships between the {len(self.modules)} modules.")
        self.figures("dependencies")
        groups = _dicts(dep.get("dependency_groups"))
        if groups:
            self.h2("Dependency groups")
            self.table(["Group", "Modules", "Description"], [[g.get("name"), ", ".join(_strings(g.get("modules"))[:10]), g.get("description")] for g in groups], [1.3, 2.4, 2.6])
        key = _dicts(dep.get("key_dependencies"))
        if key:
            self.h2("Key dependencies")
            self.table(["From", "To", "Relationship", "Certainty"], [[d.get("source"), d.get("target"), d.get("relationship"), d.get("certainty")] for d in key], [1.5, 1.5, 3, 0.9], code=(0, 1))
        cycles = _dicts(self.internal.get("circular_dependencies"))
        self.h2("Circular dependencies")
        if cycles:
            explained = {tuple(sorted(_strings(c.get("modules")))): c for c in _dicts(dep.get("circular_dependencies"))}
            rows = []
            for cycle in cycles[:20]:
                modules = tuple(sorted(cycle.get("modules", [])))
                extra = explained.get(modules, {})
                rows.append([" -> ".join(cycle.get("cycle_path") or modules), "Import time" if cycle.get("import_time") else "Deferred", extra.get("explanation") or "-"])
            self.table(["Cycle", "When", "Explanation"], rows, [3, 0.9, 3], code=(0,))
        else:
            self.p("No circular imports were detected.")
        if _strings(dep.get("coupling_observations")):
            self.h2("Coupling observations")
            self.bullets(_strings(dep["coupling_observations"]), 260)
        relations = dep.get("function_relationships") if isinstance(dep.get("function_relationships"), dict) else {}
        if _inline(relations.get("summary")) or _dicts(relations.get("key_call_chains")):
            self.h2("Function relationships")
            if _inline(relations.get("summary")):
                self.p(relations["summary"])
            chains = _dicts(relations.get("key_call_chains"))
            if chains:
                self.table(["Call chain", "What it accomplishes"], [[" -> ".join(str(c).split(":", 1)[-1] for c in _list(ch.get("chain"))), ch.get("description")] for ch in chains], [3, 3], code=(0,))
        if edges:
            self.h2("Import relationships")
            ordered = sorted(edges, key=lambda e: (e.get("kind") != "import_time", str(e.get("source")), str(e.get("target"))))
            self.table(["Importing module", "Imported module", "Kind", "Count"], [[e.get("source"), e.get("target"), str(e.get("kind", "")).replace("_", " "), _number(e.get("count"))] for e in ordered[:MAX_EDGE_ROWS]],
                       [2, 2, 1.1, 0.6], code=(0, 1), shown_of=(min(MAX_EDGE_ROWS, len(ordered)), len(ordered)))
            self.note("Import time: the import runs when the module loads. Lazy: inside a function. Type checking: only for type hints.")
        self.uncertainties(dep)

    def execution(self) -> None:
        self.h1("Execution flow")
        flow = self.ai.get("execution_flow") if isinstance(self.ai.get("execution_flow"), dict) else {}
        self.source_note(flow, "execution-flow description")
        entries = _dicts(self.a.get("execution_entry_points"))
        if _inline(flow.get("summary")):
            self.p(flow["summary"])
        elif not entries:
            self.p("No execution entry point was detected by static analysis.")
        if entries:
            self.h2("Entry points")
            self.table(["Type", "Module", "Line", "Description"], [[str(e.get("type", "")).replace("_", " "), e.get("module"), _number(e.get("line")), e.get("description")] for e in entries[:30]],
                       [1.2, 1.6, 0.5, 3.6], code=(1,), shown_of=(min(30, len(entries)), len(entries)))
        figures_before = len(self.blocks)
        self.figures("execution")
        if len(self.blocks) > figures_before and self.headings and self.headings[-1].level == 1 and False:
            pass
        for entry in _dicts(flow.get("entry_points")):
            steps = sorted(_dicts(entry.get("steps")), key=lambda s: s.get("order") or 0)
            if not steps and not _inline(entry.get("description")):
                continue
            self.h2(f"Walkthrough: {str(entry.get('id', '')).split(':', 1)[-1] or entry.get('type', 'entry point')}")
            if _inline(entry.get("description")):
                self.p(entry["description"])
            self.numbered([self.auto(_inline(s.get("description"), 260) + ("" if s.get("certainty") == "confirmed" else f" ({s.get('certainty', 'unknown')})")) for s in steps])
        if _strings(flow.get("runtime_notes")):
            self.h2("Runtime notes")
            self.bullets(_strings(flow["runtime_notes"]), 260)
        if _strings(flow.get("uncertain_links")):
            self.h2("Links that cannot be followed statically")
            self.bullets(_strings(flow["uncertain_links"]), 260)

    def data_flow(self) -> None:
        self.h1("Data flow")
        arch = self.ai.get("architecture_description") if isinstance(self.ai.get("architecture_description"), dict) else {}
        obs = self.ai.get("technical_observations") if isinstance(self.ai.get("technical_observations"), dict) else {}
        shown = False
        if _inline(arch.get("data_flow")):
            self.p(arch["data_flow"])
            shown = True
        self.figures("data_flow")
        operations = _dicts(obs.get("data_processing_operations"))
        if operations:
            self.h2("Data-processing operations")
            self.table(["Operation", "Description", "Where"], [[o.get("operation"), _inline(o.get("description")) + (" (low confidence)" if str(o.get("confidence")).lower() == "low" else ""),
                                                                 ", ".join(str(i).split(":", 1)[-1] for i in _list(o.get("locations"))[:5])] for o in operations], [1.5, 3.4, 2], code=(2,))
            shown = True
        module_ops = []
        for _, module, doc in self._module_rows():
            for op in _dicts(doc.get("data_processing")):
                module_ops.append([module.get("name") or doc.get("module"), op.get("operation"), op.get("confidence")])
        if module_ops:
            self.h2("Operations by module")
            self.table(["Module", "Operation", "Confidence"], module_ops[:60], [1.8, 4, 0.9], code=(0,), shown_of=(min(60, len(module_ops)), len(module_ops)))
            shown = True
        if not shown:
            self.note("No data-flow information is available. Data-handling libraries, if any, are listed in the technology stack.")

    def exceptions(self) -> None:
        self.h1("Exception handling")
        err = self.ai.get("error_handling") if isinstance(self.ai.get("error_handling"), dict) else {}
        self.source_note(err, "exception-handling analysis")
        if _inline(err.get("summary")):
            self.p(err["summary"])
        if _inline(err.get("strategy")):
            self.raw(B("Strategy. ") + self.auto(err["strategy"]))
        tries = handlers = raises = 0
        for function in self.functions.values():
            eh = (function.get("control_flow") or {}).get("exception_handling") or {}
            tries += eh.get("try_blocks", 0)
            handlers += eh.get("except_handlers", 0)
            raises += eh.get("raise_statements", 0)
        self.h2("Facts from static analysis")
        self.kv([("try blocks in functions", _number(tries)), ("except handlers", _number(handlers)), ("raise statements", _number(raises)),
                 ("Custom exception classes", _number(sum(1 for c in self.classes.values() if "exception" in c.get("stereotypes", []))))])
        custom = [c for c in self.classes.values() if "exception" in c.get("stereotypes", [])]
        if custom:
            self.table(["Exception class", "Base classes", "Module"], [[c.get("qualified_name") or c.get("name"), ", ".join(_inline(b.get("expression")) for b in _dicts(c.get("bases"))) or "-", c.get("module")] for c in custom[:40]], [2, 2, 2], code=(0, 2))
        patterns = _dicts(err.get("patterns"))
        if patterns:
            self.h2("Handling patterns")
            self.table(["Pattern", "Description", "Where"], [[p.get("pattern"), _inline(p.get("description")) + (" (low confidence)" if str(p.get("confidence")).lower() == "low" else ""), ", ".join(str(i).split(":", 1)[-1] for i in _list(p.get("locations"))[:4])] for p in patterns], [1.5, 3.5, 2], code=(2,))
        for title, key, field_name in (("Exceptions raised", "exceptions_raised", "meaning"), ("Exceptions handled", "exceptions_handled", "handling")):
            items = _dicts(err.get(key))
            if items:
                self.h2(title)
                self.table(["Exception", "Where", title.split()[1].capitalize()], [[i.get("exception"), ", ".join(str(x).split(":", 1)[-1] for x in _list(i.get("where"))[:4]), i.get(field_name)] for i in items], [1.5, 2, 3], code=(0, 1))
        risks = _dicts(err.get("risks"))
        if risks:
            self.h2("Risks")
            self.table(["Severity", "Description", "Where"], [[r.get("severity"), r.get("description"), ", ".join(str(x).split(":", 1)[-1] for x in _list(r.get("locations"))[:4])] for r in risks], [0.9, 4, 2], code=(2,))
        self.uncertainties(err)

    def observations(self) -> None:
        self.h1("Technical observations")
        obs = self.ai.get("technical_observations") if isinstance(self.ai.get("technical_observations"), dict) else {}
        self.source_note(obs, "assessment")
        if _inline(obs.get("summary")):
            self.p(obs["summary"])
        s = self.stats
        self.h2("Metrics")
        self.kv([("Lines of code", _number(s.get("code_lines"))), ("Comment lines", _number(s.get("comment_lines"))), ("Average function length", f"{_number(s.get('average_function_lines'))} lines"),
                 ("Longest function", f"{_number(s.get('max_function_lines'))} lines"), ("Docstring coverage", f"{_number(s.get('docstring_coverage_percent'))}%"),
                 ("Return annotation coverage", f"{_number(s.get('return_annotation_coverage_percent'))}%"), ("Conditionals / loops", f"{_number(s.get('conditionals'))} / {_number(s.get('loops'))}"),
                 ("Call relationships resolved", f"{_number(s.get('internal_call_edges'))} internal, {_number(s.get('unresolved_call_edges'))} unresolved"),
                 ("Circular dependency groups", _number(s.get("circular_dependencies")))])
        for title, key in (("Most complex functions", "most_complex_functions"), ("Longest functions", "longest_functions")):
            items = _dicts(s.get(key))[:8]
            if items:
                self.h3(title)
                self.table(["Function", "File", "Lines", "CC"], [[str(i.get("id", "")).split(":", 1)[-1], i.get("file"), _number(i.get("line_count")), _number(i.get("cyclomatic_complexity"))] for i in items], [2.4, 2.4, 0.7, 0.6], code=(0, 1))
        if _strings(obs.get("strengths")):
            self.h2("Strengths")
            self.bullets(_strings(obs["strengths"]), 260)
        risks = _dicts(obs.get("risks"))
        if risks:
            self.h2("Risks")
            self.table(["Severity", "Risk", "Evidence"], [[r.get("severity"), r.get("description"), r.get("evidence")] for r in risks], [0.9, 3.2, 2.8])
        maint = obs.get("maintainability") if isinstance(obs.get("maintainability"), dict) else {}
        if _inline(maint.get("assessment")):
            self.h2("Maintainability")
            self.p(maint["assessment"])
            self.bullets(_strings(maint.get("evidence")), 240)
        recs = _dicts(obs.get("recommendations"))
        if recs:
            self.h2("Recommendations")
            self.table(["Priority", "Recommendation", "Rationale"], [[r.get("priority"), r.get("recommendation"), r.get("rationale")] for r in recs], [0.9, 3.2, 2.8])
        errors = _dicts(self.a.get("parsing_errors"))
        severe = [e for e in errors if e.get("severity") == "error"]
        if severe:
            self.h2("Files that could not be analyzed")
            self.table(["File", "Problem", "Line"], [[e.get("file"), f"{e.get('error_type')}: {_inline(e.get('message'), 160)}", _number(e.get("line"))] for e in severe[:25]], [2.2, 4, 0.6], code=(0,), shown_of=(min(25, len(severe)), len(severe)))
        self.uncertainties(obs)

    def conclusion(self) -> None:
        self.h1("Conclusion")
        con = self.ai.get("conclusion") if isinstance(self.ai.get("conclusion"), dict) else {}
        self.source_note(con, "conclusion")
        if _inline(con.get("summary")):
            self.p(con["summary"])
        else:
            self.p(f"This document describes {self.project}: {len(self.modules)} modules, {len(self.classes)} classes and {len(self.functions)} functions, analyzed statically.")
        if _strings(con.get("key_findings")):
            self.h2("Key findings")
            self.bullets(_strings(con["key_findings"]), 280)
        if _strings(con.get("limitations")):
            self.h2("Limitations of this analysis")
            self.bullets(_strings(con["limitations"]), 280)
        if _strings(con.get("suggested_next_steps")):
            self.h2("Suggested next steps")
            self.bullets(_strings(con["suggested_next_steps"]), 280)
        self.h2("About this document")
        usage = self.metadata.get("usage") if isinstance(self.metadata.get("usage"), dict) else {}
        self.kv([("Generated", _dt.datetime.now().strftime("%d %B %Y, %H:%M")), ("Analysis tool", f"Static analysis (analyzer {_inline(self.a.get('analyzer_version')) or 'n/a'})"),
                 ("AI model", self.metadata.get("model") or "not used"), ("AI requests", _number(usage.get("api_calls")) if usage else "-"),
                 ("Prompt version", self.metadata.get("prompt_version") or "-")])
        self.p("Facts such as names, line numbers, imports, calls and metrics come from static analysis of the source code. Descriptions, roles and assessments were written by an AI model from that evidence; "
               "statements marked as inferred or low confidence should be verified against the code.", "small")
        for warning in _strings(self.metadata.get("warnings"), 220)[:6]:
            self.note(f"Generation note: {warning}")
        leftovers = [d for items in self.diagrams.values() for d in items]
        if leftovers:
            self.h2("Additional diagrams")
            for diagram in leftovers:
                self._figure_number += 1
                self.blocks.append(Figure(diagram["path"], f"Figure {self._figure_number}. {diagram['name']}", diagram["description"]))

    # -- assembly --------------------------------------------------------------------------- #

    def compose(self) -> Model:
        for build in (self.overview, self.tech_stack, self.structure, self.architecture, self.modules_section, self.classes_section, self.functions_section,
                      self.dependencies, self.execution, self.data_flow, self.exceptions, self.observations, self.conclusion):
            try:
                build()
            except Exception:  # noqa: BLE001 - one faulty section must not cost the whole document.
                logger.exception("Could not compose section %s", build.__name__)
                self.warnings.append(f"Section '{build.__name__}' could not be composed.")
                self.note("This section could not be generated.")
        s = self.stats
        meta = [("Project", self.project), ("Document", DOCUMENT_TYPE), ("Date", _dt.datetime.now().strftime("%d %B %Y")),
                ("Scope", f"{_number(s.get('files_analyzed', len(self.modules)))} Python files, {_number(s.get('code_lines'))} lines of code"),
                ("Method", "Static analysis" + (f" with AI-written descriptions ({self.metadata.get('model')})" if self.metadata.get("model") else ""))]
        return Model(self.project, DOCUMENT_TYPE, meta, self.blocks, self.headings)


def _normalize_diagrams(diagrams: Any, warnings: list[str]) -> list[dict[str, Any]]:
    """Accepts flowchart_generator's list of dicts (also a dict or list of paths) and drops missing files."""
    if not diagrams:
        return []
    items: list[dict[str, Any]] = []
    if isinstance(diagrams, dict):
        diagrams = [{"diagram_name": k, "image_path": v} for k, v in diagrams.items()]
    for entry in diagrams if isinstance(diagrams, (list, tuple)) else [diagrams]:
        if isinstance(entry, (str, os.PathLike)):
            entry = {"diagram_name": os.path.splitext(os.path.basename(str(entry)))[0].replace("_", " ").capitalize(), "image_path": str(entry)}
        if not isinstance(entry, dict):
            continue
        path = str(entry.get("image_path") or "")
        if not path or not os.path.isfile(path):
            warnings.append(f"Diagram '{entry.get('diagram_name', '?')}' was skipped because its image file is missing.")
            continue
        items.append({"name": _inline(entry.get("diagram_name"), 120) or "Diagram", "type": str(entry.get("diagram_type") or "other"),
                      "path": path, "description": _inline(entry.get("description"), 700)})
    return items


# --------------------------------------------------------------------------- #
# DOCX rendering
# --------------------------------------------------------------------------- #

_PPR_ORDER = ["pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr", "widowControl", "numPr", "suppressLineNumbers", "pBdr", "shd", "tabs", "suppressAutoHyphens",
              "kinsoku", "wordWrap", "overflowPunct", "topLinePunct", "autoSpaceDE", "autoSpaceDN", "bidi", "adjustRightInd", "snapToGrid", "spacing", "ind", "contextualSpacing",
              "mirrorIndents", "suppressOverlap", "jc", "textDirection", "textAlignment", "textboxTightWrap", "outlineLvl", "divId", "cnfStyle", "rPr", "sectPr", "pPrChange"]
_RPR_ORDER = ["rStyle", "rFonts", "b", "bCs", "i", "iCs", "caps", "smallCaps", "strike", "dstrike", "outline", "shadow", "emboss", "imprint", "noProof", "snapToGrid", "vanish",
              "webHidden", "color", "spacing", "w", "kern", "position", "sz", "szCs", "highlight", "u", "effect", "bdr", "shd", "fitText", "vertAlign", "rtl", "cs", "em", "lang"]
_TCPR_ORDER = ["cnfStyle", "tcW", "gridSpan", "hMerge", "vMerge", "tcBorders", "shd", "noWrap", "tcMar", "textDirection", "tcFitText", "vAlign", "hideMark"]
_TRPR_ORDER = ["cnfStyle", "divId", "gridBefore", "gridAfter", "wBefore", "wAfter", "cantSplit", "trHeight", "tblHeader", "tblCellSpacing", "jc", "hidden"]
_TBLPR_ORDER = ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize", "tblStyleColBandSize", "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders", "shd",
                "tblLayout", "tblCellMar", "tblLook"]


def _ordered_insert(parent: Any, child: Any, order: list[str]) -> None:
    """Inserts a child at its schema position so Word never sees out-of-order properties."""
    name = child.tag.split("}")[1]
    for existing in parent.findall(child.tag):
        parent.remove(existing)
    index = order.index(name) if name in order else len(order)
    for sibling in list(parent):
        sibling_name = sibling.tag.split("}")[1]
        if sibling_name in order and order.index(sibling_name) > index:
            sibling.addprevious(child)
            return
    parent.append(child)


def _el(tag: str, **attrs: str) -> Any:
    element = OxmlElement(tag)
    for key, value in attrs.items():
        element.set(qn(key.replace("_", ":", 1)), value)
    return element


def _shade(properties: Any, fill: str, order: list[str]) -> None:
    _ordered_insert(properties, _el("w:shd", w_val="clear", w_color="auto", w_fill=fill), order)


def _set_fonts(run_or_style: Any, name: str) -> None:
    properties = run_or_style.element.get_or_add_rPr() if hasattr(run_or_style, "element") else run_or_style._r.get_or_add_rPr()
    fonts = _el("w:rFonts", w_ascii=name, w_hAnsi=name, w_cs=name, w_eastAsia=name)
    _ordered_insert(properties, fonts, _RPR_ORDER)


class _DocxRenderer:
    PAGE_WIDTH_IN = 6.45

    def __init__(self, model: Model, path: str, warnings: list[str]) -> None:
        self.model, self.path, self.warnings = model, path, warnings
        self.doc = _DocxDocument()

    # -- styles and page setup ------------------------------------------------------------ #

    def _setup(self) -> None:
        section = self.doc.sections[0]
        section.page_width, section.page_height = Mm(210), Mm(297)
        section.left_margin = section.right_margin = Mm(21)
        section.top_margin, section.bottom_margin = Mm(24), Mm(22)
        section.header_distance = section.footer_distance = Mm(11)
        section.different_first_page_header_footer = True

        styles = self.doc.styles
        normal = styles["Normal"]
        normal.font.name, normal.font.size = "Calibri", Pt(10.5)
        _set_fonts(normal, "Calibri")
        normal.paragraph_format.space_after = Pt(6)
        normal.paragraph_format.line_spacing = 1.12
        for name, size, before, after in (("Heading 1", 20, 0, 10), ("Heading 2", 14, 16, 6), ("Heading 3", 11.5, 12, 4)):
            style = styles[name]
            style.font.name, style.font.size, style.font.bold = "Calibri", Pt(size), True
            style.font.color.rgb = RGBColor.from_string(ACCENT if name != "Heading 3" else INK)
            _set_fonts(style, "Calibri")
            style.paragraph_format.space_before, style.paragraph_format.space_after = Pt(before), Pt(after)
            style.paragraph_format.keep_with_next = True
        caption = styles["Caption"]
        caption.font.name, caption.font.size, caption.font.italic, caption.font.bold = "Calibri", Pt(9), True, False
        caption.font.color.rgb = RGBColor.from_string(MUTED)
        for name in ("List Bullet",):
            styles[name].paragraph_format.space_after = Pt(2)

    # -- inline content ------------------------------------------------------------------- #

    def _add_runs(self, paragraph: Any, text: str, *, size: float | None = None, color: str | None = None, italic: bool = False) -> None:
        for part, style in _runs(text):
            if not part:
                continue
            run = paragraph.add_run(part)
            if size:
                run.font.size = Pt(size)
            if color:
                run.font.color.rgb = RGBColor.from_string(color)
            if style == "code":
                run.font.size = Pt((size or 10.5) - 1)
                _set_fonts(run, "Consolas")
                _shade(run._r.get_or_add_rPr(), CODE_BG, _RPR_ORDER)
            elif style == "bold":
                run.bold = True
            elif style == "italic" or italic:
                run.italic = True
            if style != "italic" and italic:
                run.italic = True

    def _paragraph(self, text: str, style: str = "body") -> Any:
        paragraph = self.doc.add_paragraph()
        if style == "note":
            self._add_runs(paragraph, text, size=9.5, color=MUTED, italic=True)
        elif style == "small":
            self._add_runs(paragraph, text, size=9.5, color=MUTED)
            paragraph.paragraph_format.space_after = Pt(3)
            paragraph.paragraph_format.keep_with_next = True
        else:
            self._add_runs(paragraph, text)
        return paragraph

    # -- blocks ------------------------------------------------------------------------------ #

    def _bookmark(self, paragraph: Any, key: str, number: int) -> None:
        start = _el("w:bookmarkStart", w_id=str(number), w_name=key)
        end = _el("w:bookmarkEnd", w_id=str(number))
        paragraph._p.insert(1 if paragraph._p.pPr is not None else 0, start)
        paragraph._p.append(end)

    def _heading(self, block: Heading, number: int) -> None:
        paragraph = self.doc.add_heading(block.text, level=block.level)
        if block.page_break:
            paragraph.paragraph_format.page_break_before = True
        if block.key:
            self._bookmark(paragraph, block.key, number)

    def _bullets(self, block: Bullets) -> None:
        for index, item in enumerate(block.items, start=1):
            if block.ordered:
                paragraph = self.doc.add_paragraph()
                paragraph.paragraph_format.left_indent = Inches(0.3)
                paragraph.paragraph_format.first_line_indent = Inches(-0.25)
                paragraph.paragraph_format.space_after = Pt(2)
                self._add_runs(paragraph, f"{index}.\t{item}")
                paragraph.paragraph_format.tab_stops.add_tab_stop(Inches(0.3))
            else:
                paragraph = self.doc.add_paragraph(style="List Bullet")
                self._add_runs(paragraph, item)

    def _cell_text(self, cell: Any, text: str, *, header: bool = False, size: float = 9) -> None:
        paragraph = cell.paragraphs[0]
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.0
        if header:
            run = paragraph.add_run(_plain(text))
            run.bold, run.font.size = True, Pt(size)
            run.font.color.rgb = RGBColor(255, 255, 255)
        else:
            self._add_runs(paragraph, text, size=size)

    def _table(self, block: Table) -> None:
        count = len(block.headers)
        table = self.doc.add_table(rows=1, cols=count)
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        total = sum(block.weights) or 1
        widths = [Inches(self.PAGE_WIDTH_IN * w / total) for w in block.weights]
        properties = table._tbl.tblPr
        _ordered_insert(properties, _el("w:tblLayout", w_type="fixed"), _TBLPR_ORDER)
        margins = _el("w:tblCellMar")
        for side, width in (("top", "50"), ("left", "90"), ("bottom", "50"), ("right", "90")):
            margins.append(_el(f"w:{side}", w_w=width, w_type="dxa"))
        _ordered_insert(properties, margins, _TBLPR_ORDER)
        borders = _el("w:tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            borders.append(_el(f"w:{side}", w_val="single", w_sz="4", w_space="0", w_color=RULE))
        _ordered_insert(properties, borders, _TBLPR_ORDER)

        header = table.rows[0]
        _ordered_insert(header._tr.get_or_add_trPr(), _el("w:tblHeader"), _TRPR_ORDER)
        for index, title in enumerate(block.headers):
            cell = header.cells[index]
            cell.width = widths[index]
            _shade(cell._tc.get_or_add_tcPr(), ACCENT, _TCPR_ORDER)
            self._cell_text(cell, title, header=True)
        for row_number, row in enumerate(block.rows):
            cells = table.add_row().cells
            _ordered_insert(table.rows[-1]._tr.get_or_add_trPr(), _el("w:cantSplit"), _TRPR_ORDER)
            for index in range(count):
                cells[index].width = widths[index]
                if row_number % 2:
                    _shade(cells[index]._tc.get_or_add_tcPr(), ZEBRA, _TCPR_ORDER)
                self._cell_text(cells[index], row[index] if index < len(row) else "")
        self.doc.add_paragraph().paragraph_format.space_after = Pt(4)

    def _key_values(self, block: KeyValues) -> None:
        table = self.doc.add_table(rows=0, cols=2)
        table.style = "Table Grid"
        table.autofit = False
        widths = [Inches(2.1), Inches(self.PAGE_WIDTH_IN - 2.1)]
        for label, value in block.rows:
            cells = table.add_row().cells
            for cell, width in zip(cells, widths):
                cell.width = width
            _shade(cells[0]._tc.get_or_add_tcPr(), ZEBRA, _TCPR_ORDER)
            self._cell_text(cells[0], B(label))
            self._cell_text(cells[1], value)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(4)

    def _code(self, block: Code) -> None:
        paragraph = self.doc.add_paragraph()
        properties = paragraph._p.get_or_add_pPr()
        _shade(properties, CODE_BG, _PPR_ORDER)
        paragraph.paragraph_format.left_indent = Inches(0.1)
        paragraph.paragraph_format.space_after = Pt(6)
        paragraph.paragraph_format.line_spacing = 1.0
        lines = block.text.split("\n")
        for index, line in enumerate(lines):
            run = paragraph.add_run(line)
            run.font.size = Pt(8.5)
            _set_fonts(run, "Consolas")
            if index < len(lines) - 1:
                run.add_break()
        if len(lines) <= 25:
            paragraph.paragraph_format.keep_together = True

    def _figure(self, block: Figure) -> None:
        try:
            with PILImage.open(block.path) as image:
                width_px, height_px = image.size
        except Exception:  # noqa: BLE001
            self.warnings.append(f"Image {os.path.basename(block.path)} could not be read and was skipped.")
            return
        max_width, max_height = self.PAGE_WIDTH_IN, 7.6
        width = min(max_width, max_height * width_px / height_px)
        paragraph = self.doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.keep_with_next = True
        paragraph.paragraph_format.space_before = Pt(6)
        paragraph.add_run().add_picture(block.path, width=Inches(width))
        caption = self.doc.add_paragraph(block.caption, style="Caption")
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.paragraph_format.space_after = Pt(2)
        if block.description:
            caption.paragraph_format.keep_with_next = True
            description = self.doc.add_paragraph()
            description.alignment = WD_ALIGN_PARAGRAPH.CENTER
            self._add_runs(description, block.description, size=8.5, color=MUTED)
            description.paragraph_format.space_after = Pt(10)

    # -- cover, table of contents, header and footer ------------------------------------------- #

    def _field(self, paragraph: Any, instruction: str, placeholder: str = "1") -> None:
        for kind in ("begin", None, "separate", "text", "end"):
            run = paragraph.add_run()
            run.font.size = Pt(8.5)
            if kind == "text":
                run.text = placeholder
            elif kind is None:
                instr = _el("w:instrText")
                instr.set(qn("xml:space"), "preserve")
                instr.text = f" {instruction} "
                run._r.append(instr)
            else:
                run._r.append(_el("w:fldChar", w_fldCharType=kind))

    def _header_footer(self) -> None:
        section = self.doc.sections[0]
        header = section.header.paragraphs[0]
        header.text = ""
        self._add_runs(header, f"{self.model.title}  |  {self.model.subtitle}", size=8.5, color=MUTED)
        _ordered_insert(header._p.get_or_add_pPr(), _el("w:pBdr"), _PPR_ORDER)
        borders = header._p.pPr.find(qn("w:pBdr"))
        borders.append(_el("w:bottom", w_val="single", w_sz="4", w_space="4", w_color=RULE))
        footer = section.footer.paragraphs[0]
        footer.text = ""
        footer.paragraph_format.tab_stops.add_tab_stop(Inches(self.PAGE_WIDTH_IN), WD_TAB_ALIGNMENT.RIGHT)
        self._add_runs(footer, "Generated by Technical Document Generator\tPage ", size=8.5, color=MUTED)
        self._field(footer, "PAGE")
        self._add_runs(footer, " of ", size=8.5, color=MUTED)
        self._field(footer, "NUMPAGES")
        for paragraph in (section.first_page_header.paragraphs[0], section.first_page_footer.paragraphs[0]):
            paragraph.text = ""

    def _cover(self) -> None:
        for _ in range(5):
            self.doc.add_paragraph()
        rule = self.doc.add_paragraph()
        _ordered_insert(rule._p.get_or_add_pPr(), _el("w:pBdr"), _PPR_ORDER)
        rule._p.pPr.find(qn("w:pBdr")).append(_el("w:top", w_val="single", w_sz="24", w_space="1", w_color=ACCENT))
        title = self.doc.add_paragraph()
        run = title.add_run(self.model.title)
        run.bold, run.font.size = True, Pt(34)
        run.font.color.rgb = RGBColor.from_string(ACCENT)
        title.paragraph_format.space_after = Pt(4)
        subtitle = self.doc.add_paragraph()
        run = subtitle.add_run(self.model.subtitle)
        run.font.size = Pt(18)
        run.font.color.rgb = RGBColor.from_string(MUTED)
        subtitle.paragraph_format.space_after = Pt(60)
        self._key_values(KeyValues([(k, v) for k, v in self.model.meta if k not in ("Project", "Document")]))
        self.doc.add_paragraph()
        note = self.doc.add_paragraph()
        self._add_runs(note, "Generated from a static analysis of the source code. Descriptions written by an AI model are based on that evidence and should be reviewed.", size=9, color=MUTED, italic=True)
        self.doc.add_page_break()

    def _toc(self) -> None:
        title = self.doc.add_paragraph()
        run = title.add_run("Table of contents")
        run.bold, run.font.size = True, Pt(20)
        run.font.color.rgb = RGBColor.from_string(ACCENT)
        title.paragraph_format.space_after = Pt(12)
        entries = [h for h in self.model.headings if h.level <= 2]
        if not entries:
            return
        paragraphs = []
        for index, heading in enumerate(entries):
            paragraph = self.doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Inches(0 if heading.level == 1 else 0.3)
            paragraph.paragraph_format.space_after = Pt(2 if heading.level == 2 else 4)
            paragraph.paragraph_format.space_before = Pt(6 if heading.level == 1 else 0)
            link = _el("w:hyperlink", w_anchor=heading.key, w_history="1")
            run = _el("w:r")
            properties = _el("w:rPr")
            if heading.level == 1:
                properties.append(_el("w:b"))
            properties.append(_el("w:sz", w_val="21" if heading.level == 1 else "19"))
            run.append(properties)
            text = _el("w:t")
            text.text = heading.text
            text.set(qn("xml:space"), "preserve")
            run.append(text)
            link.append(run)
            paragraph._p.append(link)
            paragraphs.append(paragraph)
        # Wrap the entries in a TOC field so that Word can rebuild them with page numbers.
        first, last = paragraphs[0], paragraphs[-1]
        begin = _el("w:r")
        begin.append(_el("w:fldChar", w_fldCharType="begin"))
        instruction = _el("w:r")
        instr = _el("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = ' TOC \\o "1-2" \\h \\z \\u '
        instruction.append(instr)
        separate = _el("w:r")
        separate.append(_el("w:fldChar", w_fldCharType="separate"))
        anchor = first._p.pPr if first._p.pPr is not None else None
        position = list(first._p).index(anchor) + 1 if anchor is not None else 0
        for offset, element in enumerate((begin, instruction, separate)):
            first._p.insert(position + offset, element)
        finish = _el("w:r")
        finish.append(_el("w:fldChar", w_fldCharType="end"))
        last._p.append(finish)
        hint = self.doc.add_paragraph()
        self._add_runs(hint, "In Word, right-click the table of contents and choose Update Field to add page numbers.", size=8.5, color=MUTED, italic=True)
        hint.paragraph_format.space_before = Pt(10)
        self.doc.add_page_break()

    # -- driver ------------------------------------------------------------------------------- #

    def render(self) -> None:
        self._setup()
        self._header_footer()
        self._cover()
        self._toc()
        bookmark = 100
        for block in self.model.blocks:
            if isinstance(block, Heading):
                bookmark += 1
                self._heading(block, bookmark)
            elif isinstance(block, Para):
                self._paragraph(block.text, block.style)
            elif isinstance(block, Bullets):
                self._bullets(block)
            elif isinstance(block, Table):
                self._table(block)
            elif isinstance(block, KeyValues):
                self._key_values(block)
            elif isinstance(block, Code):
                self._code(block)
            elif isinstance(block, Figure):
                self._figure(block)
        properties = self.doc.core_properties
        properties.title = f"{self.model.title} - {self.model.subtitle}"
        properties.author = "Technical Document Generator"
        properties.subject = self.model.subtitle
        properties.created = _dt.datetime.now()
        self.doc.save(self.path)


# --------------------------------------------------------------------------- #
# PDF rendering
# --------------------------------------------------------------------------- #

_FONT_CANDIDATES = [
    ("DejaVu", ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf", "/Library/Fonts/DejaVuSans.ttf"],
     ["DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf", "DejaVuSans-BoldOblique.ttf"], ["DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf"]),
    ("Liberation", ["/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "/usr/share/fonts/liberation/LiberationSans-Regular.ttf"],
     ["LiberationSans-Bold.ttf", "LiberationSans-Italic.ttf", "LiberationSans-BoldItalic.ttf"], ["LiberationMono-Regular.ttf", "LiberationMono-Bold.ttf"]),
    ("Arial", ["C:/Windows/Fonts/arial.ttf", "/Library/Fonts/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"],
     ["arialbd.ttf", "ariali.ttf", "arialbi.ttf", "Arial Bold.ttf", "Arial Italic.ttf", "Arial Bold Italic.ttf"], ["cour.ttf", "courbd.ttf", "Courier New.ttf", "Courier New Bold.ttf"]),
]
_fonts_cache: dict[str, Any] | None = None


def _register_fonts() -> dict[str, Any]:
    """Registers a Unicode TrueType family if one is installed; falls back to the PDF core fonts."""
    global _fonts_cache
    if _fonts_cache is not None:
        return _fonts_cache
    for family, regulars, siblings, monos in _FONT_CANDIDATES:
        regular = next((p for p in regulars if os.path.isfile(p)), None)
        if not regular:
            continue
        folder = os.path.dirname(regular)

        def find(names: list[str]) -> str | None:
            return next((os.path.join(folder, n) for n in names if os.path.isfile(os.path.join(folder, n))), None)

        try:
            bold = find([n for n in siblings if "Bold" in n or "bd" in n.lower()][:1] + [n for n in siblings if "bd" in n.lower() or "Bold" in n]) or regular
            italic = find([n for n in siblings if "Oblique" in n or "Italic" in n or "ariali" in n]) or regular
            both = find([n for n in siblings if "BoldOblique" in n or "BoldItalic" in n or "arialbi" in n or "Bold Italic" in n]) or bold
            mono = find(monos[:1]) or find(monos)
            mono_bold = find(monos[1:2]) or mono
            pdfmetrics.registerFont(TTFont("TD-Sans", regular))
            pdfmetrics.registerFont(TTFont("TD-Sans-Bold", bold))
            pdfmetrics.registerFont(TTFont("TD-Sans-Italic", italic))
            pdfmetrics.registerFont(TTFont("TD-Sans-BoldItalic", both))
            pdfmetrics.registerFontFamily("TD-Sans", normal="TD-Sans", bold="TD-Sans-Bold", italic="TD-Sans-Italic", boldItalic="TD-Sans-BoldItalic")
            if mono:
                pdfmetrics.registerFont(TTFont("TD-Mono", mono))
                pdfmetrics.registerFont(TTFont("TD-Mono-Bold", mono_bold or mono))
                pdfmetrics.registerFontFamily("TD-Mono", normal="TD-Mono", bold="TD-Mono-Bold", italic="TD-Mono", boldItalic="TD-Mono-Bold")
            _fonts_cache = {"sans": "TD-Sans", "bold": "TD-Sans-Bold", "mono": "TD-Mono" if mono else "Courier", "unicode": True}
            return _fonts_cache
        except Exception:  # noqa: BLE001 - try the next family
            logger.warning("Could not register the %s fonts", family, exc_info=True)
    _fonts_cache = {"sans": "Helvetica", "bold": "Helvetica-Bold", "mono": "Courier", "unicode": False}
    return _fonts_cache


def _latin1(text: str) -> str:
    """Transliterates characters the PDF core fonts cannot show."""
    out = []
    for char in text:
        try:
            char.encode("cp1252")
            out.append(char)
        except UnicodeEncodeError:
            ascii_form = unicodedata.normalize("NFKD", char).encode("ascii", "ignore").decode("ascii")
            out.append(ascii_form or "?")
    return "".join(out)


class _Heading(Paragraph):
    """A heading paragraph that tells the document template to register it in the outline and TOC."""

    toc_level = 0
    toc_text = ""
    toc_key = ""


class _PdfDoc(BaseDocTemplate):
    def afterFlowable(self, flowable: Any) -> None:  # noqa: N802 - ReportLab hook
        if isinstance(flowable, _Heading) and flowable.toc_key:
            self.canv.bookmarkPage(flowable.toc_key)
            self.canv.addOutlineEntry(flowable.toc_text, flowable.toc_key, flowable.toc_level, closed=flowable.toc_level > 0)
            self.notify("TOCEntry", (flowable.toc_level, flowable.toc_text, self.page, flowable.toc_key))


def _canvas_factory(title: str, subtitle: str, fonts: dict[str, Any]) -> Any:
    class NumberedCanvas(_canvas.Canvas):
        """Adds the header and 'Page X of Y' once the page count is known. The cover page has neither."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._states: list[dict[str, Any]] = []

        def showPage(self) -> None:  # noqa: N802
            self._states.append(dict(self.__dict__))
            self._startPage()

        def save(self) -> None:
            total = len(self._states)
            for state in self._states:
                self.__dict__.update(state)
                if self._pageNumber > 1:
                    self._decorate(total)
                super().showPage()
            super().save()

        def _decorate(self, total: int) -> None:
            width, _ = A4
            left, right = 54, width - 54
            conv = (lambda s: s) if fonts["unicode"] else _latin1
            self.setStrokeColor(colors.HexColor("#" + RULE))
            self.setLineWidth(0.5)
            self.line(left, 806, right, 806)
            self.line(left, 44, right, 44)
            self.setFont(fonts["sans"], 8)
            self.setFillColor(colors.HexColor("#" + MUTED))
            self.drawString(left, 812, conv(Utils.truncate_text(f"{title}  |  {subtitle}", 95)))
            self.drawString(left, 32, "Generated by Technical Document Generator")
            self.drawRightString(right, 32, f"Page {self._pageNumber} of {total}")

    return NumberedCanvas


class _PdfRenderer:
    FRAME_WIDTH = A4[0] - 108

    def __init__(self, model: Model, path: str, warnings: list[str]) -> None:
        self.model, self.path, self.warnings = model, path, warnings
        self.fonts = _register_fonts()
        self._styles = self._make_styles()

    def _make_styles(self) -> dict[str, ParagraphStyle]:
        sans, bold, mono = self.fonts["sans"], self.fonts["bold"], self.fonts["mono"]
        ink, muted = colors.HexColor("#" + INK), colors.HexColor("#" + MUTED)
        accent = colors.HexColor("#" + ACCENT)
        base = dict(fontName=sans, fontSize=9.5, leading=13.2, textColor=ink, spaceAfter=6)
        return {
            "body": ParagraphStyle("body", **base),
            "small": ParagraphStyle("small", **{**base, "fontSize": 8.8, "leading": 11.5, "textColor": muted, "spaceAfter": 3}),
            "note": ParagraphStyle("note", **{**base, "fontSize": 8.8, "leading": 11.5, "textColor": muted}),
            "bullet": ParagraphStyle("bullet", **{**base, "leftIndent": 16, "bulletIndent": 4, "spaceAfter": 2}),
            "h1": ParagraphStyle("h1", fontName=bold, fontSize=19, leading=24, textColor=accent, spaceAfter=10, spaceBefore=0, keepWithNext=1),
            "h2": ParagraphStyle("h2", fontName=bold, fontSize=13.5, leading=17, textColor=accent, spaceBefore=14, spaceAfter=5, keepWithNext=1),
            "h3": ParagraphStyle("h3", fontName=bold, fontSize=11, leading=14, textColor=ink, spaceBefore=10, spaceAfter=3, keepWithNext=1),
            "cell": ParagraphStyle("cell", fontName=sans, fontSize=8.2, leading=10.4, textColor=ink),
            "head": ParagraphStyle("head", fontName=bold, fontSize=8.4, leading=10.4, textColor=colors.white),
            "caption": ParagraphStyle("caption", fontName=sans, fontSize=8.8, leading=11, textColor=muted, alignment=TA_CENTER, spaceBefore=3, spaceAfter=2),
            "desc": ParagraphStyle("desc", fontName=sans, fontSize=8, leading=10, textColor=muted, alignment=TA_CENTER, spaceAfter=10),
            "code": ParagraphStyle("code", fontName=mono, fontSize=7.8, leading=9.6, textColor=ink, backColor=colors.HexColor("#" + CODE_BG), borderPadding=5, leftIndent=5, rightIndent=5, spaceBefore=4, spaceAfter=10),
            "toc1": ParagraphStyle("toc1", fontName=bold, fontSize=10, leading=15, leftIndent=0, spaceBefore=5, textColor=ink),
            "toc2": ParagraphStyle("toc2", fontName=sans, fontSize=9, leading=12.5, leftIndent=16, textColor=ink),
            "title": ParagraphStyle("title", fontName=bold, fontSize=32, leading=38, textColor=accent, spaceAfter=6),
            "subtitle": ParagraphStyle("subtitle", fontName=sans, fontSize=17, leading=22, textColor=muted, spaceAfter=40),
            "tochead": ParagraphStyle("tochead", fontName=bold, fontSize=19, leading=24, textColor=accent, spaceAfter=12),
        }

    # -- text -------------------------------------------------------------------------------- #

    def _markup(self, text: str) -> str:
        """Marked-up text as ReportLab paragraph XML."""
        convert = (lambda s: s) if self.fonts["unicode"] else _latin1
        out = []
        for part, style in _runs(text):
            part = _xml_escape(convert(part))
            if style == "code":
                out.append(f'<font name="{self.fonts["mono"]}" size="0.9em" backColor="#{CODE_BG}">{part}</font>')
            elif style == "bold":
                out.append(f"<b>{part}</b>")
            elif style == "italic":
                out.append(f"<i>{part}</i>")
            else:
                out.append(part)
        return "".join(out)

    def _para(self, text: str, style: str) -> Paragraph:
        return Paragraph(self._markup(text), self._styles[style])

    # -- blocks ---------------------------------------------------------------------------------- #

    def _table(self, block: Table) -> Any:
        total = sum(block.weights) or 1
        widths = [self.FRAME_WIDTH * w / total for w in block.weights]
        data = [[self._para(h, "head") for h in block.headers]]
        for row in block.rows:
            data.append([self._para(row[i] if i < len(row) else "", "cell") for i in range(len(block.headers))])
        table = RLTable(data, colWidths=widths, repeatRows=1, splitByRow=1)
        style = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#" + ACCENT)),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#" + RULE)),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#" + ZEBRA)]),
        ]
        table.setStyle(TableStyle(style))
        return [table, Spacer(1, 8)]

    def _key_values(self, block: KeyValues) -> Any:
        data = [[self._para(B(label), "cell"), self._para(value, "cell")] for label, value in block.rows]
        table = RLTable(data, colWidths=[self.FRAME_WIDTH * 0.32, self.FRAME_WIDTH * 0.68])
        table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#" + RULE)), ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#" + ZEBRA)),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        return [table, Spacer(1, 8)]

    def _code(self, block: Code) -> Any:
        convert = (lambda s: s) if self.fonts["unicode"] else _latin1
        lines: list[str] = []
        for line in convert(block.text).split("\n"):
            lines.extend(textwrap.wrap(line, 96, subsequent_indent="    ", replace_whitespace=False, drop_whitespace=False, break_long_words=True) or [""])
        return Preformatted("\n".join(lines), self._styles["code"])

    def _figure(self, block: Figure) -> Any:
        try:
            with PILImage.open(block.path) as image:
                width_px, height_px = image.size
        except Exception:  # noqa: BLE001
            self.warnings.append(f"Image {os.path.basename(block.path)} could not be read and was skipped.")
            return []
        max_w, max_h = self.FRAME_WIDTH, 540.0
        scale = min(max_w / width_px, max_h / height_px)
        parts = [RLImage(block.path, width=width_px * scale, height=height_px * scale), self._para(block.caption, "caption")]
        if block.description:
            parts.append(self._para(block.description, "desc"))
        return [KeepTogether(parts)]

    def _bullets(self, block: Bullets) -> Any:
        flowables = []
        for index, item in enumerate(block.items, start=1):
            bullet = f"{index}." if block.ordered else "\u2022" if self.fonts["unicode"] else "-"
            flowables.append(Paragraph(self._markup(item), self._styles["bullet"], bulletText=bullet))
        return flowables

    def _heading(self, block: Heading) -> Any:
        flowable = _Heading(self._markup(block.text), self._styles[f"h{block.level}"])
        if block.key and block.level <= 2:
            flowable.toc_level = block.level - 1
            flowable.toc_text = _plain(block.text)
            flowable.toc_key = block.key
        return [PageBreak(), flowable] if block.page_break else [flowable]

    def _story(self, *, with_figures: bool = True) -> list[Any]:
        model = self.model
        story: list[Any] = [Spacer(1, 150), HRFlowable(width="100%", thickness=3, color=colors.HexColor("#" + ACCENT), spaceAfter=18),
                            self._para(model.title, "title"), self._para(model.subtitle, "subtitle")]
        story += self._key_values(KeyValues([(k, v) for k, v in model.meta if k not in ("Project", "Document")]))
        story += [Spacer(1, 30), self._para(I("Generated from a static analysis of the source code. Descriptions written by an AI model are based on that evidence and should be reviewed."), "note")]
        story += [NextPageTemplate("body"), PageBreak(), self._para("Table of contents", "tochead")]
        toc = TableOfContents()
        toc.levelStyles = [self._styles["toc1"], self._styles["toc2"]]
        toc.dotsMinLevel = 0
        story.append(toc)
        for block in model.blocks:
            if isinstance(block, Heading):
                story += self._heading(block)
            elif isinstance(block, Para):
                story.append(self._para(block.text, block.style))
            elif isinstance(block, Bullets):
                story += self._bullets(block)
            elif isinstance(block, Table):
                story += self._table(block)
            elif isinstance(block, KeyValues):
                story += self._key_values(block)
            elif isinstance(block, Code):
                story.append(self._code(block))
            elif isinstance(block, Figure) and with_figures:
                story += self._figure(block)
        return story

    def render(self) -> None:
        width, height = A4
        for attempt in (0, 1):
            doc = _PdfDoc(self.path, pagesize=A4, leftMargin=54, rightMargin=54, topMargin=58, bottomMargin=58,
                          title=f"{self.model.title} - {self.model.subtitle}", author="Technical Document Generator", subject=self.model.subtitle)
            frame = Frame(54, 58, width - 108, height - 116, id="body-frame", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
            doc.addPageTemplates([PageTemplate(id="cover", frames=[frame]), PageTemplate(id="body", frames=[frame])])
            try:
                doc.multiBuild(self._story(with_figures=attempt == 0), canvasmaker=_canvas_factory(self.model.title, self.model.subtitle, self.fonts))
                return
            except Exception:  # noqa: BLE001
                if attempt:
                    raise
                logger.exception("PDF layout failed; retrying without figures")
                self.warnings.append("The PDF was produced without diagrams because of a layout problem.")


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def generate_document(
    project_name: str,
    analysis_data: dict[str, Any],
    ai_documentation: dict[str, Any] | None,
    diagrams: Any,
    output_dir: str,
) -> dict[str, Any]:
    """
    Writes the technical design document as DOCX and PDF.

    Args:
        project_name: Title of the document. Falls back to the analyzed project's name.
        analysis_data: Result of code_analyzer.analyze_project.
        ai_documentation: Result of ai_engine.analyze_project_with_ai (None or empty is allowed).
        diagrams: Result of flowchart_generator.generate_flowcharts (missing files are skipped).
        output_dir: Directory for the files (created if needed).

    Returns:
        {"docx_path", "pdf_path", "docx", "pdf", "warnings"}; a path is None if that format failed.

    Raises:
        DocumentGenerationError if neither file could be written.
    """
    if not isinstance(analysis_data, dict):
        analysis_data = {}
    ai = ai_documentation if isinstance(ai_documentation, dict) else {}
    warnings: list[str] = []
    directory = Utils.ensure_directory(output_dir)
    name = _inline(project_name) or _inline(analysis_data.get("project_name")) or "Project"

    model = _Composer(name, analysis_data, ai, _normalize_diagrams(diagrams, warnings), warnings).compose()
    base = os.path.join(directory, Utils.safe_filename(name, default="project", max_length=60).rsplit(".", 1)[0] + "_Technical_Design_Document")
    result: dict[str, Any] = {"docx_path": None, "pdf_path": None}

    for key, renderer_class, extension in (("docx_path", _DocxRenderer, ".docx"), ("pdf_path", _PdfRenderer, ".pdf")):
        path = base + extension
        try:
            renderer_class(model, path, warnings).render()
            result[key] = path
        except Exception as exc:  # noqa: BLE001 - one format failing must not lose the other.
            logger.exception("Could not write %s", extension)
            warnings.append(f"The {extension[1:].upper()} file could not be created ({type(exc).__name__}: {_inline(exc, 160)}).")
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
    if not (result["docx_path"] or result["pdf_path"]):
        raise DocumentGenerationError("Neither the DOCX nor the PDF document could be created. " + " ".join(warnings[-2:]))
    result.update(docx=result["docx_path"], pdf=result["pdf_path"], warnings=warnings)
    return result