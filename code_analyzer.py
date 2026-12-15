
from __future__ import annotations

import ast
import builtins
import os
import re
import sys
import time
import warnings
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import Utils

__all__ = ["ANALYZER_VERSION", "AnalyzerConfig", "analyze_project"]

ANALYZER_VERSION = "1.0.0"
logger = Utils.get_logger(__name__)


@dataclass(frozen=True)
class AnalyzerConfig:
    """Limits that keep the output compact and the analysis fast on large projects."""

    max_file_bytes: int = 5 * 1024 * 1024     # Larger files are skipped and reported.
    max_docstring_chars: int = 1500
    max_expression_chars: int = 120
    max_value_chars: int = 80
    max_outline_nodes: int = 120              # Control-flow outline entries per function.
    max_class_attributes: int = 200
    max_edge_lines: int = 5                   # Example line numbers kept per call edge.
    max_external_modules: int = 50            # Importing modules listed per external package.
    chunk_threshold_lines: int = 200          # Definitions longer than this get source_chunks.
    chunk_max_lines: int = 150
    chunk_overlap_lines: int = 10
    top_n: int = 10                           # Entries in "most complex / longest" rankings.


_STDLIB_FALLBACK = frozenset("""
__future__ abc argparse array ast asyncio atexit base64 bisect builtins bz2 calendar cgi cmath
cmd codecs collections colorsys concurrent configparser contextlib contextvars copy csv ctypes
dataclasses datetime decimal difflib dis doctest email enum errno faulthandler fcntl filecmp
fileinput fnmatch fractions ftplib functools gc getopt getpass gettext glob graphlib gzip
hashlib heapq hmac html http imaplib imp importlib inspect io ipaddress itertools json keyword
linecache locale logging lzma mailbox marshal math mimetypes mmap multiprocessing netrc numbers
operator optparse os pathlib pdb pickle pkgutil platform plistlib poplib posixpath pprint
profile pstats pty pwd py_compile queue quopri random re readline reprlib resource runpy sched
secrets select selectors shelve shlex shutil signal site smtplib socket socketserver sqlite3 ssl
stat statistics string stringprep struct subprocess sys sysconfig syslog tarfile telnetlib
tempfile termios textwrap threading time timeit tkinter token tokenize tomllib trace traceback
tracemalloc tty turtle types typing unicodedata unittest urllib uuid venv warnings wave weakref
webbrowser winreg winsound wsgiref xml xmlrpc zipapp zipfile zipimport zlib zoneinfo
""".split())
STDLIB_MODULES = frozenset(getattr(sys, "stdlib_module_names", _STDLIB_FALLBACK))

_BUILTIN_NAMES = frozenset(dir(builtins))
_SENSITIVE_NAME = re.compile(
    r"(secret|passw(or)?d|pwd|token|api[_-]?key|apikey|private[_-]?key|credential|access[_-]?key)", re.I
)
_SECRET_VALUE = re.compile(r"^(sk-|AIza|ghp_|gho_|ghs_|xox[abprs]-|AKIA|ya29\.|eyJ)[A-Za-z0-9_\-.]{10,}")
_CONSTANT_NAME = re.compile(r"^_{0,2}[A-Z][A-Z0-9_]*$")
_CAMEL_CASE = re.compile(r"^_?[A-Z][A-Za-z0-9]*[a-z][A-Za-z0-9]*$")
_SIMPLE_DOTTED = re.compile(r"^[A-Za-z_][\w.]*$")

_ENUM_BASES = {"Enum", "IntEnum", "StrEnum", "Flag", "IntFlag"}
_TRY_STAR = getattr(ast, "TryStar", None)
_MATCH = getattr(ast, "Match", None)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

_MAIN_FUNCTION_NAMES = {"main", "cli", "run_app", "run_server", "serve"}
_ROUTE_DECORATOR = re.compile(r"^[\w.]+\.(route|get|post|put|delete|patch|head|options|websocket|api_route)\(")
_CLI_DECORATOR = re.compile(r"^[\w.]*\b(command|group)\b(\(|$)")
_WEB_FRAMEWORKS = {"flask", "fastapi", "starlette", "sanic", "quart", "bottle", "falcon", "aiohttp"}
_ENTRY_PRIORITY = [
    "main_guard", "package_main", "streamlit_app", "web_application", "setup_script", "django_manage",
    "wsgi_application", "asgi_application", "cli_command", "main_function", "http_route",
]
_MAX_ROUTE_ENTRIES = 100

def _expr_name(node: ast.AST, *, strip_subscripts: bool = False, limit: int = 160) -> str | None:
    tokens: list[str] = []
    current: ast.AST = node
    for _ in range(200):                      # Gurds against pathological chains.
        if isinstance(current, ast.Name):
            tokens.append(current.id)
            break
        if isinstance(current, ast.Attribute):
            tokens.append(current.attr)
            current = current.value
        elif isinstance(current, ast.Call):
            tokens.append("()")
            current = current.func
        elif isinstance(current, ast.Subscript):
            if not strip_subscripts:
                tokens.append("[...]")
            current = current.value
        elif isinstance(current, ast.Constant):
            tokens.append("<literal>")
            break
        else:
            tokens.append("<expr>")
            break
    text = ""
    for token in reversed(tokens):
        if token in ("()", "[...]"):
            text += token
        elif text:
            text += "." + token
        else:
            text = token
    return text[:limit] or None


def _annotation_class_name(annotation: ast.AST | None) -> str | None:
    if annotation is None:
        return None
    if isinstance(annotation, (ast.Name, ast.Attribute)):
        return _expr_name(annotation, strip_subscripts=True)
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        text = annotation.value.strip()
        return text if _SIMPLE_DOTTED.match(text) else None
    if isinstance(annotation, ast.Subscript):
        base = _expr_name(annotation.value, strip_subscripts=True)
        if base and base.rsplit(".", 1)[-1] in {"Optional", "Final", "ClassVar", "Annotated", "Type", "type"}:
            inner = annotation.slice
            if isinstance(inner, ast.Tuple) and inner.elts:
                inner = inner.elts[0]
            return _annotation_class_name(inner)
        return base
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        for side in (annotation.left, annotation.right):
            if isinstance(side, ast.Constant) and side.value is None:
                continue
            name = _annotation_class_name(side)
            if name:
                return name
    return None


def _target_names(target: ast.AST) -> list[str]:
    names: list[str] = []
    stack = [target]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            stack.extend(reversed(node.elts))
        elif isinstance(node, ast.Starred):
            stack.append(node.value)
    return names


def _value_type(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        return "None" if node.value is None else type(node.value).__name__
    kinds = {
        ast.List: "list", ast.ListComp: "list", ast.Tuple: "tuple", ast.Set: "set", ast.SetComp: "set",
        ast.Dict: "dict", ast.DictComp: "dict", ast.JoinedStr: "str", ast.Call: "call", ast.Name: "name",
        ast.Attribute: "attribute", ast.Lambda: "lambda", ast.GeneratorExp: "generator",
        ast.Subscript: "subscript",
    }
    return kinds.get(type(node), "expression")


def _method_type(decorators: list[str]) -> str:
    base = {d.split("(")[0].rsplit(".", 1)[-1] for d in decorators}
    if "staticmethod" in base:
        return "static"
    if "classmethod" in base:
        return "class"
    if base & {"property", "cached_property", "setter", "getter", "deleter"}:
        return "property"
    return "instance"


def _is_main_guard(test: ast.AST) -> bool:
    """True for `__name__ == "__main__"` in either operand order."""
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)):
        return False
    operands = [test.left, test.comparators[0]]
    has_name = any(isinstance(o, ast.Name) and o.id == "__name__" for o in operands)
    has_main = any(isinstance(o, ast.Constant) and o.value == "__main__" for o in operands)
    return has_name and has_main


def _is_type_checking(test: ast.AST) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _count_lines(text: str) -> tuple[int, int, int, int]:
    """(total, code, comment, blank) lines. Comment detection is line based and approximate."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    blank = comment = 0
    for line in lines:
        stripped = line.strip()
        if not stripped:
            blank += 1
        elif stripped.startswith("#"):
            comment += 1
    total = len(lines)
    return total, total - blank - comment, comment, blank


def _error_entry(
    file: str,
    module: str | None,
    error_type: str,
    message: str,
    *,
    line: int | None = None,
    column: int | None = None,
    text: str | None = None,
    severity: str = "error",
) -> dict[str, Any]:
    return {
        "file": file,
        "module": module,
        "error_type": error_type,
        "message": Utils.truncate_text(message, 300),
        "line": line,
        "column": column,
        "text": Utils.truncate_text(text.strip(), 200) if text else None,
        "severity": severity,
    }

class _Flow:
    """Counts the control-flow constructs found in one scope (function, module or main block)."""

    __slots__ = (
        "if_count", "elif_count", "else_count", "ternary", "match_count", "case_count", "for_count",
        "async_for_count", "while_count", "comprehensions", "comp_branches", "try_count", "handler_count",
        "finally_count", "try_else_count", "with_count", "return_count", "raise_count", "assert_count",
        "yield_count", "await_count", "bool_ops", "call_count", "lambda_count", "max_depth", "outline",
        "outline_dropped", "return_values", "handled", "raised", "_max_outline",
    )

    def __init__(self, max_outline: int) -> None:
        for name in self.__slots__:
            if name not in ("outline", "return_values", "handled", "raised", "_max_outline"):
                setattr(self, name, 0)
        self.outline: list[dict[str, Any]] = []
        self.return_values: list[str] = []
        self.handled: list[str] = []
        self.raised: list[str] = []
        self._max_outline = max_outline

    def add_outline(self, kind: str, line: int, depth: int, text: str | None = "") -> None:
        if len(self.outline) < self._max_outline:
            self.outline.append({"type": kind, "line": line, "depth": depth, "text": text or ""})
        else:
            self.outline_dropped += 1

    def note_depth(self, depth: int) -> None:
        if depth > self.max_depth:
            self.max_depth = depth

    @staticmethod
    def _remember(items: list[str], value: str, cap: int) -> None:
        if value and value not in items and len(items) < cap:
            items.append(value)

    def note_value(self, text: str) -> None:
        self._remember(self.return_values, text, 5)

    def note_handled(self, name: str) -> None:
        self._remember(self.handled, name, 20)

    def note_raised(self, name: str) -> None:
        self._remember(self.raised, name, 20)

    def complexity(self) -> int:
        return (
            1 + self.if_count + self.elif_count + self.for_count + self.async_for_count + self.while_count
            + self.handler_count + self.case_count + self.ternary + self.bool_ops + self.comp_branches
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "conditionals": {
                "if": self.if_count, "elif": self.elif_count, "else": self.else_count,
                "ternary": self.ternary, "match": self.match_count,
            },
            "loops": {
                "for": self.for_count + self.async_for_count, "while": self.while_count,
                "comprehensions": self.comprehensions,
            },
            "exception_handling": {
                "try_blocks": self.try_count, "except_handlers": self.handler_count,
                "finally_blocks": self.finally_count, "exceptions_handled": list(self.handled),
                "raise_statements": self.raise_count, "exceptions_raised": list(self.raised),
            },
            "returns": {"count": self.return_count, "values": list(self.return_values)},
            "with_blocks": self.with_count,
            "assertions": self.assert_count,
            "awaits": self.await_count,
            "yields": self.yield_count,
            "max_nesting_depth": self.max_depth,
            "outline": list(self.outline),
            "outline_truncated": self.outline_dropped > 0,
        }


@dataclass
class _Scope:
    kind: str                       # "module", "class", "function" or "main"
    id: str
    qualname: str
    record: dict[str, Any] | None
    flow: _Flow
    class_id: str | None        
    self_name: str | None           # Name of the instance/class parameter in methods.
    depth: int = 0                  # Current control-flow nesting inside this scope.


@dataclass
class _ModuleResult:
    record: dict[str, Any]
    is_package: bool = False
    classes: list[dict[str, Any]] = field(default_factory=list)
    functions: list[dict[str, Any]] = field(default_factory=list)
    imports: list[dict[str, Any]] = field(default_factory=list)
    calls: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    defs: dict[str, tuple[str, str]] = field(default_factory=dict)          # qualname -> (id, kind)
    local_types: dict[str, dict[str, str]] = field(default_factory=dict)    # function id -> var -> type
    attr_types: dict[str, dict[str, str]] = field(default_factory=dict)     # class id -> attr -> type
    main_guards: list[dict[str, Any]] = field(default_factory=list)

class _ModuleAnalyzer:
    """Walks one parsed module and collects classes, functions, imports, calls and flow data."""

    def __init__(self, module: str, rel_path: str, is_package: bool, tree: ast.Module, cfg: AnalyzerConfig) -> None:
        self.module = module
        self.rel_path = rel_path
        self.is_package = is_package
        self.tree = tree
        self.cfg = cfg

        self.functions: list[dict[str, Any]] = []
        self.classes: list[dict[str, Any]] = []
        self.imports: list[dict[str, Any]] = []
        self.calls: dict[tuple[str, str], dict[str, Any]] = {}
        self.defs: dict[str, tuple[str, str]] = {}
        self.local_types: dict[str, dict[str, str]] = defaultdict(dict)
        self.attr_types: dict[str, dict[str, str]] = defaultdict(dict)
        self.main_guards: list[dict[str, Any]] = []
        self.global_variables: list[dict[str, Any]] = []
        self.constants: list[dict[str, Any]] = []
        self.exports: list[str] | None = None
        self.top_functions: list[str] = []
        self.top_classes: list[str] = []

        self._class_records: dict[str, dict[str, Any]] = {}
        self._instance_seen: dict[str, set[str]] = defaultdict(set)
        self._id_counts: dict[str, int] = {}
        self._type_checking = 0
        self._optional_import = 0
        self._scope: _Scope = None  # type: ignore[assignment]
        self.module_scope: _Scope = None  # type: ignore[assignment]
        self.main_scope: _Scope | None = None

        self._dispatch = {
            ast.FunctionDef: self._visit_function, ast.AsyncFunctionDef: self._visit_function,
            ast.ClassDef: self._visit_class, ast.If: self._visit_if, ast.For: self._visit_for,
            ast.AsyncFor: self._visit_for, ast.While: self._visit_while, ast.Try: self._visit_try,
            ast.With: self._visit_with, ast.AsyncWith: self._visit_with, ast.Return: self._visit_return,
            ast.Raise: self._visit_raise, ast.Assert: self._visit_assert, ast.Assign: self._visit_assign,
            ast.AnnAssign: self._visit_assign, ast.Import: self._visit_import,
            ast.ImportFrom: self._visit_import_from,
        }
        if _TRY_STAR is not None:
            self._dispatch[_TRY_STAR] = self._visit_try
        if _MATCH is not None:
            self._dispatch[_MATCH] = self._visit_match

    def run(self) -> None:
        self.module_scope = _Scope(
            "module", f"{self.module}:<module>", "", None, _Flow(self.cfg.max_outline_nodes), None, None
        )
        self._scope = self.module_scope
        self._visit_body(self.tree.body)

    def _visit_body(self, statements: list[ast.stmt]) -> None:
        for statement in statements:
            handler = self._dispatch.get(type(statement))
            if handler is not None:
                handler(statement)
            else:
                self._scan(statement)

    def _unparse(self, node: ast.AST | None, limit: int | None = None) -> str | None:
        if node is None:
            return None
        start, end = getattr(node, "lineno", None), getattr(node, "end_lineno", None)
        if start is not None and end is not None and end - start > 15:
            return f"<{type(node).__name__} spanning {end - start + 1} lines>"
        try:
            text = ast.unparse(node)
        except Exception:  # noqa: BLE001 - includes RecursionError on absurdly nested code.
            return "<unparseable>"
        return Utils.truncate_text(" ".join(text.split()), limit or self.cfg.max_expression_chars)

    def _value_text(self, name: str | None, node: ast.AST | None) -> str | None:
        """Short text for an assigned value; secrets are replaced with a placeholder."""
        if node is None:
            return None
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            raw = node.value if isinstance(node.value, str) else node.value.decode("utf-8", "replace")
            if raw and (_SENSITIVE_NAME.search(name or "") or _SECRET_VALUE.match(raw)):
                return "'<hidden>'"
        return self._unparse(node, self.cfg.max_value_chars)

    def _unique_id(self, qualname: str) -> str:
        base = f"{self.module}:{qualname}"
        count = self._id_counts.get(base, 0) + 1
        self._id_counts[base] = count
        return base if count == 1 else f"{base}#{count}"

    def _docstring(self, node: ast.AST) -> str | None:
        try:
            text = ast.get_docstring(node, clean=True)  # type: ignore[arg-type]
        except TypeError:
            return None
        return Utils.truncate_text(text, self.cfg.max_docstring_chars) if text else None

    # -- expression scanning #

    def _scan(self, node: ast.AST) -> None:
        """Finds calls and expression-level control flow inside a statement or expression."""
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            return                                   # Docstring or bare literal.
        flow = self._scope.flow
        awaited: set[int] = set()
        for sub in ast.walk(node):
            kind = type(sub)
            if kind is ast.Call:
                self._record_call(sub, id(sub) in awaited)  # type: ignore[arg-type]
            elif kind is ast.Await:
                flow.await_count += 1
                if type(sub.value) is ast.Call:  # type: ignore[attr-defined]
                    awaited.add(id(sub.value))   # type: ignore[attr-defined]
            elif kind is ast.Yield or kind is ast.YieldFrom:
                flow.yield_count += 1
            elif kind is ast.IfExp:
                flow.ternary += 1
            elif kind is ast.BoolOp:
                flow.bool_ops += len(sub.values) - 1  # type: ignore[attr-defined]
            elif kind in _COMPREHENSIONS:
                flow.comprehensions += 1
                flow.comp_branches += sum(1 + len(g.ifs) for g in sub.generators)  # type: ignore[attr-defined]
            elif kind is ast.Lambda:
                flow.lambda_count += 1

    def _record_call(self, call: ast.Call, awaited: bool) -> None:
        scope = self._scope
        scope.flow.call_count += 1
        raw = _expr_name(call.func, limit=self.cfg.max_expression_chars)
        if not raw or raw.startswith("<"):
            return
        key = (scope.id, raw)
        record = self.calls.get(key)
        if record is None:
            record = {
                "caller_qual": scope.qualname, "caller_kind": scope.kind, "class_id": scope.class_id,
                "self_name": scope.self_name, "count": 0, "lines": [], "awaited": False,
            }
            self.calls[key] = record
        record["count"] += 1
        if len(record["lines"]) < self.cfg.max_edge_lines:
            record["lines"].append(call.lineno)
        record["awaited"] = record["awaited"] or awaited

    # -- definitions -------------------------------------------------------- #

    def _arg_record(self, arg: ast.arg, kind: str, default: ast.AST | None) -> dict[str, Any]:
        return {
            "name": arg.arg,
            "kind": kind,
            "annotation": self._unparse(arg.annotation, 80),
            "default": self._value_text(arg.arg, default),
            "has_default": default is not None,
        }

    def _extract_arguments(self, args: ast.arguments) -> list[dict[str, Any]]:
        positional = list(args.posonlyargs) + list(args.args)
        defaults: list[ast.AST | None] = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
        result = []
        for index, arg in enumerate(positional):
            kind = "positional_only" if index < len(args.posonlyargs) else "positional_or_keyword"
            result.append(self._arg_record(arg, kind, defaults[index]))
        if args.vararg:
            result.append(self._arg_record(args.vararg, "var_positional", None))
        for arg, default in zip(args.kwonlyargs, args.kw_defaults):
            result.append(self._arg_record(arg, "keyword_only", default))
        if args.kwarg:
            result.append(self._arg_record(args.kwarg, "var_keyword", None))
        return result

    @staticmethod
    def _signature(name: str, arguments: list[dict[str, Any]], returns: str | None, is_async: bool) -> str:
        parts: list[str] = []
        has_vararg = any(a["kind"] == "var_positional" for a in arguments)
        last_positional_only = max((i for i, a in enumerate(arguments) if a["kind"] == "positional_only"), default=-1)
        star_added = False
        for index, arg in enumerate(arguments):
            if arg["kind"] == "keyword_only" and not has_vararg and not star_added:
                parts.append("*")
                star_added = True
            prefix = {"var_positional": "*", "var_keyword": "**"}.get(arg["kind"], "")
            text = prefix + arg["name"]
            if arg["annotation"]:
                text += f": {arg['annotation']}"
            if arg["has_default"]:
                text += (" = " if arg["annotation"] else "=") + (arg["default"] or "...")
            parts.append(text)
            if index == last_positional_only:
                parts.append("/")
        signature = f"{'async ' if is_async else ''}def {name}({', '.join(parts)})"
        if returns:
            signature += f" -> {returns}"
        return Utils.truncate_text(signature, 400)

    def _chunks(self, record: dict[str, Any], start: int, end: int) -> None:
        if end - start + 1 > self.cfg.chunk_threshold_lines:
            record["source_chunks"] = [
                {"index": i, "start_line": a, "end_line": b}
                for i, (a, b) in enumerate(
                    Utils.chunk_line_ranges(start, end, self.cfg.chunk_max_lines, self.cfg.chunk_overlap_lines)
                )
            ]

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        parent = self._scope
        for decorator in node.decorator_list:
            self._scan(decorator)
        for default in [*node.args.defaults, *[d for d in node.args.kw_defaults if d is not None]]:
            self._scan(default)

        is_async = isinstance(node, ast.AsyncFunctionDef)
        qualname = f"{parent.qualname}.{node.name}" if parent.qualname else node.name
        kind = {"class": "method", "function": "nested_function"}.get(parent.kind, "function")
        function_id = self._unique_id(qualname)
        decorators = [self._unparse(d) or "" for d in node.decorator_list]
        arguments = self._extract_arguments(node.args)
        returns = self._unparse(node.returns)
        method_type = _method_type(decorators) if kind == "method" else None
        line_start = min([node.lineno, *[d.lineno for d in node.decorator_list]])
        line_end = getattr(node, "end_lineno", None) or node.lineno
        decorator_names = {d.split("(")[0].rsplit(".", 1)[-1] for d in decorators}

        record: dict[str, Any] = {
            "id": function_id,
            "name": node.name,
            "qualified_name": qualname,
            "module": self.module,
            "file": self.rel_path,
            "kind": kind,
            "method_type": method_type,
            "is_async": is_async,
            "is_abstract": bool(decorator_names & {"abstractmethod", "abstractproperty"}),
            "parent": parent.id if parent.kind in ("class", "function") else None,
            "parent_type": parent.kind if parent.kind in ("class", "function") else "module",
            "line_start": line_start,
            "line_end": line_end,
            "line_count": line_end - line_start + 1,
            "definition_line": node.lineno,
            "signature": self._signature(node.name, arguments, returns, is_async),
            "arguments": arguments,
            "returns_annotation": returns,
            "docstring": self._docstring(node),
            "decorators": decorators,
            "nested_functions": [],
            "nested_classes": [],
        }
        self.functions.append(record)
        self.defs.setdefault(qualname, (function_id, kind))
        if parent.kind == "class":
            parent.record["methods"].append(function_id)            # type: ignore[index]
        elif parent.kind == "function":
            parent.record["nested_functions"].append(function_id)   # type: ignore[index]
        else:
            self.top_functions.append(function_id)

        self_name = None
        if kind == "method" and method_type != "static" and arguments:
            self_name = arguments[0]["name"]
        elif kind == "nested_function":
            self_name = parent.self_name
        scope = _Scope(
            "function", function_id, qualname, record, _Flow(self.cfg.max_outline_nodes),
            parent.id if parent.kind == "class" else parent.class_id, self_name,
        )

        all_args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        if node.args.vararg:
            all_args.append(node.args.vararg)
        if node.args.kwarg:
            all_args.append(node.args.kwarg)
        for arg in all_args:                         # Annotated parameters give variable types.
            type_name = _annotation_class_name(arg.annotation)
            if type_name:
                self.local_types[function_id][arg.arg] = type_name

        self._scope = scope
        self._visit_body(node.body)
        self._scope = parent

        flow = scope.flow
        record["is_generator"] = flow.yield_count > 0
        record["cyclomatic_complexity"] = flow.complexity()
        record["call_count"] = flow.call_count
        record["control_flow"] = flow.to_dict()
        self._chunks(record, line_start, line_end)

    def _visit_class(self, node: ast.ClassDef) -> None:
        parent = self._scope
        for expression in [*node.decorator_list, *node.bases, *[k.value for k in node.keywords]]:
            self._scan(expression)

        qualname = f"{parent.qualname}.{node.name}" if parent.qualname else node.name
        class_id = self._unique_id(qualname)
        decorators = [self._unparse(d) or "" for d in node.decorator_list]
        line_start = min([node.lineno, *[d.lineno for d in node.decorator_list]])
        line_end = getattr(node, "end_lineno", None) or node.lineno
        bases = [
            {
                "expression": _expr_name(base, strip_subscripts=True) or self._unparse(base) or "<expr>",
                "resolved": None,
                "type": "unresolved",
            }
            for base in node.bases
        ]
        keywords = [
            f"{k.arg}={self._unparse(k.value, 60)}" if k.arg else f"**{self._unparse(k.value, 60)}"
            for k in node.keywords
        ]
        record: dict[str, Any] = {
            "id": class_id,
            "name": node.name,
            "qualified_name": qualname,
            "module": self.module,
            "file": self.rel_path,
            "parent": parent.id if parent.kind in ("class", "function") else None,
            "parent_type": parent.kind if parent.kind in ("class", "function") else "module",
            "line_start": line_start,
            "line_end": line_end,
            "line_count": line_end - line_start + 1,
            "definition_line": node.lineno,
            "bases": bases,
            "keywords": keywords,
            "decorators": decorators,
            "docstring": self._docstring(node),
            "methods": [],
            "nested_classes": [],
            "class_attributes": [],
            "instance_attributes": [],
            "stereotypes": [],
            "subclasses": [],
        }
        self.classes.append(record)
        self._class_records[class_id] = record
        self.defs.setdefault(qualname, (class_id, "class"))
        if parent.kind == "class":
            parent.record["nested_classes"].append(class_id)          # type: ignore[index]
        elif parent.kind == "function":
            parent.record["nested_classes"].append(class_id)          # type: ignore[index]
        else:
            self.top_classes.append(class_id)

        scope = _Scope("class", class_id, qualname, record, _Flow(self.cfg.max_outline_nodes), class_id, None)
        self._scope = scope
        self._visit_body(node.body)
        self._scope = parent
        self._chunks(record, line_start, line_end)

    # -- control flow ------------------------------------------------------- #

    def _enter(self) -> None:
        scope = self._scope
        scope.depth += 1
        scope.flow.note_depth(scope.depth)

    def _leave(self) -> None:
        self._scope.depth -= 1

    def _visit_if(self, node: ast.If) -> None:
        scope = self._scope
        if scope.kind == "module" and _is_main_guard(node.test):
            self._visit_main_guard(node)
            return
        flow = scope.flow
        current: ast.If = node
        is_elif = False
        while True:
            if is_elif:
                flow.elif_count += 1
            else:
                flow.if_count += 1
            flow.add_outline("elif" if is_elif else "if", current.lineno, scope.depth, self._unparse(current.test, 80))
            self._scan(current.test)
            type_checking = _is_type_checking(current.test)
            self._enter()
            if type_checking:
                self._type_checking += 1
            self._visit_body(current.body)
            if type_checking:
                self._type_checking -= 1
            self._leave()

            orelse = current.orelse
            if len(orelse) == 1 and type(orelse[0]) is ast.If:      # elif chain, handled iteratively.
                current = orelse[0]
                is_elif = True
                continue
            if orelse:
                flow.else_count += 1
                flow.add_outline("else", orelse[0].lineno, scope.depth)
                self._enter()
                self._visit_body(orelse)
                self._leave()
            break

    def _visit_main_guard(self, node: ast.If) -> None:
        parent = self._scope
        if self.main_scope is None:
            self.main_scope = _Scope(
                "main", f"{self.module}:<main>", "", None, _Flow(self.cfg.max_outline_nodes), None, None
            )
        self.main_guards.append({
            "line": node.lineno,
            "end_line": getattr(node, "end_lineno", None) or node.lineno,
            "id": self.main_scope.id,
        })
        self._scope = self.main_scope
        self._visit_body(node.body)
        self._scope = parent
        if node.orelse:
            self._visit_body(node.orelse)

    def _visit_for(self, node: ast.For | ast.AsyncFor) -> None:
        scope = self._scope
        flow = scope.flow
        is_async = isinstance(node, ast.AsyncFor)
        if is_async:
            flow.async_for_count += 1
        else:
            flow.for_count += 1
        flow.add_outline(
            "async for" if is_async else "for", node.lineno, scope.depth,
            f"{self._unparse(node.target, 40)} in {self._unparse(node.iter, 60)}",
        )
        self._scan(node.iter)
        self._enter()
        self._visit_body(node.body)
        self._leave()
        if node.orelse:
            flow.add_outline("else", node.orelse[0].lineno, scope.depth, "loop completed without break")
            self._enter()
            self._visit_body(node.orelse)
            self._leave()

    def _visit_while(self, node: ast.While) -> None:
        scope = self._scope
        flow = scope.flow
        flow.while_count += 1
        flow.add_outline("while", node.lineno, scope.depth, self._unparse(node.test, 80))
        self._scan(node.test)
        self._enter()
        self._visit_body(node.body)
        self._leave()
        if node.orelse:
            self._enter()
            self._visit_body(node.orelse)
            self._leave()

    @staticmethod
    def _handler_names(handler: ast.ExceptHandler) -> list[str]:
        if handler.type is None:
            return []
        elements = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
        return [name for name in (_expr_name(e, strip_subscripts=True) for e in elements) if name]

    def _visit_try(self, node: ast.Try) -> None:
        scope = self._scope
        flow = scope.flow
        flow.try_count += 1
        flow.add_outline("try", node.lineno, scope.depth)
        catches_import_error = any(
            name in ("ImportError", "ModuleNotFoundError")
            for handler in node.handlers for name in self._handler_names(handler)
        )
        self._enter()
        if catches_import_error:
            self._optional_import += 1
        self._visit_body(node.body)
        if catches_import_error:
            self._optional_import -= 1
        self._leave()

        for handler in node.handlers:
            flow.handler_count += 1
            names = self._handler_names(handler)
            for name in names or ["bare except"]:
                flow.note_handled(name)
            flow.add_outline("except", handler.lineno, scope.depth, ", ".join(names) or "bare except")
            if handler.type is not None:
                self._scan(handler.type)
            self._enter()
            self._visit_body(handler.body)
            self._leave()
        if node.orelse:
            flow.try_else_count += 1
            flow.add_outline("else", node.orelse[0].lineno, scope.depth, "no exception raised")
            self._enter()
            self._visit_body(node.orelse)
            self._leave()
        if node.finalbody:
            flow.finally_count += 1
            flow.add_outline("finally", node.finalbody[0].lineno, scope.depth)
            self._enter()
            self._visit_body(node.finalbody)
            self._leave()

    def _visit_with(self, node: ast.With | ast.AsyncWith) -> None:
        scope = self._scope
        flow = scope.flow
        flow.with_count += 1
        texts = []
        for item in node.items:
            self._scan(item.context_expr)
            if item.optional_vars is not None:
                self._scan(item.optional_vars)
            texts.append(self._unparse(item.context_expr, 50) or "")
            if (
                scope.kind == "function"
                and isinstance(item.optional_vars, ast.Name)
                and isinstance(item.context_expr, ast.Call)
            ):
                raw = _expr_name(item.context_expr.func, strip_subscripts=True)
                if raw and not raw.startswith("<"):
                    self.local_types[scope.id].setdefault(item.optional_vars.id, raw)
        flow.add_outline("async with" if isinstance(node, ast.AsyncWith) else "with", node.lineno, scope.depth, ", ".join(texts))
        self._enter()
        self._visit_body(node.body)
        self._leave()

    def _visit_match(self, node: Any) -> None:
        scope = self._scope
        flow = scope.flow
        flow.match_count += 1
        flow.add_outline("match", node.lineno, scope.depth, self._unparse(node.subject, 60))
        self._scan(node.subject)
        self._enter()
        for case in node.cases:
            flow.case_count += 1
            flow.add_outline("case", getattr(case.pattern, "lineno", node.lineno), scope.depth, self._unparse(case.pattern, 60))
            if case.guard is not None:
                self._scan(case.guard)
            self._enter()
            self._visit_body(case.body)
            self._leave()
        self._leave()

    def _visit_return(self, node: ast.Return) -> None:
        scope = self._scope
        flow = scope.flow
        flow.return_count += 1
        text = self._unparse(node.value, 60) if node.value is not None else "None"
        flow.note_value(text or "")
        flow.add_outline("return", node.lineno, scope.depth, text)
        if node.value is not None:
            self._scan(node.value)

    def _visit_raise(self, node: ast.Raise) -> None:
        scope = self._scope
        flow = scope.flow
        flow.raise_count += 1
        name = None
        if node.exc is not None:
            target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            name = _expr_name(target, strip_subscripts=True)
            self._scan(node.exc)
        if name:
            flow.note_raised(name)
        flow.add_outline("raise", node.lineno, scope.depth, name or "re-raise")

    def _visit_assert(self, node: ast.Assert) -> None:
        self._scope.flow.assert_count += 1
        self._scan(node)

    # -- assignments -------------------------------------------------------- #

    def _visit_assign(self, node: ast.Assign | ast.AnnAssign) -> None:
        self._scan(node)
        scope = self._scope
        if isinstance(node, ast.Assign):
            targets, value, annotation = node.targets, node.value, None
        else:
            targets, value, annotation = [node.target], node.value, node.annotation
        if scope.kind == "module":
            self._record_global(targets, value, annotation, node.lineno)
        elif scope.kind == "class":
            self._record_class_attributes(targets, value, annotation, node.lineno)
        elif scope.kind == "function":
            self._record_function_assignment(targets, value, annotation, node.lineno)

    def _record_global(self, targets: list[ast.AST], value: ast.AST | None, annotation: ast.AST | None, line: int) -> None:
        annotation_text = self._unparse(annotation, 80)
        for target in targets:
            for name in _target_names(target):
                if name == "__all__" and isinstance(value, (ast.List, ast.Tuple)):
                    self.exports = [e.value for e in value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
                is_constant = bool(_CONSTANT_NAME.match(name)) or bool(annotation_text and "Final" in annotation_text)
                entry = {
                    "name": name,
                    "line": line,
                    "kind": "constant" if is_constant else "variable",
                    "annotation": annotation_text,
                    "value": self._value_text(name, value),
                    "value_type": _value_type(value),
                    "conditional": self._scope.depth > 0,
                }
                (self.constants if is_constant else self.global_variables).append(entry)

    def _record_class_attributes(self, targets: list[ast.AST], value: ast.AST | None, annotation: ast.AST | None, line: int) -> None:
        scope = self._scope
        record = scope.record
        assert record is not None
        for target in targets:
            for name in _target_names(target):
                if len(record["class_attributes"]) >= self.cfg.max_class_attributes:
                    record["class_attributes_truncated"] = True
                    continue
                record["class_attributes"].append({
                    "name": name, "line": line, "annotation": self._unparse(annotation, 80),
                    "value": self._value_text(name, value), "value_type": _value_type(value),
                })
                type_name = _annotation_class_name(annotation)
                if not type_name and isinstance(value, ast.Call):
                    raw = _expr_name(value.func, strip_subscripts=True)
                    type_name = raw if raw and not raw.startswith("<") else None
                if type_name:
                    self.attr_types[scope.id].setdefault(name, type_name)

    def _record_function_assignment(self, targets: list[ast.AST], value: ast.AST | None, annotation: ast.AST | None, line: int) -> None:
        scope = self._scope
        if isinstance(value, ast.Await):
            value = value.value
        for target in targets:
            if isinstance(target, ast.Name):
                type_name = _annotation_class_name(annotation)
                if not type_name and isinstance(value, ast.Call):
                    raw = _expr_name(value.func, strip_subscripts=True)
                    type_name = raw if raw and not raw.startswith("<") else None
                if type_name:
                    self.local_types[scope.id].setdefault(target.id, type_name)
            elif (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and scope.class_id
                and target.value.id in (scope.self_name, "self", "cls")
            ):
                self._record_instance_attribute(target.attr, value, annotation, line)

    def _record_instance_attribute(self, name: str, value: ast.AST | None, annotation: ast.AST | None, line: int) -> None:
        scope = self._scope
        record = self._class_records.get(scope.class_id or "")
        if record is None:
            return
        type_name: str | None = None
        type_hint: str | None = None
        if annotation is not None:
            type_name, type_hint = _annotation_class_name(annotation), self._unparse(annotation, 60)
        elif isinstance(value, ast.Call):
            raw = _expr_name(value.func, strip_subscripts=True)
            if raw and not raw.startswith("<"):
                type_name = type_hint = raw
        elif isinstance(value, ast.Name):
            type_name = self.local_types.get(scope.id, {}).get(value.id)
            type_hint = type_name
        elif isinstance(value, ast.Constant):
            type_hint = _value_type(value)
        seen = self._instance_seen[record["id"]]
        if name not in seen and len(record["instance_attributes"]) < self.cfg.max_class_attributes:
            seen.add(name)
            record["instance_attributes"].append(
                {"name": name, "type_hint": type_hint, "line": line, "defined_in": scope.qualname}
            )
        if type_name:
            self.attr_types[record["id"]].setdefault(name, type_name)

    # -- imports #

    def _import_record(self, kind: str, target: str | None, level: int, names: list[dict[str, Any]], line: int) -> dict[str, Any]:
        scope = self._scope
        if kind == "import":
            item = names[0]
            statement = f"import {item['name']}" + (f" as {item['alias']}" if item["alias"] else "")
        else:
            listed = ", ".join(n["name"] + (f" as {n['alias']}" if n["alias"] else "") for n in names)
            statement = Utils.truncate_text(f"from {'.' * level}{target or ''} import {listed}", 160)
        return {
            "module": self.module,
            "file": self.rel_path,
            "line": line,
            "type": kind,
            "target": target or "",
            "level": level,
            "names": names,
            "statement": statement,
            "scope": scope.kind,
            "conditional": scope.depth > 0,
            "type_checking": self._type_checking > 0,
            "optional": self._optional_import > 0,
        }

    def _visit_import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.imports.append(
                self._import_record("import", alias.name, 0, [{"name": alias.name, "alias": alias.asname}], node.lineno)
            )

    def _visit_import_from(self, node: ast.ImportFrom) -> None:
        names = [{"name": a.name, "alias": a.asname} for a in node.names]
        self.imports.append(self._import_record("from", node.module, node.level or 0, names, node.lineno))


def _analyze_file(
    abs_path: str,
    rel_path: str,
    module: str,
    is_package: bool,
    cfg: AnalyzerConfig,
) -> tuple[_ModuleResult, list[dict[str, Any]]]:
    """Reads, parses and analyzes one file. Problems become parsing_errors, never exceptions."""
    record: dict[str, Any] = {
        "name": module,
        "path": rel_path,
        "is_package_init": is_package,
        "package": Utils.module_package(module, is_package),
        "size_bytes": 0,
        "encoding": None,
        "line_count": 0,
        "code_lines": 0,
        "comment_lines": 0,
        "blank_lines": 0,
        "parse_status": "ok",
        "docstring": None,
        "classes": [],
        "functions": [],
        "global_variables": [],
        "constants": [],
        "exports": None,
        "has_main_guard": False,
        "main_guard": None,
        "import_count": 0,
        "control_flow": None,
    }
    result = _ModuleResult(record=record, is_package=is_package)
    errors: list[dict[str, Any]] = []

    try:
        record["size_bytes"] = os.path.getsize(abs_path)
        text, encoding = Utils.read_text_with_encoding(abs_path, max_bytes=cfg.max_file_bytes)
    except Utils.FileTooLargeError as exc:
        record["parse_status"] = "too_large"
        errors.append(_error_entry(rel_path, module, "FileTooLarge", str(exc)))
        return result, errors
    except OSError as exc:
        record["parse_status"] = "read_error"
        errors.append(_error_entry(rel_path, module, "ReadError", f"{type(exc).__name__}: {exc}"))
        return result, errors

    record["encoding"] = encoding
    total, code, comment, blank = _count_lines(text)
    record.update(line_count=total, code_lines=code, comment_lines=comment, blank_lines=blank)
    if encoding not in ("utf-8", "utf-8-sig", "ascii"):
        errors.append(_error_entry(
            rel_path, module, "NonUtf8Encoding", f"File is not UTF-8; decoded as {encoding}.", severity="warning"
        ))

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # Invalid escape sequences etc. are not our concern.
            tree = ast.parse(text, filename=rel_path)
    except SyntaxError as exc:
        record["parse_status"] = "syntax_error"
        errors.append(_error_entry(
            rel_path, module, type(exc).__name__, exc.msg or "Invalid syntax",
            line=exc.lineno, column=exc.offset, text=exc.text,
        ))
        return result, errors
    except (ValueError, RecursionError, MemoryError, OverflowError) as exc:
        record["parse_status"] = "syntax_error"
        errors.append(_error_entry(rel_path, module, type(exc).__name__, str(exc) or "The file could not be parsed."))
        return result, errors

    analyzer = _ModuleAnalyzer(module, rel_path, is_package, tree, cfg)
    try:
        analyzer.run()
    except Exception as exc:  # noqa: BLE001 - includes RecursionError; keep the rest of the project going.
        logger.warning("Analysis of %s failed: %s", rel_path, exc, exc_info=True)
        record["parse_status"] = "analysis_error"
        errors.append(_error_entry(rel_path, module, type(exc).__name__, f"Analysis stopped: {exc}"))
        return result, errors

    result.classes = analyzer.classes
    result.functions = analyzer.functions
    result.imports = analyzer.imports
    result.calls = analyzer.calls
    result.defs = analyzer.defs
    result.local_types = dict(analyzer.local_types)
    result.attr_types = dict(analyzer.attr_types)
    result.main_guards = analyzer.main_guards

    main_scope = analyzer.main_scope
    record.update(
        docstring=analyzer._docstring(tree),
        classes=analyzer.top_classes,
        functions=analyzer.top_functions,
        global_variables=analyzer.global_variables,
        constants=analyzer.constants,
        exports=analyzer.exports,
        has_main_guard=bool(analyzer.main_guards),
        main_guard=(
            {"lines": [g["line"] for g in analyzer.main_guards], "caller_id": main_scope.id,
             "control_flow": main_scope.flow.to_dict()}
            if main_scope is not None else None
        ),
        import_count=len(analyzer.imports),
        control_flow=analyzer.module_scope.flow.to_dict(),
    )
    if total > cfg.chunk_threshold_lines:
        analyzer._chunks(record, 1, total)
    return result, errors


def _assign_module_names(rel_paths: list[str], project_name: str) -> tuple[dict[str, str], dict[str, str]]:
    """
    Returns (names, alias_map).

    names maps each relative path to its module name ("pkg/sub/mod.py" -> "pkg.sub.mod",
    "src/pkg/mod.py" -> "pkg.mod" in a src layout). alias_map maps every name an import
    could use (including the unstripped path name) to the canonical module name.
    """
    path_set = set(rel_paths)
    strip: tuple[str, ...] = ()
    if "src/__init__.py" not in path_set and any(p.startswith("src/") for p in rel_paths):
        strip = ("src",)

    plain = {p: Utils.path_to_module_name(p) or "__init__" for p in rel_paths}
    plain_names = set(plain.values())
    names: dict[str, str] = {}
    used: set[str] = set()
    for path in sorted(rel_paths):
        candidate = Utils.path_to_module_name(path, strip_prefixes=strip) or "__init__"
        if candidate != plain[path] and (candidate in plain_names or candidate in used):
            candidate = plain[path]
        base, counter = candidate, 2
        while candidate in used:                  # Two files that map to one name (pkg.py and pkg/__init__.py).
            candidate = f"{base}~{counter}"
            counter += 1
        used.add(candidate)
        names[path] = candidate

    alias_map = {name: name for name in names.values()}
    for path, name in names.items():
        alias_map.setdefault(plain[path], name)
        if "__init__.py" in path_set and project_name:
            alias_map.setdefault(f"{project_name}.{name}", name)
    if "__init__.py" in path_set and project_name:
        alias_map.setdefault(project_name, names["__init__.py"])
    return names, alias_map


def _build_structure(project_name: str, files: dict[str, dict[str, Any]], init_dirs: set[str]) -> dict[str, Any]:
    root: dict[str, Any] = {"name": project_name, "type": "directory", "path": "", "is_package": False, "children": []}
    directories: dict[str, dict[str, Any]] = {"": root}
    max_depth = 0
    for path in sorted(files, key=str.casefold):
        parts = path.split("/")
        max_depth = max(max_depth, len(parts) - 1)
        for index in range(len(parts) - 1):
            dir_path = "/".join(parts[: index + 1])
            if dir_path not in directories:
                node = {
                    "name": parts[index], "type": "directory", "path": dir_path,
                    "is_package": dir_path in init_dirs, "children": [],
                }
                directories["/".join(parts[:index])]["children"].append(node)
                directories[dir_path] = node
        info = files[path]
        directories["/".join(parts[:-1])]["children"].append({
            "name": parts[-1], "type": "file", "path": path, "module": info["name"],
            "lines": info["line_count"], "size_bytes": info["size_bytes"], "parse_status": info["parse_status"],
        })
    stack = [root]
    while stack:                                   # Directories first, then files, both alphabetical.
        node = stack.pop()
        node["children"].sort(key=lambda c: (c["type"] != "directory", c["name"].casefold()))
        stack.extend(c for c in node["children"] if c["type"] == "directory")
    dir_list = sorted(d for d in directories if d)
    return {
        "tree": root,
        "directories": dir_list,
        "packages": [d for d in dir_list if d in init_dirs],
        "file_count": len(files),
        "directory_count": len(dir_list),
        "max_depth": max_depth,
    }

class _ModuleLookup:
    """Maps the module names used in import statements to the project's module names."""

    def __init__(self, alias_map: dict[str, str], packages: dict[str, str]) -> None:
        self.alias_map = alias_map
        self.packages = packages                   # module -> its package

    def find(self, importer: str, dotted: str, exact: bool = False) -> str | None:
        if not dotted:
            return None
        hit = self.alias_map.get(dotted)
        if hit or exact:
            return hit
        package = self.packages.get(importer, "")  # Script-style import of a sibling module.
        return self.alias_map.get(f"{package}.{dotted}") if package else None


def _short_cycle(start: str, component: set[str], adjacency: dict[str, list[str]]) -> list[str]:
    """Shortest import cycle through `start`, restricted to one strongly connected component."""
    parents: dict[str, str | None] = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for nxt in adjacency.get(node, ()):
            if nxt == start:
                chain = [node]
                while parents[chain[-1]] is not None:
                    chain.append(parents[chain[-1]])  # type: ignore[arg-type]
                chain.reverse()                        # start ... node
                return [*chain, start]
            if nxt in component and nxt not in parents:
                parents[nxt] = node
                queue.append(nxt)
    return [start]


def _strongly_connected(nodes: list[str], adjacency: dict[str, list[str]]) -> list[list[str]]:
    """Tarjan's algorithm, iterative so very large graphs cannot exhaust the recursion limit."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []
    counter = 0
    for root in nodes:
        if root in index:
            continue
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        work = [(root, iter(adjacency.get(root, ())))]
        while work:
            node, neighbours = work[-1]
            descended = False
            for nxt in neighbours:
                if nxt not in index:
                    index[nxt] = low[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, iter(adjacency.get(nxt, ()))))
                    descended = True
                    break
                if nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
            if descended:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                component = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(component)
    return components


def _process_imports(
    results: dict[str, _ModuleResult],
    lookup: _ModuleLookup,
    cfg: AnalyzerConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Classifies every import and builds the internal graph and the external dependency summary."""
    edge_map: dict[tuple[str, str], dict[str, Any]] = {}
    unresolved: list[dict[str, Any]] = []
    external: dict[str, dict[str, Any]] = {}

    for module in sorted(results):
        result = results[module]
        for imp in result.imports:
            level = imp["level"]
            base: str | None
            targets: list[str] = []
            imported: list[str] = []

            if imp["type"] == "import":
                base = imp["target"]
                internal = lookup.find(module, base)
                if not internal:                                  # "import a.b.c" may only match package "a.b".
                    parts = base.split(".")
                    for k in range(len(parts) - 1, 0, -1):
                        internal = lookup.find(module, ".".join(parts[:k]))
                        if internal:
                            break
                if internal:
                    targets.append(internal)
                imported.append(base)
            else:
                base = Utils.resolve_relative_import(module, level, imp["target"] or None, is_package=result.is_package) if level else imp["target"]
                if base is not None:
                    base_internal = lookup.find(module, base, exact=bool(level))
                    for item in imp["names"]:
                        name = item["name"]
                        if name == "*":
                            if base_internal:
                                targets.append(base_internal)
                            imported.append(base or "*")
                            continue
                        sub = f"{base}.{name}" if base else name
                        sub_internal = lookup.find(module, sub, exact=bool(level))
                        if sub_internal:
                            targets.append(sub_internal)
                        elif base_internal:
                            targets.append(base_internal)
                        imported.append(sub)

            targets = [t for t in dict.fromkeys(targets)]
            if targets:
                classification = "internal"
            elif level > 0 or base is None:
                classification = "unresolved_relative"
            else:
                classification = "standard_library" if Utils.top_level_package(base) in STDLIB_MODULES else "third_party"

            package = Utils.top_level_package(base) if (base and classification in ("standard_library", "third_party")) else None
            imp.update(
                absolute_target=base, classification=classification,
                resolves_to=[t for t in targets if t != module], package=package,
            )

            if classification == "unresolved_relative":
                unresolved.append({
                    "module": module, "file": imp["file"], "line": imp["line"], "statement": imp["statement"],
                    "reason": "relative import climbs above the project root" if base is None else "target module not found in the analyzed files",
                })
            elif package and package != "__future__":      # Compiler directive, not a dependency.
                entry = external.setdefault(package, {
                    "name": package, "category": classification, "import_count": 0, "modules": set(),
                    "imported_names": set(), "optional": True, "type_checking_only": True,
                })
                entry["import_count"] += 1
                entry["modules"].add(module)
                entry["imported_names"].update(imported)
                entry["optional"] = entry["optional"] and imp["optional"]
                entry["type_checking_only"] = entry["type_checking_only"] and imp["type_checking"]

            for target in imp["resolves_to"]:
                edge = edge_map.setdefault((module, target), {
                    "source": module, "target": target, "source_file": result.record["path"],
                    "target_file": results[target].record["path"], "count": 0, "lines": [], "statements": [],
                    "import_time": False, "type_checking_only": True, "optional": True,
                })
                edge["count"] += 1
                if len(edge["lines"]) < cfg.max_edge_lines:
                    edge["lines"].append(imp["line"])
                if imp["statement"] not in edge["statements"] and len(edge["statements"]) < cfg.max_edge_lines:
                    edge["statements"].append(imp["statement"])
                edge["import_time"] = edge["import_time"] or (imp["scope"] == "module" and not imp["type_checking"])
                edge["type_checking_only"] = edge["type_checking_only"] and imp["type_checking"]
                edge["optional"] = edge["optional"] and imp["optional"]

    edges = sorted(edge_map.values(), key=lambda e: (e["source"], e["target"]))
    for edge in edges:
        edge["kind"] = "import_time" if edge["import_time"] else ("type_checking" if edge["type_checking_only"] else "lazy")

    nodes = sorted(results)
    all_adjacency: dict[str, list[str]] = defaultdict(list)
    runtime_adjacency: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        all_adjacency[edge["source"]].append(edge["target"])
        if edge["import_time"]:
            runtime_adjacency[edge["source"]].append(edge["target"])

    runtime_components = [set(c) for c in _strongly_connected(nodes, runtime_adjacency) if len(c) > 1]
    cycles = []
    for component in _strongly_connected(nodes, all_adjacency):
        if len(component) < 2:
            continue
        members = set(component)
        start = sorted(members)[0]
        import_time_part = next((c for c in runtime_components if c <= members), None)
        cycles.append({
            "modules": sorted(members),
            "cycle_path": _short_cycle(start, members, all_adjacency),
            "import_time": import_time_part is not None,
            "import_time_path": (
                _short_cycle(sorted(import_time_part)[0], import_time_part, runtime_adjacency) if import_time_part else None
            ),
            "severity": "high" if import_time_part else "low",
        })
    cycles.sort(key=lambda c: (not c["import_time"], c["modules"]))

    internal_dependencies = {
        "nodes": [{"module": m, "path": results[m].record["path"]} for m in nodes],
        "edges": edges,
        "circular_dependencies": cycles,
        "unresolved": unresolved,
    }

    third_party, standard_library = [], []
    for entry in sorted(external.values(), key=lambda e: (-e["import_count"], e["name"])):
        item = {
            "name": entry["name"],
            "import_count": entry["import_count"],
            "module_count": len(entry["modules"]),
            "modules": sorted(entry["modules"])[: cfg.max_external_modules],
            "imported_names": sorted(entry["imported_names"])[:30],
            "optional": entry["optional"],
            "type_checking_only": entry["type_checking_only"],
        }
        (third_party if entry["category"] == "third_party" else standard_library).append(item)
    external_dependencies = {
        "third_party": third_party,
        "standard_library": standard_library,
        "summary": {
            "third_party_count": len(third_party),
            "standard_library_count": len(standard_library),
            "total_external_imports": sum(e["import_count"] for e in external.values()),
        },
    }
    return internal_dependencies, external_dependencies

def _kind_to_type(kind: str) -> str:
    return {"method": "method", "class": "class"}.get(kind, "function")


class _Resolver:
    """Resolves names such as `helper`, `self.run`, `np.array` or `Foo.create` to their definitions."""

    def __init__(self, results: dict[str, _ModuleResult], lookup: _ModuleLookup) -> None:
        self.results = results
        self.lookup = lookup
        self.bindings: dict[str, dict[str, tuple[Any, ...]]] = {}
        self.stars: dict[str, list[str]] = {}
        self.methods: dict[str, dict[str, str]] = defaultdict(dict)
        self.bases: dict[str, list[str]] = defaultdict(list)
        self.class_module: dict[str, str] = {}
        self._build_bindings()
        self._build_methods()
        self._resolve_bases()

    # -- setup ---------------------------------------------------------------- #

    def _build_bindings(self) -> None:
        """What each imported name refers to inside every module."""
        for module, result in self.results.items():
            table: dict[str, tuple[Any, ...]] = {}
            stars: list[str] = []
            for imp in result.imports:
                if imp["type"] == "import":
                    full = imp["target"]
                    alias = imp["names"][0]["alias"]
                    if alias:
                        table[alias] = ("module", full, None, False)
                    else:
                        table[full.split(".")[0]] = ("module", full.split(".")[0], None, False)
                    continue
                base, relative = imp.get("absolute_target"), imp["level"] > 0
                for item in imp["names"]:
                    if base is None:
                        table[item["alias"] or item["name"]] = ("unresolved", None, None, True)
                    elif item["name"] == "*":
                        stars.append(base)
                    else:
                        table[item["alias"] or item["name"]] = ("from", base, item["name"], relative)
            self.bindings[module] = table
            self.stars[module] = stars

    def _build_methods(self) -> None:
        for module, result in self.results.items():
            for cls in result.classes:
                self.class_module[cls["id"]] = module
            for function in result.functions:
                if function["parent_type"] == "class":
                    self.methods[function["parent"]].setdefault(function["name"], function["id"])

    def _resolve_bases(self) -> None:
        for module, result in self.results.items():
            for cls in result.classes:
                context = {"caller_qual": cls["qualified_name"].rpartition(".")[0]}
                for base in cls["bases"]:
                    resolved, target_type = self.resolve(module, base["expression"], context)
                    if target_type == "class" and resolved:
                        base.update(resolved=resolved, type="internal")
                        self.bases[cls["id"]].append(resolved)
                    elif target_type in ("external", "builtin"):
                        base.update(resolved=resolved, type=target_type)

    # -- lookups -------------------------------------------------------------- #

    def find_method(self, class_id: str, name: str, depth: int = 0) -> str | None:
        found = self.methods.get(class_id, {}).get(name)
        if found or depth >= 8:
            return found
        for base in self.bases.get(class_id, ()):
            found = self.find_method(base, name, depth + 1)
            if found:
                return found
        return None

    def _find_attr_type(self, class_id: str, attr: str, depth: int = 0) -> tuple[str, str] | None:
        module = self.class_module.get(class_id)
        if module:
            type_name = self.results[module].attr_types.get(class_id, {}).get(attr)
            if type_name:
                return type_name, module
        if depth < 8:
            for base in self.bases.get(class_id, ()):
                found = self._find_attr_type(base, attr, depth + 1)
                if found:
                    return found
        return None

    def lookup_symbol(self, module: str, path: list[str], depth: int = 0) -> tuple[str, str] | None:
        """Finds a definition inside a project module, following re-exports and star imports."""
        result = self.results.get(module)
        if result is None or not path or depth > 6:
            return None
        hit = result.defs.get(".".join(path))
        if hit:
            return hit
        head, rest = path[0], path[1:]
        head_def = result.defs.get(head)
        if head_def is not None:
            if head_def[1] == "class" and len(rest) == 1:
                method = self.find_method(head_def[0], rest[0])
                if method:
                    return method, "method"
            return None
        binding = self.bindings.get(module, {}).get(head)
        if binding and binding[0] == "from":
            _, base, symbol, relative = binding
            sub = self.lookup.find(module, f"{base}.{symbol}" if base else symbol, exact=relative)
            if sub:
                return self.lookup_symbol(sub, rest, depth + 1) if rest else None
            target = self.lookup.find(module, base, exact=relative) if base else None
            if target and target != module:
                return self.lookup_symbol(target, [symbol, *rest], depth + 1)
        for star in self.stars.get(module, ()):
            target = self.lookup.find(module, star)
            if target and target != module:
                hit = self.lookup_symbol(target, path, depth + 1)
                if hit:
                    return hit
        return None

    @staticmethod
    def _lookup_local(result: _ModuleResult, caller_qual: str, name: str) -> tuple[str, str] | None:
        """Nested definitions first, then module level. Class scopes are invisible from methods."""
        parts = caller_qual.split(".") if caller_qual else []
        for count in range(len(parts), -1, -1):
            prefix = ".".join(parts[:count])
            if count and count != len(parts):
                owner = result.defs.get(prefix)
                if owner and owner[1] == "class":
                    continue
            hit = result.defs.get(f"{prefix}.{name}" if prefix else name)
            if hit:
                return hit
        return None

    # -- resolution ----------------------------------------------------------- #

    def _resolve_typed(self, type_name: str, module: str, rest: list[str]) -> tuple[str | None, str]:
        """`rest` is the attribute path called on a value whose type is type_name."""
        resolved, target_type = self.resolve(module, type_name, {"caller_qual": ""})
        if not rest or not resolved:
            return None, "unresolved"
        if target_type == "class":
            method = self.find_method(resolved, rest[0]) if len(rest) == 1 else None
            return (method, "method") if method else (None, "unresolved")
        if target_type == "external" and _CAMEL_CASE.match(resolved.rsplit(".", 1)[-1]):
            return f"{resolved}.{'.'.join(rest)}", "external"
        return None, "unresolved"

    def _resolve_on_instance(self, class_id: str, rest: list[str]) -> tuple[str | None, str]:
        if not rest:
            return None, "unresolved"
        if len(rest) == 1:
            method = self.find_method(class_id, rest[0])
            return (method, "method") if method else (None, "unresolved")
        found = self._find_attr_type(class_id, rest[0])
        if found:
            return self._resolve_typed(found[0], found[1], rest[1:])
        return None, "unresolved"

    def _resolve_binding(self, module: str, binding: tuple[Any, ...], rest: list[str]) -> tuple[str | None, str]:
        kind = binding[0]
        if kind == "unresolved":
            return None, "unresolved"
        if kind == "module":
            parts = binding[1].split(".") + rest
            for count in range(len(parts), 0, -1):
                internal = self.lookup.find(module, ".".join(parts[:count]))
                if internal:
                    remainder = parts[count:]
                    hit = self.lookup_symbol(internal, remainder) if remainder else None
                    return (hit[0], _kind_to_type(hit[1])) if hit else (None, "unresolved")
            return ".".join(parts), "external"
        _, base, symbol, relative = binding
        sub = self.lookup.find(module, f"{base}.{symbol}" if base else symbol, exact=relative)
        if sub:
            hit = self.lookup_symbol(sub, rest) if rest else None
            return (hit[0], _kind_to_type(hit[1])) if hit else (None, "unresolved")
        internal_base = self.lookup.find(module, base, exact=relative) if base else None
        if internal_base:
            hit = self.lookup_symbol(internal_base, [symbol, *rest])
            return (hit[0], _kind_to_type(hit[1])) if hit else (None, "unresolved")
        if relative:
            return None, "unresolved"
        return ".".join(p for p in (base, symbol, *rest) if p), "external"

    def resolve(self, module: str, raw: str, context: dict[str, Any]) -> tuple[str | None, str]:
        """
        Resolves a callee expression written in `module`.

        Returns (target, type) with type one of function, method, class, external, builtin
        or unresolved. Internal targets are ids; external targets are dotted names.
        """
        parts = raw.split(".")
        head, rest = parts[0], parts[1:]
        result = self.results[module]
        class_id = context.get("class_id")

        if head == "super()" and class_id:
            for base in self.bases.get(class_id, ()):
                method = self.find_method(base, rest[0]) if rest else None
                if method:
                    return method, "method"
            return None, "unresolved"
        if class_id and head in (context.get("self_name"), "self", "cls"):
            return self._resolve_on_instance(class_id, rest)

        # `Foo(...).method()`: the receiver is a fresh instance of a class we may know.
        for index, part in enumerate(parts[:-1]):
            if part.endswith("()") and part != "super()":
                receiver = ".".join(parts[: index + 1])[:-2]
                if receiver and "(" not in receiver:
                    return self._resolve_typed(receiver, module, parts[index + 1:])
                break

        variable_type = result.local_types.get(context.get("caller") or "", {}).get(head)
        if variable_type and rest:
            outcome = self._resolve_typed(variable_type, module, rest)
            if outcome[1] != "unresolved":
                return outcome

        local = self._lookup_local(result, context.get("caller_qual", ""), head)
        if local:
            if not rest:
                return local[0], _kind_to_type(local[1])
            if local[1] == "class" and len(rest) == 1:
                method = self.find_method(local[0], rest[0])
                if method:
                    return method, "method"
            return None, "unresolved"

        binding = self.bindings.get(module, {}).get(head)
        if binding:
            return self._resolve_binding(module, binding, rest)
        for star in self.stars.get(module, ()):
            target = self.lookup.find(module, star)
            if target and target != module:
                hit = self.lookup_symbol(target, parts)
                if hit:
                    return hit[0], _kind_to_type(hit[1])
        if head in _BUILTIN_NAMES:
            return raw, "builtin"
        return None, "unresolved"


def _resolve_calls(results: dict[str, _ModuleResult], resolver: _Resolver) -> tuple[list[dict[str, Any]], int]:
    """Builds the deduplicated call_relationships list. Returns (edges, builtin call count)."""
    edges: list[dict[str, Any]] = []
    builtin_calls = 0
    for module in sorted(results):
        for (caller, raw), call in results[module].calls.items():
            resolved, target_type = resolver.resolve(module, raw, {**call, "caller": caller})
            if target_type == "builtin":
                builtin_calls += call["count"]
                continue
            is_internal = target_type in ("function", "method", "class")
            edges.append({
                "caller": caller,
                "caller_module": module,
                "caller_type": call["caller_kind"],
                "callee": raw,
                "resolved": resolved,
                "target_type": target_type,
                "target_module": resolved.split(":", 1)[0] if (is_internal and resolved) else None,
                "package": Utils.top_level_package(resolved) if (target_type == "external" and resolved) else None,
                "is_instantiation": target_type == "class" or (
                    target_type == "external" and bool(resolved and _CAMEL_CASE.match(resolved.rsplit(".", 1)[-1]))
                ),
                "is_await": call["awaited"],
                "count": call["count"],
                "lines": sorted(call["lines"]),
            })
    edges.sort(key=lambda e: (e["caller_module"], e["caller"], e["callee"]))
    return edges, builtin_calls

def _is_exception_name(name: str) -> bool:
    if name.endswith(("Error", "Exception", "Warning")):
        return True
    candidate = getattr(builtins, name, None)
    return isinstance(candidate, type) and issubclass(candidate, BaseException)


def _finalize_classes(results: dict[str, _ModuleResult]) -> None:
    """Adds stereotypes (dataclass, enum, exception, abstract...) and subclass links."""
    records = {cls["id"]: cls for result in results.values() for cls in result.classes}
    abstract_owners = {f["parent"] for r in results.values() for f in r.functions if f.get("is_abstract")}
    exceptions: set[str] = set()

    for cls in records.values():
        names = [b["expression"].rsplit(".", 1)[-1] for b in cls["bases"]]
        decorators = {d.split("(")[0].rsplit(".", 1)[-1] for d in cls["decorators"]}
        stereotypes: list[str] = []
        if "dataclass" in decorators:
            stereotypes.append("dataclass")
        if _ENUM_BASES & set(names):
            stereotypes.append("enum")
        if "Protocol" in names:
            stereotypes.append("protocol")
        if "TypedDict" in names:
            stereotypes.append("typeddict")
        if "NamedTuple" in names:
            stereotypes.append("namedtuple")
        if "BaseModel" in names:
            stereotypes.append("pydantic_model")
        if "ABC" in names or any("ABCMeta" in k for k in cls["keywords"]) or cls["id"] in abstract_owners:
            stereotypes.append("abstract")
        if any(_is_exception_name(n) for n in names):
            exceptions.add(cls["id"])
        cls["stereotypes"] = stereotypes

    changed, passes = True, 0
    while changed and passes < 10:               # Propagate "exception" through project subclasses.
        changed, passes = False, passes + 1
        for cls in records.values():
            if cls["id"] not in exceptions and any(
                b["type"] == "internal" and b["resolved"] in exceptions for b in cls["bases"]
            ):
                exceptions.add(cls["id"])
                changed = True
    for class_id in exceptions:
        records[class_id]["stereotypes"].append("exception")

    for cls in records.values():
        for base in cls["bases"]:
            if base["type"] == "internal" and base["resolved"] in records:
                records[base["resolved"]]["subclasses"].append(cls["id"])


def _detect_entry_points(
    results: dict[str, _ModuleResult],
    call_edges: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Finds the places where execution of the project can start."""
    by_caller: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for edge in call_edges:
        by_caller[edge["caller"]].append(edge)

    def calls_of(caller_id: str) -> list[dict[str, Any]]:
        ordered = sorted(by_caller.get(caller_id, []), key=lambda e: (e["lines"][0] if e["lines"] else 0))
        return [
            {"callee": e["callee"], "resolved": e["resolved"], "target_type": e["target_type"]}
            for e in ordered[:15]
        ]

    entries: list[dict[str, Any]] = []
    route_count = 0
    for module in sorted(results):
        result = results[module]
        path = result.record["path"]
        base_name = os.path.basename(path)
        module_edges = by_caller.get(f"{module}:<module>", [])

        def add(entry_type: str, line: int, description: str, **extra: Any) -> None:
            entries.append({"type": entry_type, "module": module, "file": path, "line": line,
                            "description": description, **extra})

        for guard in result.main_guards:
            add("main_guard", guard["line"], "Runs when the file is executed as a script.",
                id=guard["id"], calls=calls_of(guard["id"]))
        if base_name == "__main__.py":
            add("package_main", 1, "Runs when the package is executed with python -m.", id=f"{module}:<module>", calls=calls_of(f"{module}:<module>"))
        if base_name == "manage.py" and any(e["callee"].endswith("execute_from_command_line") for e in module_edges):
            add("django_manage", 1, "Django management command runner.", id=f"{module}:<module>")
        if base_name in ("wsgi.py", "asgi.py"):
            add("wsgi_application" if base_name == "wsgi.py" else "asgi_application", 1,
                f"{base_name[:-3].upper()} application entry point.", id=f"{module}:<module>")
        if base_name == "setup.py" and any(e["callee"].rsplit(".", 1)[-1] == "setup" for e in module_edges):
            add("setup_script", 1, "Packaging script.", id=f"{module}:<module>")

        if any(e["package"] == "streamlit" for e in module_edges):
            add("streamlit_app", 1, "Streamlit application (renders when the script runs).", framework="streamlit",
                id=f"{module}:<module>", calls=calls_of(f"{module}:<module>"))
        for edge in module_edges:
            if edge["package"] in _WEB_FRAMEWORKS and edge["is_instantiation"]:
                add("web_application", edge["lines"][0] if edge["lines"] else 1,
                    f"{edge['package']} application object ({edge['callee']}).", framework=edge["package"],
                    id=f"{module}:<module>")

        for function in result.functions:
            if function["kind"] == "function" and function["name"] in _MAIN_FUNCTION_NAMES:
                add("main_function", function["line_start"], f"Function {function['name']}() looks like a program entry.",
                    id=function["id"], name=function["name"], is_async=function["is_async"], calls=calls_of(function["id"]))
            for decorator in function["decorators"]:
                if _CLI_DECORATOR.match(decorator) and any(k in decorator for k in ("click", "typer", "command", "group")):
                    add("cli_command", function["line_start"], f"Command line command {function['name']}().",
                        id=function["id"], name=function["name"], decorator=decorator)
                    break
                if _ROUTE_DECORATOR.match(decorator) and route_count < _MAX_ROUTE_ENTRIES:
                    route_count += 1
                    add("http_route", function["line_start"], f"HTTP handler {function['name']}().",
                        id=function["id"], name=function["name"], decorator=decorator)
                    break

    entries.sort(key=lambda e: (_ENTRY_PRIORITY.index(e["type"]), e["module"], e["line"]))
    return entries


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #

def _percent(part: int, whole: int) -> float:
    return round(100.0 * part / whole, 1) if whole else 0.0


def _build_statistics(
    modules: list[dict[str, Any]],
    classes: list[dict[str, Any]],
    functions: list[dict[str, Any]],
    imports: list[dict[str, Any]],
    structure: dict[str, Any],
    internal: dict[str, Any],
    external: dict[str, Any],
    call_edges: list[dict[str, Any]],
    builtin_calls: int,
    entries: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    cfg: AnalyzerConfig,
) -> dict[str, Any]:
    kinds = defaultdict(int)
    for function in functions:
        kinds[function["kind"]] += 1

    flows = [f["control_flow"] for f in functions if f.get("control_flow")]
    flows += [m["control_flow"] for m in modules if m.get("control_flow")]
    flows += [m["main_guard"]["control_flow"] for m in modules if m.get("main_guard")]

    def total(path: tuple[str, ...]) -> int:
        count = 0
        for flow in flows:
            node: Any = flow
            for key in path:
                node = node[key]
            count += node
        return count

    documented_modules = sum(1 for m in modules if m["docstring"])
    documented_classes = sum(1 for c in classes if c["docstring"])
    documented_functions = sum(1 for f in functions if f["docstring"])
    documented = documented_modules + documented_classes + documented_functions
    definitions = len(modules) + len(classes) + len(functions)
    with_return = sum(1 for f in functions if f["returns_annotation"])
    lengths = [f["line_count"] for f in functions]

    def ranked(key: str) -> list[dict[str, Any]]:
        top = sorted(functions, key=lambda f: (-f[key], f["id"]))[: cfg.top_n]
        return [{"id": f["id"], "file": f["file"], "line_start": f["line_start"], "line_count": f["line_count"],
                 "cyclomatic_complexity": f["cyclomatic_complexity"]} for f in top]

    cycles = internal["circular_dependencies"]
    edges_by_type = defaultdict(int)
    for edge in call_edges:
        edges_by_type[edge["target_type"]] += 1

    return {
        "files_total": len(modules),
        "files_analyzed": sum(1 for m in modules if m["parse_status"] == "ok"),
        "files_with_errors": len({e["file"] for e in errors if e["severity"] == "error"}),
        "total_lines": sum(m["line_count"] for m in modules),
        "code_lines": sum(m["code_lines"] for m in modules),
        "comment_lines": sum(m["comment_lines"] for m in modules),
        "blank_lines": sum(m["blank_lines"] for m in modules),
        "modules": len(modules),
        "packages": len(structure["packages"]),
        "classes": len(classes),
        "functions": kinds["function"],
        "methods": kinds["method"],
        "nested_functions": kinds["nested_function"],
        "functions_total": len(functions),
        "async_functions": sum(1 for f in functions if f["is_async"]),
        "generator_functions": sum(1 for f in functions if f.get("is_generator")),
        "decorated_functions": sum(1 for f in functions if f["decorators"]),
        "imports": len(imports),
        "internal_dependency_edges": len(internal["edges"]),
        "third_party_packages": external["summary"]["third_party_count"],
        "standard_library_packages": external["summary"]["standard_library_count"],
        "call_edges": len(call_edges),
        "internal_call_edges": sum(edges_by_type[t] for t in ("function", "method", "class")),
        "external_call_edges": edges_by_type["external"],
        "unresolved_call_edges": edges_by_type["unresolved"],
        "builtin_calls": builtin_calls,
        "class_instantiations": sum(1 for e in call_edges if e["is_instantiation"]),
        "circular_dependencies": len(cycles),
        "import_time_cycles": sum(1 for c in cycles if c["import_time"]),
        "entry_points": len(entries),
        "global_variables": sum(len(m["global_variables"]) for m in modules),
        "constants": sum(len(m["constants"]) for m in modules),
        "conditionals": total(("conditionals", "if")) + total(("conditionals", "elif")) + total(("conditionals", "match")),
        "loops": total(("loops", "for")) + total(("loops", "while")),
        "try_blocks": total(("exception_handling", "try_blocks")),
        "return_statements": total(("returns", "count")),
        "docstring_coverage_percent": _percent(documented, definitions),
        "return_annotation_coverage_percent": _percent(with_return, len(functions)),
        "average_function_lines": round(sum(lengths) / len(lengths), 1) if lengths else 0.0,
        "max_function_lines": max(lengths, default=0),
        "longest_functions": ranked("line_count"),
        "most_complex_functions": ranked("cyclomatic_complexity"),
    }



def _derive_project_name(root: str) -> str:
    name = os.path.basename(root.rstrip("/\\")) or "project"
    return "project" if name.startswith(Utils.WORKSPACE_PREFIX) else name   # Temporary extraction folder.


def _collect_files(
    python_files: Any,
    root: str,
    errors: list[dict[str, Any]],
) -> list[tuple[str, str]]:
    """Resolves, de-duplicates and validates the input paths. Returns (absolute, relative) pairs."""
    seen: set[str] = set()
    collected: list[tuple[str, str]] = []
    for item in python_files or []:
        raw = os.fspath(item)
        absolute = os.path.realpath(raw if os.path.isabs(raw) else os.path.join(root, raw))
        relative = os.path.relpath(absolute, root).replace(os.sep, "/") if Utils.is_path_within(root, absolute) else None
        if relative is None:
            errors.append(_error_entry(os.path.basename(raw), None, "OutsideProjectRoot",
                                       "The file is outside the project root and was not read."))
            continue
        if absolute in seen:
            continue
        seen.add(absolute)
        if not os.path.isfile(absolute):
            errors.append(_error_entry(relative, None, "FileNotFound", "The file does not exist."))
            continue
        collected.append((absolute, relative))
    collected.sort(key=lambda pair: pair[1].casefold())
    return collected


def analyze_project(
    python_files: Any,
    project_root: str | os.PathLike[str],
    *,
    config: AnalyzerConfig | None = None,
) -> dict[str, Any]:
    """
    Statically analyzes the given Python files. Nothing is imported or executed.

    Args:
        python_files: Paths of the files to analyze (absolute, or relative to project_root).
        project_root: The project directory; file paths in the result are relative to it.
        config: Optional AnalyzerConfig to change limits.

    Returns:
        A JSON-serializable dictionary described in the module docstring. Files that cannot
        be read or parsed are listed in "parsing_errors" and analysis continues.
    """
    started = time.perf_counter()
    cfg = config or AnalyzerConfig()
    root = os.path.realpath(os.fspath(project_root))
    project_name = _derive_project_name(root)
    errors: list[dict[str, Any]] = []

    files = _collect_files(python_files, root, errors)
    names, alias_map = _assign_module_names([rel for _, rel in files], project_name)

    # 1. Parse and analyze every file independently.
    results: dict[str, _ModuleResult] = {}
    for absolute, relative in files:
        module = names[relative]
        is_package = relative == "__init__.py" or relative.endswith("/__init__.py")
        result, file_errors = _analyze_file(absolute, relative, module, is_package, cfg)
        results[module] = result
        errors.extend(file_errors)

    # 2. Relationships between files.
    packages = {m: Utils.module_package(m, r.is_package) for m, r in results.items()}
    lookup = _ModuleLookup(alias_map, packages)
    internal, external = _process_imports(results, lookup, cfg)
    resolver = _Resolver(results, lookup)
    call_edges, builtin_calls = _resolve_calls(results, resolver)
    _finalize_classes(results)
    entries = _detect_entry_points(results, call_edges)

    # 3. Assemble the output.
    modules = [results[m].record for m in sorted(results)]
    classes = [c for m in sorted(results) for c in results[m].classes]
    functions = [f for m in sorted(results) for f in results[m].functions]
    imports = [i for m in sorted(results) for i in results[m].imports]
    structure = _build_structure(
        project_name,
        {m["path"]: m for m in modules},
        {os.path.dirname(m["path"]) for m in modules if m["is_package_init"]},
    )
    errors.sort(key=lambda e: (e["file"].casefold(), e["line"] or 0))

    statistics = _build_statistics(
        modules, classes, functions, imports, structure, internal, external,
        call_edges, builtin_calls, entries, errors, cfg,
    )
    statistics["analysis_seconds"] = round(time.perf_counter() - started, 3)
    logger.info(
        "Analyzed %d files (%d classes, %d functions, %d parse errors) in %.2fs",
        len(modules), len(classes), len(functions), statistics["files_with_errors"], statistics["analysis_seconds"],
    )

    analysis = {
        "project_name": project_name,
        "project_root": root,
        "analyzer_version": ANALYZER_VERSION,
        "project_structure": structure,
        "modules": modules,
        "classes": classes,
        "functions": functions,
        "imports": imports,
        "internal_dependencies": internal,
        "external_dependencies": external,
        "call_relationships": call_edges,
        "execution_entry_points": entries,
        "parsing_errors": errors,
        "analysis_statistics": statistics,
    }
    return Utils.to_serializable(analysis)