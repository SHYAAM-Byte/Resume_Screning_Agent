from __future__ import annotations

import codecs
import contextlib
import dataclasses
import datetime as _dt
import decimal
import enum
import io
import json
import logging
import logging.handlers
import math
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
import tokenize
import unicodedata
from collections import deque
from collections.abc import Iterator, Mapping
from pathlib import PurePath
from typing import Any

__all__ = [
    "FileTooLargeError",
    "JSONValidationError",
    "build_statistics",
    "chunk_line_ranges",
    "chunk_text",
    "clean_text",
    "cleanup_stale_workspaces",
    "cleanup_workspace",
    "configure_logging",
    "count_words",
    "create_workspace",
    "decode_bytes",
    "ensure_directory",
    "extract_json_text",
    "format_file_size",
    "get_logger",
    "is_path_within",
    "is_valid_module_name",
    "module_package",
    "normalize_module_name",
    "normalize_newlines",
    "parse_json",
    "path_to_module_name",
    "read_binary_file",
    "read_json_file",
    "read_source_segment",
    "read_text_file",
    "read_text_with_encoding",
    "resolve_relative_import",
    "safe_filename",
    "safe_json_dumps",
    "strip_code_fences",
    "temporary_workspace",
    "to_serializable",
    "top_level_package",
    "truncate_text",
    "unique_filepath",
    "validate_file_size",
    "validate_json",
    "write_json_file",
    "write_text_file",
]

APP_LOGGER_NAME = "techdoc"
WORKSPACE_PREFIX = "techdoc_"
DEFAULT_MAX_TEXT_FILE_BYTES = 10 * 1024 * 1024


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_logging_lock = threading.Lock()


def get_logger(name: str | None = None) -> logging.Logger:
    """Returns a logger inside the application's "techdoc" namespace."""
    if not name:
        return logging.getLogger(APP_LOGGER_NAME)
    if name == APP_LOGGER_NAME or name.startswith(APP_LOGGER_NAME + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{APP_LOGGER_NAME}.{name}")


def _parse_log_level(level: int | str | None) -> int:
    if isinstance(level, int):
        return level
    resolved = logging.getLevelName(str(level or "INFO").upper())
    return resolved if isinstance(resolved, int) else logging.INFO


def configure_logging(
    level: int | str | None = None,
    log_file: str | os.PathLike[str] | None = None,
    *,
    console: bool = True,
) -> logging.Logger:
    """
    Configures the "techdoc" logger. Safe to call repeatedly: handlers are added once.

    The level defaults to the TECHDOC_LOG_LEVEL environment variable, then INFO.
    A rotating log file (5 MB, 3 backups) is added when log_file is given.
    """
    logger = logging.getLogger(APP_LOGGER_NAME)
    with _logging_lock:
        logger.setLevel(_parse_log_level(level or os.getenv("TECHDOC_LOG_LEVEL")))
        logger.propagate = False  # Avoid duplicate lines when the root logger is configured too.
        formatter = logging.Formatter(_LOG_FORMAT)

        if console and not any(getattr(h, "_techdoc_console", False) for h in logger.handlers):
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            console_handler._techdoc_console = True  # type: ignore[attr-defined]
            logger.addHandler(console_handler)

        if log_file:
            target = os.path.abspath(os.fspath(log_file))
            already = any(
                getattr(h, "baseFilename", None) == target for h in logger.handlers
            )
            if not already:
                ensure_directory(os.path.dirname(target))
                file_handler = logging.handlers.RotatingFileHandler(
                    target, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
                )
                file_handler.setFormatter(formatter)
                logger.addHandler(file_handler)
    return logger


logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# JSON: serialization, parsing and validation
# --------------------------------------------------------------------------- #

class JSONValidationError(ValueError):
    """Raised when text is not valid JSON or does not match the expected structure."""


def to_serializable(obj: Any, *, max_depth: int = 64) -> Any:
    """
    Converts arbitrary Python data into plain JSON types.

    Handles sets, tuples, paths, dates, enums, bytes, decimals and dataclasses, turns
    non-string keys into strings, replaces NaN/Infinity with None and breaks circular
    references. The input is never modified.
    """
    return _to_serializable(obj, max_depth, 0, set())


def _to_serializable(obj: Any, max_depth: int, depth: int, active: set[int]) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, enum.Enum):
        return _to_serializable(obj.value, max_depth, depth + 1, active)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if depth > max_depth:
        return f"<max depth exceeded: {type(obj).__name__}>"
    if isinstance(obj, (bytes, bytearray)):
        return bytes(obj).decode("utf-8", errors="replace")
    if isinstance(obj, (_dt.datetime, _dt.date, _dt.time)):
        return obj.isoformat()
    if isinstance(obj, _dt.timedelta):
        return obj.total_seconds()
    if isinstance(obj, decimal.Decimal):
        return float(obj) if obj.is_finite() else None
    if isinstance(obj, PurePath):
        return obj.as_posix()

    marker = id(obj)
    if marker in active:
        return "<circular reference>"
    active.add(marker)
    try:
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            obj = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
        if isinstance(obj, Mapping):
            return {
                (k if isinstance(k, str) else str(k)): _to_serializable(v, max_depth, depth + 1, active)
                for k, v in obj.items()
            }
        if isinstance(obj, (list, tuple, deque, range)):
            return [_to_serializable(v, max_depth, depth + 1, active) for v in obj]
        if isinstance(obj, (set, frozenset)):
            items = [_to_serializable(v, max_depth, depth + 1, active) for v in obj]
            return sorted(items, key=repr)           # Deterministic output.
        return str(obj)
    finally:
        active.discard(marker)


def safe_json_dumps(
    obj: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = False,
    ensure_ascii: bool = False,
) -> str:
    """json.dumps that never fails on unusual types and never emits NaN or Infinity."""
    return json.dumps(
        to_serializable(obj),
        indent=indent,
        sort_keys=sort_keys,
        ensure_ascii=ensure_ascii,
        allow_nan=False,
    )


def write_json_file(path: str | os.PathLike[str], obj: Any, *, indent: int | None = 2) -> None:
    """Writes JSON atomically (temporary file, then rename) so readers never see a partial file."""
    write_text_file(path, safe_json_dumps(obj, indent=indent) + "\n")


def read_json_file(path: str | os.PathLike[str], default: Any = None, *, strict: bool = False) -> Any:
    """Reads a JSON file. Returns default when it is missing or invalid, unless strict is True."""
    try:
        return json.loads(read_text_file(path, strict=True))
    except (OSError, ValueError) as exc:
        if strict:
            raise
        logger.warning("Could not read JSON file %s: %s", path, exc)
        return default


def _balanced_json_span(text: str, start: int) -> int | None:
    """Index just past the JSON value that opens at text[start], or None if it never closes."""
    opening = text[start]
    closing = "}" if opening == "{" else "]"
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def extract_json_text(text: str) -> str:
    """
    Finds the JSON value inside text that may carry Markdown fences or surrounding prose,
    which is typical for AI model responses.
    """
    cleaned = strip_code_fences(text.lstrip("\ufeff")).strip()
    if cleaned[:1] in ("{", "["):
        end = _balanced_json_span(cleaned, 0)
        if end is not None:
            return cleaned[:end]
    for match in re.finditer(r"[{\[]", cleaned):
        end = _balanced_json_span(cleaned, match.start())
        if end is not None:
            return cleaned[match.start():end]
    return cleaned


def parse_json(
    text: str | bytes,
    *,
    expected_type: type | tuple[type, ...] | None = None,
    schema: Any = None,
) -> Any:
    """
    Parses JSON (never eval), optionally checks its top-level type and a schema.

    Raises JSONValidationError with a readable message on any problem.
    """
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8", errors="replace")
    if not isinstance(text, str) or not text.strip():
        raise JSONValidationError("No JSON content was provided.")
    try:
        data = json.loads(extract_json_text(text))
    except json.JSONDecodeError as exc:
        raise JSONValidationError(f"Invalid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno}).") from exc
    if expected_type is not None and (
        not isinstance(data, expected_type) or (isinstance(data, bool) and bool not in _as_tuple(expected_type))
    ):
        raise JSONValidationError(
            f"Expected JSON {_type_names(expected_type)} at the top level, got {_type_name(data)}."
        )
    if schema is not None:
        validate_json(data, schema)
    return data


def _as_tuple(types: type | tuple[type, ...]) -> tuple[type, ...]:
    return types if isinstance(types, tuple) else (types,)


def _type_name(value: Any) -> str:
    return {type(None): "null", dict: "object", list: "array"}.get(type(value), type(value).__name__)


def _type_names(types: type | tuple[type, ...]) -> str:
    names = {type(None): "null", dict: "object", list: "array"}
    return " or ".join(names.get(t, t.__name__) for t in _as_tuple(types))


def validate_json(data: Any, schema: Any, path: str = "$") -> None:
    """
    Checks data against a small schema and raises JSONValidationError on the first mismatch.

    A schema is one of:
        a type or tuple of types   e.g. str, (int, float), type(None)
        a dict                     object; each key maps to a schema, and a key ending in
                                   "?" is optional ("notes?": str)
        a one-item list            array whose items all match that schema ([str])
    Booleans are not accepted where int or float is expected.
    """
    if isinstance(schema, dict):
        if not isinstance(data, dict):
            raise JSONValidationError(f"{path}: expected object, got {_type_name(data)}.")
        for raw_key, sub_schema in schema.items():
            optional = raw_key.endswith("?")
            key = raw_key[:-1] if optional else raw_key
            if key not in data:
                if optional:
                    continue
                raise JSONValidationError(f"{path}: missing required key '{key}'.")
            validate_json(data[key], sub_schema, f"{path}.{key}")
    elif isinstance(schema, list):
        if len(schema) != 1:
            raise ValueError("An array schema must contain exactly one item schema.")
        if not isinstance(data, list):
            raise JSONValidationError(f"{path}: expected array, got {_type_name(data)}.")
        for index, item in enumerate(data):
            validate_json(item, schema[0], f"{path}[{index}]")
    else:
        types = _as_tuple(schema)
        if isinstance(data, bool) and bool not in types:
            raise JSONValidationError(f"{path}: expected {_type_names(types)}, got boolean.")
        if not isinstance(data, types):
            raise JSONValidationError(f"{path}: expected {_type_names(types)}, got {_type_name(data)}.")


# --------------------------------------------------------------------------- #
# File size
# --------------------------------------------------------------------------- #

class FileTooLargeError(ValueError):
    """A file is larger than the configured limit."""


def format_file_size(num_bytes: int | float | None) -> str:
    """Formats a byte count for people, for example 2457600 -> '2.3 MB'."""
    try:
        size = float(num_bytes)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "unknown"
    if math.isnan(size) or size < 0:
        return "unknown"
    if size < 1024:
        return f"{int(size)} B"
    for unit in ("KB", "MB", "GB", "TB"):
        size /= 1024
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}"
    return f"{size:.1f} TB"  # Unreachable; keeps type checkers satisfied.


def validate_file_size(
    path: str | os.PathLike[str],
    max_bytes: int = DEFAULT_MAX_TEXT_FILE_BYTES,
    *,
    min_bytes: int = 0,
) -> int:
    """
    Returns the size of a regular file after checking it against the limits.

    Raises FileNotFoundError, FileTooLargeError or ValueError (below min_bytes).
    """
    target = os.fspath(path)
    if not os.path.isfile(target):
        raise FileNotFoundError(f"File not found: {os.path.basename(target)}")
    size = os.path.getsize(target)
    if size > max_bytes:
        raise FileTooLargeError(
            f"{os.path.basename(target)} is {format_file_size(size)}, above the "
            f"{format_file_size(max_bytes)} limit."
        )
    if size < min_bytes:
        raise ValueError(f"{os.path.basename(target)} is smaller than {format_file_size(min_bytes)}.")
    return size


# --------------------------------------------------------------------------- #
# File reading and writing
# --------------------------------------------------------------------------- #

def normalize_newlines(text: str) -> str:
    """Converts Windows and old-Mac line endings to "\\n", matching how Python counts lines."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def decode_bytes(data: bytes) -> tuple[str, str]:
    """
    Decodes bytes of unknown encoding and returns (text, encoding_name).

    Order: byte-order marks, a PEP 263 coding cookie, UTF-8, Windows-1252, Latin-1.
    The last step accepts every byte, so decoding never raises.
    """
    if data.startswith(codecs.BOM_UTF8):
        with contextlib.suppress(UnicodeDecodeError):
            return data[len(codecs.BOM_UTF8):].decode("utf-8"), "utf-8-sig"
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        with contextlib.suppress(UnicodeDecodeError):
            return data.decode("utf-16"), "utf-16"

    candidates: list[str] = []
    with contextlib.suppress(SyntaxError, LookupError, ValueError):
        declared, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
        candidates.append(declared)
    candidates.extend(["utf-8", "cp1252", "latin-1"])

    for encoding in dict.fromkeys(candidates):
        try:
            return data.decode(encoding), encoding
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace"), "utf-8"  # Defensive; not normally reached.


def read_text_with_encoding(
    path: str | os.PathLike[str],
    *,
    max_bytes: int = DEFAULT_MAX_TEXT_FILE_BYTES,
    normalize: bool = True,
) -> tuple[str, str]:
    """
    Reads a text file and returns (text, encoding). Encoding problems never raise.

    Line endings are normalized to "\\n" by default. Raises OSError, FileNotFoundError or
    FileTooLargeError for file-system problems and oversized files.
    """
    validate_file_size(path, max_bytes)
    with open(path, "rb") as handle:
        data = handle.read(max_bytes + 1)
    text, encoding = decode_bytes(data)
    text = text.lstrip("\ufeff")
    return (normalize_newlines(text) if normalize else text), encoding


def read_text_file(
    path: str | os.PathLike[str],
    default: str = "",
    *,
    max_bytes: int = DEFAULT_MAX_TEXT_FILE_BYTES,
    strict: bool = False,
) -> str:
    """
    Reads a text file as a string.

    Returns default when the file is missing, unreadable or too large, unless strict is
    True, in which case the underlying error is raised.
    """
    try:
        return read_text_with_encoding(path, max_bytes=max_bytes)[0]
    except (OSError, ValueError) as exc:
        if strict:
            raise
        if not isinstance(exc, FileNotFoundError):
            logger.warning("Could not read %s: %s", path, exc)
        return default


def read_binary_file(path: str | os.PathLike[str], *, max_bytes: int | None = None) -> bytes:
    """Reads a file as bytes, optionally refusing files above max_bytes."""
    if max_bytes is not None:
        validate_file_size(path, max_bytes)
    with open(path, "rb") as handle:
        return handle.read()


def read_source_segment(
    path: str | os.PathLike[str],
    start_line: int,
    end_line: int,
    *,
    max_chars: int | None = None,
    max_bytes: int = DEFAULT_MAX_TEXT_FILE_BYTES,
) -> str:
    """
    Returns lines start_line..end_line (1-based, inclusive) of a file.

    Lets callers fetch one function or class on demand instead of holding whole files.
    """
    text, _ = read_text_with_encoding(path, max_bytes=max_bytes)
    lines = text.split("\n")
    start = max(1, int(start_line))
    end = min(len(lines), max(start, int(end_line)))
    segment = "\n".join(lines[start - 1:end])
    return truncate_text(segment, max_chars) if max_chars else segment


def write_text_file(
    path: str | os.PathLike[str],
    content: str,
    *,
    encoding: str = "utf-8",
) -> None:
    """Writes text atomically, creating parent directories as needed."""
    target = os.path.abspath(os.fspath(path))
    ensure_directory(os.path.dirname(target))
    handle = tempfile.NamedTemporaryFile(
        "w", encoding=encoding, newline="", dir=os.path.dirname(target),
        prefix=".tmp_", delete=False,
    )
    try:
        with handle:
            handle.write(content)
        os.replace(handle.name, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(handle.name)
        raise


# --------------------------------------------------------------------------- #
# Text cleaning
# --------------------------------------------------------------------------- #

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_INVISIBLE_CHARS = re.compile("[\u200b\u2060\ufeff]")   # Zero-width space, word joiner, BOM.
_FENCE = re.compile(r"^\s*```[\w+-]*[ \t]*\n(?P<body>.*?)\n?```\s*$", re.DOTALL)
_WORD = re.compile(r"\w+", re.UNICODE)


def truncate_text(text: str, max_chars: int | None, suffix: str = "…") -> str:
    """Shortens text to at most max_chars characters, adding a suffix when it was cut."""
    if max_chars is None or max_chars < 0 or len(text) <= max_chars:
        return text
    if max_chars <= len(suffix):
        return text[:max_chars]
    return text[:max_chars - len(suffix)].rstrip() + suffix


def clean_text(
    text: str | None,
    *,
    collapse_whitespace: bool = False,
    strip_control: bool = True,
    normalize_unicode: bool = True,
    max_length: int | None = None,
) -> str:
    """
    Cleans text for display or for prompts: normalizes line endings and Unicode (NFC),
    removes control and invisible characters, and optionally collapses whitespace.
    """
    if not text:
        return ""
    cleaned = normalize_newlines(str(text))
    if normalize_unicode:
        cleaned = unicodedata.normalize("NFC", cleaned)
    if strip_control:
        cleaned = _CONTROL_CHARS.sub("", cleaned)
    cleaned = _INVISIBLE_CHARS.sub("", cleaned)
    if collapse_whitespace:
        cleaned = re.sub(r"\s+", " ", cleaned)
    else:
        cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)       # Trailing spaces.
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)       # Runs of blank lines.
    return truncate_text(cleaned.strip(), max_length)


def strip_code_fences(text: str) -> str:
    """Removes one surrounding Markdown code fence (```json ... ```) if present."""
    match = _FENCE.match(text)
    return match.group("body") if match else text


def count_words(value: Any, *, _depth: int = 0) -> int:
    """Counts words in a string, or in every string inside nested dicts, lists and sets."""
    if value is None or _depth > 32:
        return 0
    if isinstance(value, str):
        return len(_WORD.findall(value))
    if isinstance(value, Mapping):
        return sum(count_words(v, _depth=_depth + 1) for v in value.values())
    if isinstance(value, (list, tuple, set, frozenset)):
        return sum(count_words(v, _depth=_depth + 1) for v in value)
    return 0


# --------------------------------------------------------------------------- #
# Python module names
# --------------------------------------------------------------------------- #

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def is_valid_module_name(name: str) -> bool:
    """True when every dotted part of name is a valid Python identifier."""
    return bool(name) and all(_IDENTIFIER.match(part) for part in name.split("."))


def normalize_module_name(name: str, *, sanitize: bool = False) -> str:
    """
    Normalizes a path or dotted name to an absolute module name.

        "pkg\\\\sub/mod.py"  -> "pkg.sub.mod"
        "pkg/__init__.py"  -> "pkg"
        "__init__.py"      -> ""

    With sanitize=True, characters that are not valid in identifiers become "_", which is
    useful for diagram node ids.
    """
    text = name.strip().replace("\\", "/").replace("/", ".")
    for suffix in (".pyi", ".py"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
            break
    parts = [part for part in text.split(".") if part]
    if parts and parts[-1] == "__init__":
        parts.pop()
    if sanitize:
        cleaned = []
        for part in parts:
            part = re.sub(r"\W", "_", part)
            cleaned.append(f"_{part}" if part[:1].isdigit() else part)
        parts = cleaned
    return ".".join(parts)


def path_to_module_name(rel_path: str, *, strip_prefixes: tuple[str, ...] = ()) -> str:
    """
    Converts a project-relative file path to a module name, optionally removing a leading
    source directory such as "src" (the "src layout").
    """
    posix = rel_path.replace("\\", "/")
    while posix.startswith("./"):
        posix = posix[2:]
    posix = posix.lstrip("/")
    for prefix in strip_prefixes:
        normalized = prefix.strip("/") + "/"
        if normalized != "/" and posix.startswith(normalized):
            posix = posix[len(normalized):]
            break
    return normalize_module_name(posix)


def module_package(module_name: str, is_package: bool = False) -> str:
    """The package that contains module_name (the module itself for a package __init__)."""
    return module_name if is_package else module_name.rpartition(".")[0]


def top_level_package(name: str) -> str:
    """The first component of a dotted name: "numpy.linalg" -> "numpy"."""
    return name.split(".", 1)[0]


def resolve_relative_import(
    current_module: str,
    level: int,
    target: str | None = None,
    *,
    is_package: bool = False,
) -> str | None:
    """
    Resolves "from <dots><target> import ..." to an absolute module name.

    Returns "" for the project's top level and None when the dots climb above it.
    """
    if level <= 0:
        return target or ""
    parts = [p for p in module_package(current_module, is_package).split(".") if p]
    climb = level - 1
    if climb > len(parts):
        return None
    base = parts[: len(parts) - climb]
    if target:
        base.extend(target.split("."))
    return ".".join(base)


# --------------------------------------------------------------------------- #
# Chunking large source sections
# --------------------------------------------------------------------------- #

def chunk_line_ranges(
    start_line: int,
    end_line: int,
    max_lines: int,
    overlap: int = 0,
) -> list[tuple[int, int]]:
    """
    Splits the inclusive line range start_line..end_line into windows of at most max_lines
    lines. Consecutive windows share `overlap` lines. Pure arithmetic: no source is copied.
    """
    if max_lines < 1:
        raise ValueError("max_lines must be at least 1.")
    overlap = max(0, min(overlap, max_lines - 1))
    if end_line < start_line:
        return []
    ranges: list[tuple[int, int]] = []
    current = start_line
    while current <= end_line:
        stop = min(current + max_lines - 1, end_line)
        ranges.append((current, stop))
        if stop >= end_line:
            break
        current = stop - overlap + 1
    return ranges


def chunk_text(
    text: str,
    max_chars: int = 6000,
    *,
    overlap_lines: int = 3,
    first_line_number: int = 1,
    prefer_boundaries: bool = True,
) -> list[dict[str, Any]]:
    """
    Splits source text into pieces of at most max_chars characters on line boundaries.

    Pieces end after a blank line when one is available in the second half of the piece, so
    functions are less likely to be cut mid-statement. Each piece repeats the last
    `overlap_lines` lines of the previous one for context. Lines longer than max_chars are
    split. Every item is {"index", "start_line", "end_line", "char_count", "text"}.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1.")
    lines = normalize_newlines(text).split("\n")
    total = len(lines)
    chunks: list[dict[str, Any]] = []

    def add(start: int, end: int, body: str) -> None:
        chunks.append({
            "index": len(chunks),
            "start_line": first_line_number + start,
            "end_line": first_line_number + end - 1,
            "char_count": len(body),
            "text": body,
        })

    start = 0
    while start < total:
        size = 0
        end = start
        last_break = None
        while end < total:
            line_length = len(lines[end]) + 1
            if size + line_length > max_chars and end > start:
                break
            size += line_length
            end += 1
            if prefer_boundaries and not lines[end - 1].strip():
                last_break = end
        if end < total and last_break and (last_break - start) >= max(1, (end - start) // 2):
            end = last_break

        body = "\n".join(lines[start:end])
        if end - start == 1 and len(body) > max_chars:       # One very long line.
            for offset in range(0, len(body), max_chars):
                add(start, start + 1, body[offset:offset + max_chars])
        else:
            add(start, end, body)

        if end >= total:
            break
        start = max(end - max(0, overlap_lines), start + 1)
    return chunks


# --------------------------------------------------------------------------- #
# Directories and temporary workspaces
# --------------------------------------------------------------------------- #

def ensure_directory(path: str | os.PathLike[str]) -> str:
    """Creates a directory (and parents) if needed and returns its absolute path."""
    target = os.path.abspath(os.fspath(path) or ".")
    os.makedirs(target, exist_ok=True)
    return target


def is_path_within(base: str | os.PathLike[str], path: str | os.PathLike[str]) -> bool:
    """True if path is base itself or lies inside it. Both are resolved first (symlinks too)."""
    try:
        real_base = os.path.realpath(os.fspath(base))
        return os.path.commonpath([real_base, os.path.realpath(os.fspath(path))]) == real_base
    except ValueError:                                       # Different drives on Windows.
        return False


_managed_workspaces: set[str] = set()
_workspace_lock = threading.Lock()


def create_workspace(prefix: str = WORKSPACE_PREFIX, base_dir: str | os.PathLike[str] | None = None) -> str:
    """Creates a private temporary directory and returns its real path."""
    if base_dir:
        ensure_directory(base_dir)
    path = os.path.realpath(tempfile.mkdtemp(prefix=prefix, dir=os.fspath(base_dir) if base_dir else None))
    with _workspace_lock:
        _managed_workspaces.add(path)
    return path


def _is_safe_to_delete(target: str) -> bool:
    """Only directories this module made, or "techdoc_*" folders in the temp directory, qualify."""
    with _workspace_lock:
        if target in _managed_workspaces:
            return True
    temp_root = os.path.realpath(tempfile.gettempdir())
    protected = {os.path.realpath(os.path.expanduser("~")), os.path.realpath(os.getcwd()), os.path.abspath(os.sep)}
    return (
        target not in protected
        and os.path.dirname(target) == temp_root
        and os.path.basename(target).startswith(WORKSPACE_PREFIX)
    )


def _retry_after_chmod(function: Any, path: str, *_unused: Any) -> None:
    """rmtree error handler: clears read-only flags (common on Windows) and retries once."""
    with contextlib.suppress(OSError):
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
        function(path)


def _remove_tree(path: str) -> None:
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_retry_after_chmod)
    else:
        shutil.rmtree(path, onerror=_retry_after_chmod)


def cleanup_workspace(path: str | os.PathLike[str] | None) -> None:
    """
    Deletes a temporary directory. Never raises.

    Refuses anything that is not a workspace made by create_workspace or a "techdoc_*"
    folder directly inside the system temp directory, so a wrong path cannot delete
    unrelated data.
    """
    try:
        if not path:
            return
        target = os.path.realpath(os.fspath(path))
        if not os.path.isdir(target):
            with _workspace_lock:
                _managed_workspaces.discard(target)
            return
        if not _is_safe_to_delete(target):
            logger.warning("Refusing to delete a directory that is not a temporary workspace: %s", target)
            return
        _remove_tree(target)
        with _workspace_lock:
            _managed_workspaces.discard(target)
    except Exception:  # noqa: BLE001 - cleanup must never break the caller.
        logger.warning("Could not remove workspace %s", path, exc_info=True)


def cleanup_stale_workspaces(max_age_seconds: float = 24 * 3600, prefix: str = WORKSPACE_PREFIX) -> int:
    """
    Removes old "techdoc_*" directories from the system temp directory, for example ones
    left behind by abandoned sessions. Returns how many were removed.
    """
    removed = 0
    temp_root = tempfile.gettempdir()
    cutoff = time.time() - max_age_seconds
    try:
        entries = list(os.scandir(temp_root))
    except OSError:
        return 0
    for entry in entries:
        try:
            if (
                entry.name.startswith(prefix)
                and entry.is_dir(follow_symlinks=False)
                and entry.stat(follow_symlinks=False).st_mtime < cutoff
            ):
                cleanup_workspace(entry.path)
                removed += 0 if os.path.exists(entry.path) else 1
        except OSError:
            continue
    return removed


@contextlib.contextmanager
def temporary_workspace(prefix: str = WORKSPACE_PREFIX) -> Iterator[str]:
    """Context manager that yields a temporary directory and always removes it afterwards."""
    path = create_workspace(prefix)
    try:
        yield path
    finally:
        cleanup_workspace(path)


# --------------------------------------------------------------------------- #
# Safe file names
# --------------------------------------------------------------------------- #

_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def safe_filename(
    name: str,
    *,
    default: str = "file",
    max_length: int = 100,
    allow_unicode: bool = False,
    extension: str | None = None,
) -> str:
    """
    Turns arbitrary text into a file name that is safe on Windows, macOS and Linux.

    Removes any directory part, replaces forbidden characters, avoids reserved Windows
    names and trailing dots, and limits the length while keeping the extension.
    Pass extension="docx" to force an extension.
    """
    base = os.path.basename(str(name or "").replace("\\", "/"))
    form = "NFKC" if allow_unicode else "NFKD"
    base = unicodedata.normalize(form, base)
    if not allow_unicode:
        base = base.encode("ascii", "ignore").decode("ascii")

    stem, ext = os.path.splitext(base)
    ext = re.sub(r"[^A-Za-z0-9.]", "", ext)[:16]
    if extension is not None:
        ext = "." + re.sub(r"[^A-Za-z0-9]", "", extension) if extension.strip(". ") else ""

    stem = _INVALID_FILENAME_CHARS.sub("_", stem)
    stem = re.sub(r"[\s_]+", "_", stem).strip(" ._-")
    if not stem:
        stem = default
    if stem.upper() in _WINDOWS_RESERVED:
        stem = f"_{stem}"
    stem = stem[: max(1, max_length - len(ext))].rstrip(" ._-") or default
    return stem + ext


def unique_filepath(directory: str | os.PathLike[str], filename: str) -> str:
    """Returns a path inside directory that does not exist yet (adds -1, -2, ... if needed)."""
    stem, ext = os.path.splitext(filename)
    candidate = os.path.join(os.fspath(directory), filename)
    counter = 1
    while os.path.exists(candidate):
        candidate = os.path.join(os.fspath(directory), f"{stem}-{counter}{ext}")
        counter += 1
    return candidate


# --------------------------------------------------------------------------- #
# Dashboard statistics
# --------------------------------------------------------------------------- #

def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)) and math.isfinite(value):
        return int(value)
    return default


def _length(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    try:
        return len(value)
    except TypeError:
        return 0


def build_statistics(
    *,
    extraction: Mapping[str, Any] | None = None,
    analysis_data: Mapping[str, Any] | None = None,
    ai_documentation: Any = None,
    diagrams: Any = None,
) -> dict[str, int | float | str]:
    """
    Summarizes a finished run for the dashboard as {label: value}, in display order.

    Reads the structure produced by code_analyzer.analyze_project and falls back to
    counting lists when the "analysis_statistics" block is missing. Entries that cannot
    be determined are skipped instead of raising.
    """
    extraction = extraction or {}
    analysis = analysis_data if isinstance(analysis_data, Mapping) else {}
    stats = analysis.get("analysis_statistics")
    stats = stats if isinstance(stats, Mapping) else {}
    external = analysis.get("external_dependencies")
    external = external if isinstance(external, Mapping) else {}
    internal = analysis.get("internal_dependencies")
    internal = internal if isinstance(internal, Mapping) else {}

    def stat_or(key: str, fallback: int) -> int:
        return _as_int(stats[key], fallback) if key in stats else fallback

    files = stat_or("files_analyzed", _as_int(extraction.get("python_file_count"), _length(extraction.get("python_files"))))
    lines = stat_or("code_lines", stat_or("total_lines", 0))
    classes = stat_or("classes", _length(analysis.get("classes")))
    callables_ = stat_or("functions_total", _length(analysis.get("functions")))
    edges = stat_or("internal_dependency_edges", _length(internal.get("edges")))
    packages = stat_or("third_party_packages", _length(external.get("third_party")))
    calls = stat_or("call_edges", _length(analysis.get("call_relationships")))
    entries = stat_or("entry_points", _length(analysis.get("execution_entry_points")))
    cycles = stat_or("circular_dependencies", _length(internal.get("circular_dependencies")))
    errors = stat_or("files_with_errors", _length(analysis.get("parsing_errors")))

    try:
        words = count_words(to_serializable(ai_documentation))
    except Exception:  # noqa: BLE001
        words = 0

    summary: dict[str, int | float | str] = {
        "Python files": files,
        "Lines of code": lines,
        "Classes": classes,
        "Functions and methods": callables_,
        "Internal dependencies": edges,
        "External packages": packages,
        "Call relationships": calls,
        "Entry points": entries,
        "Circular imports": cycles,
    }
    if errors:
        summary["Files with parse errors"] = errors
    summary["Documentation words"] = words
    summary["Flowcharts"] = _length(diagrams)
    return summary

