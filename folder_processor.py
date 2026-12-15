"""
folder_processor.py: safe ZIP intake and Python file discovery.

Turns an uploaded ZIP archive of a Python project into a temporary directory and a
list of the Python files that should be analyzed. Uploaded code is only ever copied
as bytes; it is never imported, compiled or executed here.

Public entry point (the interface app.py relies on)
---------------------------------------------------
    process_uploaded_zip(uploaded_file, ignore_file_path) -> dict

    uploaded_file     Streamlit UploadedFile, any binary file object, bytes or a path.
    ignore_file_path  Path of the ignore file. It is read again on every call, so edits
                      take effect immediately. None means "no ignore rules".

Returned dictionary
-------------------
    project_name         Name of the project (top-level folder or ZIP file name).
    project_root         Directory holding the project. Paths of python_files are
                         relative to it. A single wrapper folder (for example
                         "my-repo-main/") is stripped automatically.
    extract_dir          Temporary directory that owns everything extracted. The caller
                         deletes it when the project is no longer needed.
    python_files         Absolute paths of the .py files to analyze, sorted.
    python_file_count    len(python_files).
    excluded_files       Project-relative paths removed by the ignore rules, the hidden
                         directory rule, or a safety limit (symlink, oversized file).
    excluded_file_count  len(excluded_files).
    total_files          File entries in the archive (directories and macOS "__MACOSX"
                         metadata are not counted).
    non_python_file_count  Files that are not excluded but are not .py files.
    duplicate_file_count   Entries skipped because the same path appeared twice.
    ignore_rule_count    Number of ignore patterns that were loaded.
    ignore_hidden_dirs   Whether hidden directories (".git", ".venv", ...) were skipped.
    warnings             Human-readable notes about anything that was skipped.

    total_files == python_file_count + excluded_file_count
                   + non_python_file_count + duplicate_file_count

Design notes
------------
* Validation happens before anything is written: the archive is opened, every entry
  name is checked, and the ignore rules are applied on the archive's file list.
* Only the Python files that will be analyzed are written to disk. Excluded folders
  such as node_modules or a virtual environment are never extracted, which keeps large
  uploads fast and small. The original folder hierarchy is preserved for what is kept.
* Extraction streams in small chunks and enforces size limits on the bytes actually
  written, not on the sizes the archive claims, so a forged or "bomb" archive is stopped.
* Files with identical content are deliberately NOT merged: many projects contain several
  empty __init__.py files, and each one is part of the package structure. Duplicate
  handling is based on the path (including case-insensitive collisions).
* Any failure removes the temporary directory before the error is raised.
"""

from __future__ import annotations

import io
import logging
import os
import re
import shutil
import tempfile
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "ArchiveTooLargeError",
    "DEFAULT_LIMITS",
    "EmptyProjectError",
    "FolderProcessingError",
    "IgnoreFileError",
    "IgnoreMatcher",
    "IgnoreRule",
    "IgnoreRules",
    "InvalidArchiveError",
    "ProcessingLimits",
    "UnsafeArchiveError",
    "load_ignore_rules",
    "parse_ignore_text",
    "process_uploaded_zip",
]

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

PYTHON_SUFFIX = ".py"
DEFAULT_IGNORE_HIDDEN_DIRS = True

_MACOS_METADATA_DIR = "__macosx"        # Resource-fork folder added by macOS Finder.
_COPY_CHUNK_SIZE = 64 * 1024
_MAX_IGNORE_FILE_BYTES = 1024 * 1024
_MAX_PATTERN_LENGTH = 512
_MAX_PATTERN_WILDCARDS = 10             # Guards against pathological regular expressions.
_MAX_WARNINGS = 25
_UNIX_CREATE_SYSTEM = 3
_UNIX_FILE_TYPE_MASK = 0o170000
_UNIX_SYMLINK_TYPE = 0o120000
_ENCRYPTED_FLAG = 0x1
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")
_DIRECTIVE = re.compile(r"^#@\s*(\w+)\s*=\s*(\w+)\s*$")
_BOOLEANS = {
    "true": True, "yes": True, "on": True, "1": True,
    "false": False, "no": False, "off": False, "0": False,
}


@dataclass(frozen=True)
class ProcessingLimits:
    """Upper bounds that keep large or hostile uploads from exhausting the server."""

    max_archive_bytes: int = 512 * 1024 * 1024        # Size of the uploaded ZIP itself.
    max_entries: int = 100_000                        # Entries listed in the archive.
    max_python_file_bytes: int = 5 * 1024 * 1024      # One .py file, uncompressed.
    max_extracted_bytes: int = 256 * 1024 * 1024      # All extracted .py files together.
    max_path_length: int = 1024                       # Characters in a kept file's path.
    max_path_depth: int = 64                          # Folder levels above a kept file.


DEFAULT_LIMITS = ProcessingLimits()


# --------------------------------------------------------------------------- #
# Errors (messages are written for end users and are safe to display)
# --------------------------------------------------------------------------- #

class FolderProcessingError(Exception):
    """Base class for every error raised by this module."""


class IgnoreFileError(FolderProcessingError):
    """The ignore file is missing, unreadable or too large."""


class InvalidArchiveError(FolderProcessingError):
    """The upload is not a usable ZIP archive."""


class UnsafeArchiveError(FolderProcessingError):
    """The archive contains entries that could escape the extraction directory."""


class ArchiveTooLargeError(FolderProcessingError):
    """The archive exceeds one of the configured size or entry limits."""


class EmptyProjectError(FolderProcessingError):
    """The archive contains no files."""


# --------------------------------------------------------------------------- #
# Ignore rules
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class IgnoreRule:
    """One compiled line of the ignore file."""

    source: str
    regex_source: str
    regex: re.Pattern[str]
    negated: bool      # "!pattern" re-includes what an earlier rule excluded.
    dir_only: bool     # Pattern ended with "/": applies to directories only.
    anchored: bool     # Pattern contains "/": matched against the full relative path.


@dataclass(frozen=True)
class IgnoreRules:
    rules: tuple[IgnoreRule, ...]
    ignore_hidden_dirs: bool | None   # None means "not set in the file".
    warnings: tuple[str, ...]


def _glob_to_regex(glob: str) -> str:
    """
    Translates a gitignore-style glob into a regular expression source string.

        *      any characters except "/"
        ?      one character except "/"
        [abc]  one character from the set ([!abc] negates it)
        **     any number of directories when used as a whole path segment
        \\x     the literal character x
    """
    parts: list[str] = []
    i, n = 0, len(glob)
    while i < n:
        char = glob[i]
        if char == "*":
            j = i
            while j < n and glob[j] == "*":
                j += 1
            at_segment_start = i == 0 or glob[i - 1] == "/"
            is_double = j - i >= 2
            if is_double and at_segment_start and glob[j:j + 1] == "/":
                parts.append("(?:.*/)?")            # "**/": zero or more directories
                i = j + 1
                continue
            parts.append(".*" if (is_double and at_segment_start and j == n) else "[^/]*")
            i = j
        elif char == "?":
            parts.append("[^/]")
            i += 1
        elif char == "[":
            j = i + 1
            if j < n and glob[j] in "!^":
                j += 1
            if j < n and glob[j] == "]":
                j += 1
            while j < n and glob[j] != "]":
                j += 1
            if j >= n:                               # No closing bracket: literal "[".
                parts.append(re.escape(char))
                i += 1
            else:
                body = glob[i + 1:j]
                negate = body[:1] in ("!", "^")
                if negate:
                    body = body[1:]
                body = body.replace("\\", "\\\\").replace("[", "\\[")
                parts.append(f"[^{body}/]" if negate else f"[{body}]")
                i = j + 1
        elif char == "\\" and i + 1 < n:
            parts.append(re.escape(glob[i + 1]))
            i += 2
        else:
            parts.append(re.escape(char))
            i += 1
    return "".join(parts)


def _compile_rule(line: str) -> IgnoreRule | None:
    """Builds one rule from a cleaned, non-comment line. Raises re.error if invalid."""
    pattern = line
    negated = pattern.startswith("!")
    if negated:
        pattern = pattern[1:]
    dir_only = pattern.endswith("/")
    pattern = pattern.rstrip("/")
    anchored = "/" in pattern          # A slash at the start or middle ties it to the root.
    pattern = pattern.lstrip("/")
    if not pattern:
        return None
    regex_source = _glob_to_regex(pattern)
    return IgnoreRule(
        source=line,
        regex_source=regex_source,
        regex=re.compile(regex_source, re.IGNORECASE),
        negated=negated,
        dir_only=dir_only,
        anchored=anchored,
    )


def parse_ignore_text(text: str) -> IgnoreRules:
    """
    Parses ignore-file text.

    Blank lines and lines starting with "#" are ignored. The special comment
    "#@ ignore_hidden_dirs = true|false" configures hidden directory handling.
    """
    rules: list[IgnoreRule] = []
    warnings: list[str] = []
    ignore_hidden: bool | None = None

    for number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        directive = _DIRECTIVE.match(line)
        if directive:
            key, value = directive.group(1).lower(), directive.group(2).lower()
            if key == "ignore_hidden_dirs" and value in _BOOLEANS:
                ignore_hidden = _BOOLEANS[value]
            else:
                warnings.append(f"Ignore file line {number}: unknown option '{line}' was skipped.")
            continue
        if line.startswith("#"):
            continue

        if len(line) > _MAX_PATTERN_LENGTH or line.count("*") > _MAX_PATTERN_WILDCARDS:
            warnings.append(f"Ignore file line {number}: pattern is too long or too complex and was skipped.")
            continue
        try:
            rule = _compile_rule(line)
        except re.error as exc:
            warnings.append(f"Ignore file line {number}: invalid pattern '{line}' was skipped ({exc}).")
            continue
        if rule is not None:
            rules.append(rule)

    return IgnoreRules(tuple(rules), ignore_hidden, tuple(warnings))


def load_ignore_rules(ignore_file_path: str | os.PathLike[str] | None) -> IgnoreRules:
    """Reads and parses the ignore file. Called on every upload so edits apply at once."""
    if not ignore_file_path:
        return IgnoreRules((), None, ())

    path = Path(ignore_file_path)
    if not path.is_file():
        raise IgnoreFileError(
            f"The ignore file was not found at '{path}'. Create it, or pass None to skip ignore rules."
        )
    try:
        if path.stat().st_size > _MAX_IGNORE_FILE_BYTES:
            raise IgnoreFileError(
                f"The ignore file is larger than {_human_size(_MAX_IGNORE_FILE_BYTES)}. "
                "Keep it to a short list of patterns."
            )
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        raise IgnoreFileError(f"The ignore file could not be read: {exc.strerror or exc}") from exc
    return parse_ignore_text(text)


class IgnoreMatcher:
    """
    Decides whether a project-relative path is excluded.

    Semantics follow gitignore: the last matching rule wins, a negated rule re-includes
    a path, and a path inside an excluded directory stays excluded. Matching is
    case-insensitive because archives are often created on Windows or macOS.
    Directory decisions are cached, so whole excluded trees cost almost nothing.
    """

    def __init__(self, rules: IgnoreRules, ignore_hidden_dirs: bool) -> None:
        self._rules = rules.rules
        self._ignore_hidden = ignore_hidden_dirs
        self._has_negation = any(rule.negated for rule in rules.rules)
        self._directory_cache: dict[str, bool] = {}

        # Fast pre-check: one combined regex per (anchored, dir_only) group of
        # exclusion rules. A path that none of them matches cannot be excluded,
        # whatever the negated rules say, so most files need only a couple of regex calls.
        grouped: dict[tuple[bool, bool], list[str]] = {}
        for rule in rules.rules:
            if not rule.negated:
                grouped.setdefault((rule.anchored, rule.dir_only), []).append(rule.regex_source)
        self._prefilter = {
            key: re.compile("|".join(f"(?:{source})" for source in sources), re.IGNORECASE)
            for key, sources in grouped.items()
        }

    def is_excluded(self, rel_path: str) -> bool:
        """True if the file at this project-relative POSIX path must be skipped."""
        parent, _, name = rel_path.rpartition("/")
        if self._directory_excluded(parent):
            return True
        return self._matches(rel_path, name, is_dir=False)

    def _directory_excluded(self, rel_dir: str) -> bool:
        if not rel_dir:
            return False
        cached = self._directory_cache.get(rel_dir)
        if cached is not None:
            return cached

        prefix = ""
        for part in rel_dir.split("/"):
            prefix = f"{prefix}/{part}" if prefix else part
            excluded = self._directory_cache.get(prefix)
            if excluded is None:
                excluded = bool(
                    (self._ignore_hidden and part.startswith("."))
                    or self._matches(prefix, part, is_dir=True)
                )
                self._directory_cache[prefix] = excluded
            if excluded:                       # Everything below is excluded as well.
                self._directory_cache[rel_dir] = True
                return True
        self._directory_cache[rel_dir] = False
        return False

    def _matches(self, rel_path: str, name: str, is_dir: bool) -> bool:
        hit = False
        for (anchored, dir_only), pattern in self._prefilter.items():
            if dir_only and not is_dir:
                continue
            if pattern.fullmatch(rel_path if anchored else name):
                hit = True
                break
        if not hit:
            return False
        if not self._has_negation:
            return True

        excluded = False                       # Resolve negations: the last match wins.
        for rule in self._rules:
            if rule.dir_only and not is_dir:
                continue
            if rule.regex.fullmatch(rel_path if rule.anchored else name):
                excluded = not rule.negated
        return excluded


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def _human_size(num_bytes: float) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def _label(name: str) -> str:
    """A short, printable form of an archive entry name for error messages."""
    text = ascii(name)
    return text if len(text) <= 80 else text[:77] + "..."


def _is_within(base: str, candidate: str) -> bool:
    try:
        return os.path.commonpath([base, candidate]) == base
    except ValueError:                         # Different drives on Windows.
        return False


def _cap_warnings(warnings: list[str]) -> list[str]:
    if len(warnings) <= _MAX_WARNINGS:
        return warnings
    return warnings[:_MAX_WARNINGS] + [f"...and {len(warnings) - _MAX_WARNINGS} more warnings."]


# --------------------------------------------------------------------------- #
# Upload handling
# --------------------------------------------------------------------------- #

@dataclass
class _ArchiveSource:
    stream: Any
    name: str
    size: int
    owned: bool = False        # True when this module opened the stream and must close it.

    def close(self) -> None:
        if self.owned:
            self.stream.close()


def _open_source(uploaded_file: Any, limits: ProcessingLimits) -> _ArchiveSource:
    """Normalizes the accepted input types and checks the archive's own size."""
    if uploaded_file is None:
        raise InvalidArchiveError("No file was uploaded. Choose a .zip archive of your Python project.")

    owned = False
    if isinstance(uploaded_file, (str, os.PathLike)):
        path = Path(uploaded_file)
        if not path.is_file():
            raise InvalidArchiveError(f"The file '{path.name}' was not found.")
        try:
            stream: Any = open(path, "rb")
        except OSError as exc:
            raise InvalidArchiveError(f"The file could not be opened: {exc.strerror or exc}") from exc
        name, size, owned = path.name, path.stat().st_size, True
    elif isinstance(uploaded_file, (bytes, bytearray, memoryview)):
        data = bytes(uploaded_file)
        stream, name, size = io.BytesIO(data), "upload.zip", len(data)
    elif hasattr(uploaded_file, "read"):
        stream = uploaded_file
        name = os.path.basename(str(getattr(uploaded_file, "name", "") or ""))
        try:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(0)
        except (AttributeError, OSError, ValueError):   # Not seekable: buffer it, bounded.
            data = stream.read(limits.max_archive_bytes + 1)
            stream, size = io.BytesIO(data), len(data)
    else:
        raise InvalidArchiveError("Unsupported upload type. Provide a ZIP file.")

    source = _ArchiveSource(stream, name, size, owned)
    try:
        if size == 0:
            raise InvalidArchiveError("The uploaded file is empty.")
        if size > limits.max_archive_bytes:
            raise ArchiveTooLargeError(
                f"The archive is {_human_size(size)}, which is above the "
                f"{_human_size(limits.max_archive_bytes)} limit. Remove dependencies, virtual "
                "environments and build output, then upload again."
            )
    except FolderProcessingError:
        source.close()
        raise
    return source


# --------------------------------------------------------------------------- #
# Planning: classify every archive entry before anything is written
# --------------------------------------------------------------------------- #

def _split_entry_name(name: str) -> tuple[str, ...]:
    """
    Validates an archive entry name and returns its path components.

    Rejects absolute paths, drive letters, NUL bytes and ".." segments, the building
    blocks of ZIP path traversal ("zip slip") attacks. Backslashes are treated as
    separators because some Windows tools write them.
    """
    if "\x00" in name:
        raise UnsafeArchiveError(f"The archive contains an entry with an invalid name ({_label(name)}).")
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or _DRIVE_PREFIX.match(normalized):
        raise UnsafeArchiveError(
            f"The archive contains an absolute path ({_label(name)}). "
            "Re-create the ZIP from the project folder so all paths are relative."
        )
    parts: list[str] = []
    for part in normalized.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise UnsafeArchiveError(
                f"The archive contains a path that leaves the project folder ({_label(name)}). "
                "It was rejected for safety."
            )
        parts.append(part)
    return tuple(parts)


def _is_directory_entry(info: zipfile.ZipInfo) -> bool:
    return info.is_dir() or info.filename.replace("\\", "/").endswith("/")


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    return (
        info.create_system == _UNIX_CREATE_SYSTEM
        and (info.external_attr >> 16) & _UNIX_FILE_TYPE_MASK == _UNIX_SYMLINK_TYPE
    )


@dataclass
class _Plan:
    wrapper: str | None
    total_files: int
    candidates: list[tuple[zipfile.ZipInfo, tuple[str, ...], str]] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)
    non_python: int = 0
    duplicates: int = 0
    warnings: list[str] = field(default_factory=list)


def _plan_entries(
    infos: list[zipfile.ZipInfo],
    matcher: IgnoreMatcher,
    limits: ProcessingLimits,
) -> _Plan:
    """Validates names, strips a wrapper folder, removes duplicates and applies the rules."""
    if len(infos) > limits.max_entries:
        raise ArchiveTooLargeError(
            f"The archive lists {len(infos):,} entries, above the limit of {limits.max_entries:,}. "
            "Remove dependencies such as node_modules or virtual environments and upload again."
        )

    # Pass 1: every entry name is validated, including ones that will never be extracted.
    file_entries: list[tuple[zipfile.ZipInfo, tuple[str, ...]]] = []
    for info in infos:
        parts = _split_entry_name(info.filename)
        if not parts or parts[0].lower() == _MACOS_METADATA_DIR or _is_directory_entry(info):
            continue
        file_entries.append((info, parts))

    if not file_entries:
        raise EmptyProjectError("The ZIP archive contains no files. Add your project files and upload again.")

    # A single top-level folder (typical for GitHub downloads) becomes the project root.
    tops = {parts[0] for _, parts in file_entries}
    wrapper = next(iter(tops)) if len(tops) == 1 and all(len(p) > 1 for _, p in file_entries) else None

    plan = _Plan(wrapper=wrapper, total_files=len(file_entries))
    seen: set[str] = set()

    # Pass 2: classify each file.
    for info, parts in file_entries:
        rel_parts = parts[1:] if wrapper else parts
        rel = "/".join(rel_parts)

        key = rel.casefold()
        if key in seen:
            plan.duplicates += 1
            plan.warnings.append(f"Duplicate entry skipped: {rel}")
            continue
        seen.add(key)

        if matcher.is_excluded(rel):
            plan.excluded.append(rel)
            continue
        if not rel.lower().endswith(PYTHON_SUFFIX):
            plan.non_python += 1
            continue

        # From here on the file is a Python file that would be analyzed.
        if info.flag_bits & _ENCRYPTED_FLAG:
            raise InvalidArchiveError(
                f"'{rel}' is password-protected. Upload an archive without a password."
            )
        if _is_symlink(info):
            plan.excluded.append(rel)
            plan.warnings.append(f"Symbolic link skipped (links are never followed): {rel}")
            continue
        if info.file_size > limits.max_python_file_bytes:
            plan.excluded.append(rel)
            plan.warnings.append(
                f"Skipped {rel}: {_human_size(info.file_size)} is above the "
                f"{_human_size(limits.max_python_file_bytes)} per-file limit."
            )
            continue
        if len(rel) > limits.max_path_length or len(rel_parts) > limits.max_path_depth:
            plan.excluded.append(rel)
            plan.warnings.append(f"Skipped a file with an excessively long or deep path: {_label(rel)}")
            continue

        plan.candidates.append((info, parts, rel))

    return plan


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #

def _copy_member(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    target: str,
    per_file_limit: int,
    budget: int,
) -> int:
    """
    Streams one archive member to disk and returns the bytes written.

    Limits apply to the bytes actually produced by decompression, so a header that
    understates the size cannot slip a decompression bomb through.
    """
    written = 0
    try:
        # Mode "xb" refuses to overwrite anything that already exists at the target.
        with archive.open(info, "r") as source, open(target, "xb") as destination:
            while True:
                chunk = source.read(_COPY_CHUNK_SIZE)
                if not chunk:
                    break
                written += len(chunk)
                if written > per_file_limit:
                    raise ArchiveTooLargeError(
                        f"'{_label(info.filename)}' expands beyond the {_human_size(per_file_limit)} "
                        "per-file limit. The archive was rejected as unsafe."
                    )
                if written > budget:
                    raise ArchiveTooLargeError(
                        "The Python source files in this archive are larger than the allowed total. "
                        "Remove generated or vendored code and upload again."
                    )
                destination.write(chunk)
    except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
        raise InvalidArchiveError(
            f"'{_label(info.filename)}' is corrupted inside the archive. Re-create the ZIP and try again."
        ) from exc
    except NotImplementedError as exc:
        raise InvalidArchiveError(
            f"'{_label(info.filename)}' uses a compression method that is not supported. "
            "Re-create the archive with standard ZIP (deflate) compression."
        ) from exc
    except RuntimeError as exc:                # Raised for encrypted members.
        raise InvalidArchiveError(f"'{_label(info.filename)}' could not be read: {exc}") from exc
    return written


def _extract_python_files(
    archive: zipfile.ZipFile,
    plan: _Plan,
    extract_root: str,
    limits: ProcessingLimits,
) -> tuple[list[tuple[str, str]], int]:
    """Writes the kept .py files under extract_root, keeping their folder layout."""
    extracted: list[tuple[str, str]] = []
    conflicts = 0
    total_written = 0

    for info, parts, rel in plan.candidates:
        target = os.path.join(extract_root, *parts)

        # Defense in depth: names were validated, but the final path must still
        # resolve inside the extraction directory.
        if not _is_within(extract_root, os.path.realpath(target)):
            raise UnsafeArchiveError(f"The archive entry {_label(info.filename)} resolves outside the project folder.")

        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            total_written += _copy_member(
                archive,
                info,
                target,
                per_file_limit=limits.max_python_file_bytes,
                budget=limits.max_extracted_bytes - total_written,
            )
        except (FileExistsError, NotADirectoryError, IsADirectoryError):
            # Two entries need the same path as both a file and a folder.
            conflicts += 1
            plan.warnings.append(f"Skipped {rel}: its path conflicts with another archive entry.")
            continue
        extracted.append((rel, target))

    return extracted, conflicts


def _no_python_message(plan: _Plan, excluded_count: int) -> str:
    if excluded_count:
        return (
            f"No Python files remain after applying the ignore rules ({excluded_count:,} files were "
            "excluded). Review the ignore rules if this is unexpected."
        )
    return "The archive contains no .py files, so there is nothing to analyze."


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def process_uploaded_zip(
    uploaded_file: Any,
    ignore_file_path: str | os.PathLike[str] | None,
    *,
    ignore_hidden_dirs: bool | None = None,
    limits: ProcessingLimits = DEFAULT_LIMITS,
) -> dict[str, Any]:
    """
    Safely unpacks an uploaded project ZIP and returns the Python files to analyze.

    Args:
        uploaded_file: Streamlit UploadedFile, binary file object, bytes or path.
        ignore_file_path: Ignore file to load now (None for no rules).
        ignore_hidden_dirs: Overrides the ignore file's "#@ ignore_hidden_dirs" option.
            The built-in default is True.
        limits: Size and entry limits. See ProcessingLimits.

    Returns:
        The dictionary described in the module docstring.

    Raises:
        FolderProcessingError: (or a subclass) with a message that is safe to show to
            users. The temporary directory is removed before any error is raised.
    """
    rules = load_ignore_rules(ignore_file_path)
    if ignore_hidden_dirs is None:
        ignore_hidden_dirs = (
            rules.ignore_hidden_dirs if rules.ignore_hidden_dirs is not None else DEFAULT_IGNORE_HIDDEN_DIRS
        )
    matcher = IgnoreMatcher(rules, ignore_hidden_dirs)

    source = _open_source(uploaded_file, limits)
    try:
        return _process_archive(source, matcher, rules, ignore_hidden_dirs, limits)
    finally:
        source.close()


def _process_archive(
    source: _ArchiveSource,
    matcher: IgnoreMatcher,
    rules: IgnoreRules,
    ignore_hidden_dirs: bool,
    limits: ProcessingLimits,
) -> dict[str, Any]:
    try:
        archive = zipfile.ZipFile(source.stream)
    except (zipfile.BadZipFile, EOFError) as exc:
        raise InvalidArchiveError(
            "The file is not a valid ZIP archive. It may be corrupted or in another format "
            "(RAR, 7z or tar.gz). Create a .zip file and upload it again."
        ) from exc
    except OSError as exc:
        raise InvalidArchiveError(f"The archive could not be read: {exc.strerror or exc}") from exc

    with archive:
        # Everything is validated and classified before the first byte is written.
        plan = _plan_entries(archive.infolist(), matcher, limits)

        extract_root = os.path.realpath(tempfile.mkdtemp(prefix="techdoc_project_"))
        try:
            project_root = os.path.join(extract_root, plan.wrapper) if plan.wrapper else extract_root
            os.makedirs(project_root, exist_ok=True)   # Exists even when no file is kept.

            extracted, conflicts = _extract_python_files(archive, plan, extract_root, limits)
        except BaseException as exc:
            shutil.rmtree(extract_root, ignore_errors=True)
            if isinstance(exc, OSError):
                raise FolderProcessingError(
                    f"The project could not be written to disk: {exc.strerror or exc}"
                ) from exc
            raise

    extracted.sort(key=lambda pair: pair[0].casefold())
    python_files = [path for _, path in extracted]
    excluded_files = sorted(plan.excluded, key=str.casefold)
    duplicates = plan.duplicates + conflicts

    warnings = list(rules.warnings) + plan.warnings
    if not python_files:
        warnings.insert(0, _no_python_message(plan, len(excluded_files)))

    project_name = plan.wrapper or Path(source.name).stem or "project"
    project_name = "".join(ch for ch in project_name if ch.isprintable()).strip()[:100] or "project"

    logger.info(
        "Processed '%s': %d files, %d Python, %d excluded, %d other, %d duplicates",
        source.name, plan.total_files, len(python_files), len(excluded_files), plan.non_python, duplicates,
    )

    return {
        "project_name": project_name,
        "project_root": project_root,
        "extract_dir": extract_root,
        "python_files": python_files,
        "python_file_count": len(python_files),
        "excluded_files": excluded_files,
        "excluded_file_count": len(excluded_files),
        "total_files": plan.total_files,
        "non_python_file_count": plan.non_python,
        "duplicate_file_count": duplicates,
        "ignore_rule_count": len(rules.rules),
        "ignore_hidden_dirs": ignore_hidden_dirs,
        "warnings": _cap_warnings(warnings),
    }


# --------------------------------------------------------------------------- #
# Command line check:  python folder_processor.py project.zip ignore.txt
# --------------------------------------------------------------------------- #

def _main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="List the Python files that would be analyzed in a project ZIP.")
    parser.add_argument("zip_path", help="Path of the project ZIP file")
    parser.add_argument("ignore_file", help="Path of the ignore file")
    args = parser.parse_args(argv)

    try:
        result = process_uploaded_zip(args.zip_path, args.ignore_file)
    except FolderProcessingError as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    try:
        print(f"Project: {result['project_name']}")
        print(
            f"Files: {result['total_files']} total, {result['python_file_count']} Python, "
            f"{result['excluded_file_count']} excluded"
        )
        for path in result["python_files"]:
            print(f"  {os.path.relpath(path, result['project_root'])}")
        for warning in result["warnings"]:
            print(f"Warning: {warning}", file=sys.stderr)
    finally:
        shutil.rmtree(result["extract_dir"], ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())