from __future__ import annotations
import hashlib
import html
import itertools
import logging
import mimetypes
import os
import time
import traceback
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import streamlit as st
from dotenv import load_dotenv

st.set_page_config(
    page_title="Technical Document Generator",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()  

try:
    import ai_engine
    import code_analyzer
    import document_generator
    import flowchart_generator
    import folder_processor
    import Utils
except ImportError as import_error:  # pragma: no cover - startup guard
    st.error(
        "A project module could not be loaded. Install the dependencies with "
        "`pip install -r requirements.txt` and make sure every module sits next to app.py."
    )
    st.code(str(import_error), language=None)
    st.stop()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("techdoc.app")




BASE_DIR = Path(__file__).resolve().parent
IGNORE_FILE = BASE_DIR / "ignore.txt"

DEFAULT_MODEL = "gemini-3.8-flash"
MODEL_LABELS = {
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "gemini-3.7-flash": "Gemini 3.7 Flash",
}
CUSTOM_MODEL = "Custom model ID"  

API_KEY_ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")

MAX_LISTED_FILES = 500 
METRIC_COLUMNS = 4

DOCUMENT_FORMATS = {
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pdf": "application/pdf",
}


@dataclass(frozen=True)
class Stage:
    """One step of the generation pipeline as shown in the progress rail."""

    key: str
    title: str
    hint: str  


STAGES: tuple[Stage, ...] = (
    Stage(
        "extract",
        "Project extraction",
        "Make sure the archive is a valid ZIP file that contains Python files.",
    ),
    Stage(
        "analyze",
        "Code analysis",
        "A file could not be analyzed. Check the project for unreadable or unusual files.",
    ),
    Stage(
        "ai",
        "AI documentation",
        "Check your API key, the model ID and your network connection.",
    ),
    Stage(
        "flowcharts",
        "Flowcharts",
        "Graphviz must be installed on this machine, with the dot command on your PATH.",
    ),
    Stage(
        "document",
        "Document build",
        "Check that the document libraries are installed and the output folder is writable.",
    ),
)
STAGE_KEYS = [stage.key for stage in STAGES]
STAGE_BY_KEY = {stage.key: stage for stage in STAGES}
STATUS_LABELS = {"pending": "Waiting", "running": "In progress", "done": "Done", "failed": "Failed"}


class PipelineError(Exception):
    """Raised when a pipeline stage fails. Carries the stage and the original error."""

    def __init__(self, stage: Stage, original: Exception) -> None:
        super().__init__(f"{stage.title} failed: {original}")
        self.stage = stage
        self.original = original

CUSTOM_CSS = """
@import url("https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap");
:root {
  --td-accent: #2f5fd0;
  --td-ok: #2e8b6a;
  --td-fail: #c0392b;
  --td-line: rgba(127, 127, 127, 0.3);
  --td-serif: "Source Serif 4", "Iowan Old Style", Georgia, serif;
  --td-sans: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --td-mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.stApp, .stApp [data-testid="stWidgetLabel"], .stApp .stMarkdown,
.stApp button, .stApp input, .stApp textarea {
  font-family: var(--td-sans);
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, [data-testid="stMetricValue"] {
  font-family: var(--td-serif);
  letter-spacing: -0.01em;
}
[data-testid="stMainBlockContainer"] { padding-top: 2.5rem; max-width: 1120px; }
.stApp [data-testid="stBaseButton-primary"]:not(:disabled),
.stApp button[kind="primary"]:not(:disabled) {
  background-color: var(--td-accent);
  border-color: var(--td-accent);
  color: #ffffff;
}
.stApp [data-testid="stBaseButton-primary"]:not(:disabled):hover,
.stApp button[kind="primary"]:not(:disabled):hover { filter: brightness(1.1); }

.td-hero { max-width: 44rem; margin: 0 0 1.75rem 0; }
.td-hero h1 { font-size: 2.3rem; line-height: 1.15; margin: 0 0 0.6rem 0; padding: 0; }
.td-hero p { font-size: 1.05rem; line-height: 1.55; opacity: 0.8; margin: 0; }

.td-rail { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); list-style: none; margin: 0.25rem 0 0.5rem 0; padding: 0; }
.td-rail > li.td-stage { position: relative; margin: 0; padding: 0; list-style: none; }
.td-rail > li.td-stage::before { content: ""; position: absolute; top: 15px; left: 40px; right: 8px; height: 2px; background: var(--td-line); }
.td-rail > li.td-stage:last-child::before { display: none; }
.td-rail > li.td-done::before { background: var(--td-ok); }
.td-node { display: flex; align-items: center; justify-content: center; width: 32px; height: 32px; border-radius: 50%; border: 2px solid var(--td-line); font: 500 0.8rem/1 var(--td-mono); }
.td-rail > li.td-running .td-node { border-color: var(--td-accent); color: var(--td-accent); }
.td-rail > li.td-done .td-node { background: var(--td-ok); border-color: var(--td-ok); color: #ffffff; }
.td-rail > li.td-failed .td-node { background: var(--td-fail); border-color: var(--td-fail); color: #ffffff; }
.td-rail > li.td-pending .td-text { opacity: 0.65; }
.td-text { display: block; margin-top: 0.55rem; padding-right: 0.5rem; }
.td-label { display: block; font-weight: 600; font-size: 0.92rem; line-height: 1.3; }
.td-detail { display: block; margin-top: 0.15rem; font: 400 0.78rem/1.4 var(--td-mono); opacity: 0.75; }
@keyframes td-pulse {
  0% { box-shadow: 0 0 0 0 rgba(47, 95, 208, 0.45); }
  100% { box-shadow: 0 0 0 10px rgba(47, 95, 208, 0); }
}
@media (prefers-reduced-motion: no-preference) {
  .td-rail > li.td-running .td-node { animation: td-pulse 1.4s ease-out infinite; }
}
@media (max-width: 760px) {
  .td-hero h1 { font-size: 1.8rem; }
  .td-rail { grid-template-columns: 1fr; row-gap: 0.9rem; }
  .td-rail > li.td-stage { display: flex; align-items: center; gap: 0.75rem; }
  .td-rail > li.td-stage::before { display: none; }
  .td-node { flex: none; }
  .td-text { margin-top: 0; }
}
"""


def inject_styles() -> None:
    """Adds the dashboard styling once per script run."""
    st.html(f"<style>{CUSTOM_CSS}</style>")

def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _count(value: Any) -> int:
    """Counts a list-like value, or passes an integer through."""
    if value is None:
        return 0
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    try:
        return len(value)
    except TypeError:
        return 0


def _format_number(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.1f}"
    return str(value)


def _format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes} min {rest:02d} s"


def _display_path(item: Any, root: str) -> str:
    """Shows a path relative to the project root when possible."""
    if isinstance(item, dict):
        item = item.get("path") or item.get("file") or ""
    text = str(item)
    if os.path.isabs(text):
        try:
            return os.path.relpath(text, root)
        except ValueError:  # Different drive on Windows.
            return text
    return text


def redact(text: str, *secrets: str) -> str:
    """Removes secrets (such as the API key) from text before it reaches the UI."""
    for secret in secrets:
        if secret and len(secret) >= 6:
            text = text.replace(secret, "***")
    return text


def get_environment_api_key() -> str:
    for name in API_KEY_ENV_VARS:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def load_default_ignore_text() -> str:
    return Utils.read_text_file(str(IGNORE_FILE), default="")

def hint_for(stage: Stage | None, message: str) -> str:
    """Returns the most useful troubleshooting hint for a failure."""
    lowered = message.lower()
    if stage is None:
        return "Try again. If the problem continues, check the application logs."
    if stage.key == "ai":
        if any(token in lowered for token in ("api key", "api_key", "permission_denied", "unauthenticated", "401", "403")):
            return "Gemini rejected the API key. Check that it is valid and can use the selected model."
        if any(token in lowered for token in ("429", "quota", "resource_exhausted", "rate limit")):
            return "Gemini reports a rate or quota limit. Wait a moment, or choose another model, and try again."
        if "404" in lowered or "not found" in lowered:
            return "Gemini could not find that model. Check the model ID in the sidebar."
    return stage.hint


def build_error_info(
    exc: Exception,
    headline: str,
    *,
    stage: Stage | None = None,
    secrets: tuple[str, ...] = (),
) -> dict[str, str]:
    """Packages an exception into plain strings that are safe to store and show."""
    raw = str(exc).strip()
    message = f"{type(exc).__name__}: {raw}" if raw else type(exc).__name__
    details = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return {
        "headline": headline,
        "message": redact(message, *secrets),
        "hint": hint_for(stage, message),
        "details": redact(details, *secrets),
    }


def render_error_block(error: dict[str, str]) -> None:
    st.error(f"{error['headline']} {error['hint']}")
    st.code(error["message"], language=None, wrap_lines=True)
    with st.expander("Technical details"):
        st.code(error["details"], language=None, wrap_lines=True)


def init_session_state() -> None:
    """Creates every session key once, so later code can read them freely."""
    defaults: dict[str, Any] = {
        "upload_id": None,      
        "uploader_nonce": 0,   
        "project_name": "",
        "extraction": None,      # dict returned by process_uploaded_zip.
        "scan_signature": None, 
        "scan_error": None,
        "result": None,          # Finished run: files as bytes, stats, timings.
        "run_error": None,
        "stage_states": None,    # Last progress rail state, kept across reruns.
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    if "ignore_applied" not in st.session_state:
        default_rules = load_default_ignore_text()
        st.session_state["ignore_applied"] = default_rules  
        st.session_state["ignore_editor"] = default_rules  


def release_extraction() -> None:
    extraction = st.session_state.get("extraction")
    if isinstance(extraction, dict) and extraction.get("extract_dir"):
        Utils.cleanup_workspace(str(extraction["extract_dir"]))
    st.session_state["extraction"] = None


def reset_project_state() -> None:
    release_extraction()
    st.session_state.update(
        scan_signature=None,
        scan_error=None,
        result=None,
        run_error=None,
        stage_states=None,
    )


def start_over() -> None:
    """Sidebar callback: clears the project and resets the file uploader."""
    reset_project_state()
    st.session_state.update(upload_id=None, project_name="")
    st.session_state["uploader_nonce"] += 1


def apply_ignore_rules() -> None:
    st.session_state["ignore_applied"] = st.session_state["ignore_editor"]


def restore_ignore_rules() -> None:
    default_rules = load_default_ignore_text()
    st.session_state["ignore_applied"] = default_rules
    st.session_state["ignore_editor"] = default_rules


def extraction_is_usable(extraction: Any) -> bool:
    return isinstance(extraction, dict) and os.path.isdir(str(extraction.get("project_root", "")))


def summarize_extraction(extraction: dict[str, Any]) -> dict[str, Any]:
    total = extraction.get("total_files")
    return {
        "python": _count(extraction.get("python_files")),
        "excluded": _count(extraction.get("excluded_files")),
        "total": total if isinstance(total, int) else None,
    }


def extract_project(uploaded_file: Any, ignore_text: str) -> dict[str, Any]:
    """Runs folder_processor with the current ignore rules and validates the result."""
    # The module takes a file path, so the (possibly edited) rules go into a temp file.
    workspace = Utils.create_workspace(prefix="techdoc_ignore_")
    try:
        ignore_path = os.path.join(workspace, "ignore.txt")
        Utils.write_text_file(ignore_path, ignore_text)
        uploaded_file.seek(0)
        extraction = folder_processor.process_uploaded_zip(uploaded_file, ignore_path)
    finally:
        Utils.cleanup_workspace(workspace)

    if not isinstance(extraction, dict):
        raise TypeError("process_uploaded_zip() must return a dict.")
    missing = [key for key in ("project_root", "python_files") if key not in extraction]
    if missing:
        raise KeyError(f"process_uploaded_zip() result is missing: {', '.join(missing)}")
    return extraction


def sync_upload(uploaded_file: Any) -> None:
    """Resets project state whenever the uploaded file changes or is removed."""
    if uploaded_file is None:
        upload_id = None
    else:
        upload_id = getattr(uploaded_file, "file_id", None) or f"{uploaded_file.name}:{uploaded_file.size}"

    if upload_id != st.session_state["upload_id"]:
        reset_project_state()
        st.session_state["upload_id"] = upload_id
        if uploaded_file is not None:
            st.session_state["project_name"] = Path(uploaded_file.name).stem


def ensure_scan(uploaded_file: Any) -> None:
    """
    Extracts the project once per (upload, ignore rules) pair. The pipeline reuses
    this scan, so large archives are only unpacked once.
    """
    signature = (st.session_state["upload_id"], _digest(st.session_state["ignore_applied"]))
    if st.session_state["scan_signature"] == signature:
        if st.session_state["scan_error"] or extraction_is_usable(st.session_state["extraction"]):
            return

    release_extraction()
    st.session_state.update(scan_error=None, result=None, run_error=None, stage_states=None)
    st.session_state["scan_signature"] = signature
    try:
        with st.spinner("Reading the archive and applying ignore rules…"):
            st.session_state["extraction"] = extract_project(
                uploaded_file, st.session_state["ignore_applied"]
            )
    except Exception as exc:  # noqa: BLE001 - shown to the user, logged for operators.
        logger.exception("Project scan failed")
        st.session_state["scan_error"] = build_error_info(
            exc, "The archive could not be read.", stage=STAGE_BY_KEY["extract"]
        )


def idle_states() -> dict[str, dict[str, str]]:
    return {stage.key: {"status": "pending", "detail": ""} for stage in STAGES}


def render_stage_rail(slot: Any, states: dict[str, dict[str, str]]) -> None:
    """Draws the five pipeline stages with their current status into a placeholder."""
    items = []
    for number, stage in enumerate(STAGES, start=1):
        state = states.get(stage.key) or {"status": "pending", "detail": ""}
        status = state["status"]
        glyph = {"done": "✓", "failed": "✕"}.get(status, str(number))
        detail = html.escape(state.get("detail") or STATUS_LABELS[status])
        items.append(
            f'<li class="td-stage td-{status}">'
            f'<span class="td-node">{glyph}</span>'
            f'<span class="td-text"><span class="td-label">{html.escape(stage.title)}</span>'
            f'<span class="td-detail">{detail}</span></span></li>'
        )
    slot.markdown(
        f'<ol class="td-rail" aria-label="Generation progress">{"".join(items)}</ol>',
        unsafe_allow_html=True,
    )


class PipelineTracker:
    """Keeps the progress rail and the progress bar in sync with the running pipeline."""

    def __init__(self, rail_slot: Any, bar_slot: Any) -> None:
        self.states = idle_states()
        self._rail_slot = rail_slot
        self._bar = bar_slot.progress(0, text="Preparing…")
        render_stage_rail(self._rail_slot, self.states)

    def _refresh(self, fraction: float, text: str) -> None:
        render_stage_rail(self._rail_slot, self.states)
        self._bar.progress(min(max(fraction, 0.0), 1.0), text=text)

    @contextmanager
    def stage(self, key: str) -> Iterator[dict[str, str]]:
        """
        Times one stage and updates the UI. The body may set note["text"] to add a
        short result (for example a file count) to the finished stage. Any failure is
        re-raised as PipelineError so the caller knows which stage broke.
        """
        stage = STAGE_BY_KEY[key]
        position = STAGE_KEYS.index(key)
        total = len(STAGES)
        note: dict[str, str] = {}

        self.states[key] = {"status": "running", "detail": "In progress"}
        self._refresh(position / total, f"Step {position + 1} of {total}: {stage.title}")
        started = time.perf_counter()
        try:
            yield note
        except Exception as exc:
            self.states[key] = {"status": "failed", "detail": "Failed"}
            self._refresh(position / total, f"{stage.title} failed")
            raise PipelineError(stage, exc) from exc

        elapsed = time.perf_counter() - started
        detail = ", ".join(part for part in (note.get("text"), _format_duration(elapsed)) if part)
        self.states[key] = {"status": "done", "detail": detail}
        self._refresh((position + 1) / total, f"{stage.title} finished")


def collect_documents(generated: Any, warnings: list[str]) -> dict[str, dict[str, Any]]:
    """Reads the generated DOCX/PDF files into memory so the temp folder can be removed."""
    if not isinstance(generated, dict):
        raise TypeError("generate_document() must return a dict of format -> file path.")

    by_format = {str(key).lower().lstrip("."): value for key, value in generated.items()}
    documents: dict[str, dict[str, Any]] = {}
    for fmt, mime in DOCUMENT_FORMATS.items():
        path = by_format.get(fmt)
        if path and os.path.isfile(str(path)):
            documents[fmt] = {
                "name": os.path.basename(str(path)),
                "mime": mime,
                "data": Utils.read_binary_file(str(path)),
            }
        else:
            warnings.append(f"The {fmt.upper()} file was not produced.")
    if not documents:
        raise FileNotFoundError("generate_document() did not produce a DOCX or PDF file.")
    return documents


def collect_diagrams(generated: Any, warnings: list[str]) -> list[dict[str, Any]]:
    if not generated:
        return []
    if isinstance(generated, (str, os.PathLike)):
        entries: list[tuple[Any, Any]] = [(None, generated)]
    elif isinstance(generated, dict):
        entries = list(generated.items())
    else:
        entries = [(None, path) for path in generated]

    diagrams: list[dict[str, Any]] = []
    for title, path in entries:
        path = str(path)
        if not os.path.isfile(path):
            warnings.append(f"A flowchart file is missing: {os.path.basename(path)}")
            continue
        name = os.path.basename(path)
        fallback_title = Path(name).stem.replace("_", " ").replace("-", " ").strip().capitalize()
        diagrams.append(
            {
                "title": str(title) if title else fallback_title,
                "name": name,
                "mime": mimetypes.guess_type(path)[0] or "application/octet-stream",
                "data": Utils.read_binary_file(path),
            }
        )
    return diagrams

def run_pipeline(
    *,
    uploaded_file: Any,
    project_name: str,
    api_key: str,
    model: str,
    rail_slot: Any,
    bar_slot: Any,
) -> None:
    """
    Runs the five stages in order and stores the outcome in session state.
    Generated files are read into memory and the temporary output folder is always
    removed, so nothing lingers on disk. Analysis data is not kept after the run.
    """
    st.session_state.update(result=None, run_error=None)
    tracker = PipelineTracker(rail_slot, bar_slot)
    warnings: list[str] = []
    output_dir: str | None = None
    started = time.perf_counter()

    try:
        output_dir = Utils.create_workspace(prefix="techdoc_out_")

        with tracker.stage("extract") as note:
            extraction = st.session_state["extraction"]
            if not extraction_is_usable(extraction):  # Scan was lost: extract again.
                extraction = extract_project(uploaded_file, st.session_state["ignore_applied"])
                st.session_state["extraction"] = extraction
            python_count = summarize_extraction(extraction)["python"]
            if python_count == 0:
                raise ValueError("No Python files were found after applying the ignore rules.")
            note["text"] = f"{python_count:,} Python files"

        with tracker.stage("analyze"):
            analysis_data = code_analyzer.analyze_project(
                extraction["python_files"], extraction["project_root"]
            )

        with tracker.stage("ai"):
            ai_documentation = ai_engine.analyze_project_with_ai(analysis_data, api_key, model)

        with tracker.stage("flowcharts") as note:
            diagrams = flowchart_generator.generate_flowcharts(analysis_data, output_dir)
            diagram_files = collect_diagrams(diagrams, warnings)
            note["text"] = f"{len(diagram_files):,} images"

        with tracker.stage("document") as note:
            generated = document_generator.generate_document(
                project_name, analysis_data, ai_documentation, diagrams, output_dir
            )
            documents = collect_documents(generated, warnings)
            note["text"] = ", ".join(fmt.upper() for fmt in documents)

        # Statistics are a bonus: a failure here must not discard the finished documents.
        stats: dict[str, Any] = {}
        try:
            stats = dict(
                Utils.build_statistics(
                    extraction=extraction,
                    analysis_data=analysis_data,
                    ai_documentation=ai_documentation,
                    diagrams=diagrams,
                )
            )
        except Exception:  # noqa: BLE001
            logger.exception("Could not build statistics")
            warnings.append("Documentation statistics are unavailable for this run.")

        total_seconds = time.perf_counter() - started
        stats["Generation time"] = _format_duration(total_seconds)
        st.session_state["result"] = {
            "run_id": uuid.uuid4().hex[:8],
            "project_name": project_name,
            "model": model,
            "generated_at": datetime.now().strftime("%d %b %Y, %H:%M"),
            "stats": stats,
            "documents": documents,
            "diagrams": diagram_files,
            "warnings": warnings,
        }

    except PipelineError as error:
        logger.error("Stage '%s' failed", error.stage.key, exc_info=error.original)
        st.session_state["run_error"] = build_error_info(
            error.original, f"{error.stage.title} failed.", stage=error.stage, secrets=(api_key,)
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected pipeline failure")
        st.session_state["run_error"] = build_error_info(
            exc, "Generation stopped unexpectedly.", secrets=(api_key,)
        )
    finally:
        if output_dir:
            Utils.cleanup_workspace(output_dir)
        st.session_state["stage_states"] = tracker.states
        bar_slot.empty()

def render_sidebar() -> dict[str, str]:
    """Draws the settings sidebar and returns the effective API key and model."""
    with st.sidebar:
        st.subheader("Gemini settings")

        typed_key = st.text_input(
            "Gemini API key",
            type="password",
            autocomplete="off",
            placeholder="Paste your key",
            help="The key stays in this session. You can also set GEMINI_API_KEY in a .env file.",
            key="api_key_input",
        ).strip()
        environment_key = get_environment_api_key()
        if typed_key:
            st.caption("Using the key you entered.")
        elif environment_key:
            st.caption("Using the key from the environment.")
        else:
            st.caption("A key is required to write the documentation.")

        options = [*MODEL_LABELS, CUSTOM_MODEL]
        choice = st.selectbox(
            "Model",
            options=options,
            index=options.index(DEFAULT_MODEL),
            format_func=lambda option: MODEL_LABELS.get(option, option),
            key="model_choice",
        )
        if choice == CUSTOM_MODEL:
            model = st.text_input("Model ID", placeholder=DEFAULT_MODEL, key="custom_model").strip()
        else:
            model = choice
            st.caption(f"Model ID: {model}")

        st.divider()
        st.caption("Your code is analyzed statically and is never executed.")
        st.caption("Analysis results from your project are sent to the Gemini API to write the documentation.")
        st.button("Start over", on_click=start_over, width="stretch", help="Remove the project and results.")

    return {"api_key": typed_key or environment_key, "model": model}


def render_header() -> None:
    st.markdown(
        '<div class="td-hero"><h1>Technical document generator</h1>'
        "<p>Upload a Python project and get a structured technical document with flowcharts, "
        "written from a static analysis of your code.</p></div>",
        unsafe_allow_html=True,
    )


def render_upload_inputs() -> Any:
    """Draws the ZIP uploader and the project name field."""
    left, right = st.columns([3, 2], gap="large")
    with left:
        uploaded_file = st.file_uploader(
            "Python project (.zip)",
            type=["zip"],
            key=f"uploader_{st.session_state['uploader_nonce']}",
            help="The upload limit is set by the server.maxUploadSize option (200 MB by default).",
        )
    sync_upload(uploaded_file)
    with right:
        st.text_input(
            "Project name",
            key="project_name",
            placeholder="For example, Billing service",
            help="Used as the title of the generated document.",
        )
    return uploaded_file


def render_ignore_editor() -> None:
    """Lets the user view and edit the ignore rules for this session."""
    with st.expander("Ignore rules"):
        if not IGNORE_FILE.is_file():
            st.caption("ignore.txt was not found next to app.py, so the rule list starts empty.")
        rules = st.session_state["ignore_applied"].splitlines()
        active = sum(1 for line in rules if line.strip() and not line.strip().startswith("#"))
        st.caption(
            f"{active} active rules. Changes apply to this session only; "
            "edit ignore.txt on disk to change the defaults."
        )
        with st.form("ignore_form", border=False):
            st.text_area(
                "Rules",
                key="ignore_editor",
                height=220,
                help="One pattern per line. Lines starting with # are treated as comments.",
            )
            apply_column, restore_column, _ = st.columns([1, 1, 2])
            apply_column.form_submit_button(
                "Apply rules", type="primary", on_click=apply_ignore_rules, width="stretch"
            )
            restore_column.form_submit_button(
                "Restore defaults", on_click=restore_ignore_rules, width="stretch"
            )


def render_file_list(title: str, files: Any, root: str) -> None:
    """Shows a capped, scrollable list of paths inside an expander."""
    total = _count(files)
    if not total or isinstance(files, int):
        return
    sample = list(itertools.islice(files, MAX_LISTED_FILES))
    with st.expander(f"{title} ({total:,})"):
        st.dataframe({"Path": [_display_path(item, root) for item in sample]}, hide_index=True, width="stretch")
        if total > len(sample):
            st.caption(f"Showing the first {len(sample):,} of {total:,}.")


def render_project_info(uploaded_file: Any) -> None:
    st.markdown("#### Uploaded project")
    st.text(uploaded_file.name)

    if st.session_state["scan_error"]:
        render_error_block(st.session_state["scan_error"])
        return
    extraction = st.session_state["extraction"]
    if not isinstance(extraction, dict):
        return

    counts = summarize_extraction(extraction)
    columns = st.columns(METRIC_COLUMNS)
    columns[0].metric("Archive size", Utils.format_file_size(uploaded_file.size), border=True)
    columns[1].metric("Python files", f"{counts['python']:,}", border=True)
    columns[2].metric("Excluded files", f"{counts['excluded']:,}", border=True)
    columns[3].metric(
        "Files scanned", f"{counts['total']:,}" if counts["total"] is not None else "n/a", border=True
    )

    if counts["python"] == 0:
        st.warning(
            "No Python files were found after applying the ignore rules. "
            "Review the ignore rules below or upload a different archive."
        )

    root = str(extraction.get("project_root", ""))
    render_file_list("Python files", extraction.get("python_files"), root)
    render_file_list("Excluded files", extraction.get("excluded_files"), root)


def readiness_problems(uploaded_file: Any, project_name: str, settings: dict[str, str]) -> list[str]:
    """Lists what is still missing before generation can start."""
    problems: list[str] = []
    extraction = st.session_state["extraction"]
    if uploaded_file is None:
        problems.append("upload a project ZIP")
    elif st.session_state["scan_error"]:
        problems.append("fix the archive problem above")
    elif isinstance(extraction, dict) and summarize_extraction(extraction)["python"] == 0:
        problems.append("include at least one Python file")
    if not project_name.strip():
        problems.append("enter a project name")
    if not settings["api_key"]:
        problems.append("add your Gemini API key in the sidebar")
    if not settings["model"]:
        problems.append("choose a model")
    return problems


def render_statistics(stats: dict[str, Any]) -> None:
    items = list(stats.items())
    for start in range(0, len(items), METRIC_COLUMNS):
        columns = st.columns(METRIC_COLUMNS)
        for column, (label, value) in zip(columns, items[start : start + METRIC_COLUMNS]):
            column.metric(str(label), _format_number(value), border=True)


def render_downloads(result: dict[str, Any]) -> None:
    st.markdown("#### Documents")
    columns = st.columns(METRIC_COLUMNS)
    for index, (fmt, document) in enumerate(result["documents"].items()):
        column = columns[index % METRIC_COLUMNS]
        column.download_button(
            f"Download {fmt.upper()}",
            data=document["data"],
            file_name=document["name"],
            mime=document["mime"],
            type="primary" if index == 0 else "secondary",
            width="stretch",
            on_click="ignore",  # Do not rerun the script on download.
            key=f"download_{fmt}_{result['run_id']}",
        )
        column.caption(f"{document['name']}, {Utils.format_file_size(len(document['data']))}")


def render_diagrams(result: dict[str, Any]) -> None:
    st.markdown("#### Flowcharts")
    diagrams = result["diagrams"]
    if not diagrams:
        st.info("No flowcharts were generated for this project.")
        return

    if len(diagrams) > 1:
        index = st.selectbox(
            f"Flowchart ({len(diagrams)} available)",
            options=range(len(diagrams)),
            format_func=lambda i: diagrams[i]["title"],
            key=f"diagram_choice_{result['run_id']}",
        )
    else:
        index = 0
    selected = diagrams[index]

    if selected["mime"] == "image/svg+xml":
        st.image(selected["data"].decode("utf-8", errors="replace"))
    else:
        st.image(selected["data"], caption=selected["title"], width="stretch")
    st.download_button(
        "Download this flowchart",
        data=selected["data"],
        file_name=selected["name"],
        mime=selected["mime"],
        on_click="ignore",
        key=f"download_diagram_{result['run_id']}_{index}",
    )


def render_results(result: dict[str, Any]) -> None:
    st.subheader("Results")
    st.caption(f"Documented with {result['model']} on {result['generated_at']}.")
    for warning in result["warnings"]:
        st.warning(warning)

    if result["stats"]:
        st.markdown("#### Documentation statistics")
        render_statistics(result["stats"])
    render_downloads(result)
    render_diagrams(result)


def main() -> None:
    init_session_state()
    inject_styles()
    settings = render_sidebar()
    render_header()
    st.subheader("Project")
    uploaded_file = render_upload_inputs()
    info_slot = st.container()  # Filled after the scan so counts are current.
    render_ignore_editor()
    with info_slot:
        if uploaded_file is None:
            st.info("Upload a ZIP archive of your Python project to begin.")
        else:
            ensure_scan(uploaded_file)
            render_project_info(uploaded_file)

    # Generate: readiness hint, button and live progress rail.
    st.subheader("Generate")
    project_name = st.session_state["project_name"].strip()
    problems = readiness_problems(uploaded_file, project_name, settings)
    if problems:
        st.caption("To generate, " + ", ".join(problems) + ".")
    generate_clicked = st.button(
        "Generate technical document", type="primary", disabled=bool(problems)
    )

    with st.container(border=True):
        rail_slot = st.empty()
        bar_slot = st.empty()
    render_stage_rail(rail_slot, st.session_state["stage_states"] or idle_states())

    if generate_clicked and not problems:
        run_pipeline(
            uploaded_file=uploaded_file,
            project_name=project_name,
            api_key=settings["api_key"],
            model=settings["model"],
            rail_slot=rail_slot,
            bar_slot=bar_slot,
        )

    if st.session_state["run_error"]:
        render_error_block(st.session_state["run_error"])
    if st.session_state["result"]:
        render_results(st.session_state["result"])


if __name__ == "__main__":
    main()