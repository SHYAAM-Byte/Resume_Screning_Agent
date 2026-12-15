from __future__ import annotations
import json
import math
import random
import re
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable
import prompts
import Utils

__all__ = [
    "AIAuthenticationError",
    "AIBudgetExceededError",
    "AIConfig",
    "AIConfigurationError",
    "AIEngineError",
    "AIInputTooLargeError",
    "AIModelError",
    "AIQuotaError",
    "AIRateLimitError",
    "AIResponseError",
    "AIServiceError",
    "CAPABLE_MODEL",
    "DEFAULT_MODEL",
    "MODEL_PRESETS",
    "analyze_project_with_ai",
    "estimate_tokens",
]

logger = Utils.get_logger(__name__)

DEFAULT_MODEL = "gemini-3.8-flash"
CAPABLE_MODEL = "gemini-4-argon"
MODEL_PRESETS: dict[str, dict[str, Any]] = {
    DEFAULT_MODEL: {
        "label": "Gemini 3.8 Flash",
        "description": "Fast and economical; the default for most projects.",
        "max_output_tokens": 65_536,
        "thinking_levels": ("low", "medium", "high"),
    },
    CAPABLE_MODEL: {
        "label": "Gemini 4 Argon",
        "description": "Most capable; better for large or intricate codebases, at a higher cost.",
        "max_output_tokens": 65_536,
        "thinking_levels": ("low", "medium", "high"),
    },
}

CHARS_PER_TOKEN = 3.5                 
_MODEL_OUTPUT_CAP = 65_536
_SOURCE_FILE_LIMIT = 6 * 1024 * 1024

class AIEngineError(Exception):
    """Base class. Messages are written for end users and never contain the API key."""


class AIConfigurationError(AIEngineError):
    """Invalid input or configuration (missing key, malformed analysis data, missing SDK)."""


class AIAuthenticationError(AIEngineError):
    """The API key was rejected (HTTP 401/403)."""


class AIModelError(AIEngineError):
    """The model does not exist or is not available to this key (HTTP 404)."""


class AIQuotaError(AIEngineError):
    """The quota is exhausted; retrying will not help until it resets."""


class AIRateLimitError(AIEngineError):
    """Requests were rate limited even after retries."""


class AIServiceError(AIEngineError):
    """Temporary server or network failure that persisted after retries."""


class AIResponseError(AIEngineError):
    """The model answered, but not with usable structured data."""


class AIInputTooLargeError(AIEngineError):
    """A request was too large; callers split it into smaller requests."""


class AIBudgetExceededError(AIEngineError):
    """The configured maximum number of API calls was reached."""


_FATAL = (AIConfigurationError, AIAuthenticationError, AIModelError)

@dataclass(frozen=True)
class AIConfig:
    max_retries: int = 4                       # Retries per request for temporary failures.
    retry_base_delay: float = 2.0              # Seconds; doubles each retry (with jitter).
    retry_max_delay: float = 60.0
    request_timeout_seconds: float = 180.0
    requests_per_minute: int | None = None     # Optional client-side pacing for low quotas.
    max_workers: int = 3                       # Parallel requests within a stage.
    max_api_calls: int = 300                   # Hard cap on requests, retries included.
    format_retries: int = 1                    # Corrective retries for malformed or invalid JSON.
    repair_calls: bool = True                  # Allow one AI call to repair unparsable JSON.
    circuit_breaker_failures: int = 6          # Consecutive failed requests before giving up.

    # Token budgets (estimated tokens)
    max_input_tokens: int = 24_000             # Per request.
    batch_tokens: int = 12_000                 # Evidence per function/class batch.
    module_digest_tokens: int = 8_000          # Digest per module request.
    max_function_tokens: int = 6_000           # Function source above this is analyzed in chunks.
    max_output_tokens: int = 16_384            # Includes thinking tokens.

    # What gets analyzed
    max_modules: int = 120
    max_functions: int = 80
    max_classes: int = 40
    max_chunks_per_function: int = 6
    include_ast_only_entries: int = 150        # Extra facts-only function/class entries.

    thinking_level: str | None = "low"
    synthesis_thinking_level: str | None = "medium"

    # Output limits
    max_text_chars: int = 1_800
    max_list_items: int = 24
    redact_secrets: bool = True                # Mask secret-looking values in source sent to the API.


def _validated_config(config: AIConfig | None) -> AIConfig:
    cfg = config or AIConfig()
    levels = {"low", "medium", "high", None}
    for name in ("thinking_level", "synthesis_thinking_level"):
        value = getattr(cfg, name)
        if isinstance(value, str) and value.lower() not in levels:
            raise AIConfigurationError(f"{name} must be 'low', 'medium', 'high' or None, not '{value}'.")
    if cfg.max_input_tokens < 4_000 or cfg.batch_tokens < 1_000 or cfg.module_digest_tokens < 1_000:
        raise AIConfigurationError("Token budgets are too small to build a request.")
    if cfg.max_workers < 1 or cfg.max_api_calls < 1 or cfg.max_retries < 0:
        raise AIConfigurationError("max_workers, max_api_calls and max_retries must be positive.")
    return cfg

def estimate_tokens(text: str) -> int:
    """Cheap local token estimate (no API call): about 3.5 characters per token."""
    return int(len(text) / CHARS_PER_TOKEN) + 1


def _jdump(value: Any) -> str:
    return json.dumps(Utils.to_serializable(value), ensure_ascii=False, separators=(",", ":"))


def _prune(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned = {k: _prune(v) for k, v in value.items()}
        return {k: v for k, v in cleaned.items() if v not in (None, "", [], {})}
    if isinstance(value, list):
        return [v for v in (_prune(i) for i in value) if v not in (None, "", [], {})]
    return value


def _clip(text: Any, limit: int) -> str:
    return Utils.truncate_text(" ".join(str(text or "").split()), limit)


def _first_line(text: Any, limit: int = 160) -> str:
    for line in str(text or "").splitlines():
        if line.strip():
            return _clip(line, limit)
    return ""


def _top(items: Any, count: int) -> list[Any]:
    return list(items)[: max(1, count)]


_SECRET_ASSIGNMENT = re.compile(
    r"""(\b[\w.\-]*(?:secret|passw(?:or)?d|pwd|token|api[_\-]?key|apikey|private[_\-]?key|credential|access[_\-]?key)[\w.\-]*\s*[:=]\s*)(['"])(.*?)\2""",
    re.IGNORECASE,
)
_SECRET_TOKEN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_\-]{16,}|AIza[0-9A-Za-z_\-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{12,}"
    r"|xox[abprs]-[A-Za-z0-9\-]{10,}|eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{5,})\b"
)
_PRIVATE_KEY = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL)


def _redact_source(text: str) -> str:
    """Masks secret-looking values so credentials in analyzed code are never sent to the API."""
    text = _PRIVATE_KEY.sub("<redacted private key>", text)
    text = _SECRET_ASSIGNMENT.sub(lambda m: f"{m.group(1)}{m.group(2)}<redacted>{m.group(2)}", text)
    return _SECRET_TOKEN.sub("<redacted>", text)

def _repair_json(text: str) -> Any:
    body = Utils.strip_code_fences(text.lstrip("\ufeff")).strip()
    starts = [i for i in (body.find("{"), body.find("[")) if i >= 0]
    if not starts:
        return None
    body = body[min(starts):]

    stack: list[str] = []
    in_string = escaped = False
    commas: list[tuple[int, str]] = []            # (index, bracket stack at that comma)
    for index, char in enumerate(body):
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
        elif char in "{[":
            stack.append("}" if char == "{" else "]")
        elif char in "}]":
            if stack:
                stack.pop()
        elif char == "," and stack:
            commas.append((index, "".join(stack)))

    def attempt(candidate: str) -> Any:
        try:
            return json.loads(candidate)
        except ValueError:
            return None

    closers = "".join(reversed(stack))
    tail = body + ('"' if in_string else "")
    found = attempt(re.sub(r"[,:\s]+$", "", tail) + closers)
    if found is not None:
        return found
    for index, pending in reversed(commas[-60:]):   # Cut back to the last complete element.
        found = attempt(body[:index] + "".join(reversed(pending)))
        if found is not None:
            return found
    return None


def _schema_to_dsl(schema: dict[str, Any]) -> Any:
    """Converts a JSON Schema into the schema notation of utils.validate_json."""
    types = schema.get("type")
    types = types if isinstance(types, list) else [types]
    nullable = "null" in types
    base = next((t for t in types if t != "null"), None)
    none = (type(None),) if nullable else ()
    if base == "object":
        if nullable:
            return (dict, type(None))
        required = set(schema.get("required", schema.get("properties", {})))
        return {
            (key if key in required else key + "?"): _schema_to_dsl(sub)
            for key, sub in schema.get("properties", {}).items()
        }
    if base == "array":
        return (list, type(None)) if nullable else [_schema_to_dsl(schema.get("items", {}))]
    scalar = {"string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,)}.get(base, (object,))
    return scalar + none


def _schema_problem(data: Any, schema: dict[str, Any]) -> str | None:
    try:
        Utils.validate_json(data, _schema_to_dsl(schema))
    except Utils.JSONValidationError as exc:
        return str(exc)
    return None


class _Normalizer:
    def __init__(self, ids: dict[str, set[str]], cfg: AIConfig) -> None:
        self.ids = ids
        self.cfg = cfg
        self.dropped_ids = 0
        self._lock = threading.Lock()

    def default(self, schema: dict[str, Any]) -> Any:
        types = schema.get("type")
        types = types if isinstance(types, list) else [types]
        if "null" in types:
            return None
        base = types[0]
        if base == "object":
            return {key: self.default(sub) for key, sub in schema.get("properties", {}).items()}
        if base == "array":
            return []
        if "enum" in schema:
            return schema["enum"][-1]
        return {"integer": 0, "number": 0.0, "boolean": False}.get(base, "")

    def normalize(self, value: Any, schema: dict[str, Any]) -> Any:
        types = schema.get("type")
        types = types if isinstance(types, list) else [types]
        base = next((t for t in types if t != "null"), "string")
        if value is None:
            return self.default(schema)

        if base == "object":
            if not isinstance(value, dict):
                return self.default(schema)
            return {key: self.normalize(value.get(key), sub) for key, sub in schema.get("properties", {}).items()}

        if base == "array":
            if not isinstance(value, list):
                return []
            item_schema = schema.get("items", {"type": "string"})
            cap = int(schema.get("maxItems", self.cfg.max_list_items))
            result, seen = [], set()
            for item in value[:cap * 2]:
                cleaned = self.normalize(item, item_schema)
                if cleaned in (None, "", {}) or (isinstance(cleaned, str) and cleaned in seen):
                    continue
                if isinstance(cleaned, str):
                    seen.add(cleaned)
                result.append(cleaned)
                if len(result) >= cap:
                    break
            return result

        if base == "integer":
            try:
                return int(float(value))
            except (TypeError, ValueError):
                return 0
        if base == "number":
            try:
                return float(value)
            except (TypeError, ValueError):
                return 0.0
        if base == "boolean":
            return value.strip().lower() in ("true", "yes", "1") if isinstance(value, str) else bool(value)

        text = Utils.clean_text(str(value) if not isinstance(value, (dict, list)) else _jdump(value))
        text = Utils.truncate_text(text, self.cfg.max_text_chars)
        if "enum" in schema:
            lowered = {choice.lower(): choice for choice in schema["enum"]}
            return lowered.get(text.strip().lower(), schema["enum"][-1])
        kind = schema.get("x-id")
        if kind:
            if text in self.ids.get(kind, ()):
                return text
            with self._lock:
                self.dropped_ids += 1
            return None if "null" in types else ""
        return text

@dataclass
class JsonResult:
    data: Any
    truncated: bool = False
    valid: bool = True
    problem: str | None = None


@dataclass
class _RawResponse:
    text: str
    truncated: bool
    blocked: str | None
    finish: str


@dataclass
class _ErrorInfo:
    kind: str                 # auth, not_found, quota, rate_limit, server, network, input_too_large, bad_request, unknown
    code: int | None
    message: str
    blob: str
    delay_hint: float | None = None

    @property
    def retryable(self) -> bool:
        return self.kind in ("rate_limit", "server", "network")


class UsageTracker:
    """Thread-safe counters for requests and tokens."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls = 0
        self.successful_calls = 0
        self.failed_calls = 0
        self.retries = 0
        self.prompt_tokens = 0
        self.output_tokens = 0
        self.thought_tokens = 0
        self.total_tokens = 0
        self.by_stage: dict[str, dict[str, int]] = defaultdict(lambda: {"calls": 0, "prompt_tokens": 0, "output_tokens": 0})

    def record_success(self, stage: str, usage: Any) -> None:
        def number(name: str) -> int:
            value = getattr(usage, name, None)
            return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0

        with self._lock:
            self.successful_calls += 1
            self.prompt_tokens += number("prompt_token_count")
            self.output_tokens += number("candidates_token_count")
            self.thought_tokens += number("thoughts_token_count")
            self.total_tokens += number("total_token_count")
            entry = self.by_stage[stage]
            entry["calls"] += 1
            entry["prompt_tokens"] += number("prompt_token_count")
            entry["output_tokens"] += number("candidates_token_count") + number("thoughts_token_count")

    def record_failure(self) -> None:
        with self._lock:
            self.failed_calls += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "api_calls": self.calls,
                "successful_calls": self.successful_calls,
                "failed_calls": self.failed_calls,
                "retries": self.retries,
                "prompt_tokens": self.prompt_tokens,
                "output_tokens": self.output_tokens,
                "thinking_tokens": self.thought_tokens,
                "total_tokens": self.total_tokens,
                "by_stage": {stage: dict(values) for stage, values in self.by_stage.items()},
            }


_RETRY_DELAY = re.compile(r"(?:retry(?:\s+in|delay[\"':\s]+)|retry-after[\"':\s]+)\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s)?", re.IGNORECASE)


class GeminiClient:
    """
    Thin, hardened wrapper around google-genai's models.generate_content.

    Sends only options that Gemini 3.x and later accept: no temperature, top_p or top_k (they are
    ignored and slated to become errors), thinking through thinking_level, and structured output
    through response_mime_type and response_json_schema. If the API rejects the schema or the
    thinking option, the option is dropped and the request repeated.
    """

    def __init__(self, api_key: str, model: str, cfg: AIConfig, *, client: Any = None, sleep: Callable[[float], None] = time.sleep) -> None:
        if not api_key or not str(api_key).strip():
            raise AIConfigurationError("A Gemini API key is required. Enter your API key and try again.")
        if not model or not str(model).strip():
            raise AIConfigurationError("A Gemini model id is required, for example 'gemini-3.8-flash'.")
        self.api_key = str(api_key).strip()
        self.model = str(model).strip()
        self.cfg = cfg
        self.usage = UsageTracker()
        self._sleep = sleep
        self._lock = threading.Lock()
        self._cooldown_until = 0.0
        self._next_slot = 0.0
        self._consecutive_failures = 0
        self._disabled: AIEngineError | None = None
        self._schema_enabled = True
        self._thinking_enabled = True

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise AIConfigurationError("The google-genai package is not installed. Run: pip install google-genai") from exc
        self._types = types
        self._client = client if client is not None else genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=int(cfg.request_timeout_seconds * 1000)),
        )

    # -- helpers -------------------------------------------------------------- #

    def redact(self, text: str) -> str:
        return text.replace(self.api_key, "<api-key>") if self.api_key else text

    def abort(self, error: AIEngineError) -> None:
        """Makes every further request fail immediately with `error` (used after fatal errors)."""
        with self._lock:
            self._disabled = self._disabled or error

    @property
    def thinking_supported(self) -> bool:
        return self.model.lower().startswith(("gemini-3", "gemini-4"))

    def _output_limit(self, requested: int) -> int:
        if self.model.lower().startswith("gemini-4"):
            requested = max(requested, 32_768)       # Gemini 4 may spend more of the limit on thinking.
        return min(max(requested, 1_024), _MODEL_OUTPUT_CAP)

    def _make_config(self, *, schema: dict[str, Any] | None, thinking_level: str | None, max_output: int) -> Any:
        types = self._types
        options: dict[str, Any] = {
            "system_instruction": prompts.SYSTEM_INSTRUCTION,
            "response_mime_type": "application/json",
            "max_output_tokens": max_output,
        }
        if schema is not None and self._schema_enabled:
            options["response_json_schema"] = prompts.api_schema(schema)
        if thinking_level and self._thinking_enabled and self.thinking_supported:
            level = thinking_level.lower() if thinking_level.lower() in ("low", "medium", "high") else "low"
            enum_value = getattr(types.ThinkingLevel, level.upper(), None)
            if enum_value is not None:
                options["thinking_config"] = types.ThinkingConfig(thinking_level=enum_value)
        known = getattr(types.GenerateContentConfig, "model_fields", None)
        if known:
            options = {key: value for key, value in options.items() if key in known}
        return types.GenerateContentConfig(**options)

    # -- error handling ---------------------------------------------------------- #

    def _classify(self, exc: Exception) -> _ErrorInfo:
        code = getattr(exc, "code", None)
        if not isinstance(code, int):
            code = getattr(exc, "status_code", None)
            code = code if isinstance(code, int) else None
        status = str(getattr(exc, "status", "") or "").upper()
        message = str(getattr(exc, "message", "") or "") or str(exc)
        blob = f"{message} {getattr(exc, 'details', '') or ''} {status}"
        lowered = blob.lower()
        compact = lowered.replace(" ", "").replace("_", "")

        hint = None
        found = _RETRY_DELAY.search(blob)
        if found:
            hint = float(found.group(1)) / (1000.0 if (found.group(2) or "").lower() == "ms" else 1.0)

        def info(kind: str) -> _ErrorInfo:
            return _ErrorInfo(kind, code, self.redact(_clip(message, 300)), lowered, hint)

        if code in (401, 403) or status in ("UNAUTHENTICATED", "PERMISSION_DENIED") or "api_key_invalid" in compact or "apikeynotvalid" in compact:
            return info("auth")
        if code == 404 or status == "NOT_FOUND":
            return info("not_found")
        if code == 429 or status == "RESOURCE_EXHAUSTED":
            if "perday" in compact or "daily" in lowered or "billing" in lowered and "free" in lowered and "limit: 0" in lowered:
                return info("quota")
            return info("rate_limit")
        if code == 400 or status == "INVALID_ARGUMENT":
            if ("token" in lowered and any(w in lowered for w in ("exceed", "too long", "maximum"))) or "context length" in lowered:
                return info("input_too_large")
            return info("bad_request")
        if (code is not None and code >= 500) or code == 408 or status in ("UNAVAILABLE", "INTERNAL", "DEADLINE_EXCEEDED"):
            return info("server")
        module = type(exc).__module__.split(".")[0]
        if isinstance(exc, (ConnectionError, TimeoutError, OSError)) or module in ("httpx", "httpcore", "requests", "urllib3", "aiohttp", "ssl"):
            return info("network")
        return info("unknown")

    def _exception_for(self, info: _ErrorInfo, retries: int) -> AIEngineError:
        where = f"HTTP {info.code}" if info.code else "network error"
        if info.kind == "auth":
            return AIAuthenticationError(
                f"Gemini rejected the API key ({where}). Check that the API key is valid and allowed to use the model '{self.model}'."
            )
        if info.kind == "not_found":
            return AIModelError(f"Gemini could not find the model '{self.model}' ({where} not found). Check the model id.")
        if info.kind == "quota":
            return AIQuotaError(
                f"The Gemini quota is exhausted ({where} RESOURCE_EXHAUSTED). Wait for the quota to reset, enable billing or choose another model."
            )
        if info.kind == "rate_limit":
            return AIRateLimitError(f"Gemini kept rate limiting requests ({where}) after {retries} retries. Try again later or lower the request rate.")
        if info.kind in ("server", "network"):
            return AIServiceError(f"The Gemini service was unavailable ({where}) after {retries} retries: {info.message}")
        if info.kind == "input_too_large":
            return AIInputTooLargeError(f"Gemini reported that the request was too large ({where}).")
        return AIResponseError(f"Gemini rejected the request ({where}): {info.message}")

    def _adapt(self, info: _ErrorInfo, state: dict[str, Any]) -> bool:
        """Drops an option the API rejected. Returns True if the request should be repeated."""
        if state.get("schema") is not None and self._schema_enabled and any(
            word in info.blob for word in ("schema", "response_json", "response_mime", "nesting", "too complex", "constraint")
        ):
            self._schema_enabled = False
            logger.warning("Gemini rejected the response schema; continuing without it.")
            return True
        if state.get("thinking_level") and self._thinking_enabled and any(word in info.blob for word in ("thinking", "thought")):
            self._thinking_enabled = False
            logger.warning("Gemini rejected the thinking option; continuing without it.")
            return True
        return False

    # -- request execution --------------------------------------------------------- #

    def _before_call(self) -> None:
        with self._lock:
            if self._disabled is not None:
                raise self._disabled
            if self.usage.calls >= self.cfg.max_api_calls:
                raise AIBudgetExceededError(
                    f"The limit of {self.cfg.max_api_calls} Gemini requests for one analysis was reached; remaining sections use static-analysis facts only."
                )
            self.usage.calls += 1
            now = time.monotonic()
            slot = max(now, self._next_slot, self._cooldown_until)
            if self.cfg.requests_per_minute:
                self._next_slot = slot + 60.0 / self.cfg.requests_per_minute
            wait = slot - now
        if wait > 0:
            self._sleep(wait)

    def _backoff(self, attempt: int, hint: float | None) -> float:
        delay = min(self.cfg.retry_max_delay, self.cfg.retry_base_delay * (2 ** attempt))
        delay *= 0.5 + random.random() * 0.5
        if hint is not None:
            delay = max(delay, min(hint + 0.5, self.cfg.retry_max_delay * 2))
        return delay

    def _call(self, stage: str, prompt: str, state: dict[str, Any]) -> _RawResponse:
        attempt = adaptations = 0
        while True:
            self._before_call()
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=self._make_config(
                        schema=state.get("schema"), thinking_level=state.get("thinking_level"), max_output=state["max_output"]
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - classified below; SDK errors have several types.
                info = self._classify(exc)
                self.usage.record_failure()
                logger.warning("Gemini request failed (%s, %s): %s", stage, info.kind, info.message)
                if info.kind == "bad_request" and adaptations < 2 and self._adapt(info, state):
                    adaptations += 1
                    if not self._schema_enabled:
                        state["schema"] = None
                    if not self._thinking_enabled:
                        state["thinking_level"] = None
                    continue
                if info.retryable and attempt < self.cfg.max_retries:
                    delay = self._backoff(attempt, info.delay_hint)
                    if info.kind == "rate_limit":
                        with self._lock:
                            self._cooldown_until = max(self._cooldown_until, time.monotonic() + delay)
                    attempt += 1
                    with self.usage._lock:
                        self.usage.retries += 1
                    self._sleep(delay)
                    continue
                error = self._exception_for(info, attempt)
                if info.kind in ("auth", "not_found", "quota"):
                    self.abort(error)
                else:
                    self._register_failure()
                raise error
            with self._lock:
                self._consecutive_failures = 0
            return self._read(stage, response)

    def _register_failure(self) -> None:
        with self._lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.cfg.circuit_breaker_failures and self._disabled is None:
                self._disabled = AIServiceError(
                    "Gemini requests kept failing, so the remaining AI steps were skipped. Try again later."
                )

    def _read(self, stage: str, response: Any) -> _RawResponse:
        self.usage.record_success(stage, getattr(response, "usage_metadata", None))
        try:
            text = response.text
        except Exception:  # noqa: BLE001 - the SDK raises for responses without text parts.
            text = None
        if not text:
            pieces = []
            for candidate in (getattr(response, "candidates", None) or [])[:1]:
                for part in getattr(getattr(candidate, "content", None), "parts", None) or []:
                    if not getattr(part, "thought", False) and getattr(part, "text", None):
                        pieces.append(part.text)
            text = "".join(pieces)
        candidates = getattr(response, "candidates", None) or []
        reason = getattr(candidates[0], "finish_reason", None) if candidates else None
        finish = (getattr(reason, "name", None) or str(reason or "")).upper()
        feedback = getattr(response, "prompt_feedback", None)
        block = getattr(feedback, "block_reason", None)
        blocked = (getattr(block, "name", None) or str(block)) if block else None
        if not blocked and not text and any(word in finish for word in ("SAFETY", "PROHIBITED", "RECITATION", "BLOCKLIST")):
            blocked = finish
        return _RawResponse(text or "", "MAX_TOKENS" in finish, blocked, finish)

    # -- public ------------------------------------------------------------------- #

    def generate_json(
        self,
        stage: str,
        prompt: str,
        schema: dict[str, Any],
        *,
        thinking_level: str | None = None,
        max_output_tokens: int | None = None,
    ) -> JsonResult:
        """
        Sends a prompt and returns parsed, schema-checked JSON.

        Handles truncation (retries with a larger output limit, then repairs the JSON locally),
        malformed JSON (local repair, then one AI repair call), and schema violations (one
        corrective retry, then the data is returned with valid=False for lenient normalization).
        """
        output_limit = self._output_limit(max_output_tokens or self.cfg.max_output_tokens)
        state: dict[str, Any] = {"schema": schema, "thinking_level": thinking_level, "max_output": output_limit}
        current_prompt = prompt
        format_attempts = 0
        truncation_retries = 0
        repaired_by_ai = False

        while True:
            raw = self._call(stage, current_prompt, state)
            if raw.blocked:
                raise AIResponseError(f"Gemini declined to answer this request ({raw.blocked}).")
            if raw.truncated and truncation_retries < 1 and state["max_output"] < _MODEL_OUTPUT_CAP:
                truncation_retries += 1
                state["max_output"] = min(_MODEL_OUTPUT_CAP, int(state["max_output"] * 1.75))
                continue

            data: Any = None
            problem: str | None = None
            if raw.text.strip():
                try:
                    data = Utils.parse_json(raw.text)
                except Utils.JSONValidationError as exc:
                    problem = str(exc)
                    data = _repair_json(raw.text)
            else:
                problem = "The answer was empty."

            if data is None and raw.text.strip() and self.cfg.repair_calls and not repaired_by_ai and not raw.truncated:
                repaired_by_ai = True
                try:
                    fixed = self._call(f"{stage}:repair", prompts.build_repair_prompt(raw.text, problem or "invalid JSON"),
                                       {"schema": None, "thinking_level": "low", "max_output": state["max_output"]})
                    data = Utils.parse_json(fixed.text) if fixed.text.strip() else None
                except (Utils.JSONValidationError, AIEngineError):
                    data = None

            if data is not None and not isinstance(data, (dict, list)):
                data, problem = None, "The answer was not a JSON object."
            if data is not None:
                problem = _schema_problem(data, schema)
                if problem is None:
                    return JsonResult(data, truncated=raw.truncated)
            if format_attempts < self.cfg.format_retries and not raw.truncated:
                format_attempts += 1
                current_prompt = (
                    f"{prompt}\n\nYour previous answer was rejected: {problem}. "
                    "Answer again with one valid JSON object of exactly the requested shape."
                )
                continue
            if isinstance(data, dict):
                return JsonResult(data, truncated=raw.truncated, valid=False, problem=problem)
            raise AIResponseError(f"Gemini returned an unusable answer for '{stage}': {problem or 'no JSON found'}.")


# --------------------------------------------------------------------------- #
# Source access
# --------------------------------------------------------------------------- #

class _SourceCache:
    """Reads each analyzed file once and serves numbered line ranges from memory."""

    def __init__(self, root: str, redact: bool) -> None:
        self._root = root
        self._redact = redact
        self._files: dict[str, list[str] | None] = {}
        self._lock = threading.Lock()

    def lines(self, rel_path: str) -> list[str] | None:
        with self._lock:
            if rel_path not in self._files:
                path = Utils.os.path.join(self._root, rel_path) if hasattr(Utils, "os") else None
                lines: list[str] | None = None
                try:
                    import os

                    path = os.path.join(self._root, rel_path)
                    if self._root and Utils.is_path_within(self._root, path):
                        text, _ = Utils.read_text_with_encoding(path, max_bytes=_SOURCE_FILE_LIMIT)
                        lines = text.split("\n")
                except (OSError, ValueError):
                    lines = None
                self._files[rel_path] = lines
            return self._files[rel_path]

    def numbered(self, rel_path: str, start: int, end: int, max_chars: int | None = None) -> str | None:
        """Source lines start..end (1-based, inclusive) with line numbers, or None if unavailable."""
        lines = self.lines(rel_path)
        if not lines:
            return None
        start = max(1, start)
        end = min(len(lines), max(start, end))
        out: list[str] = []
        size = 0
        for number in range(start, end + 1):
            row = f"{number:>5}| {lines[number - 1]}"
            size += len(row) + 1
            if max_chars and size > max_chars:
                out.append("      | ... (truncated)")
                break
            out.append(row)
        text = "\n".join(out)
        return _redact_source(text) if self._redact else text

    def raw_lines(self, rel_path: str, start: int, end: int) -> str | None:
        lines = self.lines(rel_path)
        if not lines:
            return None
        text = "\n".join(lines[max(1, start) - 1:min(len(lines), end)])
        return _redact_source(text) if self._redact else text


# --------------------------------------------------------------------------- #
# The staged pipeline
# --------------------------------------------------------------------------- #

ProgressCallback = Callable[[str, int, int, str], None]


class _Pipeline:
    """Runs the six analysis stages over one analysis_data dictionary."""

    STAGES = (
        "Module structure",
        "Classes and functions",
        "Module relationships",
        "System architecture",
        "Technical documentation",
        "Final summary",
    )

    def __init__(self, analysis: dict[str, Any], gemini: GeminiClient, cfg: AIConfig, progress: ProgressCallback | None) -> None:
        self.a = analysis
        self.gemini = gemini
        self.cfg = cfg
        self._progress_cb = progress
        self.project = str(analysis.get("project_name") or "project")
        self.warnings: list[str] = []
        self.stage_status: dict[str, dict[str, Any]] = {}
        self.degraded = False
        self._progress_lock = threading.Lock()
        self._stage_index = 0

        self.modules: dict[str, dict[str, Any]] = {m["name"]: m for m in analysis.get("modules", []) if isinstance(m, dict) and m.get("name")}
        self.classes: dict[str, dict[str, Any]] = {c["id"]: c for c in analysis.get("classes", []) if isinstance(c, dict) and c.get("id")}
        self.functions: dict[str, dict[str, Any]] = {f["id"]: f for f in analysis.get("functions", []) if isinstance(f, dict) and f.get("id")}
        self.edges: list[dict[str, Any]] = [e for e in analysis.get("call_relationships", []) if isinstance(e, dict)]
        self.entries: list[dict[str, Any]] = [e for e in analysis.get("execution_entry_points", []) if isinstance(e, dict)]
        self.internal = analysis.get("internal_dependencies") or {}
        self.external = analysis.get("external_dependencies") or {}
        self.stats: dict[str, Any] = analysis.get("analysis_statistics") or {}

        self.edges_by_caller: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.callers_of: dict[str, set[str]] = defaultdict(set)
        for edge in self.edges:
            self.edges_by_caller[edge.get("caller", "")].append(edge)
            if edge.get("target_type") in ("function", "method", "class") and edge.get("resolved"):
                self.callers_of[edge["resolved"]].add(edge.get("caller", ""))

        pseudo = set()
        for name, module in self.modules.items():
            pseudo.add(f"{name}:<module>")
            if module.get("has_main_guard"):
                pseudo.add(f"{name}:<main>")
        ids = {
            "module": set(self.modules),
            "class": set(self.classes),
            "function": set(self.functions),
        }
        ids["any"] = ids["module"] | ids["class"] | ids["function"]
        ids["exec"] = ids["function"] | pseudo
        self.pseudo_ids = pseudo
        self.normalizer = _Normalizer(ids, cfg)
        self.source = _SourceCache(str(analysis.get("project_root") or ""), cfg.redact_secrets)

        self.module_docs: dict[str, dict[str, Any]] = {}
        self.function_docs: dict[str, dict[str, Any]] = {}
        self.class_docs: dict[str, dict[str, Any]] = {}
        self.sections: dict[str, dict[str, Any]] = {}
        self.entry_function_ids = {e.get("id") for e in self.entries if e.get("id")}

    # -- infrastructure ------------------------------------------------------------ #

    def _warn(self, message: str) -> None:
        text = self.gemini.redact(_clip(message, 300))
        if text not in self.warnings and len(self.warnings) < 40:
            self.warnings.append(text)
        logger.warning("%s", text)

    def _progress(self, done: int, total: int, message: str) -> None:
        if self._progress_cb is None:
            return
        label = f"Stage {self._stage_index}/{len(self.STAGES)}: {self.STAGES[max(0, self._stage_index - 1)]}"
        try:
            with self._progress_lock:
                self._progress_cb(label, done, total, message)
        except Exception:  # noqa: BLE001 - a broken progress callback must never stop the analysis.
            logger.debug("progress callback failed", exc_info=True)

    def _begin(self, index: int, total: int = 1, message: str = "") -> None:
        self._stage_index = index
        self._progress(0, total, message or "Starting")

    def _thinking(self, synthesis: bool = False) -> str | None:
        return self.cfg.synthesis_thinking_level if synthesis else self.cfg.thinking_level

    def _guard(self, what: str, action: Callable[[], Any], default: Any = None) -> Any:
        """Runs one unit of work. Fatal errors propagate; anything else becomes a warning."""
        try:
            return action()
        except _FATAL:
            raise
        except (AIQuotaError, AIBudgetExceededError) as exc:
            self.degraded = True
            self._warn(f"{what}: {exc}")
        except AIEngineError as exc:
            self._warn(f"{what}: {exc}")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error in %s", what)
            self._warn(f"{what}: unexpected {type(exc).__name__}.")
        return default

    def _map(self, items: list[Any], action: Callable[[Any], Any], *, stage_message: str) -> list[Any]:
        """Runs action over items with bounded parallelism. Results keep the input order."""
        total = len(items)
        results: list[Any] = [None] * total
        if total == 0:
            return results
        fatal: list[Exception] = []
        done = 0

        def run(index: int) -> tuple[int, Any]:
            try:
                return index, action(items[index])
            except _FATAL as exc:
                self.gemini.abort(exc)
                fatal.append(exc)
                return index, None
            except Exception as exc:  # noqa: BLE001
                logger.exception("Unhandled error while processing item %d", index)
                self._warn(f"Unexpected {type(exc).__name__} while processing an item.")
                return index, None

        workers = min(self.cfg.max_workers, total)
        if workers <= 1:
            for index in range(total):
                _, results[index] = run(index)
                done += 1
                self._progress(done, total, stage_message)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(run, i) for i in range(total)]
                for future in as_completed(futures):
                    index, value = future.result()
                    results[index] = value
                    done += 1
                    self._progress(done, total, stage_message)
        if fatal:
            raise fatal[0]
        return results

    def _ask(
        self,
        key: str,
        evidence: dict[str, str],
        *,
        stage: str,
        params: dict[str, Any] | None = None,
        sanitized: bool = False,
        synthesis: bool = False,
    ) -> tuple[Any, JsonResult]:
        """Builds a prompt, calls Gemini, and returns the normalized answer."""
        prompt = prompts.build_prompt(key, evidence=evidence, sanitized=sanitized, project=self.project, **(params or {}))
        if estimate_tokens(prompt) > int(self.cfg.max_input_tokens * 1.5):
            raise AIInputTooLargeError(f"The '{key}' request is too large ({estimate_tokens(prompt):,} estimated tokens).")
        schema = prompts.SCHEMAS[key]
        result = self.gemini.generate_json(stage, prompt, schema, thinking_level=self._thinking(synthesis))
        if not result.valid:
            self._warn(f"{key}: the answer did not fully match the expected structure ({result.problem}); missing parts were filled with defaults.")
        return self.normalizer.normalize(result.data, schema), result

    def _fit(self, builder: Callable[[float], dict[str, str]], budget: int | None = None) -> dict[str, str]:
        """Builds evidence, shrinking list sizes step by step until it fits the token budget."""
        limit = budget or int(self.cfg.max_input_tokens * 0.8)
        evidence: dict[str, str] = {}
        for scale in (1.0, 0.6, 0.35, 0.2, 0.1):
            evidence = builder(scale)
            if sum(estimate_tokens(text) for text in evidence.values()) <= limit:
                return evidence
        return evidence

    # -- facts about code elements ---------------------------------------------------- #

    def _call_facts(self, function_id: str, scale: float = 1.0) -> dict[str, Any]:
        internal: dict[str, int] = {}
        external: list[str] = []
        unresolved: list[str] = []
        for edge in self.edges_by_caller.get(function_id, []):
            target_type = edge.get("target_type")
            if target_type in ("function", "method", "class") and edge.get("resolved"):
                internal[edge["resolved"]] = internal.get(edge["resolved"], 0) + int(edge.get("count", 1))
            elif target_type == "external":
                external.append(edge.get("resolved") or edge.get("callee", ""))
            else:
                unresolved.append(edge.get("callee", ""))
        return {
            "calls_internal": [{"to": k, "n": v} for k, v in list(internal.items())[: max(3, int(12 * scale))]],
            "calls_external": list(dict.fromkeys(external))[: max(3, int(12 * scale))],
            "calls_unresolved": list(dict.fromkeys(unresolved))[: max(2, int(8 * scale))],
            "called_by": sorted(self.callers_of.get(function_id, ()))[: max(3, int(8 * scale))],
        }

    @staticmethod
    def _exception_facts(function: dict[str, Any]) -> dict[str, Any]:
        handling = (function.get("control_flow") or {}).get("exception_handling") or {}
        return {
            "try_blocks": handling.get("try_blocks", 0),
            "handlers": handling.get("except_handlers", 0),
            "handles": handling.get("exceptions_handled", []),
            "raises": handling.get("exceptions_raised", []),
        }

    def _function_facts(self, function: dict[str, Any], scale: float = 1.0) -> dict[str, Any]:
        flow = function.get("control_flow") or {}
        return _prune({
            "kind": function.get("kind"),
            "signature": _clip(function.get("signature"), 220),
            "doc": _clip(function.get("docstring"), 500),
            "decorators": [_clip(d, 80) for d in function.get("decorators", [])[:4]],
            "lines": f"{function.get('line_start')}-{function.get('line_end')}",
            "async": function.get("is_async") or None,
            "generator": function.get("is_generator") or None,
            "complexity": function.get("cyclomatic_complexity"),
            "branches": (flow.get("conditionals") or {}).get("if"),
            "loops": sum((flow.get("loops") or {}).get(k, 0) for k in ("for", "while")) or None,
            "exceptions": self._exception_facts(function),
            **self._call_facts(function["id"], scale),
        })

    def _one_liner(self, element_id: str, limit: int = 140) -> str:
        """The best short description available for any id (AI summary first, then docstring)."""
        doc = self.function_docs.get(element_id) or self.class_docs.get(element_id)
        if doc and doc.get("summary"):
            return _clip(doc["summary"], limit)
        if element_id in self.module_docs and self.module_docs[element_id].get("purpose"):
            return _clip(self.module_docs[element_id]["purpose"], limit)
        record = self.functions.get(element_id) or self.classes.get(element_id) or self.modules.get(element_id)
        if record:
            return _first_line(record.get("docstring"), limit) or _clip(record.get("signature") or record.get("name"), limit)
        if element_id in self.pseudo_ids:
            return "module-level code" if element_id.endswith(":<module>") else "script entry block (main guard)"
        return ""

    def _module_imports(self, module: str) -> dict[str, list[str]]:
        internal = sorted({e["target"] for e in self.internal.get("edges", []) if e.get("source") == module})
        external = sorted({
            i.get("package") for i in self.a.get("imports", [])
            if i.get("module") == module and i.get("package")
        })
        return {"internal": internal, "external": external}

    # =========================================================================== #
    # Stage 1: module structure
    # =========================================================================== #

    def _module_header(self, module: dict[str, Any]) -> dict[str, Any]:
        name = module["name"]
        guard = module.get("main_guard") or {}
        flow = module.get("control_flow") or {}
        module_calls = [e["callee"] for e in self.edges_by_caller.get(f"{name}:<module>", [])][:10]
        guard_calls = [e["callee"] for e in self.edges_by_caller.get(guard.get("caller_id", ""), [])][:10]
        return _prune({
            "module": name,
            "path": module.get("path"),
            "lines": module.get("line_count"),
            "doc": _clip(module.get("docstring"), 400),
            "imports": self._module_imports(name),
            "constants": [c["name"] for c in module.get("constants", [])][:15],
            "globals": [g["name"] for g in module.get("global_variables", [])][:10],
            "exports": module.get("exports"),
            "module_level_calls": module_calls,
            "main_guard_calls": guard_calls,
            "module_level_branches": (flow.get("conditionals") or {}).get("if"),
        })

    def _function_digest(self, function: dict[str, Any]) -> dict[str, Any]:
        facts = self._call_facts(function["id"], 0.5)
        exceptions = self._exception_facts(function)
        return _prune({
            "id": function["id"],
            "sig": _clip(function.get("signature"), 160),
            "doc": _first_line(function.get("docstring"), 160),
            "lines": function.get("line_count"),
            "cx": function.get("cyclomatic_complexity"),
            "async": function.get("is_async") or None,
            "deco": [_clip(d, 50) for d in function.get("decorators", [])[:3]],
            "calls": [c["to"] for c in facts["calls_internal"]][:6],
            "ext": facts["calls_external"][:6],
            "raises": exceptions["raises"][:4],
            "handles": exceptions["handles"][:4],
        })

    def _class_digest(self, cls: dict[str, Any]) -> dict[str, Any]:
        methods = [self._function_digest(self.functions[m]) for m in cls.get("methods", []) if m in self.functions]
        return _prune({
            "id": cls["id"],
            "bases": [b.get("expression") for b in cls.get("bases", [])],
            "stereotypes": cls.get("stereotypes"),
            "doc": _first_line(cls.get("docstring"), 200),
            "lines": cls.get("line_count"),
            "attributes": [a["name"] for a in (cls.get("class_attributes", []) + cls.get("instance_attributes", []))][:15],
            "methods": methods,
        })

    def _module_parts(self, module: dict[str, Any]) -> list[dict[str, Any]]:
        """The module digest, split into several digests when it exceeds the per-request budget."""
        members: list[dict[str, Any]] = []
        for class_id in module.get("classes", []):
            if class_id in self.classes:
                members.append(self._class_digest(self.classes[class_id]))
        for function_id in module.get("functions", []):
            if function_id in self.functions:
                members.append(self._function_digest(self.functions[function_id]))
        header = self._module_header(module)
        budget = self.cfg.module_digest_tokens - estimate_tokens(_jdump(header))
        parts: list[list[dict[str, Any]]] = [[]]
        used = 0
        for member in members:
            cost = estimate_tokens(_jdump(member))
            if used + cost > budget and parts[-1]:
                parts.append([])
                used = 0
            parts[-1].append(member)
            used += cost
        return [{"header": header, "definitions": group} for group in parts]

    def _module_facts(self, module: dict[str, Any]) -> dict[str, Any]:
        return {
            "path": module.get("path"),
            "line_count": module.get("line_count", 0),
            "code_lines": module.get("code_lines", 0),
            "classes": list(module.get("classes", [])),
            "functions": list(module.get("functions", [])),
            "imports": self._module_imports(module["name"]),
            "has_main_guard": bool(module.get("has_main_guard")),
            "parse_status": module.get("parse_status", "ok"),
        }

    def _ast_only_module(self, module: dict[str, Any], note: str) -> dict[str, Any]:
        entry = self.normalizer.default(prompts.SCHEMAS["module_analysis"])
        entry.update(module=module["name"], purpose=_first_line(module.get("docstring"), 300), confidence="low")
        if note:
            entry["uncertainties"] = [note]
        return entry

    def _needs_ai(self, module: dict[str, Any]) -> bool:
        if module.get("parse_status", "ok") != "ok":
            return False
        return bool(module.get("classes") or module.get("functions") or module.get("docstring")
                    or module.get("code_lines", 0) > 5)

    def _analyze_module(self, module: dict[str, Any]) -> dict[str, Any] | None:
        name = module["name"]
        parts = self._module_parts(module)

        def run() -> dict[str, Any]:
            if len(parts) == 1:
                data, _ = self._ask("module_analysis", {"module_digest": _jdump(parts[0])}, stage="module", params={"module": name})
                return data
            partials = []
            for index, part in enumerate(parts, start=1):
                data, _ = self._ask(
                    "module_part", {"module_digest_part": _jdump(part)}, stage="module",
                    params={"module": name, "part": index, "total": len(parts)},
                )
                partials.append(data)
            merged, _ = self._ask(
                "module_merge",
                {"module_header": _jdump(parts[0]["header"]), "partial_analyses": _jdump(partials)},
                stage="module", params={"module": name}, synthesis=True,
            )
            return merged

        return self._guard(f"module {name}", run)

    def stage_modules(self) -> None:
        self._begin(1, 1, "Analyzing module structure")
        ranked = sorted(self.modules.values(), key=lambda m: (-(m.get("code_lines", 0) + 20 * len(m.get("functions", [])) + 40 * len(m.get("classes", []))), m["name"]))
        selected = [m for m in ranked[: self.cfg.max_modules]]
        selected_names = {m["name"] for m in selected}
        if len(ranked) > len(selected):
            self._warn(f"{len(ranked) - len(selected)} smaller modules were not analyzed by the model (limit {self.cfg.max_modules}); only their static facts are listed.")

        todo = [m for m in selected if self._needs_ai(m)]
        results = self._map(todo, self._analyze_module, stage_message="Analyzing modules")
        by_name = {m["name"]: r for m, r in zip(todo, results)}

        for name in sorted(self.modules):
            module = self.modules[name]
            data = by_name.get(name)
            if data is not None:
                data["module"] = name
                source = "ai"
            else:
                if module.get("parse_status", "ok") != "ok":
                    note = "The file could not be parsed, so it is not analyzed."
                elif name not in selected_names:
                    note = "Not analyzed by the model (module limit)."
                elif self._needs_ai(module):
                    note = "The model analysis failed; only static facts are shown."
                else:
                    note = ""
                data, source = self._ast_only_module(module, note), "ast_only"
            self.module_docs[name] = {"module": name, "source": source, **{k: v for k, v in data.items() if k != "module"}, "facts": self._module_facts(module)}
        self.stage_status["module_structure"] = {
            "status": "completed" if all(d["source"] == "ai" or not self._needs_ai(self.modules[n]) for n, d in self.module_docs.items()) else "partial",
            "modules": len(self.modules), "ai_modules": sum(1 for d in self.module_docs.values() if d["source"] == "ai"),
        }

    # =========================================================================== #
    # Stage 2: classes and functions
    # =========================================================================== #

    def _function_score(self, function: dict[str, Any]) -> float:
        handling = self._exception_facts(function)
        name = function.get("name", "")
        score = 0.0
        if function["id"] in self.entry_function_ids:
            score += 100
        score += 12 if not name.startswith("_") else (6 if name == "__init__" else 0)
        score += min(len(self.callers_of.get(function["id"], ())), 10) * 3
        score += min(function.get("cyclomatic_complexity", 1), 30)
        score += min(function.get("line_count", 0) / 8, 25)
        if handling["try_blocks"] or handling["raises"]:
            score += 8
        if function.get("decorators"):
            score += 4
        if function.get("method_type") == "property":
            score -= 8
        if function.get("line_count", 0) <= 3 and function.get("cyclomatic_complexity", 1) <= 1 and not function.get("call_count"):
            score -= 25
        return score

    def _select_functions(self) -> list[dict[str, Any]]:
        scored = {f["id"]: self._function_score(f) for f in self.functions.values()}
        best_per_module: dict[str, str] = {}
        for function in self.functions.values():
            current = best_per_module.get(function["module"])
            if current is None or scored[function["id"]] > scored[current]:
                best_per_module[function["module"]] = function["id"]
        for function_id in best_per_module.values():
            scored[function_id] += 15                     # Every module contributes its best function.
        ranked = sorted((f for f in self.functions.values() if scored[f["id"]] > 0),
                        key=lambda f: (-scored[f["id"]], f["id"]))
        return ranked[: self.cfg.max_functions]

    def _select_classes(self) -> list[dict[str, Any]]:
        def score(cls: dict[str, Any]) -> float:
            return (2 * len(cls.get("methods", [])) + 5 * len(cls.get("subclasses", []))
                    + min(cls.get("line_count", 0) / 10, 20) + (10 if not cls["name"].startswith("_") else 0)
                    + (4 if cls.get("stereotypes") else 0) + (3 if cls.get("docstring") else 0))
        ranked = sorted(self.classes.values(), key=lambda c: (-score(c), c["id"]))
        return [c for c in ranked if score(c) > 0][: self.cfg.max_classes]

    def _function_block(self, function: dict[str, Any], source: str | None) -> str:
        return prompts.function_block(function["id"], _jdump(self._function_facts(function)), source)

    def _function_source(self, function: dict[str, Any], max_chars: int | None = None) -> str | None:
        return self.source.numbered(function.get("file", ""), function.get("line_start", 1), function.get("line_end", 1), max_chars)

    def _analyze_function_batch(self, batch: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Explains several functions in one request; splits the batch if the answer is unusable."""
        evidence = "\n\n".join(self._function_block(f, self._function_source(f)) for f in batch)
        wanted = {f["id"] for f in batch}
        try:
            data, result = self._ask("function_analysis", {"functions": evidence}, stage="function", sanitized=True)
        except (AIResponseError, AIInputTooLargeError):
            if len(batch) == 1:
                raise
            data, result = {"functions": []}, JsonResult(None)
        found = {entry["id"]: entry for entry in data.get("functions", []) if entry.get("id") in wanted}
        missing = [f for f in batch if f["id"] not in found]
        if missing and len(batch) > 1:
            half = max(1, len(missing) // 2) if len(missing) > 1 else 1
            for chunk in (missing[:half], missing[half:]):
                if chunk:
                    found.update(self._guard("function batch retry", lambda c=chunk: self._analyze_function_batch(c), {}))
        return found

    def _analyze_large_function(self, function: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Analyzes a function that exceeds the source budget in chunks, then merges the parts."""
        source = self.source.raw_lines(function.get("file", ""), function.get("line_start", 1), function.get("line_end", 1))
        if not source:
            return {}
        start = function.get("line_start", 1)
        chunks = Utils.chunk_text(source, int(self.cfg.max_function_tokens * CHARS_PER_TOKEN * 0.8), overlap_lines=0, first_line_number=start)
        if len(chunks) > self.cfg.max_chunks_per_function:
            self._warn(f"{function['id']} is very long; only its first {self.cfg.max_chunks_per_function} of {len(chunks)} parts were analyzed.")
            chunks = chunks[: self.cfg.max_chunks_per_function]
        partials: list[dict[str, Any]] = []
        previous = ""
        for chunk in chunks:
            numbered = "\n".join(f"{chunk['start_line'] + i:>5}| {line}" for i, line in enumerate(chunk["text"].split("\n")))
            evidence = {
                "function": prompts.function_block(function["id"], _jdump(self._function_facts(function, 0.5)), numbered),
                "previous_part_summary": previous or "(first part)",
            }
            data, _ = self._ask(
                "function_part", evidence, stage="function", sanitized=True,
                params={"function_id": function["id"], "part": chunk["index"] + 1, "total": len(chunks),
                        "start": chunk["start_line"], "end": chunk["end_line"]},
            )
            entries = [e for e in data.get("functions", []) if e.get("id") == function["id"]]
            if entries:
                partials.append(entries[0])
                previous = entries[0].get("summary", "")
        if not partials:
            return {}
        data, _ = self._ask(
            "function_merge",
            {"function_facts": _jdump(self._function_facts(function)), "partial_analyses": _jdump(partials)},
            stage="function", params={"function_id": function["id"]}, synthesis=True,
        )
        entries = [e for e in data.get("functions", []) if e.get("id") == function["id"]]
        return {function["id"]: entries[0]} if entries else {}

    def _finish_function_entry(self, function: dict[str, Any], analysis: dict[str, Any] | None) -> dict[str, Any]:
        facts = self._call_facts(function["id"])
        internal_calls = [c["to"] for c in facts["calls_internal"]]
        known_targets = set(internal_calls) | set(facts["calls_external"])
        entry: dict[str, Any] = {
            "id": function["id"],
            "name": function.get("name"),
            "qualified_name": function.get("qualified_name"),
            "module": function.get("module"),
            "file": function.get("file"),
            "kind": function.get("kind"),
            "signature": function.get("signature"),
            "line_start": function.get("line_start"),
            "line_end": function.get("line_end"),
            "is_async": bool(function.get("is_async")),
            "decorators": function.get("decorators", [])[:6],
            "docstring": _clip(function.get("docstring"), 400) or None,
            "cyclomatic_complexity": function.get("cyclomatic_complexity"),
            "calls_internal": internal_calls,
            "called_by": facts["called_by"],
            "source": "ai" if analysis else "ast_only",
        }
        if analysis:
            body = {k: v for k, v in analysis.items() if k != "id"}
            for call in body.get("calls", []):                       # Never overstate certainty.
                if call.get("certainty") == "confirmed" and call.get("target") not in known_targets:
                    call["certainty"] = "inferred"
            entry.update(body)
        else:
            entry.update(summary=_first_line(function.get("docstring"), 240), confidence="low")
        return entry

    def _analyze_classes(self, batch: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        blocks = []
        for cls in batch:
            facts = _prune({
                "name": cls.get("name"),
                "bases": [{"expr": b.get("expression"), "resolved": b.get("resolved"), "type": b.get("type")} for b in cls.get("bases", [])],
                "decorators": [_clip(d, 80) for d in cls.get("decorators", [])[:4]],
                "stereotypes": cls.get("stereotypes"),
                "doc": _clip(cls.get("docstring"), 500),
                "lines": f"{cls.get('line_start')}-{cls.get('line_end')}",
                "class_attributes": [{"name": a["name"], "type": a.get("annotation")} for a in cls.get("class_attributes", [])[:12]],
                "instance_attributes": [{"name": a["name"], "type": a.get("type_hint")} for a in cls.get("instance_attributes", [])[:12]],
                "methods": [
                    {"id": m, "sig": _clip(self.functions[m].get("signature"), 140), "summary": self._one_liner(m, 120)}
                    for m in cls.get("methods", [])[:25] if m in self.functions
                ],
                "subclasses": cls.get("subclasses", [])[:8],
            })
            blocks.append(prompts.function_block(cls["id"], _jdump(facts)))
        wanted = {c["id"] for c in batch}
        try:
            data, _ = self._ask("class_analysis", {"classes": "\n\n".join(blocks)}, stage="class", sanitized=True)
        except (AIResponseError, AIInputTooLargeError):
            if len(batch) == 1:
                raise
            data = {"classes": []}
        found = {e["id"]: e for e in data.get("classes", []) if e.get("id") in wanted}
        missing = [c for c in batch if c["id"] not in found]
        if missing and len(batch) > 1:
            for single in missing:
                found.update(self._guard(f"class {single['id']}", lambda c=single: self._analyze_classes([c]), {}))
        return found

    def _finish_class_entry(self, cls: dict[str, Any], analysis: dict[str, Any] | None) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "id": cls["id"], "name": cls.get("name"), "qualified_name": cls.get("qualified_name"),
            "module": cls.get("module"), "file": cls.get("file"),
            "line_start": cls.get("line_start"), "line_end": cls.get("line_end"),
            "bases": [{"expression": b.get("expression"), "resolved": b.get("resolved"), "type": b.get("type")} for b in cls.get("bases", [])],
            "methods": list(cls.get("methods", [])), "subclasses": list(cls.get("subclasses", [])),
            "stereotypes": list(cls.get("stereotypes", [])),
            "docstring": _clip(cls.get("docstring"), 400) or None,
            "source": "ai" if analysis else "ast_only",
        }
        if analysis:
            entry.update({k: v for k, v in analysis.items() if k != "id"})
        else:
            entry.update(summary=_first_line(cls.get("docstring"), 240), confidence="low")
        return entry

    def _pack(self, items: list[Any], cost: Callable[[Any], int], budget: int) -> list[list[Any]]:
        batches: list[list[Any]] = [[]]
        used = 0
        for item in items:
            weight = cost(item)
            if used + weight > budget and batches[-1]:
                batches.append([])
                used = 0
            batches[-1].append(item)
            used += weight
        return [b for b in batches if b]

    def stage_definitions(self) -> None:
        self._begin(2, 1, "Selecting important definitions")
        functions = sorted(self._select_functions(), key=lambda f: (f.get("file", ""), f.get("line_start", 0)))
        classes = sorted(self._select_classes(), key=lambda c: (c.get("file", ""), c.get("line_start", 0)))
        skipped_f, skipped_c = len(self.functions) - len(functions), len(self.classes) - len(classes)
        if skipped_f or skipped_c:
            self._warn(f"The model explained {len(functions)} of {len(self.functions)} functions and {len(classes)} of {len(self.classes)} classes (the most important ones); the rest are listed with static facts only.")

        # Functions: normal ones in packed batches, oversized ones chunked individually.
        big, normal = [], []
        for function in functions:
            source = self._function_source(function)
            tokens = estimate_tokens(source or "") + estimate_tokens(_jdump(self._function_facts(function)))
            (big if tokens > self.cfg.max_function_tokens else normal).append((function, tokens))
        batches = self._pack(normal, lambda pair: pair[1], self.cfg.batch_tokens)
        units: list[tuple[str, Any]] = [("batch", [f for f, _ in b]) for b in batches] + [("large", f) for f, _ in big]

        def run_unit(unit: tuple[str, Any]) -> dict[str, dict[str, Any]]:
            kind, payload = unit
            if kind == "batch":
                label = f"functions {payload[0]['id']} .."
                return self._guard(label, lambda: self._analyze_function_batch(payload), {})
            return self._guard(f"function {payload['id']}", lambda: self._analyze_large_function(payload), {})

        analyses: dict[str, dict[str, Any]] = {}
        for result in self._map(units, run_unit, stage_message="Explaining functions"):
            analyses.update(result or {})
        for function in functions:
            self.function_docs[function["id"]] = self._finish_function_entry(function, analyses.get(function["id"]))

        # Classes use the function summaries produced above as context.
        class_batches = self._pack(classes, lambda c: estimate_tokens(_jdump(self._class_digest(c))) + 150, self.cfg.batch_tokens)
        class_results = self._map(class_batches, lambda b: self._guard(f"classes {b[0]['id']} ..", lambda: self._analyze_classes(b), {}), stage_message="Explaining classes")
        class_analyses: dict[str, dict[str, Any]] = {}
        for result in class_results:
            class_analyses.update(result or {})
        for cls in classes:
            self.class_docs[cls["id"]] = self._finish_class_entry(cls, class_analyses.get(cls["id"]))

        self.stage_status["classes_and_functions"] = {
            "status": "completed" if all(d["source"] == "ai" for d in [*self.function_docs.values(), *self.class_docs.values()]) else "partial",
            "functions_selected": len(functions), "functions_explained": sum(1 for d in self.function_docs.values() if d["source"] == "ai"),
            "classes_selected": len(classes), "classes_explained": sum(1 for d in self.class_docs.values() if d["source"] == "ai"),
        }

    # =========================================================================== #
    # Stage 3: module relationships
    # =========================================================================== #

    def _dependency_evidence(self, scale: float) -> dict[str, str]:
        edges = sorted(self.internal.get("edges", []), key=lambda e: (e.get("kind") != "import_time", -int(e.get("count", 1)), e.get("source", "")))
        keep = max(10, int(150 * scale))
        pair_calls: Counter[tuple[str, str]] = Counter()
        called: Counter[str] = Counter()
        for edge in self.edges:
            target_module = edge.get("target_module")
            if target_module and target_module != edge.get("caller_module"):
                pair_calls[(edge["caller_module"], target_module)] += int(edge.get("count", 1))
            if edge.get("target_type") in ("function", "method") and edge.get("resolved"):
                called[edge["resolved"]] += len(self.callers_of.get(edge["resolved"], ())) and 1
        most_called = sorted(((fid, len(self.callers_of.get(fid, ()))) for fid in called), key=lambda p: (-p[1], p[0]))[: max(3, int(15 * scale))]
        third_party = self.external.get("third_party", [])
        stdlib = self.external.get("standard_library", [])
        names = sorted(self.modules)[: max(15, int(200 * scale))]
        return {
            "dependency_graph": _jdump(_prune({
                "project": self.project,
                "module_count": len(self.modules),
                "import_edges": [[e["source"], e["target"], e.get("kind"), e.get("count")] for e in edges[:keep]],
                "omitted_import_edges": max(0, len(edges) - keep),
                "cycles": [{"modules": c.get("modules", [])[:10], "import_time": c.get("import_time"), "path": c.get("cycle_path", [])[:10]} for c in self.internal.get("circular_dependencies", [])[:8]],
                "unresolved_imports": [{"module": u.get("module"), "statement": u.get("statement")} for u in self.internal.get("unresolved", [])[:8]],
            })),
            "external_libraries": _jdump([
                {"name": d["name"], "imports": d["import_count"], "used_by": d.get("modules", [])[:5], "optional": d.get("optional") or None}
                for d in third_party[: max(5, int(25 * scale))]
            ] + [{"name": d["name"], "stdlib": True, "used_by_count": d.get("module_count")} for d in stdlib[: max(5, int(15 * scale))]]),
            "cross_module_calls": _jdump([[s, t, n] for (s, t), n in pair_calls.most_common(max(10, int(60 * scale)))]),
            "most_called_functions": _jdump([{"id": fid, "callers": n, "summary": self._one_liner(fid, 100)} for fid, n in most_called]),
            "module_summaries": _jdump({m: self._one_liner(m, 120) for m in names}),
        }

    def stage_dependencies(self) -> None:
        self._begin(3, 1, "Analyzing module relationships")
        evidence = self._fit(self._dependency_evidence)
        data = self._guard("dependency analysis", lambda: self._ask("dependency_analysis", evidence, stage="dependencies", synthesis=False)[0])
        source = "ai"
        if data is None:
            data, source = self.normalizer.default(prompts.SCHEMAS["dependency_analysis"]), "ast_only"
            data["summary"] = (f"The project has {len(self.modules)} analyzed modules with {len(self.internal.get('edges', []))} "
                               f"internal import relationships and {len(self.internal.get('circular_dependencies', []))} circular dependency group(s).")
        cycles = self.internal.get("circular_dependencies", [])
        data["facts"] = {
            "module_count": len(self.modules),
            "import_edges": len(self.internal.get("edges", [])),
            "circular_dependencies": [{"modules": c.get("modules", []), "cycle_path": c.get("cycle_path", []), "import_time": c.get("import_time")} for c in cycles[:20]],
            "unresolved_imports": [{"module": u.get("module"), "statement": u.get("statement"), "reason": u.get("reason")} for u in self.internal.get("unresolved", [])[:20]],
            "third_party_packages": [d["name"] for d in self.external.get("third_party", [])],
            "standard_library_packages": [d["name"] for d in self.external.get("standard_library", [])][:40],
        }
        data["source"] = source
        self.sections["dependency_explanation"] = data
        self.stage_status["module_relationships"] = {"status": "completed" if source == "ai" else "facts_only"}

    # =========================================================================== #
    # Stage 4: architecture
    # =========================================================================== #

    def _group_of(self, module: dict[str, Any]) -> str:
        path = module.get("path", "")
        return path.split("/", 1)[0] if "/" in path else "(project root)"

    def _module_line(self, name: str) -> dict[str, Any]:
        doc = self.module_docs.get(name, {})
        return _prune({"m": name, "purpose": _clip(doc.get("purpose"), 160), "resp": [_clip(r, 80) for r in doc.get("responsibilities", [])[:3]]})

    def _architecture_evidence(self, scale: float, groups: list[dict[str, Any]] | None = None) -> dict[str, str]:
        dependency = self.sections.get("dependency_explanation", {})
        evidence = {
            "project_structure": _jdump({"directories": (self.a.get("project_structure") or {}).get("directories", [])[: max(10, int(60 * scale))],
                                         "packages": (self.a.get("project_structure") or {}).get("packages", [])[:30]}),
            "dependency_summary": _jdump(_prune({
                "summary": dependency.get("summary"),
                "groups": [{"name": g.get("name"), "modules": g.get("modules", [])[:12], "description": _clip(g.get("description"), 120)} for g in dependency.get("dependency_groups", [])[:8]],
                "external": [d["name"] for d in self.external.get("third_party", [])][:25],
            })),
            "entry_points": _jdump([{"id": e.get("id"), "type": e.get("type"), "module": e.get("module")} for e in self.entries[:10]]),
            "statistics": _jdump({k: self.stats.get(k) for k in ("files_analyzed", "code_lines", "classes", "functions_total", "internal_dependency_edges", "circular_dependencies") if k in self.stats}),
        }
        if groups is not None:
            evidence["group_summaries"] = _jdump(groups)
        else:
            evidence["module_summaries"] = _jdump([self._module_line(n) for n in sorted(self.modules)[: max(10, int(400 * scale))]])
        return evidence

    def _summarize_group(self, group: dict[str, Any]) -> dict[str, Any] | None:
        evidence = {
            "modules": _jdump([self._module_line(n) for n in group["modules"]]),
            "group_dependencies": _jdump({"imports_other_groups": group.get("outgoing", [])[:15], "imported_by_groups": group.get("incoming", [])[:15]}),
        }
        data = self._guard(f"group {group['name']}", lambda: self._ask("architecture_group", evidence, stage="architecture", params={"group": group["name"]})[0])
        if data is None:
            return {"group": group["name"], "summary": "", "modules": group["modules"][:40], "source": "ast_only"}
        data["group"] = group["name"]
        return data

    def stage_architecture(self) -> None:
        self._begin(4, 1, "Describing the architecture")
        names = sorted(self.modules)
        direct_tokens = estimate_tokens(_jdump([self._module_line(n) for n in names]))
        groups: list[dict[str, Any]] | None = None
        if direct_tokens > int(self.cfg.max_input_tokens * 0.55):
            # Too many modules for one request: summarize groups first, then combine the summaries.
            by_group: dict[str, list[str]] = defaultdict(list)
            for name in names:
                by_group[self._group_of(self.modules[name])].append(name)
            module_group = {n: g for g, ms in by_group.items() for n in ms}
            incoming: dict[str, Counter[str]] = defaultdict(Counter)
            outgoing: dict[str, Counter[str]] = defaultdict(Counter)
            for edge in self.internal.get("edges", []):
                a, b = module_group.get(edge.get("source")), module_group.get(edge.get("target"))
                if a and b and a != b:
                    outgoing[a][b] += 1
                    incoming[b][a] += 1
            work: list[dict[str, Any]] = []
            for group, members in sorted(by_group.items()):
                for index, chunk in enumerate(self._pack(members, lambda n: estimate_tokens(_jdump(self._module_line(n))), int(self.cfg.max_input_tokens * 0.5))):
                    suffix = f" (part {index + 1})" if index else ""
                    work.append({"name": f"{group}{suffix}", "modules": chunk, "outgoing": [f"{g}:{n}" for g, n in outgoing[group].most_common(15)], "incoming": [f"{g}:{n}" for g, n in incoming[group].most_common(15)]})
            groups = [g for g in self._map(work, self._summarize_group, stage_message="Summarizing module groups") if g]
        evidence = self._fit(lambda scale: self._architecture_evidence(scale, groups))
        data = self._guard("architecture", lambda: self._ask("architecture", evidence, stage="architecture", synthesis=True)[0])
        source = "ai"
        if data is None:
            data, source = self.normalizer.default(prompts.SCHEMAS["architecture"]), "ast_only"
            data["summary"] = (f"The project consists of {len(self.modules)} analyzed modules, {len(self.classes)} classes and {len(self.functions)} functions. "
                               "A model-written architecture description is not available.")
        data["source"] = source
        self.sections["architecture_description"] = data
        self.stage_status["system_architecture"] = {"status": "completed" if source == "ai" else "facts_only", "hierarchical": groups is not None}

    # =========================================================================== #
    # Stage 5: technical documentation
    # =========================================================================== #

    def _call_tree(self, root: str, depth: int, max_nodes: int) -> list[dict[str, Any]]:
        nodes: list[dict[str, Any]] = []
        seen = {root}
        queue: deque[tuple[str, int]] = deque([(root, 0)])
        while queue and len(nodes) < max_nodes:
            element_id, level = queue.popleft()
            edges = sorted(self.edges_by_caller.get(element_id, []), key=lambda e: (e.get("lines") or [0])[0])
            children = [e["resolved"] for e in edges if e.get("target_type") in ("function", "method", "class") and e.get("resolved")]
            nodes.append(_prune({
                "id": element_id, "depth": level, "summary": self._one_liner(element_id, 110),
                "calls": list(dict.fromkeys(children))[:12],
                "external": list(dict.fromkeys(e.get("resolved") or e.get("callee") for e in edges if e.get("target_type") == "external"))[:6],
            }))
            if level < depth:
                for child in dict.fromkeys(children):
                    if child not in seen:
                        seen.add(child)
                        queue.append((child, level + 1))
        return nodes

    def _flow_evidence(self, scale: float) -> dict[str, str]:
        items = []
        for entry in self.entries[: max(2, int(6 * scale))]:
            element_id = entry.get("id", "")
            function = self.functions.get(element_id)
            outline = ((function or {}).get("control_flow") or {}).get("outline", [])[: max(6, int(20 * scale))]
            items.append(_prune({
                "id": element_id, "type": entry.get("type"), "module": entry.get("module"), "file": entry.get("file"), "line": entry.get("line"),
                "description": entry.get("description"),
                "outline": [[o["type"], o["line"], o["depth"], _clip(o.get("text"), 60)] for o in outline],
                "call_tree": self._call_tree(element_id, 3 if scale > 0.3 else 2, max(6, int(25 * scale))),
            }))
        return {"entry_points": _jdump(items), "statistics": _jdump({"entry_points_total": len(self.entries)})}

    def stage_execution_flow(self) -> None:
        if not self.entries:
            data = self.normalizer.default(prompts.SCHEMAS["execution_flow"])
            data["summary"] = "No execution entry point (such as a main guard or main function) was detected, so the execution flow cannot be described."
            data["source"] = "ast_only"
            self.sections["execution_flow"] = data
            return
        evidence = self._fit(self._flow_evidence)
        data = self._guard("execution flow", lambda: self._ask("execution_flow", evidence, stage="execution_flow", synthesis=True)[0])
        source = "ai"
        if data is None:
            data, source = self.normalizer.default(prompts.SCHEMAS["execution_flow"]), "ast_only"
            data["summary"] = "Detected entry points: " + ", ".join(f"{e.get('type')} in {e.get('module')}" for e in self.entries[:8]) + "."
            data["entry_points"] = [{"id": e.get("id") if e.get("id") in self.normalizer.ids["exec"] else "", "type": str(e.get("type", "")), "description": str(e.get("description", "")), "steps": []} for e in self.entries[:8]]
        data["source"] = source
        self.sections["execution_flow"] = data

    def _handler_snippets(self, candidates: list[dict[str, Any]], limit: int = 18) -> list[dict[str, Any]]:
        snippets: list[dict[str, Any]] = []
        for function in candidates:
            outline = (function.get("control_flow") or {}).get("outline", [])
            for node in [o for o in outline if o.get("type") == "except"][:2]:
                code = self.source.raw_lines(function.get("file", ""), node["line"], node["line"] + 5)
                if code:
                    snippets.append({"id": function["id"], "line": node["line"], "code": Utils.truncate_text(code, 500)})
                if len(snippets) >= limit:
                    return snippets
        return snippets

    def _error_evidence(self, scale: float) -> dict[str, str]:
        with_handling = []
        raised: Counter[str] = Counter()
        handled: Counter[str] = Counter()
        broad: list[str] = []
        for function in self.functions.values():
            facts = self._exception_facts(function)
            if not (facts["try_blocks"] or facts["raises"]):
                continue
            raised.update(facts["raises"])
            handled.update(facts["handles"])
            if any(h in ("bare except", "Exception", "BaseException") for h in facts["handles"]):
                broad.append(function["id"])
            with_handling.append((facts["handlers"] + len(facts["raises"]), function, facts))
        with_handling.sort(key=lambda item: (-item[0], item[1]["id"]))
        top = with_handling[: max(5, int(50 * scale))]
        custom = [{"id": c["id"], "bases": [b.get("expression") for b in c.get("bases", [])]} for c in self.classes.values() if "exception" in c.get("stereotypes", [])]
        return {
            "exception_facts": _jdump({
                "totals": {"functions_with_handling": len(with_handling), "try_blocks": sum(f[2]["try_blocks"] for f in with_handling), "raise_sites": sum(len(f[2]["raises"]) for f in with_handling)},
                "most_raised": raised.most_common(15), "most_handled": handled.most_common(15),
                "broad_or_bare_handlers_in": broad[:15], "custom_exceptions": custom[:15],
                "functions": [{"id": f["id"], "try": x["try_blocks"], "handles": x["handles"][:5], "raises": x["raises"][:5]} for _, f, x in top],
            }),
            "handler_snippets": _jdump(self._handler_snippets([f for _, f, _ in top][: max(3, int(12 * scale))], max(3, int(18 * scale)))),
        }

    def stage_error_handling(self) -> None:
        evidence = self._fit(self._error_evidence)
        data = self._guard("error handling", lambda: self._ask("error_handling", evidence, stage="error_handling")[0])
        source = "ai"
        if data is None:
            data, source = self.normalizer.default(prompts.SCHEMAS["error_handling"]), "ast_only"
            total = sum(self._exception_facts(f)["try_blocks"] for f in self.functions.values())
            data["summary"] = f"The analyzed functions contain {total} try block(s). A model-written explanation of the error handling is not available."
        data["source"] = source
        self.sections["error_handling"] = data

    def _observation_evidence(self, scale: float) -> dict[str, str]:
        stats = {k: v for k, v in self.stats.items() if not isinstance(v, (list, dict))}
        ops = [{"id": fid, "ops": doc.get("data_processing", [])[:3], "ext": self._call_facts(fid, 0.3)["calls_external"][:4]}
               for fid, doc in self.function_docs.items() if doc.get("data_processing")]
        module_ops = [{"module": n, "ops": [d.get("operation") for d in doc.get("data_processing", [])][:3]} for n, doc in self.module_docs.items() if doc.get("data_processing")]
        return {
            "statistics": _jdump(stats),
            "hot_spots": _jdump({"most_complex": (self.stats.get("most_complex_functions") or [])[: max(3, int(8 * scale))], "longest": (self.stats.get("longest_functions") or [])[: max(3, int(8 * scale))]}),
            "data_processing_notes": _jdump({"functions": ops[: max(5, int(40 * scale))], "modules": module_ops[: max(5, int(30 * scale))]}),
            "analysis_issues": _jdump({"parsing_errors": [{"file": e.get("file"), "type": e.get("error_type"), "severity": e.get("severity")} for e in self.a.get("parsing_errors", [])[:10]],
                                       "unresolved_imports": len(self.internal.get("unresolved", [])), "entry_points": [e.get("type") for e in self.entries[:10]]}),
        }

    def stage_observations(self) -> None:
        evidence = self._fit(self._observation_evidence)
        data = self._guard("technical observations", lambda: self._ask("technical_observations", evidence, stage="observations")[0])
        source = "ai"
        if data is None:
            data, source = self.normalizer.default(prompts.SCHEMAS["technical_observations"]), "ast_only"
            data["summary"] = (f"Static metrics: {self.stats.get('code_lines', 0)} code lines, docstring coverage {self.stats.get('docstring_coverage_percent', 0)}%, "
                               f"{self.stats.get('circular_dependencies', 0)} circular dependency group(s).")
        data["source"] = source
        self.sections["technical_observations"] = data

    def stage_documentation(self) -> None:
        self._begin(5, 3, "Writing execution flow, error handling and observations")
        for done, step in enumerate((self.stage_execution_flow, self.stage_error_handling, self.stage_observations), start=1):
            step()
            self._progress(done, 3, "Technical documentation")
        self.stage_status["technical_documentation"] = {"status": "completed" if all(self.sections[k].get("source") == "ai" for k in ("execution_flow", "error_handling", "technical_observations")) else "partial"}

    # =========================================================================== #
    # Stage 6: final summary
    # =========================================================================== #

    def _overview_evidence(self, scale: float) -> dict[str, str]:
        architecture = self.sections.get("architecture_description", {})
        top_modules = sorted(self.modules, key=lambda n: -self.modules[n].get("code_lines", 0))[: max(5, int(25 * scale))]
        return {
            "architecture": _jdump(_prune({"summary": architecture.get("summary"), "style": (architecture.get("architecture_style") or {}).get("label"),
                                           "components": [{"name": c.get("name"), "responsibility": _clip(c.get("responsibility"), 120)} for c in architecture.get("components", [])[:10]]})),
            "module_summaries": _jdump([self._module_line(n) for n in top_modules]),
            "external_libraries": _jdump([{"name": d["name"], "imports": d["import_count"]} for d in self.external.get("third_party", [])[:25]]),
            "entry_points": _jdump([{"type": e.get("type"), "module": e.get("module"), "description": e.get("description")} for e in self.entries[:8]]),
            "statistics": _jdump({k: self.stats.get(k) for k in ("files_analyzed", "code_lines", "classes", "functions_total", "async_functions") if k in self.stats}),
        }

    def _quality_notes(self) -> dict[str, Any]:
        statuses = {k: v.get("status") for k, v in self.stage_status.items()}
        return {
            "stage_status": statuses,
            "modules_total": len(self.modules), "modules_ai": sum(1 for d in self.module_docs.values() if d["source"] == "ai"),
            "functions_total": len(self.functions), "functions_ai": sum(1 for d in self.function_docs.values() if d["source"] == "ai"),
            "classes_total": len(self.classes), "classes_ai": sum(1 for d in self.class_docs.values() if d["source"] == "ai"),
            "parse_failures": self.stats.get("files_with_errors", 0),
            "stopped_early": self.degraded,
            "warnings": self.warnings[:8],
        }

    def stage_summary(self) -> None:
        self._begin(6, 2, "Writing the project overview and conclusion")
        evidence = self._fit(self._overview_evidence)
        overview = self._guard("project overview", lambda: self._ask("project_overview", evidence, stage="summary", synthesis=True)[0])
        source = "ai"
        if overview is None:
            overview, source = self.normalizer.default(prompts.SCHEMAS["project_overview"]), "ast_only"
            overview["purpose"] = f"{self.project} is a Python project of {len(self.modules)} analyzed modules. A model-written overview is not available."
        overview["name"] = overview.get("name") or self.project
        overview["source"] = source
        self.sections["project_overview"] = overview
        self._progress(1, 2, "Project overview")

        def conclusion_evidence(scale: float) -> dict[str, str]:
            section = lambda key, field_name="summary": _clip(self.sections.get(key, {}).get(field_name), int(500 * max(scale, 0.4)))
            return {
                "section_summaries": _jdump({
                    "overview": _clip(overview.get("purpose"), 400), "architecture": section("architecture_description"),
                    "dependencies": section("dependency_explanation"), "execution_flow": section("execution_flow"),
                    "error_handling": section("error_handling"), "technical_observations": section("technical_observations"),
                    "risks": [r.get("description") for r in self.sections.get("technical_observations", {}).get("risks", [])[:5]],
                }),
                "analysis_quality": _jdump(self._quality_notes()),
                "statistics": _jdump({k: v for k, v in self.stats.items() if not isinstance(v, (list, dict))}),
            }

        conclusion = self._guard("conclusion", lambda: self._ask("final_documentation", self._fit(conclusion_evidence), stage="summary", synthesis=True)[0])
        c_source = "ai"
        if conclusion is None:
            conclusion, c_source = self.normalizer.default(prompts.SCHEMAS["final_documentation"]), "ast_only"
            conclusion["summary"] = f"{self.project}: {len(self.modules)} modules analyzed. A model-written conclusion is not available."
        if self.degraded or self.warnings:
            limitation = "Parts of this documentation use static-analysis facts only because some AI steps were skipped or failed; see the generation metadata."
            conclusion["limitations"] = [*conclusion.get("limitations", []), limitation][: self.cfg.max_list_items]
        conclusion["source"] = c_source
        self.sections["conclusion"] = conclusion
        self._progress(2, 2, "Conclusion")
        self.stage_status["final_summary"] = {"status": "completed" if source == "ai" and c_source == "ai" else "partial"}

    # =========================================================================== #
    # Result assembly
    # =========================================================================== #

    def _ast_only_extras(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Facts-only entries for important-looking definitions that were not sent to the model."""
        budget = self.cfg.include_ast_only_entries
        functions = [f for f in self.functions.values() if f["id"] not in self.function_docs and not f.get("name", "").startswith("_")]
        functions.sort(key=lambda f: (-self._function_score(f), f["id"]))
        classes = [c for c in self.classes.values() if c["id"] not in self.class_docs and not c.get("name", "").startswith("_")]
        extra_functions = [self._finish_function_entry(f, None) for f in functions[:budget]]
        extra_classes = [self._finish_class_entry(c, None) for c in classes[: max(0, budget - len(extra_functions))]]
        return extra_functions, extra_classes

    def assemble(self) -> dict[str, Any]:
        extra_functions, extra_classes = self._ast_only_extras()
        order = lambda doc: (doc.get("module", ""), doc.get("line_start", 0))
        function_docs = sorted([*self.function_docs.values(), *extra_functions], key=order)
        class_docs = sorted([*self.class_docs.values(), *extra_classes], key=order)
        usage = self.gemini.usage.snapshot()
        result = {
            "project_overview": self.sections["project_overview"],
            "architecture_description": self.sections["architecture_description"],
            "module_documentation": [self.module_docs[name] for name in sorted(self.module_docs)],
            "class_documentation": class_docs,
            "function_documentation": function_docs,
            "execution_flow": self.sections["execution_flow"],
            "dependency_explanation": self.sections["dependency_explanation"],
            "error_handling": self.sections["error_handling"],
            "technical_observations": self.sections["technical_observations"],
            "conclusion": self.sections["conclusion"],
            "generation_metadata": {
                "model": self.gemini.model,
                "prompt_version": prompts.PROMPT_VERSION,
                "stages": self.stage_status,
                "coverage": self._quality_notes() | {"warnings": None},
                "usage": usage,
                "unknown_ids_removed": self.normalizer.dropped_ids,
                "stopped_early": self.degraded,
                "warnings": self.warnings,
            },
        }
        del result["generation_metadata"]["coverage"]["warnings"]
        return Utils.to_serializable(result)

    def run(self) -> dict[str, Any]:
        self.stage_modules()
        self.stage_definitions()
        self.stage_dependencies()
        self.stage_architecture()
        self.stage_documentation()
        self.stage_summary()
        if self.gemini.usage.successful_calls == 0:
            raise AIServiceError("No request to Gemini succeeded, so no AI documentation could be generated. " + (self.warnings[0] if self.warnings else "Check the API key, model and network connection."))
        return self.assemble()


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def _empty_result(project: str, model: str, reason: str) -> dict[str, Any]:
    """Result for an analysis without any module, so callers always receive the full structure."""
    return Utils.to_serializable({
        "project_overview": {"name": project, "purpose": reason, "scope": "", "key_capabilities": [], "technology_stack": [], "main_components": [], "how_it_runs": None, "confidence": "low", "uncertainties": [reason], "source": "ast_only"},
        "architecture_description": {"summary": reason, "source": "ast_only"},
        "module_documentation": [], "class_documentation": [], "function_documentation": [],
        "execution_flow": {"summary": reason, "entry_points": [], "source": "ast_only"},
        "dependency_explanation": {"summary": reason, "source": "ast_only"},
        "error_handling": {"summary": reason, "source": "ast_only"},
        "technical_observations": {"summary": reason, "source": "ast_only"},
        "conclusion": {"summary": reason, "key_findings": [], "limitations": [reason], "suggested_next_steps": [], "source": "ast_only"},
        "generation_metadata": {"model": model, "prompt_version": prompts.PROMPT_VERSION, "stages": {}, "usage": {}, "warnings": [reason]},
    })


def analyze_project_with_ai(
    analysis_data: dict[str, Any],
    api_key: str,
    model: str = DEFAULT_MODEL,
    *,
    config: AIConfig | None = None,
    progress_callback: ProgressCallback | None = None,
    client: Any = None,
) -> dict[str, Any]:
    """
    Generates technical documentation for a statically analyzed project with Gemini.

    Args:
        analysis_data: Result of code_analyzer.analyze_project.
        api_key: Gemini API key.
        model: Gemini model id (default "gemini-3.8-flash").
        config: Optional AIConfig with budgets and limits.
        progress_callback: Optional callable(stage_label, done, total, message).
        client: Optional pre-built google-genai client (for tests); normally omitted.

    Returns:
        A JSON-serializable dictionary with the ten documentation sections described in the module
        docstring plus "generation_metadata".

    Raises:
        AIConfigurationError, AIAuthenticationError, AIModelError for problems the user must fix, and
        AIServiceError if no request succeeded. Quota or budget exhaustion in the middle of a run does
        not raise: the finished sections are returned and the rest fall back to static facts.
    """
    if not isinstance(analysis_data, dict) or not isinstance(analysis_data.get("modules"), list):
        raise AIConfigurationError("analysis_data must be the dictionary returned by code_analyzer.analyze_project.")
    cfg = _validated_config(config)
    model = (model or DEFAULT_MODEL).strip()
    gemini = GeminiClient(api_key, model, cfg, client=client)

    project = str(analysis_data.get("project_name") or "project")
    if not any(isinstance(m, dict) and m.get("parse_status", "ok") == "ok" for m in analysis_data["modules"]):
        return _empty_result(project, model, "No Python module could be analyzed, so there is nothing to document.")

    try:
        pipeline = _Pipeline(analysis_data, gemini, cfg, progress_callback)
        return pipeline.run()
    except AIEngineError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("AI documentation failed unexpectedly")
        raise AIEngineError(f"AI documentation failed unexpectedly ({type(exc).__name__}): {gemini.redact(_clip(str(exc), 200))}") from exc