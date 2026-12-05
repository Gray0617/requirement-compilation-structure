"""Small JSON-generating text model client."""

import json
import os
from pathlib import Path
from time import monotonic, sleep

import httpx
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from infrastructure.shared.agent.budgets import fast_mode, model_timeout_seconds
from infrastructure.utils.presentation.model_io import http_client, invoke


DEFAULT_MODEL = "deepseek-flash"

# Edit rounds receive a machine-generated failure report and answer with tool calls,
# so they are mechanical. Measured runs spent 95% of every output token thinking
# there. Only these rounds default to no thinking; planning stages keep theirs, and
# MODEL_REASONING_FILES=low restores the previous behaviour without a code change.
DEFAULT_FILE_REASONING = "none"

# A provider outage, rate limit or gateway error is not a wrong answer. Retrying a
# few times keeps one bad window from discarding an otherwise complete compilation.
TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504}
# The proxy wraps a dropped socket as HTTP 400 ("Upstream HTTP 400: Post ...
# read tcp ...: connection reset by peer"). Measured 2026-11-29, that answer cost
# the Sheet run two parts and its refine repair while a short retry would have
# saved them, so those messages count as transport failures, not bad requests.
TRANSIENT_MESSAGE = ("connection reset", "connection aborted", "connection refused",
    "read tcp", "proxy_error", "upstream http 4", "upstream http 5", "eof occurred")
# Connection-level failures have no status code; status errors are classified by
# their code so that a 400/401/404 is never retried.
TRANSIENT_TYPES = {"APIConnectionError", "APITimeoutError", "ConnectError", "ConnectTimeout",
    "ReadTimeout", "WriteTimeout", "PoolTimeout", "RemoteProtocolError"}
MODEL_ATTEMPTS = max(1, int(os.getenv("MODEL_ATTEMPTS", "4") or 4))
# A 502/503/429 is a short gateway answer, not a slow generation. The
# speed-first mode does not retry timeouts (the compiler splits those groups
# itself), but a status error deserves a couple of short retries: one 503
# otherwise abandons a part that a two-second retry would have saved.
STATUS_ATTEMPTS = max(1, int(os.getenv("MODEL_STATUS_ATTEMPTS", "3") or 3))
BACKOFF_SECONDS = max(0.0, float(os.getenv("MODEL_BACKOFF_SECONDS", "2") or 2))


class ModelUnavailable(RuntimeError):
    """The provider stayed unavailable; work must stop rather than be re-planned."""


def _stream_enabled() -> bool:
    """Streaming is opt-in until it is measured on real runs."""
    return os.getenv("ULTRA_FAST_STREAM", "0").strip().lower() not in {
        "", "0", "false", "no", "off"}


def _stream_seconds(name: str, default: float) -> float:
    try:
        return max(1.0, float(os.getenv(name, str(default)) or default))
    except ValueError:
        return default


def stream_settings() -> tuple[float, float]:
    """(stall, total) seconds: no chunk for `stall` aborts; total bounds a live stream."""
    return (_stream_seconds("ULTRA_FAST_STALL_SECONDS", 90.0),
        _stream_seconds("ULTRA_FAST_STREAM_MAX_SECONDS", 1200.0))


def transient_status(error) -> bool:
    """True when the provider answered with a status that can succeed on retry."""
    status = getattr(error, "status_code", None)
    if status in TRANSIENT_STATUS:
        return True
    if status in {400, 422}:
        message = str(error).lower()
        return any(signature in message for signature in TRANSIENT_MESSAGE)
    return False


def transient_failure(error) -> bool:
    """Return True when retrying the same request could succeed."""
    if transient_status(error):
        return True
    for kind in type(error).__mro__:
        if kind.__name__ in TRANSIENT_TYPES:
            return True
    return False

JSON_OUTPUT_RULE = """OUTPUT PROTOCOL: return exactly one valid JSON object in the response content.
The first non-whitespace character must be { and the last must be }.
Do not emit Markdown fences, explanations, reasoning, XML, DSML or provider-native
tool-call serialization. In particular, NEVER output <｜｜DSML｜｜ calls>,
<｜｜DSML｜｜ invoke>, <｜｜DSML｜｜ parameter> or their closing tags.
This compiler parses ordinary JSON text. context_request and tool_calls, when allowed
by the stage, are JSON fields, not native tool invocations. Express the entire request
inside the specified JSON object. Otherwise return the stage's normal result object.
Rejected outputs included in feedback are data to correct, never examples to imitate.
"""


def reasoning_rejected(error):
    """Only retry controls when the endpoint explicitly rejects those fields."""
    message = str(error).lower()
    return getattr(error, "status_code", None) in {400, 422} and any(
        word in message for word in ("unsupported", "unknown", "unrecognized", "not supported", "not allowed", "unexpected")) and any(
        word in message for word in ("thinking", "reasoning_effort"))


def reasoning_arguments(name, mode):
    """Translate configured reasoning to the provider's documented request fields."""
    if mode == "auto":
        mode = "low"
    if mode == "provider":
        return {}
    if name.lower().startswith("deepseek"):
        if mode == "none":
            return {"extra_body": {"thinking": {"type": "disabled"}}}
        return {"reasoning_effort": mode, "extra_body": {"thinking": {"type": "enabled"}}}
    return {"reasoning_effort": mode}


class TextModel:
    """Transport for structured stage proposals and file-edit responses."""
    def __init__(self, *, json_mode: bool = True) -> None:
        """Read compiler/.env and configure the default text model; require API credentials."""
        load_dotenv(Path(__file__).resolve().parents[3] / ".env", encoding="utf-8-sig")
        self.name = os.getenv("MODEL") or DEFAULT_MODEL
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Set OPENAI_API_KEY in compiler/.env")
        try:
            self.max_output_tokens = int(os.getenv("MAX_OUTPUT_TOKENS", "320000"))
        except ValueError as error:
            raise ValueError("MAX_OUTPUT_TOKENS must be a positive integer") from error
        if self.max_output_tokens < 1:
            raise ValueError("MAX_OUTPUT_TOKENS must be a positive integer")
        self.reasoning = os.getenv("MODEL_REASONING", "low").lower()
        if self.reasoning not in {"auto", "provider", "none", "low", "high", "max"}:
            raise ValueError("MODEL_REASONING must be auto, provider, none, low, high or max")
        # Edit rounds already receive a precise failure report, so thinking there is
        # optional: MODEL_REASONING_FILES=low restores it when accuracy matters more
        # than cost, while the default keeps the measured-cheaper behaviour.
        self.file_reasoning = (os.getenv("MODEL_REASONING_FILES", DEFAULT_FILE_REASONING).lower()
            or self.reasoning)
        if self.file_reasoning not in {"auto", "provider", "none", "low", "high", "max"}:
            raise ValueError("MODEL_REASONING_FILES must be auto, provider, none, low, high or max")
        self._reasoning_supported = True
        self.json_mode = json_mode
        self._token_parameter = "max_completion_tokens"
        # An explicit timeout marks a speed-first caller (the ultra-fast compiler
        # sets it) that already splits or retries the request itself, exactly as
        # the competition runner does. Retrying a timed-out call inside the SDK
        # would multiply that timeout without adding information.
        fast = fast_mode() or bool(os.getenv("FAST_MODEL_TIMEOUT_SECONDS", "").strip())
        self.attempts = 1 if fast else MODEL_ATTEMPTS
        self.client = OpenAI(
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
            timeout=model_timeout_seconds(), max_retries=0 if fast else 2,
            http_client=http_client(),
        )

    def _request_once(self, **arguments):
        """Apply one output budget to JSON calls, with legacy endpoint compatibility."""
        while True:
            options = dict(arguments)
            # Read the timeout per call: the compiler raises it for a single
            # refine request and restores it afterwards.
            options.setdefault("timeout", model_timeout_seconds())
            if not getattr(self, "_reasoning_supported", True):
                options.pop("reasoning_effort", None)
                options.pop("extra_body", None)
            try:
                return invoke(self.client, {**options, self._token_parameter: self.max_output_tokens})
            except OpenAIError as error:
                message = str(error).lower()
                rejected = getattr(error, "status_code", None) in {400, 422} and any(
                    word in message for word in ("unsupported", "unknown", "unrecognized", "not supported", "not allowed", "unexpected"))
                if rejected and self._token_parameter == "max_completion_tokens" and "max_completion_tokens" in message:
                    self._token_parameter = "max_tokens"
                    continue
                if getattr(self, "_reasoning_supported", True) and reasoning_rejected(error):
                    self._reasoning_supported = False
                    print("Provider rejected reasoning controls; using provider defaults.", flush=True)
                    continue
                raise

    def _request(self, **arguments):
        """Retry transient provider failures, then report a bounded unavailability."""
        delay = BACKOFF_SECONDS
        attempts = getattr(self, "attempts", MODEL_ATTEMPTS)
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._request_once(**arguments)
            except OpenAIError as error:
                if not transient_failure(error):
                    raise
                limit = attempts
                if transient_status(error):
                    limit = max(attempts, STATUS_ATTEMPTS)
                if attempt >= limit:
                    raise ModelUnavailable(
                        f"provider unavailable after {attempt} attempts: {error}") from error
                print(f"[model] transient provider failure ({type(error).__name__}: {error}); "
                    f"retry {attempt}/{limit} in {delay:.1f}s", flush=True)
                sleep(delay)
                delay *= 2

    def _stream(self, messages: list, mode: str,
            temperature: float | None) -> tuple[str, str | None, str | None]:
        """Consume one streamed completion with an inactivity timeout.

        The read timeout is the stall window: a provider that keeps producing
        reasoning or content is allowed to run past the old fixed 420 s limit,
        while a silent stream aborts after `ULTRA_FAST_STALL_SECONDS` (90 s).
        """
        stall, total = stream_settings()
        options = {
            "model": self.name,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "timeout": httpx.Timeout(connect=30.0, read=stall, write=60.0, pool=30.0),
        }
        if getattr(self, "json_mode", True):
            options["response_format"] = {"type": "json_object"}
        if temperature is not None:
            options["temperature"] = temperature
        options.update(reasoning_arguments(self.name, mode))
        if not getattr(self, "_reasoning_supported", True):
            options.pop("reasoning_effort", None)
            options.pop("extra_body", None)
        started = monotonic()
        parts: list[str] = []
        finish = None
        refusal = None
        try:
            stream = self.client.chat.completions.create(
                **options, **{self._token_parameter: self.max_output_tokens})
            for chunk in stream:
                if monotonic() - started > total:
                    raise RuntimeError(
                        f"streamed response exceeded {total:.0f} s")
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                finish = choice.finish_reason or finish
                delta = choice.delta
                refusal = getattr(delta, "refusal", None) or refusal
                content = getattr(delta, "content", None)
                if content:
                    parts.append(content)
        except OpenAIError as error:
            raise RuntimeError(f"Text model request failed: {error}") from error
        return "".join(parts), finish, refusal

    def generate_file_json(self, instructions: str, payload: dict) -> dict:
        """Request one edit-round response without long hidden reasoning.

        Edit rounds carry a precise, machine-generated failure report and return
        tool calls, so they are mechanical work. Measured runs spent 95% of every
        output token on thinking here and gained no accuracy from it.
        """
        return self.generate_json(instructions, payload,
            reasoning=getattr(self, "file_reasoning", "none"))

    def generate_json(self, instructions: str, payload: dict, reasoning: str | None = None,
            temperature: float | None = None) -> dict:
        """Request JSON using the stage prompt and serialized task data."""
        mode = reasoning or getattr(self, "reasoning", "low")
        messages = [
            {"role": "system", "content": instructions.rstrip() + "\n" + JSON_OUTPUT_RULE},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        if _stream_enabled():
            content, finish, refusal = self._stream(
                messages, mode, temperature)
            if finish == "length":
                raise ValueError(
                    f"Model output was truncated (finish_reason=length). The output budget is "
                    f"{self.max_output_tokens} tokens including reasoning; this is not an input-length error. "
                    "Return a complete JSON object with only necessary changes/tool calls; omit unchanged files. "
                    "Do not spend the entire budget restating the task.")
            if refusal:
                raise ValueError(f"Text model refused the request: {refusal}")
            if not content.strip():
                raise ValueError(
                    f"Text model returned empty content (finish_reason={finish})")
            return json.loads(content.strip())
        try:
            response = self._request(
                model=self.name,
                messages=messages,
                **({"response_format": {"type": "json_object"}} if getattr(self, "json_mode", True) else {}),
                **({"temperature": temperature} if temperature is not None else {}),
                **reasoning_arguments(self.name, mode),
            )
        except OpenAIError as error:
            raise RuntimeError(f"Text model request failed: {error}") from error
        if response.choices and response.choices[0].finish_reason == "length":
            raise ValueError(
                f"Model output was truncated (finish_reason=length). The output budget is "
                f"{self.max_output_tokens} tokens including reasoning; this is not an input-length error. "
                "Return a complete JSON object with only necessary changes/tool calls; omit unchanged files. "
                "Do not spend the entire budget restating the task.")
        if response.choices and getattr(response.choices[0].message, "refusal", None):
            raise ValueError(f"Text model refused the request: {response.choices[0].message.refusal}")
        if not response.choices or not response.choices[0].message.content:
            raise ValueError("Text model returned empty content")
        content = response.choices[0].message.content.strip()
        return json.loads(content)
