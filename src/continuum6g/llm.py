"""Pure-stdlib HTTP LLM provider clients and grounded CodeWriter integration."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
from typing import Any, Mapping, Protocol, runtime_checkable
import urllib.error
import urllib.parse
import urllib.request

from continuum6g.provenance import sha256_hex
from continuum6g.router import ModelRouter
from continuum6g.schemas import FailureClass, ImplementationPlan, PatchArtifact

VALID_PROVIDER_KINDS: frozenset[str] = frozenset({"openai", "anthropic", "gemini", "ollama"})

DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com",
    "ollama": "http://localhost:11434",
}

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-latest",
    "gemini": "gemini-2.0-flash",
    "ollama": "qwen2.5-coder:7b",
}

_ANTHROPIC_VERSION = "2023-06-01"
_PLACEHOLDER_ROUTER_MODELS: frozenset[str] = frozenset(
    {
        "frontier-reasoner-v1",
        "fast-synthesis-v1",
        "local-coder-v1",
    }
)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class LlmRequest:
    """Normalized completion request passed to an LlmProvider."""

    stage: str
    system_prompt: str
    user_prompt: str
    model: str
    max_tokens: int = 1024
    temperature: float = 0.0


@dataclass(frozen=True)
class LlmResponse:
    """Normalized completion response and token usage returned by an LlmProvider."""

    provider: str
    model: str
    text: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    raw: dict[str, Any]


class LlmProviderError(RuntimeError):
    """Raised when an LLM HTTP request or response parsing fails."""


@runtime_checkable
class LlmProvider(Protocol):
    """Protocol implemented by synchronous text-completion LLM backends."""

    def complete(self, request: LlmRequest) -> LlmResponse:
        ...


def _non_negative_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return max(0, value)


def _normalize_ollama_url(raw_host: str) -> str:
    cleaned = raw_host.strip().rstrip("/")
    if not cleaned:
        return DEFAULT_BASE_URLS["ollama"]
    if not cleaned.startswith(("http://", "https://")):
        return f"http://{cleaned}"
    return cleaned


class StdlibHttpLlmProvider:
    """Zero-dependency urllib HTTP client for OpenAI, Anthropic, Gemini, and Ollama."""

    def __init__(
        self,
        provider_kind: str,
        api_key: str | None = None,
        base_url: str | None = None,
        default_model: str | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        if not isinstance(provider_kind, str):
            raise ValueError(f"provider_kind must be a str, got {type(provider_kind).__name__}")
        normalized_kind = provider_kind.strip().lower()
        if normalized_kind not in VALID_PROVIDER_KINDS:
            raise ValueError(
                f"Unsupported provider_kind '{provider_kind}'; "
                f"expected one of {sorted(VALID_PROVIDER_KINDS)}"
            )
        if timeout_s <= 0.0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s}")

        self.provider_kind = normalized_kind
        self.api_key = api_key.strip() if isinstance(api_key, str) else None
        raw_base = base_url.strip() if isinstance(base_url, str) and base_url.strip() else DEFAULT_BASE_URLS[normalized_kind]
        self.base_url = raw_base.rstrip("/")
        self.default_model = (
            default_model.strip()
            if isinstance(default_model, str) and default_model.strip()
            else DEFAULT_MODELS[normalized_kind]
        )
        self.timeout_s = float(timeout_s)

    def _build_wire_request(
        self,
        request: LlmRequest,
    ) -> tuple[str, dict[str, str], dict[str, Any], str]:
        model = request.model.strip() if request.model and request.model.strip() else self.default_model
        headers: dict[str, str] = {"Content-Type": "application/json"}

        if self.provider_kind != "ollama" and not self.api_key:
            raise LlmProviderError(f"Missing API key for provider '{self.provider_kind}'")

        if self.provider_kind == "openai":
            url = f"{self.base_url}/v1/chat/completions"
            headers["Authorization"] = f"Bearer {self.api_key}"
            messages: list[dict[str, str]] = []
            if request.system_prompt:
                messages.append({"role": "system", "content": request.system_prompt})
            messages.append({"role": "user", "content": request.user_prompt})
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "max_tokens": request.max_tokens,
                "temperature": request.temperature,
            }
            return url, headers, payload, model

        if self.provider_kind == "anthropic":
            url = f"{self.base_url}/v1/messages"
            headers["x-api-key"] = str(self.api_key)
            headers["anthropic-version"] = _ANTHROPIC_VERSION
            payload = {
                "model": model,
                "max_tokens": request.max_tokens,
                "temperature": request.temperature,
                "messages": [{"role": "user", "content": request.user_prompt}],
            }
            if request.system_prompt:
                payload["system"] = request.system_prompt
            return url, headers, payload, model

        if self.provider_kind == "gemini":
            encoded_model = urllib.parse.quote(model, safe="._-")
            encoded_key = urllib.parse.quote(str(self.api_key), safe="")
            url = f"{self.base_url}/v1beta/models/{encoded_model}:generateContent?key={encoded_key}"
            payload = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [{"text": request.user_prompt}],
                    }
                ],
                "generationConfig": {
                    "maxOutputTokens": request.max_tokens,
                    "temperature": request.temperature,
                },
            }
            if request.system_prompt:
                payload["systemInstruction"] = {"parts": [{"text": request.system_prompt}]}
            return url, headers, payload, model

        # ollama
        url = f"{self.base_url}/api/chat"
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.user_prompt})
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        }
        return url, headers, payload, model

    def _parse_wire_response(self, data: dict[str, Any], requested_model: str) -> LlmResponse:
        if self.provider_kind == "openai":
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                raise LlmProviderError("OpenAI response missing non-empty 'choices'")
            first = choices[0]
            if not isinstance(first, dict) or not isinstance(first.get("message"), dict):
                raise LlmProviderError("OpenAI response choice missing 'message' object")
            content = first["message"].get("content")
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                parts = [
                    str(item.get("text", ""))
                    for item in content
                    if isinstance(item, dict) and isinstance(item.get("text"), str)
                ]
                text = "".join(parts)
            else:
                raise LlmProviderError("OpenAI response message missing text 'content'")

            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            input_tokens = _non_negative_int(usage.get("prompt_tokens"), 0)
            output_tokens = _non_negative_int(usage.get("completion_tokens"), 0)
            total_tokens = _non_negative_int(
                usage.get("total_tokens"), input_tokens + output_tokens
            )
            model = str(data.get("model") or requested_model)
            return LlmResponse(
                provider=self.provider_kind,
                model=model,
                text=text,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                raw=data,
            )

        if self.provider_kind == "anthropic":
            content = data.get("content")
            if not isinstance(content, list) or not content:
                raise LlmProviderError("Anthropic response missing non-empty 'content' list")
            text_parts: list[str] = []
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    if block.get("type", "text") == "text":
                        text_parts.append(block["text"])
            if not text_parts:
                raise LlmProviderError("Anthropic response contained no text blocks")
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            input_tokens = _non_negative_int(usage.get("input_tokens"), 0)
            output_tokens = _non_negative_int(usage.get("output_tokens"), 0)
            total_tokens = input_tokens + output_tokens
            model = str(data.get("model") or requested_model)
            return LlmResponse(
                provider=self.provider_kind,
                model=model,
                text="".join(text_parts),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                raw=data,
            )

        if self.provider_kind == "gemini":
            candidates = data.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                raise LlmProviderError("Gemini response missing non-empty 'candidates'")
            first = candidates[0]
            content = first.get("content") if isinstance(first, dict) else None
            parts = content.get("parts") if isinstance(content, dict) else None
            if not isinstance(parts, list) or not parts:
                raise LlmProviderError("Gemini response candidate missing 'content.parts'")
            text_parts = [
                part["text"]
                for part in parts
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            if not text_parts:
                raise LlmProviderError("Gemini response contained no text parts")
            usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
            input_tokens = _non_negative_int(usage.get("promptTokenCount"), 0)
            output_tokens = _non_negative_int(usage.get("candidatesTokenCount"), 0)
            total_tokens = _non_negative_int(
                usage.get("totalTokenCount"), input_tokens + output_tokens
            )
            model = str(data.get("modelVersion") or requested_model)
            return LlmResponse(
                provider=self.provider_kind,
                model=model,
                text="".join(text_parts),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                raw=data,
            )

        # ollama
        message = data.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            text = message["content"]
        elif isinstance(data.get("response"), str):
            text = data["response"]
        else:
            raise LlmProviderError("Ollama response missing 'message.content'")
        input_tokens = _non_negative_int(data.get("prompt_eval_count"), 0)
        output_tokens = _non_negative_int(data.get("eval_count"), 0)
        total_tokens = input_tokens + output_tokens
        model = str(data.get("model") or requested_model)
        return LlmResponse(
            provider=self.provider_kind,
            model=model,
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            raw=data,
        )

    def complete(self, request: LlmRequest) -> LlmResponse:
        """Execute a synchronous HTTP completion request and return a normalized LlmResponse."""
        url, headers, payload, requested_model = self._build_wire_request(request)
        body_bytes = json.dumps(payload).encode("utf-8")
        http_req = urllib.request.Request(url=url, data=body_bytes, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
            except OSError:
                err_body = ""
            finally:
                exc.close()
            raise LlmProviderError(
                f"{self.provider_kind} HTTP {exc.code}: {err_body or exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LlmProviderError(f"{self.provider_kind} transport error: {exc}") from exc

        try:
            decoded = raw_bytes.decode("utf-8")
            parsed = json.loads(decoded)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LlmProviderError(f"{self.provider_kind} returned invalid JSON: {exc}") from exc

        if not isinstance(parsed, dict):
            raise LlmProviderError(
                f"{self.provider_kind} response must be a JSON object, got {type(parsed).__name__}"
            )
        return self._parse_wire_response(parsed, requested_model)


def detect_live_provider(env: Mapping[str, str] | None = None) -> StdlibHttpLlmProvider | None:
    """Detect a configured live LLM provider from environment variables in priority order."""
    environ = env if env is not None else os.environ

    openai_key = environ.get("OPENAI_API_KEY", "").strip()
    if openai_key:
        return StdlibHttpLlmProvider(
            provider_kind="openai",
            api_key=openai_key,
            base_url=environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URLS["openai"],
            default_model=environ.get("OPENAI_MODEL") or DEFAULT_MODELS["openai"],
        )

    anthropic_key = environ.get("ANTHROPIC_API_KEY", "").strip()
    if anthropic_key:
        return StdlibHttpLlmProvider(
            provider_kind="anthropic",
            api_key=anthropic_key,
            base_url=environ.get("ANTHROPIC_BASE_URL") or DEFAULT_BASE_URLS["anthropic"],
            default_model=environ.get("ANTHROPIC_MODEL") or DEFAULT_MODELS["anthropic"],
        )

    gemini_key = environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key:
        return StdlibHttpLlmProvider(
            provider_kind="gemini",
            api_key=gemini_key,
            base_url=environ.get("GEMINI_BASE_URL") or DEFAULT_BASE_URLS["gemini"],
            default_model=environ.get("GEMINI_MODEL") or DEFAULT_MODELS["gemini"],
        )

    ollama_host = environ.get("OLLAMA_HOST", "").strip()
    if ollama_host:
        return StdlibHttpLlmProvider(
            provider_kind="ollama",
            api_key=None,
            base_url=_normalize_ollama_url(ollama_host),
            default_model=environ.get("OLLAMA_MODEL") or DEFAULT_MODELS["ollama"],
        )

    return None


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from plain text, markdown fenced blocks, or surrounding prose."""
    stripped = text.strip()
    if stripped:
        try:
            direct = json.loads(stripped)
            if isinstance(direct, dict):
                return direct
        except json.JSONDecodeError:
            pass

    for match in _FENCED_JSON_RE.finditer(text):
        candidate = match.group(1).strip()
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        try:
            parsed = json.loads(text[first_brace : last_brace + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    raise LlmProviderError("Could not extract a JSON object from LLM CodeWriter output")


def _build_code_writer_prompts(
    plan: ImplementationPlan,
    attempt: int,
    last_failure_class: FailureClass | None,
    last_feedback: str | None,
) -> tuple[str, str]:
    system_prompt = (
        "You are the continuum-6g CodeWriter agent. "
        "Synthesize a clean unified diff patch satisfying the implementation plan and 3GPP/O-RAN invariants. "
        "Do NOT include absolute user home paths, secrets/tokens, or unapproved custom URNs. "
        "Return ONLY a JSON object with keys: "
        '"branch" (str), "files_changed" (list[str]), "diff_summary" (str), "patch_text" (str).'
    )

    feedback_block = ""
    if (last_failure_class is not None and last_failure_class != FailureClass.NONE) or last_feedback:
        fc_label = last_failure_class.value if last_failure_class is not None else "UNKNOWN"
        feedback_block = (
            f"\nPrevious attempt failed!\n"
            f"- failure_class: {fc_label}\n"
            f"- feedback: {last_feedback or 'No additional feedback provided'}\n"
            "Fix every reported issue in this attempt.\n"
        )

    user_prompt = (
        f"Attempt: {attempt}\n"
        f"Target repository: {plan.target_repo}\n"
        f"Risk level: {plan.risk_level}\n"
        f"Estimated tier: {plan.estimated_tier}\n"
        f"Files to modify: {json.dumps(plan.files_to_modify)}\n"
        f"Test matrix: {json.dumps(plan.test_matrix)}\n"
        f"{feedback_block}"
        "Respond with valid JSON only."
    )
    return system_prompt, user_prompt


class LlmCodeWriter:
    """Grounded CodeWriterHook backed by an LlmProvider and ModelRouter accounting."""

    def __init__(
        self,
        provider: LlmProvider,
        router: ModelRouter | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.provider = provider
        self.router = router if router is not None else ModelRouter()
        self.model = model.strip() if isinstance(model, str) and model.strip() else None
        self.max_tokens = max_tokens
        self.temperature = float(temperature)
        self.last_response: LlmResponse | None = None

    def _resolve_model(self, route_model: str) -> str:
        if self.model is not None:
            return self.model
        if route_model in _PLACEHOLDER_ROUTER_MODELS:
            provider_default = getattr(self.provider, "default_model", None)
            if isinstance(provider_default, str) and provider_default.strip():
                return provider_default.strip()
        return route_model

    def __call__(
        self,
        plan: ImplementationPlan,
        attempt: int,
        last_failure_class: FailureClass | None,
        last_feedback: str | None,
    ) -> tuple[PatchArtifact, str]:
        route = self.router.select_route("code_writer")
        system_prompt, user_prompt = _build_code_writer_prompts(
            plan=plan,
            attempt=attempt,
            last_failure_class=last_failure_class,
            last_feedback=last_feedback,
        )
        request = LlmRequest(
            stage="code_writer",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=self._resolve_model(route.model_name),
            max_tokens=self.max_tokens if self.max_tokens is not None else route.max_tokens,
            temperature=self.temperature,
        )

        try:
            resp = self.provider.complete(request)
        except Exception:
            self.router.record_usage("code_writer", tokens=0, failed=True)
            raise

        self.last_response = resp
        try:
            payload = _extract_json_object(resp.text)
            patch_text = payload.get("patch_text")
            if not isinstance(patch_text, str) or not patch_text.strip():
                raise LlmProviderError("LLM CodeWriter JSON missing non-empty 'patch_text'")

            raw_branch = payload.get("branch")
            if raw_branch is None:
                branch = f"synth/{plan.target_repo}-a{attempt}"
            elif isinstance(raw_branch, str) and raw_branch.strip():
                branch = raw_branch.strip()
            else:
                raise LlmProviderError("LLM CodeWriter JSON 'branch' must be a non-empty string")

            raw_files = payload.get("files_changed")
            if raw_files is None:
                files_changed = list(plan.files_to_modify)
            elif (
                isinstance(raw_files, list)
                and raw_files
                and all(isinstance(item, str) and item.strip() for item in raw_files)
            ):
                files_changed = [item.strip() for item in raw_files]
            else:
                raise LlmProviderError(
                    "LLM CodeWriter JSON 'files_changed' must be a non-empty list of strings"
                )

            raw_summary = payload.get("diff_summary")
            if raw_summary is None:
                diff_summary = f"LLM synthesis for {plan.target_repo} (attempt {attempt})"
            elif isinstance(raw_summary, str):
                diff_summary = raw_summary
            else:
                raise LlmProviderError("LLM CodeWriter JSON 'diff_summary' must be a string")

            patch = PatchArtifact(
                branch=branch,
                files_changed=files_changed,
                diff_summary=diff_summary,
                diff_sha256=sha256_hex(patch_text),
                author_tier=route.tier.value,
            )
            patch.validate()
        except Exception:
            self.router.record_usage("code_writer", tokens=resp.total_tokens, failed=True)
            raise

        self.router.record_usage("code_writer", tokens=resp.total_tokens, failed=False)
        return patch, patch_text
