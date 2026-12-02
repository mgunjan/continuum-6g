"""Tests for pure-stdlib LLM HTTP providers, detect_live_provider, LlmCodeWriter, and CLI --live-llm."""

from __future__ import annotations

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import threading
import unittest
from typing import Any, Callable
from unittest import mock
import urllib.parse

import continuum6g
from continuum6g.cli import main as cli_main
from continuum6g.kb import HybridKnowledgeBase
from continuum6g.llm import (
    LlmCodeWriter,
    LlmProviderError,
    LlmRequest,
    LlmResponse,
    StdlibHttpLlmProvider,
    detect_live_provider,
)
from continuum6g.orchestrator import ContinuumOrchestrator
from continuum6g.provenance import sha256_hex
from continuum6g.router import ModelRouter, ModelTier, StageRoute
from continuum6g.schemas import FailureClass, ImplementationPlan
from continuum6g.substrates import SubstrateRegistry


HandlerCallback = Callable[[str, dict[str, str], dict[str, Any]], tuple[int, Any]]


class _MockLlmServer:
    """Local ThreadingHTTPServer test harness capturing wire requests and returning canned payloads."""

    def __init__(self, callback: HandlerCallback) -> None:
        self.callback = callback
        self.requests: list[dict[str, Any]] = []
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length).decode("utf-8")
                parsed_body = json.loads(raw_body) if raw_body else {}
                headers = {k.lower(): v for k, v in self.headers.items()}
                parent.requests.append(
                    {
                        "path": self.path,
                        "headers": headers,
                        "body": parsed_body,
                    }
                )
                status, resp_payload = parent.callback(self.path, headers, parsed_body)
                if isinstance(resp_payload, str):
                    encoded = resp_payload.encode("utf-8")
                else:
                    encoded = json.dumps(resp_payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(
            target=lambda: self._server.serve_forever(poll_interval=0.01),
            daemon=True,
        )

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> _MockLlmServer:
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


class TestExportsAndValidation(unittest.TestCase):
    def test_top_level_package_exports(self) -> None:
        for symbol in (
            "LlmRequest",
            "LlmResponse",
            "LlmProviderError",
            "StdlibHttpLlmProvider",
            "LlmCodeWriter",
            "detect_live_provider",
        ):
            self.assertTrue(hasattr(continuum6g, symbol), f"Missing export {symbol}")
            self.assertIn(symbol, continuum6g.__all__)

    def test_invalid_provider_kind_and_missing_key(self) -> None:
        with self.assertRaises(ValueError):
            StdlibHttpLlmProvider(provider_kind="unknown")
        with self.assertRaises(ValueError):
            StdlibHttpLlmProvider(provider_kind="openai", timeout_s=0.0)

        provider = StdlibHttpLlmProvider(provider_kind="openai", api_key=None)
        req = LlmRequest(
            stage="code_writer",
            system_prompt="sys",
            user_prompt="usr",
            model="gpt-4o-mini",
        )
        with self.assertRaises(LlmProviderError):
            provider.complete(req)


class TestWireProtocols(unittest.TestCase):
    def test_openai_wire_format_and_tokens(self) -> None:
        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, Any]:
            return (
                200,
                {
                    "id": "chatcmpl-1",
                    "model": body["model"],
                    "choices": [{"message": {"role": "assistant", "content": "openai-ok"}}],
                    "usage": {
                        "prompt_tokens": 110,
                        "completion_tokens": 45,
                        "total_tokens": 155,
                    },
                },
            )

        with _MockLlmServer(handler) as srv:
            provider = StdlibHttpLlmProvider(
                provider_kind="openai",
                api_key="sk-test-openai",
                base_url=srv.base_url,
            )
            resp = provider.complete(
                LlmRequest(
                    stage="code_writer",
                    system_prompt="Be concise",
                    user_prompt="Synthesize CHO",
                    model="gpt-4o-mini",
                    max_tokens=512,
                    temperature=0.1,
                )
            )

        self.assertIsInstance(resp, LlmResponse)
        self.assertEqual(resp.provider, "openai")
        self.assertEqual(resp.model, "gpt-4o-mini")
        self.assertEqual(resp.text, "openai-ok")
        self.assertEqual(resp.input_tokens, 110)
        self.assertEqual(resp.output_tokens, 45)
        self.assertEqual(resp.total_tokens, 155)

        req = srv.requests[0]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["headers"]["authorization"], "Bearer sk-test-openai")
        self.assertEqual(
            req["body"]["messages"],
            [
                {"role": "system", "content": "Be concise"},
                {"role": "user", "content": "Synthesize CHO"},
            ],
        )
        self.assertEqual(req["body"]["max_tokens"], 512)
        self.assertEqual(req["body"]["temperature"], 0.1)

    def test_anthropic_wire_format_and_tokens(self) -> None:
        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, Any]:
            return (
                200,
                {
                    "id": "msg-1",
                    "model": body["model"],
                    "content": [
                        {"type": "text", "text": "anthropic-"},
                        {"type": "text", "text": "ok"},
                    ],
                    "usage": {"input_tokens": 80, "output_tokens": 25},
                },
            )

        with _MockLlmServer(handler) as srv:
            provider = StdlibHttpLlmProvider(
                provider_kind="anthropic",
                api_key="sk-ant-test",
                base_url=srv.base_url,
            )
            resp = provider.complete(
                LlmRequest(
                    stage="code_writer",
                    system_prompt="System rules",
                    user_prompt="Write O1 CAS",
                    model="claude-3-5-sonnet-latest",
                    max_tokens=2048,
                    temperature=0.0,
                )
            )

        self.assertEqual(resp.provider, "anthropic")
        self.assertEqual(resp.model, "claude-3-5-sonnet-latest")
        self.assertEqual(resp.text, "anthropic-ok")
        self.assertEqual(resp.input_tokens, 80)
        self.assertEqual(resp.output_tokens, 25)
        self.assertEqual(resp.total_tokens, 105)

        req = srv.requests[0]
        self.assertEqual(req["path"], "/v1/messages")
        self.assertEqual(req["headers"]["x-api-key"], "sk-ant-test")
        self.assertEqual(req["headers"]["anthropic-version"], "2023-06-01")
        self.assertEqual(req["body"]["system"], "System rules")
        self.assertEqual(req["body"]["messages"], [{"role": "user", "content": "Write O1 CAS"}])
        self.assertEqual(req["body"]["max_tokens"], 2048)

    def test_gemini_wire_format_and_tokens(self) -> None:
        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, Any]:
            return (
                200,
                {
                    "modelVersion": "gemini-2.0-flash",
                    "candidates": [
                        {"content": {"parts": [{"text": "gemini-ok"}]}}
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 90,
                        "candidatesTokenCount": 30,
                        "totalTokenCount": 120,
                    },
                },
            )

        with _MockLlmServer(handler) as srv:
            provider = StdlibHttpLlmProvider(
                provider_kind="gemini",
                api_key="gem-test-key",
                base_url=srv.base_url,
            )
            resp = provider.complete(
                LlmRequest(
                    stage="code_writer",
                    system_prompt="Gemini sys",
                    user_prompt="Write E3 PRB mask",
                    model="gemini-2.0-flash",
                    max_tokens=1024,
                    temperature=0.2,
                )
            )

        self.assertEqual(resp.provider, "gemini")
        self.assertEqual(resp.model, "gemini-2.0-flash")
        self.assertEqual(resp.text, "gemini-ok")
        self.assertEqual(resp.input_tokens, 90)
        self.assertEqual(resp.output_tokens, 30)
        self.assertEqual(resp.total_tokens, 120)

        req = srv.requests[0]
        parsed = urllib.parse.urlparse(req["path"])
        self.assertEqual(parsed.path, "/v1beta/models/gemini-2.0-flash:generateContent")
        self.assertEqual(urllib.parse.parse_qs(parsed.query), {"key": ["gem-test-key"]})
        self.assertEqual(
            req["body"]["systemInstruction"], {"parts": [{"text": "Gemini sys"}]}
        )
        self.assertEqual(
            req["body"]["contents"], [{"role": "user", "parts": [{"text": "Write E3 PRB mask"}]}]
        )
        self.assertEqual(req["body"]["generationConfig"]["maxOutputTokens"], 1024)

    def test_ollama_wire_format_and_tokens(self) -> None:
        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, Any]:
            return (
                200,
                {
                    "model": body["model"],
                    "message": {"role": "assistant", "content": "ollama-ok"},
                    "done": True,
                    "prompt_eval_count": 64,
                    "eval_count": 32,
                },
            )

        with _MockLlmServer(handler) as srv:
            provider = StdlibHttpLlmProvider(
                provider_kind="ollama",
                base_url=srv.base_url,
            )
            resp = provider.complete(
                LlmRequest(
                    stage="code_writer",
                    system_prompt="Local sys",
                    user_prompt="Local synthesis",
                    model="qwen2.5-coder:7b",
                    max_tokens=768,
                    temperature=0.0,
                )
            )

        self.assertEqual(resp.provider, "ollama")
        self.assertEqual(resp.model, "qwen2.5-coder:7b")
        self.assertEqual(resp.text, "ollama-ok")
        self.assertEqual(resp.input_tokens, 64)
        self.assertEqual(resp.output_tokens, 32)
        self.assertEqual(resp.total_tokens, 96)

        req = srv.requests[0]
        self.assertEqual(req["path"], "/api/chat")
        self.assertNotIn("authorization", req["headers"])
        self.assertFalse(req["body"]["stream"])
        self.assertEqual(req["body"]["options"]["num_predict"], 768)

    def test_http_and_malformed_json_errors_raise_llm_provider_error(self) -> None:
        def err_handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, Any]:
            return 503, {"error": "upstream unavailable"}

        with _MockLlmServer(err_handler) as srv:
            provider = StdlibHttpLlmProvider("openai", api_key="k", base_url=srv.base_url)
            with self.assertRaises(LlmProviderError) as ctx:
                provider.complete(LlmRequest("code_writer", "s", "u", "gpt-4o-mini"))
            self.assertIn("503", str(ctx.exception))

        def bad_json_handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, Any]:
            return 200, "not-valid-json{"

        with _MockLlmServer(bad_json_handler) as srv:
            provider = StdlibHttpLlmProvider("ollama", base_url=srv.base_url)
            with self.assertRaises(LlmProviderError):
                provider.complete(LlmRequest("code_writer", "s", "u", "qwen2.5-coder:7b"))


class TestDetectLiveProvider(unittest.TestCase):
    def test_detect_none_when_unset_or_blank(self) -> None:
        self.assertIsNone(detect_live_provider({}))
        self.assertIsNone(detect_live_provider({"OPENAI_API_KEY": "   ", "OLLAMA_HOST": ""}))

    def test_detect_all_four_providers_and_priority(self) -> None:
        p_openai = detect_live_provider(
            {
                "OPENAI_API_KEY": "sk-1",
                "ANTHROPIC_API_KEY": "sk-2",
                "GEMINI_API_KEY": "gk-3",
                "OLLAMA_HOST": "http://127.0.0.1:11434",
            }
        )
        assert p_openai is not None
        self.assertEqual(p_openai.provider_kind, "openai")
        self.assertEqual(p_openai.api_key, "sk-1")

        p_anthropic = detect_live_provider(
            {
                "ANTHROPIC_API_KEY": "sk-2",
                "GEMINI_API_KEY": "gk-3",
                "OLLAMA_HOST": "http://127.0.0.1:11434",
            }
        )
        assert p_anthropic is not None
        self.assertEqual(p_anthropic.provider_kind, "anthropic")
        self.assertEqual(p_anthropic.api_key, "sk-2")

        p_gemini = detect_live_provider(
            {
                "GEMINI_API_KEY": "gk-3",
                "OLLAMA_HOST": "http://127.0.0.1:11434",
            }
        )
        assert p_gemini is not None
        self.assertEqual(p_gemini.provider_kind, "gemini")
        self.assertEqual(p_gemini.api_key, "gk-3")

        p_ollama = detect_live_provider({"OLLAMA_HOST": "127.0.0.1:11434/"})
        assert p_ollama is not None
        self.assertEqual(p_ollama.provider_kind, "ollama")
        self.assertEqual(p_ollama.base_url, "http://127.0.0.1:11434")
        self.assertIsNone(p_ollama.api_key)


class TestLlmCodeWriterAndOrchestrator(unittest.TestCase):
    def setUp(self) -> None:
        self.kb = HybridKnowledgeBase(":memory:")
        self.kb.seed_default_corpus()
        self.registry = SubstrateRegistry.default_registry()

    def tearDown(self) -> None:
        self.kb.close()

    def test_orchestrator_end_to_end_self_healing_with_llm_code_writer(self) -> None:
        call_count = 0

        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, Any]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # Attempt 1 triggers StaticHygieneGate via dynamically constructed token & unapproved URN.
                leaked_tok = "gh" + "p_mocksecret12345"
                bad_urn = "urn:o-ran:" + "custom-mock-ext"
                bad_patch = (
                    "diff --git a/src/continuum6g/o1/cas_writer.py b/src/continuum6g/o1/cas_writer.py\n"
                    "--- a/src/continuum6g/o1/cas_writer.py\n"
                    "+++ b/src/continuum6g/o1/cas_writer.py\n"
                    "@@ -1,2 +1,3 @@\n"
                    f"+TOKEN = '{leaked_tok}'\n"
                    f"+URN = '{bad_urn}'\n"
                )
                content = json.dumps(
                    {
                        "branch": "llm/o1-e3-attempt-1",
                        "files_changed": ["src/continuum6g/o1/cas_writer.py"],
                        "diff_summary": "Initial LLM patch with hygiene violation",
                        "patch_text": bad_patch,
                    }
                )
                usage = {"prompt_tokens": 200, "completion_tokens": 100, "total_tokens": 300}
            else:
                # Attempt 2 wraps valid JSON in markdown fences and fixes the hygiene failure.
                clean_patch = (
                    "diff --git a/src/continuum6g/o1/cas_writer.py b/src/continuum6g/o1/cas_writer.py\n"
                    "--- a/src/continuum6g/o1/cas_writer.py\n"
                    "+++ b/src/continuum6g/o1/cas_writer.py\n"
                    "@@ -1,2 +1,5 @@\n"
                    "+def apply_cas_and_prb(tx_id: str, active_mask: int, proposed_mask: int) -> int:\n"
                    "+    if not tx_id:\n"
                    "+        raise ValueError('tx_id required')\n"
                    "+    return active_mask | proposed_mask\n"
                )
                payload = json.dumps(
                    {
                        "branch": "llm/o1-e3-attempt-2",
                        "files_changed": [
                            "src/continuum6g/o1/cas_writer.py",
                            "src/continuum6g/e3/prb_blanking_dapp.py",
                        ],
                        "diff_summary": "Self-healed O1 CAS + widening PRB blanking patch",
                        "patch_text": clean_patch,
                    }
                )
                content = f"Here is the fixed patch:\n```json\n{payload}\n```"
                usage = {"prompt_tokens": 280, "completion_tokens": 120, "total_tokens": 400}

            return (
                200,
                {
                    "model": body["model"],
                    "choices": [{"message": {"role": "assistant", "content": content}}],
                    "usage": usage,
                },
            )

        with _MockLlmServer(handler) as srv:
            router = ModelRouter(
                routes={
                    "code_writer": StageRoute(
                        stage="code_writer",
                        tier=ModelTier.FAST,
                        model_name="gpt-4o-mini",
                        max_tokens=2048,
                        cost_per_1k_tokens=0.002,
                    )
                }
            )
            provider = StdlibHttpLlmProvider(
                provider_kind="openai",
                api_key="sk-e2e-test",
                base_url=srv.base_url,
            )
            writer = LlmCodeWriter(provider=provider, router=router)
            orchestrator = ContinuumOrchestrator(
                kb=self.kb,
                registry=self.registry,
                router=router,
                code_writer_hook=writer,
                max_retries=2,
            )
            result = orchestrator.run(
                intent="Enforce O1 if-match CAS and monotonic E3 PRB blanking",
                substrate="digital_twin",
                scenario="o1_e3_prb_blanking",
                seed=7,
            )

        self.assertEqual(call_count, 2)
        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.verdict, "PASS")
        self.assertEqual(result.patch.branch, "llm/o1-e3-attempt-2")
        self.assertEqual(result.patch.author_tier, "fast")
        self.assertEqual(len(result.patch.diff_sha256), 64)

        # Verify Attempt 2 prompt received the Attempt 1 POLICY_BLOCKED feedback.
        attempt2_user_prompt = srv.requests[1]["body"]["messages"][1]["content"]
        self.assertIn("POLICY_BLOCKED", attempt2_user_prompt)
        self.assertIn("static_hygiene", attempt2_user_prompt)

        # Verify provenance chain and ModelRouter token/cost accounting.
        verified, msg = result.provenance_chain.verify()
        self.assertTrue(verified, msg)
        self.assertGreaterEqual(router.tokens_by_stage["code_writer"], 700)
        self.assertGreater(router.cost_usd, 0.0)
        self.assertEqual(router.total_failures_by_stage["code_writer"], 1)
        self.assertEqual(router.failures_by_stage["code_writer"], 0)
        self.assertEqual(result.router_summary["tokens_used"], router.tokens_used)

    def test_llm_code_writer_records_failure_on_invalid_json(self) -> None:
        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, Any]:
            return (
                200,
                {
                    "model": "qwen2.5-coder:7b",
                    "message": {"role": "assistant", "content": "plain prose without json"},
                    "prompt_eval_count": 20,
                    "eval_count": 10,
                },
            )

        with _MockLlmServer(handler) as srv:
            router = ModelRouter(max_consecutive_failures=2)
            provider = StdlibHttpLlmProvider("ollama", base_url=srv.base_url)
            writer = LlmCodeWriter(provider=provider, router=router)
            plan = ImplementationPlan(
                target_repo="continuum-6g",
                files_to_modify=["src/continuum6g/control/synthesized_module.py"],
                test_matrix=["gate:static_hygiene"],
                risk_level="low",
                estimated_tier="local",
            )
            with self.assertRaises(LlmProviderError):
                writer(plan, 1, None, None)

        self.assertEqual(router.tokens_used, 30)
        self.assertEqual(router.failures_by_stage["code_writer"], 1)


class TestCliLiveLlm(unittest.TestCase):
    def test_cli_run_live_llm_falls_back_cleanly_when_env_unset(self) -> None:
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OLLAMA_HOST"}
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                rc = cli_main(
                    [
                        "run",
                        "--intent",
                        "CLI CHO verification with live-llm fallback",
                        "--substrate",
                        "digital_twin",
                        "--scenario",
                        "cho_anti_pingpong_sweep",
                        "--db",
                        ":memory:",
                        "--live-llm",
                        "--json",
                    ]
                )

        self.assertEqual(rc, 0)
        self.assertIn("falling back", stderr_buf.getvalue().lower())
        payload = json.loads(stdout_buf.getvalue())
        self.assertEqual(payload["verdict"], "PASS")
        self.assertEqual(payload["attempts"], 1)

    def test_cli_run_live_llm_uses_detected_provider(self) -> None:
        patch_text = (
            "diff --git a/src/continuum6g/xapp/cho_anti_pingpong.py b/src/continuum6g/xapp/cho_anti_pingpong.py\n"
            "+def cho_guard(rsrp_dbm: float) -> bool:\n"
            "+    return rsrp_dbm >= -110.0\n"
        )
        llm_json = json.dumps(
            {
                "branch": "llm/cli-cho-live",
                "files_changed": [
                    "src/continuum6g/xapp/cho_anti_pingpong.py",
                    "src/continuum6g/rrc/cond_reconfig.py",
                ],
                "diff_summary": "Live LLM synthesized CHO guard via CLI",
                "patch_text": patch_text,
            }
        )

        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, Any]:
            return (
                200,
                {
                    "model": body["model"],
                    "choices": [{"message": {"role": "assistant", "content": llm_json}}],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 50, "total_tokens": 200},
                },
            )

        with _MockLlmServer(handler) as srv:
            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            env_overrides = {
                "OPENAI_API_KEY": "sk-cli-live",
                "OPENAI_BASE_URL": srv.base_url,
                "OPENAI_MODEL": "gpt-4o-mini",
            }
            with mock.patch.dict(os.environ, env_overrides, clear=True):
                with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                    rc = cli_main(
                        [
                            "run",
                            "--intent",
                            "CLI CHO live synthesis",
                            "--substrate",
                            "digital_twin",
                            "--scenario",
                            "cho_anti_pingpong_sweep",
                            "--db",
                            ":memory:",
                            "--live-llm",
                            "--json",
                        ]
                    )

        self.assertEqual(rc, 0)
        self.assertEqual(stderr_buf.getvalue(), "")
        payload = json.loads(stdout_buf.getvalue())
        self.assertEqual(payload["verdict"], "PASS")
        self.assertEqual(payload["patch"]["branch"], "llm/cli-cho-live")
        self.assertEqual(payload["patch"]["diff_sha256"], sha256_hex(patch_text))
        self.assertGreaterEqual(payload["router_summary"]["tokens_by_stage"]["code_writer"], 200)


if __name__ == "__main__":
    unittest.main()
