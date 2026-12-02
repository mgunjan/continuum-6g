"""Tests for ModelRouter, ContinuumOrchestrator, ContinuumMcpServer, and CLI."""

from __future__ import annotations

import contextlib
import io
import json
import unittest

from continuum6g.cli import main as cli_main
from continuum6g.kb import HybridKnowledgeBase
from continuum6g.mcp_server import ContinuumMcpServer
from continuum6g.orchestrator import ContinuumOrchestrator, PipelineResult
from continuum6g.provenance import sha256_hex
from continuum6g.router import (
    BudgetExceededError,
    CircuitBreakerOpenError,
    ModelRouter,
    ModelTier,
)
from continuum6g.schemas import FailureClass, ImplementationPlan, PatchArtifact
from continuum6g.substrates import SubstrateRegistry


class TestModelRouter(unittest.TestCase):
    def test_tier_selection_default_and_prefer_local(self) -> None:
        router = ModelRouter()
        self.assertEqual(router.select_route("spec_analyzer").tier, ModelTier.FRONTIER)
        self.assertEqual(router.select_route("code_analyzer").tier, ModelTier.FRONTIER)
        self.assertEqual(router.select_route("pr_review").tier, ModelTier.FRONTIER)
        self.assertEqual(router.select_route("code_writer").tier, ModelTier.FAST)
        self.assertEqual(router.select_route("analyzer").tier, ModelTier.FAST)
        # CamelCase stage names normalize cleanly.
        self.assertEqual(router.select_route("SpecAnalyzer").tier, ModelTier.FRONTIER)
        self.assertEqual(router.select_route("CodeWriter").tier, ModelTier.FAST)

        local_router = ModelRouter(prefer_local=True)
        self.assertEqual(local_router.select_route("spec_analyzer").tier, ModelTier.FRONTIER)
        self.assertEqual(local_router.select_route("code_writer").tier, ModelTier.LOCAL)
        self.assertEqual(local_router.select_route("analyzer").tier, ModelTier.LOCAL)
        self.assertEqual(local_router.select_route("code_writer").cost_per_1k_tokens, 0.0)

    def test_budget_exceeded_guard(self) -> None:
        router = ModelRouter(max_budget_usd=0.01)
        usage = router.record_usage("spec_analyzer", tokens=1000, failed=False)
        self.assertGreater(router.cost_usd, 0.01)
        self.assertTrue(usage["budget_exceeded"])
        self.assertEqual(router.tokens_used, 1000)

        with self.assertRaises(BudgetExceededError):
            router.select_route("code_writer")

    def test_circuit_breaker_and_recovery_reset(self) -> None:
        router = ModelRouter(max_consecutive_failures=2)
        router.record_usage("code_writer", tokens=100, failed=True)
        self.assertEqual(router.failures_by_stage["code_writer"], 1)
        # Success resets consecutive failure count.
        router.record_usage("code_writer", tokens=100, failed=False)
        self.assertEqual(router.failures_by_stage["code_writer"], 0)
        self.assertEqual(router.select_route("code_writer").tier, ModelTier.FAST)

        # Two consecutive failures trip the circuit breaker.
        router.record_usage("code_writer", tokens=100, failed=True)
        res = router.record_usage("code_writer", tokens=100, failed=True)
        self.assertTrue(res["circuit_open"])
        with self.assertRaises(CircuitBreakerOpenError):
            router.select_route("code_writer")

        summary = router.summary()
        self.assertIn("code_writer", summary["open_circuits"])
        self.assertEqual(summary["tokens_used"], 400)


class TestContinuumOrchestrator(unittest.TestCase):
    def setUp(self) -> None:
        self.kb = HybridKnowledgeBase(":memory:")
        self.kb.seed_default_corpus()
        self.registry = SubstrateRegistry.default_registry()

    def tearDown(self) -> None:
        self.kb.close()

    def test_full_cho_anti_pingpong_sweep_pipeline(self) -> None:
        orchestrator = ContinuumOrchestrator(kb=self.kb, registry=self.registry)
        result = orchestrator.run(
            intent="Synthesize TS 38.331 CHO + E2SM-RC anti-ping-pong handover controller",
            substrate="digital_twin",
            scenario="cho_anti_pingpong_sweep",
            seed=42,
        )

        self.assertIsInstance(result, PipelineResult)
        self.assertEqual(result.verdict, "PASS")
        self.assertEqual(result.attempts, 1)
        self.assertEqual(result.test_artifact.failure_class, FailureClass.NONE)
        self.assertEqual(result.test_artifact.metrics["cho_success_rate"], 1.0)
        self.assertLessEqual(result.test_artifact.metrics["pingpong_rate"], 0.05)

        per_speed = result.test_artifact.metrics["per_speed"]
        self.assertEqual(len(per_speed), 5)
        for speed_data in per_speed.values():
            self.assertEqual(speed_data["cho_success_count"], 5)
            self.assertEqual(speed_data["trials"], 5)

        verified, msg = result.provenance_chain.verify()
        self.assertTrue(verified, msg)
        stages = [node.stage for node in result.provenance_chain.nodes]
        self.assertEqual(
            stages,
            ["SpecAnalyzer", "CodeAnalyzer", "CodeWriter", "TestRunner", "Analyzer", "Ingest"],
        )

        run_hits = self.kb.search_runs("cho_anti_pingpong_sweep", verdict="PASS", top_k=5)
        self.assertTrue(any(hit.item_id == result.run_id for hit in run_hits))

    def test_full_o1_e3_prb_blanking_pipeline(self) -> None:
        orchestrator = ContinuumOrchestrator(kb=self.kb, registry=self.registry)
        result = orchestrator.run(
            intent="Verify O1 if-match CAS and E3 widening-only PRB blanking during stall",
            substrate="digital_twin",
            scenario="o1_e3_prb_blanking",
            seed=7,
        )

        self.assertEqual(result.verdict, "PASS")
        self.assertEqual(result.attempts, 1)
        self.assertTrue(result.scorecard.q1_applied)
        self.assertTrue(result.scorecard.q2_survived)
        self.assertTrue(result.scorecard.q3_kpi_verified)
        verified, msg = result.provenance_chain.verify()
        self.assertTrue(verified, msg)

        run_hits = self.kb.search_runs("o1_e3_prb_blanking", verdict="PASS", top_k=5)
        self.assertTrue(any(hit.item_id == result.run_id for hit in run_hits))

    def test_self_healing_retry_loop_recovers_on_attempt_2(self) -> None:
        seen_feedback: list[tuple[int, FailureClass | None, str | None]] = []

        def flaky_writer(
            plan: ImplementationPlan,
            attempt: int,
            last_failure_class: FailureClass | None,
            last_feedback: str | None,
        ) -> tuple[PatchArtifact, str]:
            seen_feedback.append((attempt, last_failure_class, last_feedback))
            if attempt == 1:
                # Trigger StaticHygieneGate via dynamically constructed secret & unapproved URN.
                bad_token = "gh" + "p_leak123456"
                bad_urn = "urn:o-ran:" + "custom-unapproved"
                bad_diff = (
                    "diff --git a/src/policy.py b/src/policy.py\n"
                    f"+TOKEN = '{bad_token}'\n"
                    f"+URN = '{bad_urn}'\n"
                )
                patch = PatchArtifact(
                    branch="synth/attempt-1",
                    files_changed=list(plan.files_to_modify),
                    diff_summary="Initial faulty patch",
                    diff_sha256=sha256_hex(bad_diff),
                    author_tier="fast",
                )
                return patch, bad_diff

            clean_diff = (
                "diff --git a/src/policy.py b/src/policy.py\n"
                "+def enforce_safe_policy(active_mask: int, proposed_mask: int) -> int:\n"
                "+    return active_mask | proposed_mask\n"
            )
            patch = PatchArtifact(
                branch="synth/attempt-2",
                files_changed=list(plan.files_to_modify),
                diff_summary="Self-healed clean patch",
                diff_sha256=sha256_hex(clean_diff),
                author_tier="fast",
            )
            return patch, clean_diff

        orchestrator = ContinuumOrchestrator(
            kb=self.kb,
            registry=self.registry,
            code_writer_hook=flaky_writer,
            max_retries=2,
        )
        result = orchestrator.run(
            intent="Enforce O1/E3 safe policy without hygiene violations",
            substrate="digital_twin",
            scenario="o1_e3_prb_blanking",
        )

        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.verdict, "PASS")
        self.assertEqual(seen_feedback[0], (1, None, None))
        self.assertEqual(seen_feedback[1][0], 2)
        self.assertEqual(seen_feedback[1][1], FailureClass.POLICY_BLOCKED)
        self.assertIsNotNone(seen_feedback[1][2])
        self.assertIn("static_hygiene", seen_feedback[1][2] or "")

        stages = [node.stage for node in result.provenance_chain.nodes]
        self.assertEqual(
            stages,
            [
                "SpecAnalyzer",
                "CodeAnalyzer",
                "CodeWriter",
                "TestRunner",
                "CodeWriter",
                "TestRunner",
                "Analyzer",
                "Ingest",
            ],
        )
        attempt1_test = result.provenance_chain.nodes[3].payload
        attempt2_test = result.provenance_chain.nodes[5].payload
        self.assertFalse(attempt1_test["passed"])
        self.assertEqual(attempt1_test["failure_class"], "POLICY_BLOCKED")
        self.assertTrue(attempt2_test["passed"])
        self.assertEqual(attempt2_test["failure_class"], "NONE")

        verified, msg = result.provenance_chain.verify()
        self.assertTrue(verified, msg)

    def test_rf_regression_exhausts_retries_and_returns_fail(self) -> None:
        orchestrator = ContinuumOrchestrator(
            kb=self.kb,
            registry=self.registry,
            max_retries=2,
        )
        result = orchestrator.run(
            intent="Verify impossible SINR floor triggers RF_REGRESSION",
            substrate="digital_twin",
            scenario="o1_e3_prb_blanking",
            kpi_thresholds={"min_sinr_db": 99.0},
        )
        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.verdict, "FAIL")
        self.assertEqual(result.test_artifact.failure_class, FailureClass.RF_REGRESSION)
        self.assertFalse(result.scorecard.q3_kpi_verified)
        verified, msg = result.provenance_chain.verify()
        self.assertTrue(verified, msg)


class TestContinuumMcpServer(unittest.TestCase):
    def setUp(self) -> None:
        self.server = ContinuumMcpServer()

    def tearDown(self) -> None:
        self.server.close()

    def test_initialize_and_tools_list(self) -> None:
        init_resp = self.server.handle_request(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
        )
        self.assertEqual(init_resp["id"], 1)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "continuum-6g")

        list_resp = self.server.handle_request(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
        )
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {
                "kb_search",
                "kb_ingest",
                "run_substrate",
                "evaluate_gates",
                "run_pipeline",
                "verify_provenance",
            },
        )

    def test_all_six_tools_and_unknown_tool_error(self) -> None:
        # 1. kb_search
        resp = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "kb_search",
                    "arguments": {"query": "Conditional Handover A3", "top_k": 3},
                },
            }
        )
        kb_data = resp["result"]["structuredContent"]
        self.assertGreater(kb_data["count"], 0)

        # 2. kb_ingest
        resp = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "kb_ingest",
                    "arguments": {
                        "run_id": "mcp-run-001",
                        "intent": "Verify MCP ingestion",
                        "verdict": "PASS",
                        "summary": "Ingested via MCP",
                    },
                },
            }
        )
        self.assertTrue(resp["result"]["structuredContent"]["ingested"])

        # 3. run_substrate
        resp = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "run_substrate",
                    "arguments": {
                        "substrate": "protocol_sim",
                        "scenario": "o1_if_match_cas",
                        "seed": 42,
                    },
                },
            }
        )
        sub_data = resp["result"]["structuredContent"]
        self.assertTrue(sub_data["passed"])
        self.assertTrue(sub_data["metrics"]["q2_survived"])

        # 4. evaluate_gates
        resp = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "evaluate_gates",
                    "arguments": {
                        "diff_text": "+def ok():\n+    return 1\n",
                        "control_plane_evidence": {
                            "tx_id": "tx-10",
                            "if_match_enforced": True,
                            "lease_priority_respected": True,
                            "active_prb_mask": 0x00FF,
                            "proposed_prb_mask": 0x0FFF,
                        },
                        "rf_metrics": {
                            "rsrp_dbm": -85.0,
                            "sinr_db": 12.0,
                            "pingpong_rate": 0.0,
                            "cho_success_rate": 1.0,
                        },
                    },
                },
            }
        )
        gate_data = resp["result"]["structuredContent"]
        self.assertTrue(gate_data["passed"])
        self.assertEqual(gate_data["failure_class"], "NONE")

        # 5. run_pipeline
        resp = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {
                    "name": "run_pipeline",
                    "arguments": {
                        "intent": "Run CHO sweep via MCP",
                        "substrate": "digital_twin",
                        "scenario": "cho_anti_pingpong_sweep",
                        "seed": 42,
                    },
                },
            }
        )
        pipe_data = resp["result"]["structuredContent"]
        self.assertEqual(pipe_data["verdict"], "PASS")

        # 6. verify_provenance (valid and tampered)
        chain_dict = pipe_data["provenance_chain"]
        resp = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 15,
                "method": "tools/call",
                "params": {
                    "name": "verify_provenance",
                    "arguments": {"chain": chain_dict},
                },
            }
        )
        self.assertTrue(resp["result"]["structuredContent"]["verified"])

        tampered = json.loads(json.dumps(chain_dict))
        tampered["nodes"][0]["payload"]["intent"] = "tampered!"
        resp = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 16,
                "method": "tools/call",
                "params": {
                    "name": "verify_provenance",
                    "arguments": {"chain": tampered},
                },
            }
        )
        self.assertFalse(resp["result"]["structuredContent"]["verified"])

        # Unknown tool error handling
        err_resp = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": "nonexistent_tool", "arguments": {}},
            }
        )
        self.assertIn("error", err_resp)
        self.assertEqual(err_resp["id"], 99)

    def test_serve_stdio_roundtrip(self) -> None:
        requests = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        ]
        stdin_buf = io.StringIO("\n".join(requests) + "\n")
        stdout_buf = io.StringIO()

        self.server.serve_stdio(stdin=stdin_buf, stdout=stdout_buf)
        lines = [line for line in stdout_buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        resp1 = json.loads(lines[0])
        resp2 = json.loads(lines[1])
        self.assertEqual(resp1["id"], 1)
        self.assertEqual(resp2["id"], 2)
        self.assertEqual(len(resp2["result"]["tools"]), 6)


class TestCli(unittest.TestCase):
    def test_cli_run_kb_search_and_substrate_run(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                [
                    "run",
                    "--intent",
                    "CLI CHO verification",
                    "--substrate",
                    "digital_twin",
                    "--scenario",
                    "cho_anti_pingpong_sweep",
                    "--db",
                    ":memory:",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        run_payload = json.loads(buf.getvalue())
        self.assertEqual(run_payload["verdict"], "PASS")
        self.assertEqual(run_payload["attempts"], 1)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                [
                    "kb-search",
                    "--query",
                    "E3AP PRB blanking",
                    "--top-k",
                    "3",
                    "--db",
                    ":memory:",
                ]
            )
        self.assertEqual(rc, 0)
        kb_payload = json.loads(buf.getvalue())
        self.assertGreater(kb_payload["count"], 0)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                [
                    "substrate-run",
                    "--substrate",
                    "digital_twin",
                    "--scenario",
                    "cho_anti_pingpong_sweep",
                    "--seed",
                    "42",
                ]
            )
        self.assertEqual(rc, 0)
        sub_payload = json.loads(buf.getvalue())
        self.assertTrue(sub_payload["passed"])
        self.assertEqual(sub_payload["metrics"]["cho_success_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
