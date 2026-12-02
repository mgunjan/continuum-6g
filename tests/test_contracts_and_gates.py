"""Unit tests for schemas, SHA-256 provenance chain, and policy gates."""

from __future__ import annotations

import unittest

from continuum6g.gates import (
    ControlPlaneGate,
    GateResult,
    PolicyGateEngine,
    RfKpiSafetyGate,
    StaticHygieneGate,
)
from continuum6g.provenance import (
    ProvenanceChain,
    ProvenanceNode,
    canonical_json,
    sha256_hex,
)
from continuum6g.schemas import (
    EvidenceScorecard,
    FailureClass,
    ImplementationPlan,
    IngestRecord,
    PatchArtifact,
    SchemaValidationError,
    SpecBrief,
    TestArtifact,
)


class TestSchemas(unittest.TestCase):
    def test_spec_brief_roundtrip_and_validation(self) -> None:
        brief = SpecBrief(
            intent="Enforce TS 38.331 CHO anti-ping-pong guardrails",
            spec_clauses=["TS 38.331 5.3.5.13"],
            target_interfaces=["O1", "E3"],
            invariants=["widening-only PRB mask"],
            acceptance_criteria=["CHO success >= 95%"],
        )
        brief.validate()
        restored = SpecBrief.from_dict(brief.to_dict())
        self.assertEqual(restored, brief)

        with self.assertRaises(SchemaValidationError):
            SpecBrief(
                intent="   ",
                spec_clauses=["TS 38.331"],
                target_interfaces=["O1"],
                invariants=["inv"],
                acceptance_criteria=["ac"],
            ).validate()

        with self.assertRaises(SchemaValidationError):
            SpecBrief.from_dict({"intent": "only intent"})

        bad_extra = brief.to_dict()
        bad_extra["unknown"] = 123
        with self.assertRaises(SchemaValidationError):
            SpecBrief.from_dict(bad_extra)

    def test_implementation_plan_constraints(self) -> None:
        plan = ImplementationPlan(
            target_repo="o1-netconfd-rs",
            files_to_modify=["src/lib.rs"],
            test_matrix=["cargo test"],
            risk_level="medium",
            estimated_tier="frontier",
        )
        plan.validate()
        self.assertEqual(ImplementationPlan.from_dict(plan.to_dict()), plan)

        with self.assertRaises(SchemaValidationError):
            ImplementationPlan(
                target_repo="o1-netconfd-rs",
                files_to_modify=["src/lib.rs"],
                test_matrix=["cargo test"],
                risk_level="critical",
                estimated_tier="frontier",
            ).validate()

        with self.assertRaises(SchemaValidationError):
            ImplementationPlan(
                target_repo="o1-netconfd-rs",
                files_to_modify=["src/lib.rs"],
                test_matrix=["cargo test"],
                risk_level="low",
                estimated_tier="ultra",
            ).validate()

    def test_patch_artifact_and_ingest_record(self) -> None:
        patch = PatchArtifact(
            branch="feat/cho-guard",
            files_changed=["src/cho.py"],
            diff_summary="Add hysteresis timer check",
            diff_sha256="a" * 64,
            author_tier="fast",
        )
        patch.validate()
        self.assertEqual(PatchArtifact.from_dict(patch.to_dict()), patch)

        with self.assertRaises(SchemaValidationError):
            PatchArtifact(
                branch="feat/cho-guard",
                files_changed=[""],
                diff_summary="summary",
                diff_sha256="a" * 64,
                author_tier="fast",
            ).validate()

        ingest = IngestRecord(
            run_id="run-2026-001",
            status="INGESTED",
            chain_root_sha256="b" * 64,
            lessons_learned=["Always preserve active PRB bits"],
        )
        ingest.validate()
        self.assertEqual(IngestRecord.from_dict(ingest.to_dict()), ingest)

    def test_test_artifact_and_failure_class(self) -> None:
        artifact = TestArtifact(
            substrate="digital_twin",
            passed=False,
            exit_code=2,
            metrics={"sinr_db": -1.5},
            failure_class=FailureClass.RF_REGRESSION,
            raw_log_excerpt="SINR dropped below floor",
        )
        artifact.validate()
        as_dict = artifact.to_dict()
        self.assertEqual(as_dict["failure_class"], "RF_REGRESSION")
        self.assertEqual(TestArtifact.from_dict(as_dict), artifact)

        bad_fc = dict(as_dict, failure_class="UNKNOWN_ERROR")
        with self.assertRaises(SchemaValidationError):
            TestArtifact.from_dict(bad_fc)

        with self.assertRaises(SchemaValidationError):
            TestArtifact(
                substrate="sim",
                passed=True,
                exit_code=True,  # type: ignore[arg-type]
                metrics={},
                failure_class=FailureClass.NONE,
                raw_log_excerpt="",
            ).validate()

    def test_evidence_scorecard_verdict(self) -> None:
        card = EvidenceScorecard(
            q1_applied=True,
            q2_survived=True,
            q3_kpi_verified=True,
            kpi_summary={"cho_success_rate": 0.99},
            verdict="PASS",
            recommendations=["Promote to HIL"],
        )
        card.validate()
        self.assertEqual(EvidenceScorecard.from_dict(card.to_dict()), card)

        with self.assertRaises(SchemaValidationError):
            EvidenceScorecard(
                q1_applied=True,
                q2_survived=False,
                q3_kpi_verified=False,
                kpi_summary={},
                verdict="MAYBE",
                recommendations=[],
            ).validate()


class TestProvenanceChain(unittest.TestCase):
    def test_canonical_json_and_sha256(self) -> None:
        c1 = canonical_json({"b": 1, "a": {"y": 2, "x": 3}})
        c2 = canonical_json({"a": {"x": 3, "y": 2}, "b": 1})
        self.assertEqual(c1, '{"a":{"x":3,"y":2},"b":1}')
        self.assertEqual(c1, c2)
        self.assertEqual(
            sha256_hex("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )

    def test_chain_append_verify_and_roundtrip(self) -> None:
        chain = ProvenanceChain()
        self.assertIsNone(chain.root_sha256)
        self.assertIsNone(chain.head_sha256)
        ok, _ = chain.verify()
        self.assertTrue(ok)

        n1 = chain.append("spec_analyzer", {"intent": "verify CHO"})
        n2 = chain.append("code_analyzer", {"files": ["cho.py"]})
        n3 = chain.append("test_runner", {"passed": True})

        self.assertIsInstance(n1, ProvenanceNode)
        self.assertIsNone(n1.parent_sha256)
        self.assertEqual(n2.parent_sha256, n1.sha256)
        self.assertEqual(n3.parent_sha256, n2.sha256)
        self.assertEqual(chain.root_sha256, n1.sha256)
        self.assertEqual(chain.head_sha256, n3.sha256)

        ok, msg = chain.verify()
        self.assertTrue(ok, msg)

        restored = ProvenanceChain.from_dict(chain.to_dict())
        self.assertEqual(restored.root_sha256, chain.root_sha256)
        self.assertEqual(restored.head_sha256, chain.head_sha256)
        ok_restored, msg_restored = restored.verify()
        self.assertTrue(ok_restored, msg_restored)

    def test_tamper_detection(self) -> None:
        chain = ProvenanceChain()
        chain.append("spec_analyzer", {"intent": "verify CHO"})
        chain.append("code_writer", {"diff_sha256": "deadbeef"})

        # Payload tampering
        tampered_payload = ProvenanceChain.from_dict(chain.to_dict())
        tampered_payload.nodes[0].payload["intent"] = "bypass checks"
        ok, reason = tampered_payload.verify()
        self.assertFalse(ok)
        self.assertIn("SHA-256 mismatch", reason)

        # Parent hash tampering
        tampered_parent = ProvenanceChain.from_dict(chain.to_dict())
        tampered_parent.nodes[1].parent_sha256 = "0" * 64
        ok, reason = tampered_parent.verify()
        self.assertFalse(ok)
        self.assertIn("Parent hash mismatch", reason)

        # Timestamp tampering
        tampered_ts = ProvenanceChain.from_dict(chain.to_dict())
        tampered_ts.nodes[1].timestamp_utc = "1970-01-01T00:00:00+00:00"
        ok, reason = tampered_ts.verify()
        self.assertFalse(ok)
        self.assertIn("SHA-256 mismatch", reason)

        # Node hash tampering
        tampered_hash = ProvenanceChain.from_dict(chain.to_dict())
        tampered_hash.nodes[0].sha256 = "f" * 64
        ok, _ = tampered_hash.verify()
        self.assertFalse(ok)


class TestPolicyGates(unittest.TestCase):
    def test_static_hygiene_gate(self) -> None:
        gate = StaticHygieneGate()
        clean = gate.evaluate("+++ b/src/cho.py\n+return max(0, sinr)\n")
        self.assertIsInstance(clean, GateResult)
        self.assertTrue(clean.passed)
        self.assertEqual(clean.failure_class, FailureClass.NONE)

        # Empty diff check
        empty_res = gate.evaluate("   \n")
        self.assertFalse(empty_res.passed)
        self.assertEqual(empty_res.failure_class, FailureClass.POLICY_BLOCKED)

        allow_empty = StaticHygieneGate(require_non_empty=False).evaluate("")
        self.assertTrue(allow_empty.passed)

        # Forbidden user home paths (constructed dynamically)
        mac_home = "/" + "Users/alice/secret.txt"
        linux_home = "/" + "home/bob/config.yaml"
        self.assertFalse(gate.evaluate(f"path = '{mac_home}'").passed)
        self.assertFalse(gate.evaluate(f"path = '{linux_home}'").passed)

        # Secret patterns (constructed dynamically to avoid false positives)
        aws_key = "AKIA" + "IOSFODNN7EXAMPLE"
        priv_key = "-----BEGIN " + "PRIVATE KEY-----\nMIIE..."
        gh_pat = "ghp_" + "1234567890abcdef"
        for secret_sample in (aws_key, priv_key, gh_pat):
            res = gate.evaluate(f"token = '{secret_sample}'")
            self.assertFalse(res.passed)
            self.assertEqual(res.failure_class, FailureClass.POLICY_BLOCKED)

        # Fake/custom URN extensions
        fake_3gpp = gate.evaluate('xmlns="urn:3gpp:custom:ran:ext:1.0"')
        self.assertFalse(fake_3gpp.passed)
        fake_oran = gate.evaluate('xmlns="urn:o-ran:fake-ric:1.0"')
        self.assertFalse(fake_oran.passed)

        # Standard URN passes when no strict allowlist is set
        std_oran = gate.evaluate('xmlns="urn:o-ran:ric:alarm:1.0"')
        self.assertTrue(std_oran.passed)

        # Strict allowlist check
        strict_gate = StaticHygieneGate(approved_urn_prefixes=("urn:o-ran:ric:",))
        self.assertTrue(strict_gate.evaluate('xmlns="urn:o-ran:ric:alarm:1.0"').passed)
        self.assertFalse(strict_gate.evaluate('xmlns="urn:3gpp:sa5:yang"').passed)

        # Flag disabled
        unflagged = StaticHygieneGate(flag_unapproved_urns=False)
        self.assertTrue(unflagged.evaluate('xmlns="urn:3gpp:custom:ext"').passed)

    def test_control_plane_gate(self) -> None:
        gate = ControlPlaneGate()

        valid = gate.evaluate(
            {
                "tx_id": "tx-001",
                "if_match_enforced": True,
                "lease_priority_respected": True,
                "active_prb_mask": 0b0011,
                "proposed_prb_mask": 0b1011,
            }
        )
        self.assertTrue(valid.passed)
        self.assertEqual(valid.failure_class, FailureClass.NONE)

        # Omitted PRB masks are allowed
        valid_no_masks = gate.evaluate(
            {
                "tx_id": "tx-002",
                "if_match_enforced": True,
                "lease_priority_respected": True,
            }
        )
        self.assertTrue(valid_no_masks.passed)

        # Missing tx_id
        no_tx = gate.evaluate(
            {
                "if_match_enforced": True,
                "lease_priority_respected": True,
            }
        )
        self.assertFalse(no_tx.passed)
        self.assertEqual(no_tx.failure_class, FailureClass.POLICY_BLOCKED)

        # CAS / lease flags violated
        no_cas = gate.evaluate(
            {
                "tx_id": "tx-003",
                "if_match_enforced": False,
                "lease_priority_respected": True,
            }
        )
        self.assertFalse(no_cas.passed)

        no_lease = gate.evaluate(
            {
                "tx_id": "tx-004",
                "if_match_enforced": True,
                "lease_priority_respected": False,
            }
        )
        self.assertFalse(no_lease.passed)

        # Narrowing PRB mask rejected
        narrowed = gate.evaluate(
            {
                "tx_id": "tx-005",
                "if_match_enforced": True,
                "lease_priority_respected": True,
                "active_prb_mask": 0b0111,
                "proposed_prb_mask": 0b0011,
            }
        )
        self.assertFalse(narrowed.passed)
        self.assertEqual(narrowed.failure_class, FailureClass.POLICY_BLOCKED)

    def test_rf_kpi_safety_gate(self) -> None:
        gate = RfKpiSafetyGate(
            min_rsrp_dbm=-105.0,
            min_sinr_db=2.0,
            max_pingpong_rate=0.04,
            min_cho_success_rate=0.96,
        )

        good = gate.evaluate(
            {
                "rsrp_dbm": -92.5,
                "sinr_db": 11.0,
                "pingpong_rate": 0.02,
                "cho_success_rate": 0.985,
            }
        )
        self.assertTrue(good.passed)
        self.assertEqual(good.failure_class, FailureClass.NONE)

        # Each threshold violation yields RF_REGRESSION
        for bad_metrics in (
            {"rsrp_dbm": -115.0},
            {"sinr_db": -1.0},
            {"pingpong_rate": 0.09},
            {"cho_success_rate": 0.88},
            {},
        ):
            res = gate.evaluate(bad_metrics)
            self.assertFalse(res.passed)
            self.assertEqual(res.failure_class, FailureClass.RF_REGRESSION)

    def test_policy_gate_engine_aggregation(self) -> None:
        engine = PolicyGateEngine()

        all_ok, results, first_fc = engine.evaluate(
            diff_text="diff --git a/cho.py b/cho.py\n+ok = True\n",
            control_plane_evidence={
                "tx_id": "tx-99",
                "if_match_enforced": True,
                "lease_priority_respected": True,
                "active_prb_mask": 0b0101,
                "proposed_prb_mask": 0b1111,
            },
            rf_metrics={
                "rsrp_dbm": -95.0,
                "sinr_db": 8.0,
                "pingpong_rate": 0.01,
                "cho_success_rate": 0.99,
            },
        )
        self.assertTrue(all_ok)
        self.assertEqual(len(results), 3)
        self.assertEqual(first_fc, FailureClass.NONE)

        # RF failure only -> first_failure_class is RF_REGRESSION
        all_ok, results, first_fc = engine.evaluate(
            diff_text="+valid change",
            control_plane_evidence={
                "tx_id": "tx-100",
                "if_match_enforced": True,
                "lease_priority_respected": True,
            },
            rf_metrics={"sinr_db": -5.0},
        )
        self.assertFalse(all_ok)
        self.assertEqual(first_fc, FailureClass.RF_REGRESSION)
        self.assertTrue(results[0].passed)
        self.assertTrue(results[1].passed)
        self.assertFalse(results[2].passed)

        # Configured gate cannot be bypassed with None input
        all_ok, _, first_fc = engine.evaluate(
            diff_text="+valid change",
            control_plane_evidence=None,
            rf_metrics={"sinr_db": 5.0},
        )
        self.assertFalse(all_ok)
        self.assertEqual(first_fc, FailureClass.POLICY_BLOCKED)


if __name__ == "__main__":
    unittest.main()
