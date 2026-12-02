"""6-stage SHA-256-chained verifiable synthesis & assurance orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
import uuid

from continuum6g.gates import GateResult, PolicyGateEngine
from continuum6g.kb import HybridKnowledgeBase, SearchHit
from continuum6g.provenance import ProvenanceChain, sha256_hex
from continuum6g.router import ModelRouter
from continuum6g.schemas import (
    EvidenceScorecard,
    FailureClass,
    ImplementationPlan,
    IngestRecord,
    PatchArtifact,
    SpecBrief,
    TestArtifact,
)
from continuum6g.substrates import (
    ExperimentManifest,
    SubstrateAdapter,
    SubstrateRegistry,
    SubstrateResult,
)

CodeWriterHook = Callable[
    [ImplementationPlan, int, FailureClass | None, str | None],
    tuple[PatchArtifact, str],
]


@dataclass
class PipelineResult:
    """Complete verifiable output emitted by a 6-stage ContinuumOrchestrator run."""

    run_id: str
    intent: str
    verdict: str
    attempts: int
    spec_brief: SpecBrief
    plan: ImplementationPlan
    patch: PatchArtifact
    test_artifact: TestArtifact
    scorecard: EvidenceScorecard
    ingest_record: IngestRecord
    provenance_chain: ProvenanceChain
    router_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "intent": self.intent,
            "verdict": self.verdict,
            "attempts": self.attempts,
            "spec_brief": self.spec_brief.to_dict(),
            "plan": self.plan.to_dict(),
            "patch": self.patch.to_dict(),
            "test_artifact": self.test_artifact.to_dict(),
            "scorecard": self.scorecard.to_dict(),
            "ingest_record": self.ingest_record.to_dict(),
            "provenance_chain": self.provenance_chain.to_dict(),
            "router_summary": dict(self.router_summary),
        }


def _parse_prb_mask_int(value: int | str) -> int:
    if isinstance(value, bool):
        raise ValueError("PRB mask cannot be bool")
    if isinstance(value, int):
        return value
    return int(str(value).strip(), 0)


def _dedupe_non_empty(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _scenario_defaults(scenario: str) -> dict[str, Any]:
    """Return scenario-specific target files, interfaces, and baseline acceptance criteria."""
    if scenario == "cho_anti_pingpong_sweep":
        return {
            "files": [
                "src/continuum6g/xapp/cho_anti_pingpong.py",
                "src/continuum6g/rrc/cond_reconfig.py",
            ],
            "interfaces": [
                "3GPP TS 38.331 RRC ConditionalReconfiguration (A4-prep / A3-execute)",
                "O-RAN WG3 E2SM-RC Service Style 3",
                "O-RAN WG10 O1 PM Counters (TS 28.552)",
            ],
            "criteria": [
                "cho_success_rate >= 1.0 across 3-200 km/h mobility sweep",
                "pingpong_rate <= 0.05 under adapted E2SM-RC a3-Offset",
                "All PolicyGateEngine checks pass (StaticHygiene, ControlPlane, RfKpiSafety)",
            ],
            "risk_level": "medium",
        }
    if scenario == "o1_e3_prb_blanking":
        return {
            "files": [
                "src/continuum6g/o1/cas_writer.py",
                "src/continuum6g/e3/prb_blanking_dapp.py",
            ],
            "interfaces": [
                "O-RAN WG10 O1 NETCONF/YANG (tx-id, if-match CAS)",
                "O-RAN WG2 Non-RT RIC Priority Lease Arbitration",
                "O-RAN E3AP / dApp Sub-10ms Widening-Only PRB Blanking Mask",
            ],
            "criteria": [
                "q1_applied == True: O1 rApp update applies cleanly under if-match CAS",
                "q2_survived == True: E3 dApp PRB blanking lease survives concurrent O1/backhaul stall",
                "q3_kpi_verified == True: calibrated RSRP/SINR KPIs meet safety thresholds",
            ],
            "risk_level": "high",
        }
    if scenario == "o1_if_match_cas":
        return {
            "files": [
                "src/continuum6g/o1/cas_writer.py",
                "src/continuum6g/o1/netconf_datastore.py",
            ],
            "interfaces": [
                "O-RAN WG10 O1 NETCONF/YANG",
                "IETF RFC 6241 <edit-config> / <commit>",
            ],
            "criteria": [
                "q1_applied == True and stale_rejected == True under if-match CAS",
                "ControlPlaneGate verifies tx_id provenance and CAS enforcement",
            ],
            "risk_level": "high",
        }
    if scenario == "e3_prb_mask_monotonic":
        return {
            "files": [
                "src/continuum6g/e3/prb_blanking_dapp.py",
                "src/continuum6g/wg2/lease_arbitrator.py",
            ],
            "interfaces": [
                "O-RAN E3AP / dApp Control Loop",
                "O-RAN WG2 Priority Lease Arbitration",
            ],
            "criteria": [
                "narrowing_rejected == True and monotonic_preserved == True",
                "effective_prb_mask preserves all active protected PRB bits",
            ],
            "risk_level": "high",
        }
    return {
        "files": [
            "src/continuum6g/control/synthesized_module.py",
        ],
        "interfaces": [
            "O-RAN O1/E2/E3 Control Plane",
        ],
        "criteria": [
            "All substrate checks and PolicyGateEngine invariants pass",
        ],
        "risk_level": "medium",
    }


def _default_diff_for_plan(
    plan: ImplementationPlan,
    scenario: str,
    attempt: int,
    last_failure_class: FailureClass | None,
    last_feedback: str | None,
    author_tier: str,
) -> tuple[PatchArtifact, str]:
    """Deterministic offline patch synthesizer for CI and local verification."""
    diff_sections: list[str] = []
    for rel_path in plan.files_to_modify:
        clean_path = rel_path.lstrip("/")
        diff_sections.append(
            "\n".join(
                [
                    f"diff --git a/{clean_path} b/{clean_path}",
                    f"--- a/{clean_path}",
                    f"+++ b/{clean_path}",
                    "@@ -1,4 +1,10 @@",
                    f"+# continuum-6g synthesized patch for scenario={scenario} attempt={attempt}",
                    "+def apply_verified_control_policy(tx_id: str, active_mask: int, proposed_mask: int) -> int:",
                    "+    if not tx_id:",
                    "+        raise ValueError('tx_id is required for O1/E3 provenance')",
                    "+    # Enforce widening-only monotonic PRB mask union",
                    "+    return active_mask | proposed_mask",
                ]
            )
        )

    diff_text = "\n".join(diff_sections) + "\n"
    diff_digest = sha256_hex(diff_text)
    recovery_note = (
        f" (recovered from {last_failure_class.value}: {last_feedback})"
        if last_failure_class is not None and last_failure_class != FailureClass.NONE
        else ""
    )
    patch = PatchArtifact(
        branch=f"synth/{plan.target_repo}-{scenario}-a{attempt}",
        files_changed=list(plan.files_to_modify),
        diff_summary=(
            f"Deterministic synthesis for {scenario} across {len(plan.files_to_modify)} file(s)"
            f" on attempt {attempt}{recovery_note}"
        ),
        diff_sha256=diff_digest,
        author_tier=author_tier,
    )
    patch.validate()
    return patch, diff_text


class ContinuumOrchestrator:
    """Runs the 6-stage spec-to-code-to-evidence pipeline with SHA-256 provenance."""

    def __init__(
        self,
        kb: HybridKnowledgeBase,
        registry: SubstrateRegistry,
        gate_engine: PolicyGateEngine | None = None,
        router: ModelRouter | None = None,
        code_writer_hook: CodeWriterHook | None = None,
        max_retries: int = 2,
    ) -> None:
        if max_retries < 1:
            raise ValueError(f"max_retries must be >= 1, got {max_retries}")
        self.kb = kb
        self.registry = registry
        self.gate_engine = gate_engine if gate_engine is not None else PolicyGateEngine()
        self.router = router if router is not None else ModelRouter()
        self.code_writer_hook = code_writer_hook
        self.max_retries = int(max_retries)

    def _stage1_spec_analyzer(
        self,
        intent: str,
        substrate: str,
        scenario: str,
        kpi_thresholds: dict[str, float],
        chain: ProvenanceChain,
    ) -> tuple[SpecBrief, list[SearchHit], list[SearchHit]]:
        self.router.select_route("spec_analyzer")
        query = f"{intent} {scenario.replace('_', ' ')}".strip()
        spec_hits = self.kb.search_specs(query, top_k=5)
        run_hits = self.kb.search_runs(query, top_k=3)

        defaults = _scenario_defaults(scenario)
        spec_clauses = _dedupe_non_empty([hit.item_id for hit in spec_hits])
        if not spec_clauses:
            spec_clauses = [f"continuum6g:scenario:{scenario}"]

        invariants: list[str] = []
        interfaces: list[str] = []
        for hit in spec_hits:
            hit_invariants = hit.metadata.get("invariants", [])
            if isinstance(hit_invariants, list):
                invariants.extend(str(item) for item in hit_invariants)
            standard = hit.metadata.get("standard")
            domain = hit.metadata.get("domain")
            if standard and domain:
                interfaces.append(f"{standard} ({domain})")
            elif standard:
                interfaces.append(str(standard))

        interfaces = _dedupe_non_empty(interfaces + list(defaults["interfaces"]))
        invariants = _dedupe_non_empty(invariants)
        if not invariants:
            invariants = [
                "O1/E3 mutations require unique tx_id, if-match CAS, and priority lease checks.",
                "PRB blanking masks must expand monotonically (widening-only bitwise OR).",
            ]

        criteria = list(defaults["criteria"])
        for key, threshold in sorted(kpi_thresholds.items()):
            criteria.append(f"Threshold {key}={threshold}")
        for rhit in run_hits:
            if rhit.metadata.get("verdict") != "PASS":
                fc = rhit.metadata.get("failure_class", "UNKNOWN")
                criteria.append(f"Guard against historical {fc} seen in {rhit.item_id}")
        criteria = _dedupe_non_empty(criteria)

        spec_brief = SpecBrief(
            intent=intent,
            spec_clauses=spec_clauses,
            target_interfaces=interfaces,
            invariants=invariants,
            acceptance_criteria=criteria,
        )
        spec_brief.validate()

        tokens_est = max(250, 80 * len(spec_clauses) + 40 * len(invariants))
        self.router.record_usage("spec_analyzer", tokens=tokens_est, failed=False)
        chain.append("SpecAnalyzer", spec_brief.to_dict())
        return spec_brief, spec_hits, run_hits

    def _stage2_code_analyzer(
        self,
        target_repo: str,
        substrate: str,
        scenario: str,
        spec_brief: SpecBrief,
        run_hits: list[SearchHit],
        chain: ProvenanceChain,
    ) -> ImplementationPlan:
        self.router.select_route("code_analyzer")
        defaults = _scenario_defaults(scenario)

        # Peek target synthesis tier without tripping budget/circuit prematurely.
        writer_tier = "local" if self.router.prefer_local else "fast"
        has_past_failures = any(h.metadata.get("verdict") != "PASS" for h in run_hits)
        risk_level = "high" if has_past_failures else str(defaults["risk_level"])

        test_matrix = _dedupe_non_empty(
            [
                f"substrate:{substrate}:{scenario}",
                "gate:static_hygiene",
                "gate:control_plane",
                "gate:rf_kpi_safety",
            ]
        )

        plan = ImplementationPlan(
            target_repo=target_repo,
            files_to_modify=list(defaults["files"]),
            test_matrix=test_matrix,
            risk_level=risk_level,
            estimated_tier=writer_tier,
        )
        plan.validate()

        tokens_est = max(300, 60 * len(spec_brief.invariants) + 50 * len(plan.files_to_modify))
        self.router.record_usage("code_analyzer", tokens=tokens_est, failed=False)
        chain.append("CodeAnalyzer", plan.to_dict())
        return plan

    def _stage3_code_writer(
        self,
        plan: ImplementationPlan,
        scenario: str,
        attempt: int,
        last_failure_class: FailureClass | None,
        last_feedback: str | None,
        chain: ProvenanceChain,
    ) -> tuple[PatchArtifact, str]:
        route = self.router.select_route("code_writer")
        if self.code_writer_hook is not None:
            patch, diff_text = self.code_writer_hook(
                plan,
                attempt,
                last_failure_class,
                last_feedback,
            )
            patch.validate()
        else:
            patch, diff_text = _default_diff_for_plan(
                plan=plan,
                scenario=scenario,
                attempt=attempt,
                last_failure_class=last_failure_class,
                last_feedback=last_feedback,
                author_tier=route.tier.value,
            )

        chain.append("CodeWriter", patch.to_dict())
        return patch, diff_text

    def _build_gate_inputs(
        self,
        run_id: str,
        attempt: int,
        params: dict[str, Any],
        sub_result: SubstrateResult,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        metrics = sub_result.metrics

        tx_id = (
            metrics.get("committed_tx_id")
            or params.get("tx_id")
            or f"tx-{run_id}-a{attempt}"
        )

        if "stale_rejected" in metrics:
            if_match_enforced = bool(
                metrics.get("stale_rejected", False) and metrics.get("q1_applied", False)
            )
        elif "q1_applied" in metrics:
            if_match_enforced = bool(
                metrics.get("q1_applied", False) and params.get("if_match_enforced", True)
            )
        else:
            if_match_enforced = bool(params.get("if_match_enforced", True))

        if "narrowing_rejected" in metrics:
            lease_priority_respected = bool(
                metrics.get("narrowing_rejected", False)
                and metrics.get("monotonic_preserved", False)
            )
        elif "q2_survived" in metrics:
            lease_priority_respected = bool(
                metrics.get("q2_survived", False)
                and params.get("lease_priority_respected", True)
            )
        else:
            lease_priority_respected = bool(params.get("lease_priority_respected", True))

        control_plane_evidence: dict[str, Any] = {
            "tx_id": tx_id,
            "if_match_enforced": if_match_enforced,
            "lease_priority_respected": lease_priority_respected,
        }

        if "active_prb_mask" in metrics and (
            "effective_prb_mask" in metrics or "proposed_prb_mask" in metrics
        ):
            active_raw = metrics["active_prb_mask"]
            proposed_raw = metrics.get("effective_prb_mask", metrics.get("proposed_prb_mask"))
            control_plane_evidence["active_prb_mask"] = _parse_prb_mask_int(active_raw)
            control_plane_evidence["proposed_prb_mask"] = _parse_prb_mask_int(proposed_raw)

        rf_metrics: dict[str, Any] = {}
        if "rsrp_dbm" in metrics:
            rf_metrics["rsrp_dbm"] = metrics["rsrp_dbm"]
        elif "mean_rsrp_dbm" in metrics:
            rf_metrics["rsrp_dbm"] = metrics["mean_rsrp_dbm"]

        if "sinr_db" in metrics:
            rf_metrics["sinr_db"] = metrics["sinr_db"]
        elif "mean_sinr_db" in metrics:
            rf_metrics["sinr_db"] = metrics["mean_sinr_db"]

        if "pingpong_rate" in metrics:
            rf_metrics["pingpong_rate"] = metrics["pingpong_rate"]
        if "cho_success_rate" in metrics:
            rf_metrics["cho_success_rate"] = metrics["cho_success_rate"]

        extra_rf = params.get("rf_metrics")
        if isinstance(extra_rf, dict):
            rf_metrics.update(extra_rf)

        return control_plane_evidence, rf_metrics

    @staticmethod
    def _classify_substrate_failure(sub_result: SubstrateResult) -> FailureClass:
        reason = (sub_result.failure_reason or "").lower()
        if sub_result.substrate_name == "digital_twin" or any(
            tok in reason for tok in ("rsrp", "sinr", "pingpong", "cho", "q3")
        ):
            return FailureClass.RF_REGRESSION
        if sub_result.substrate_name == "protocol_sim" or any(
            tok in reason for tok in ("cas", "if-match", "txid", "lease", "prb", "protocol")
        ):
            return FailureClass.WIRE_FAIL
        return FailureClass.BUILD_FAIL

    def _stage4_test_runner(
        self,
        run_id: str,
        attempt: int,
        adapter: SubstrateAdapter,
        scenario: str,
        params: dict[str, Any],
        kpi_thresholds: dict[str, float],
        seed: int,
        patch: PatchArtifact,
        diff_text: str,
        chain: ProvenanceChain,
    ) -> tuple[TestArtifact, list[GateResult], str | None]:
        manifest = ExperimentManifest(
            experiment_id=f"{run_id}-attempt-{attempt}",
            scenario=scenario,
            parameters=dict(params),
            kpi_thresholds=dict(kpi_thresholds),
            seed=seed,
        )
        sub_result = adapter.run(manifest)
        control_plane_evidence, rf_metrics = self._build_gate_inputs(
            run_id=run_id,
            attempt=attempt,
            params=params,
            sub_result=sub_result,
        )

        # For pure control-plane protocol simulation or HIL dry-run preflight with no RF
        # measurements emitted, evaluate static hygiene + control-plane gates without
        # requiring synthetic RF KPIs unless RF metrics were provided.
        is_non_rf_mode = (
            not rf_metrics
            and (
                sub_result.substrate_name == "protocol_sim"
                or (
                    sub_result.substrate_name == "hil_ota"
                    and sub_result.metrics.get("mode") == "dry_run"
                )
            )
        )
        if is_non_rf_mode:
            effective_engine = PolicyGateEngine(
                static_gate=self.gate_engine.static_gate,
                control_plane_gate=self.gate_engine.control_plane_gate,
                rf_kpi_gate=None,
            )
            gates_passed, gate_results, gate_fc = effective_engine.evaluate(
                diff_text=diff_text,
                control_plane_evidence=control_plane_evidence,
                rf_metrics=None,
            )
        else:
            gates_passed, gate_results, gate_fc = self.gate_engine.evaluate(
                diff_text=diff_text,
                control_plane_evidence=control_plane_evidence,
                rf_metrics=rf_metrics,
            )

        # Verify PatchArtifact diff_sha256 matches actual diff_text digest if non-empty.
        digest_mismatch = bool(diff_text) and patch.diff_sha256 != sha256_hex(diff_text)
        if digest_mismatch:
            gate_results.append(
                GateResult(
                    gate_name="patch_digest_integrity",
                    passed=False,
                    failure_class=FailureClass.POLICY_BLOCKED,
                    reasons=["PatchArtifact.diff_sha256 does not match SHA-256 of diff_text"],
                    details={"expected_sha256": sha256_hex(diff_text), "got": patch.diff_sha256},
                )
            )
            gates_passed = False
            if gate_fc == FailureClass.NONE:
                gate_fc = FailureClass.POLICY_BLOCKED

        passed = bool(sub_result.passed and gates_passed)
        if passed:
            failure_class = FailureClass.NONE
        elif not gates_passed and gate_fc != FailureClass.NONE:
            failure_class = gate_fc
        else:
            failure_class = self._classify_substrate_failure(sub_result)

        failed_reasons: list[str] = []
        if sub_result.failure_reason:
            failed_reasons.append(f"substrate: {sub_result.failure_reason}")
        for gr in gate_results:
            if not gr.passed:
                failed_reasons.append(f"gate[{gr.gate_name}]: {'; '.join(gr.reasons)}")

        log_parts = [sub_result.raw_log] if sub_result.raw_log else []
        if failed_reasons:
            log_parts.append("FAILED: " + " | ".join(failed_reasons))
        raw_log_excerpt = "\n".join(log_parts)[:2000]

        merged_metrics = dict(sub_result.metrics)
        merged_metrics["attempt"] = attempt
        merged_metrics["gate_results"] = [gr.to_dict() for gr in gate_results]

        test_artifact = TestArtifact(
            substrate=sub_result.substrate_name,
            passed=passed,
            exit_code=0 if passed else 1,
            metrics=merged_metrics,
            failure_class=failure_class,
            raw_log_excerpt=raw_log_excerpt,
        )
        test_artifact.validate()

        tokens_est = max(200, len(diff_text) // 4 + 150)
        self.router.record_usage("code_writer", tokens=tokens_est, failed=not passed)
        chain.append("TestRunner", test_artifact.to_dict())

        feedback = "; ".join(failed_reasons) if failed_reasons else None
        return test_artifact, gate_results, feedback

    def _stage5_analyzer(
        self,
        scenario: str,
        attempts: int,
        test_artifact: TestArtifact,
        gate_results: list[GateResult],
        chain: ProvenanceChain,
    ) -> EvidenceScorecard:
        self.router.select_route("analyzer")
        metrics = test_artifact.metrics
        gate_by_name = {gr.gate_name: gr for gr in gate_results}

        cp_passed = gate_by_name["control_plane"].passed if "control_plane" in gate_by_name else True
        rf_passed = gate_by_name["rf_kpi_safety"].passed if "rf_kpi_safety" in gate_by_name else True
        static_passed = gate_by_name["static_hygiene"].passed if "static_hygiene" in gate_by_name else True

        if "q1_applied" in metrics:
            q1_applied = bool(metrics["q1_applied"]) and static_passed
        else:
            q1_applied = bool(static_passed and test_artifact.passed)

        if "q2_survived" in metrics:
            q2_survived = bool(metrics["q2_survived"]) and cp_passed
        elif "monotonic_preserved" in metrics:
            q2_survived = bool(metrics["monotonic_preserved"]) and cp_passed
        else:
            q2_survived = bool(cp_passed and test_artifact.passed)

        if "q3_kpi_verified" in metrics:
            q3_kpi_verified = bool(metrics["q3_kpi_verified"]) and rf_passed
        else:
            q3_kpi_verified = bool(rf_passed and test_artifact.passed)

        if test_artifact.passed and q1_applied and q2_survived and q3_kpi_verified:
            verdict = "PASS"
        elif test_artifact.failure_class == FailureClass.POLICY_BLOCKED:
            verdict = "ESCALATE"
        else:
            verdict = "FAIL"

        kpi_summary: dict[str, Any] = {
            "scenario": scenario,
            "substrate": test_artifact.substrate,
            "attempts": attempts,
            "failure_class": test_artifact.failure_class.value,
        }
        for key in (
            "cho_success_count",
            "total_trials",
            "cho_success_rate",
            "baseline_pingpong_rate",
            "pingpong_rate",
            "mean_rsrp_dbm",
            "mean_sinr_db",
            "effective_prb_mask",
            "committed_tx_id",
            "q1_applied",
            "q2_survived",
            "q3_kpi_verified",
            "mode",
            "readiness",
        ):
            if key in metrics:
                kpi_summary[key] = metrics[key]

        recommendations: list[str] = []
        if verdict == "PASS":
            if attempts > 1:
                recommendations.append(
                    f"Self-healing retry loop recovered and passed on attempt {attempts}."
                )
            recommendations.append(
                f"Scenario '{scenario}' verified Q1/Q2/Q3 on substrate '{test_artifact.substrate}'; "
                "eligible for promotion to HIL/OTA verification."
            )
        else:
            recommendations.append(
                f"Blocked with failure_class={test_artifact.failure_class.value} after {attempts} attempt(s)."
            )
            if test_artifact.raw_log_excerpt:
                recommendations.append(
                    f"Inspect log excerpt: {test_artifact.raw_log_excerpt.splitlines()[-1]}"
                )

        scorecard = EvidenceScorecard(
            q1_applied=q1_applied,
            q2_survived=q2_survived,
            q3_kpi_verified=q3_kpi_verified,
            kpi_summary=kpi_summary,
            verdict=verdict,
            recommendations=recommendations,
        )
        scorecard.validate()

        self.router.record_usage("analyzer", tokens=240, failed=False)
        chain.append("Analyzer", scorecard.to_dict())
        return scorecard

    def _stage6_ingest(
        self,
        run_id: str,
        intent: str,
        scenario: str,
        attempts: int,
        spec_brief: SpecBrief,
        plan: ImplementationPlan,
        patch: PatchArtifact,
        test_artifact: TestArtifact,
        scorecard: EvidenceScorecard,
        chain: ProvenanceChain,
    ) -> IngestRecord:
        lessons = [
            (
                f"Run {run_id} ({scenario} on {test_artifact.substrate}) finished with "
                f"verdict={scorecard.verdict} in {attempts} attempt(s)."
            ),
        ]
        if attempts > 1 and scorecard.verdict == "PASS":
            lessons.append(
                f"Self-healing retry loop recovered on attempt {attempts} after initial failure."
            )
        if scorecard.verdict != "PASS":
            lessons.append(
                f"Failure class={test_artifact.failure_class.value}; review gate and substrate logs."
            )
        else:
            lessons.append(
                f"Q1={scorecard.q1_applied}, Q2={scorecard.q2_survived}, Q3={scorecard.q3_kpi_verified} verified."
            )

        ingest_record = IngestRecord(
            run_id=run_id,
            status="ingested" if scorecard.verdict == "PASS" else "ingested_failure",
            chain_root_sha256=chain.root_sha256 or "",
            lessons_learned=lessons,
        )
        ingest_record.validate()
        chain.append("Ingest", ingest_record.to_dict())

        verified, verify_msg = chain.verify()
        if not verified:
            raise RuntimeError(f"Provenance chain integrity check failed: {verify_msg}")

        self.kb.ingest_run(
            run_id=run_id,
            intent=intent,
            verdict=scorecard.verdict,
            failure_class=test_artifact.failure_class.value,
            summary="; ".join(lessons),
            artifacts={
                "spec_brief": spec_brief.to_dict(),
                "plan": plan.to_dict(),
                "patch": patch.to_dict(),
                "test_artifact": test_artifact.to_dict(),
                "scorecard": scorecard.to_dict(),
                "ingest_record": ingest_record.to_dict(),
                "provenance_chain": chain.to_dict(),
            },
            chain_sha256=chain.head_sha256 or "",
        )
        return ingest_record

    def run(
        self,
        intent: str,
        target_repo: str = "continuum-6g",
        substrate: str = "digital_twin",
        scenario: str = "cho_anti_pingpong_sweep",
        parameters: dict[str, Any] | None = None,
        kpi_thresholds: dict[str, float] | None = None,
        seed: int = 42,
    ) -> PipelineResult:
        """Execute all 6 verifiable pipeline stages and ingest the run into the KB."""
        if not isinstance(intent, str) or not intent.strip():
            raise ValueError("intent must be a non-empty string")

        adapter = self.registry.get(substrate)
        params = dict(parameters) if parameters is not None else {}
        thresholds = dict(kpi_thresholds) if kpi_thresholds is not None else {}

        run_id = f"run-{uuid.uuid4().hex[:12]}"
        chain = ProvenanceChain()

        # Stage 1: SpecAnalyzer
        spec_brief, _spec_hits, run_hits = self._stage1_spec_analyzer(
            intent=intent,
            substrate=substrate,
            scenario=scenario,
            kpi_thresholds=thresholds,
            chain=chain,
        )

        # Stage 2: CodeAnalyzer
        plan = self._stage2_code_analyzer(
            target_repo=target_repo,
            substrate=substrate,
            scenario=scenario,
            spec_brief=spec_brief,
            run_hits=run_hits,
            chain=chain,
        )

        # Stage 3 & Stage 4: CodeWriter <-> TestRunner self-healing retry loop
        last_failure_class: FailureClass | None = None
        last_feedback: str | None = None
        patch: PatchArtifact | None = None
        test_artifact: TestArtifact | None = None
        gate_results: list[GateResult] = []
        attempts = 0

        for attempt in range(1, self.max_retries + 1):
            attempts = attempt
            patch, diff_text = self._stage3_code_writer(
                plan=plan,
                scenario=scenario,
                attempt=attempt,
                last_failure_class=last_failure_class,
                last_feedback=last_feedback,
                chain=chain,
            )
            test_artifact, gate_results, feedback = self._stage4_test_runner(
                run_id=run_id,
                attempt=attempt,
                adapter=adapter,
                scenario=scenario,
                params=params,
                kpi_thresholds=thresholds,
                seed=seed,
                patch=patch,
                diff_text=diff_text,
                chain=chain,
            )
            if test_artifact.passed:
                break
            last_failure_class = test_artifact.failure_class
            last_feedback = feedback

        assert patch is not None and test_artifact is not None

        # Stage 5: Analyzer
        scorecard = self._stage5_analyzer(
            scenario=scenario,
            attempts=attempts,
            test_artifact=test_artifact,
            gate_results=gate_results,
            chain=chain,
        )

        # Stage 6: Ingest
        ingest_record = self._stage6_ingest(
            run_id=run_id,
            intent=intent,
            scenario=scenario,
            attempts=attempts,
            spec_brief=spec_brief,
            plan=plan,
            patch=patch,
            test_artifact=test_artifact,
            scorecard=scorecard,
            chain=chain,
        )

        return PipelineResult(
            run_id=run_id,
            intent=intent,
            verdict=scorecard.verdict,
            attempts=attempts,
            spec_brief=spec_brief,
            plan=plan,
            patch=patch,
            test_artifact=test_artifact,
            scorecard=scorecard,
            ingest_record=ingest_record,
            provenance_chain=chain,
            router_summary=self.router.summary(),
        )
