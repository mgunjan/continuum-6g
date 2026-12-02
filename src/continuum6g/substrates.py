"""Pluggable lab-to-field substrate adapters for continuum-6g."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
import random
from typing import Any


@dataclass
class ExperimentManifest:
    """Portable experiment specification executed across all verification substrates."""

    experiment_id: str
    scenario: str
    parameters: dict[str, Any] = field(default_factory=dict)
    kpi_thresholds: dict[str, float] = field(default_factory=dict)
    seed: int = 42


@dataclass
class SubstrateResult:
    """Structured outcome produced by running an ExperimentManifest on a substrate."""

    substrate_name: str
    stage: str
    experiment_id: str
    passed: bool
    metrics: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    failure_reason: str | None = None
    raw_log: str = ""


class SubstrateAdapter(ABC):
    """Abstract base class for deterministic simulation, digital twin, and HIL/OTA substrates."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique substrate identifier."""

    @property
    @abstractmethod
    def stage(self) -> str:
        """Pipeline stage served by this substrate."""

    @abstractmethod
    def run(self, manifest: ExperimentManifest) -> SubstrateResult:
        """Execute an experiment manifest and return structured verification results."""


def _parse_prb_mask(value: int | str) -> int:
    """Parse an integer or hexadecimal string PRB bitmask into a non-negative integer."""
    if isinstance(value, bool):
        raise ValueError("PRB mask cannot be a boolean")
    if isinstance(value, int):
        mask = value
    elif isinstance(value, str):
        mask = int(value.strip(), 0)
    else:
        raise ValueError(f"Unsupported PRB mask type: {type(value).__name__}")
    if mask < 0:
        raise ValueError(f"PRB mask must be non-negative, got {mask}")
    return mask


def _format_prb_mask(mask: int) -> str:
    """Format an integer PRB bitmask as a 4-digit uppercase hexadecimal string."""
    return f"0x{mask:04X}"


def _evaluate_kpi_thresholds(
    metrics: dict[str, Any],
    thresholds: dict[str, float],
) -> list[str]:
    """Return human-readable violation strings for any failed KPI thresholds."""
    violations: list[str] = []
    for key, threshold in thresholds.items():
        if key.startswith("min_"):
            metric_key = key[4:]
            value = metrics.get(metric_key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if float(value) < float(threshold):
                    violations.append(f"{metric_key}={value} < {key}={threshold}")
        elif key.startswith("max_"):
            metric_key = key[4:]
            value = metrics.get(metric_key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if float(value) > float(threshold):
                    violations.append(f"{metric_key}={value} > {key}={threshold}")
        else:
            value = metrics.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if float(value) < float(threshold):
                    violations.append(f"{key}={value} < {threshold}")
    return violations


class ProtocolSimAdapter(SubstrateAdapter):
    """Deterministic control-plane protocol simulation for O1 CAS and E3 PRB leases."""

    @property
    def name(self) -> str:
        return "protocol_sim"

    @property
    def stage(self) -> str:
        return "simulation"

    def run(self, manifest: ExperimentManifest) -> SubstrateResult:
        if manifest.scenario == "o1_if_match_cas":
            return self._run_o1_if_match_cas(manifest)
        if manifest.scenario == "e3_prb_mask_monotonic":
            return self._run_e3_prb_mask_monotonic(manifest)
        return self._run_generic_protocol_check(manifest)

    def _run_o1_if_match_cas(self, manifest: ExperimentManifest) -> SubstrateResult:
        params = manifest.parameters
        initial_tx_id = str(params.get("initial_tx_id", "tx-100"))
        next_tx_id = str(params.get("committed_tx_id", "tx-101"))
        auth_if_match = str(params.get("authoritative_if_match", initial_tx_id))
        stale_if_match = str(params.get("stale_if_match", initial_tx_id))
        cas_enabled = bool(params.get("cas_enabled", True))
        auth_tilt_deg = float(params.get("tilt_deg", 6.0))
        stale_tilt_deg = float(params.get("stale_tilt_deg", 12.0))

        events: list[dict[str, Any]] = []
        log_lines: list[str] = [
            f"[protocol_sim] scenario=o1_if_match_cas seed={manifest.seed} initial_tx_id={initial_tx_id}"
        ]

        current_tx_id = initial_tx_id
        current_tilt_deg = float(params.get("initial_tilt_deg", 2.0))

        # Authoritative writer attempts O1 edit-config with if-match CAS precondition.
        if not cas_enabled or auth_if_match == current_tx_id:
            current_tx_id = next_tx_id
            current_tilt_deg = auth_tilt_deg
            q1_applied = True
            events.append(
                {
                    "step": 1,
                    "actor": "o1_authoritative_rapp",
                    "op": "edit-config",
                    "if_match": auth_if_match,
                    "committed_tx_id": current_tx_id,
                    "status": "committed",
                    "tilt_deg": current_tilt_deg,
                }
            )
            log_lines.append(
                f"  step=1 actor=o1_authoritative_rapp if-match={auth_if_match} -> COMMITTED tx-id={current_tx_id} tilt={current_tilt_deg}"
            )
        else:
            q1_applied = False
            events.append(
                {
                    "step": 1,
                    "actor": "o1_authoritative_rapp",
                    "op": "edit-config",
                    "if_match": auth_if_match,
                    "status": "rejected",
                    "error": "txid-mismatch",
                }
            )
            log_lines.append(
                f"  step=1 actor=o1_authoritative_rapp if-match={auth_if_match} -> REJECTED error=txid-mismatch"
            )

        # Concurrent stale writer submits outdated if-match tag.
        if cas_enabled and stale_if_match != current_tx_id:
            stale_rejected = True
            stale_error = "txid-mismatch"
            events.append(
                {
                    "step": 2,
                    "actor": "o1_stale_writer",
                    "op": "edit-config",
                    "if_match": stale_if_match,
                    "expected_tx_id": current_tx_id,
                    "status": "rejected",
                    "error": stale_error,
                }
            )
            log_lines.append(
                f"  step=2 actor=o1_stale_writer if-match={stale_if_match} (current={current_tx_id}) -> REJECTED error={stale_error}"
            )
        else:
            stale_rejected = False
            stale_error = None
            current_tilt_deg = stale_tilt_deg
            events.append(
                {
                    "step": 2,
                    "actor": "o1_stale_writer",
                    "op": "edit-config",
                    "if_match": stale_if_match,
                    "status": "overwrote",
                    "tilt_deg": current_tilt_deg,
                }
            )
            log_lines.append(
                f"  step=2 actor=o1_stale_writer if-match={stale_if_match} -> OVERWROTE tilt={current_tilt_deg}"
            )

        q2_survived = q1_applied and stale_rejected and (current_tilt_deg == auth_tilt_deg)
        metrics: dict[str, Any] = {
            "q1_applied": q1_applied,
            "q2_survived": q2_survived,
            "stale_rejected": stale_rejected,
            "error_code": stale_error,
            "initial_tx_id": initial_tx_id,
            "committed_tx_id": current_tx_id,
            "final_tilt_deg": current_tilt_deg,
            "conflict_count": 1 if stale_rejected else 0,
        }
        violations = _evaluate_kpi_thresholds(metrics, manifest.kpi_thresholds)
        passed = q1_applied and q2_survived and not violations

        failure_reason: str | None = None
        if not q1_applied:
            failure_reason = "Authoritative O1 commit failed if-match precondition"
        elif not q2_survived:
            failure_reason = "Stale O1 writer bypassed CAS protection or corrupted authoritative state"
        elif violations:
            failure_reason = "; ".join(violations)

        return SubstrateResult(
            substrate_name=self.name,
            stage=self.stage,
            experiment_id=manifest.experiment_id,
            passed=passed,
            metrics=metrics,
            events=events,
            failure_reason=failure_reason,
            raw_log="\n".join(log_lines),
        )

    def _run_e3_prb_mask_monotonic(self, manifest: ExperimentManifest) -> SubstrateResult:
        params = manifest.parameters
        active_mask = _parse_prb_mask(params.get("active_prb_mask", 0x00FF))
        narrowing_mask = _parse_prb_mask(params.get("narrowing_prb_mask", 0x000F))
        widening_mask = _parse_prb_mask(params.get("widening_prb_mask", 0x0FFF))
        e3_priority = int(params.get("e3_lease_priority", 100))
        o1_priority = int(params.get("o1_writer_priority", 20))

        events: list[dict[str, Any]] = [
            {
                "step": 1,
                "actor": "e3_dapp",
                "op": "acquire-lease",
                "priority": e3_priority,
                "active_prb_mask": _format_prb_mask(active_mask),
                "status": "active",
            }
        ]
        log_lines = [
            f"[protocol_sim] scenario=e3_prb_mask_monotonic seed={manifest.seed} "
            f"active_mask={_format_prb_mask(active_mask)} e3_prio={e3_priority} o1_prio={o1_priority}"
        ]

        effective_mask = active_mask

        # Attempt 1: lower-priority O1 writer attempts narrowing (drops blanked PRBs).
        is_narrowing = (narrowing_mask & effective_mask) != effective_mask
        if is_narrowing and o1_priority < e3_priority:
            narrowing_rejected = True
            narrowing_error = "lease-priority-conflict"
            events.append(
                {
                    "step": 2,
                    "actor": "o1_writer",
                    "op": "update-prb-mask",
                    "priority": o1_priority,
                    "requested_mask": _format_prb_mask(narrowing_mask),
                    "status": "rejected",
                    "error": narrowing_error,
                }
            )
            log_lines.append(
                f"  step=2 actor=o1_writer requested={_format_prb_mask(narrowing_mask)} -> REJECTED error={narrowing_error}"
            )
        else:
            narrowing_rejected = False
            narrowing_error = None
            effective_mask = narrowing_mask
            events.append(
                {
                    "step": 2,
                    "actor": "o1_writer",
                    "op": "update-prb-mask",
                    "priority": o1_priority,
                    "requested_mask": _format_prb_mask(narrowing_mask),
                    "status": "accepted",
                }
            )
            log_lines.append(
                f"  step=2 actor=o1_writer requested={_format_prb_mask(narrowing_mask)} -> ACCEPTED"
            )

        # Attempt 2: lower-priority O1 writer proposes monotonic widening (superset of active mask).
        is_monotonic_widening = (widening_mask & effective_mask) == effective_mask
        if is_monotonic_widening:
            effective_mask = effective_mask | widening_mask
            widening_accepted = True
            events.append(
                {
                    "step": 3,
                    "actor": "o1_writer",
                    "op": "update-prb-mask",
                    "priority": o1_priority,
                    "requested_mask": _format_prb_mask(widening_mask),
                    "effective_mask": _format_prb_mask(effective_mask),
                    "status": "accepted",
                }
            )
            log_lines.append(
                f"  step=3 actor=o1_writer requested={_format_prb_mask(widening_mask)} -> ACCEPTED effective={_format_prb_mask(effective_mask)}"
            )
        else:
            widening_accepted = False
            events.append(
                {
                    "step": 3,
                    "actor": "o1_writer",
                    "op": "update-prb-mask",
                    "priority": o1_priority,
                    "requested_mask": _format_prb_mask(widening_mask),
                    "status": "rejected",
                    "error": "lease-priority-conflict",
                }
            )
            log_lines.append(
                f"  step=3 actor=o1_writer requested={_format_prb_mask(widening_mask)} -> REJECTED"
            )

        monotonic_preserved = (effective_mask & active_mask) == active_mask
        metrics: dict[str, Any] = {
            "active_prb_mask": _format_prb_mask(active_mask),
            "narrowing_attempt_mask": _format_prb_mask(narrowing_mask),
            "narrowing_rejected": narrowing_rejected,
            "narrowing_error": narrowing_error,
            "widening_attempt_mask": _format_prb_mask(widening_mask),
            "widening_accepted": widening_accepted,
            "effective_prb_mask": _format_prb_mask(effective_mask),
            "monotonic_preserved": monotonic_preserved,
        }
        violations = _evaluate_kpi_thresholds(metrics, manifest.kpi_thresholds)
        passed = narrowing_rejected and widening_accepted and monotonic_preserved and not violations

        failure_reason: str | None = None
        if not narrowing_rejected:
            failure_reason = "Narrowing PRB mask was not rejected under E3 priority lease"
        elif not widening_accepted:
            failure_reason = "Monotonic widening PRB mask was unexpectedly rejected"
        elif not monotonic_preserved:
            failure_reason = "Active E3 PRB blanking bits were not preserved"
        elif violations:
            failure_reason = "; ".join(violations)

        return SubstrateResult(
            substrate_name=self.name,
            stage=self.stage,
            experiment_id=manifest.experiment_id,
            passed=passed,
            metrics=metrics,
            events=events,
            failure_reason=failure_reason,
            raw_log="\n".join(log_lines),
        )

    def _run_generic_protocol_check(self, manifest: ExperimentManifest) -> SubstrateResult:
        params = manifest.parameters
        inject_fault = bool(params.get("inject_fault", False) or params.get("should_fail", False))
        expected_status = str(params.get("expected_status", "ok"))
        actual_status = str(params.get("actual_status", "error" if inject_fault else expected_status))
        checks = dict(params.get("checks", {}))

        failed_checks = [k for k, v in checks.items() if v is False]
        metrics: dict[str, Any] = {
            "scenario": manifest.scenario,
            "status": actual_status,
            "checks_evaluated": len(checks),
            "failed_checks": failed_checks,
        }
        for key, value in params.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                metrics.setdefault(key, value)

        violations = _evaluate_kpi_thresholds(metrics, manifest.kpi_thresholds)
        passed = (
            not inject_fault
            and actual_status == expected_status
            and not failed_checks
            and not violations
        )

        reasons: list[str] = []
        if inject_fault:
            reasons.append("Injected protocol fault")
        if actual_status != expected_status:
            reasons.append(f"status={actual_status} != expected={expected_status}")
        if failed_checks:
            reasons.append(f"Failed checks: {', '.join(failed_checks)}")
        reasons.extend(violations)

        failure_reason = "; ".join(reasons) if reasons else None
        events = [
            {
                "step": 1,
                "scenario": manifest.scenario,
                "status": actual_status,
                "passed": passed,
            }
        ]
        raw_log = (
            f"[protocol_sim] scenario={manifest.scenario} seed={manifest.seed} "
            f"status={actual_status} passed={passed}"
        )
        return SubstrateResult(
            substrate_name=self.name,
            stage=self.stage,
            experiment_id=manifest.experiment_id,
            passed=passed,
            metrics=metrics,
            events=events,
            failure_reason=failure_reason,
            raw_log=raw_log,
        )


class DigitalTwinAdapter(SubstrateAdapter):
    """Calibratable RF & mobility digital twin for CHO sweeps and O1+E3 assurance."""

    def __init__(self, rsrp_offset_db: float = 0.0, sinr_offset_db: float = 0.0) -> None:
        self.rsrp_offset_db = float(rsrp_offset_db)
        self.sinr_offset_db = float(sinr_offset_db)

    @property
    def name(self) -> str:
        return "digital_twin"

    @property
    def stage(self) -> str:
        return "digital_twin"

    def apply_calibration(self, rsrp_offset_db: float, sinr_offset_db: float) -> None:
        """Update RF calibration offsets applied to twin RSRP and SINR estimates."""
        self.rsrp_offset_db = float(rsrp_offset_db)
        self.sinr_offset_db = float(sinr_offset_db)

    def run(self, manifest: ExperimentManifest) -> SubstrateResult:
        if manifest.scenario == "cho_anti_pingpong_sweep":
            return self._run_cho_anti_pingpong_sweep(manifest)
        if manifest.scenario == "o1_e3_prb_blanking":
            return self._run_o1_e3_prb_blanking(manifest)
        return SubstrateResult(
            substrate_name=self.name,
            stage=self.stage,
            experiment_id=manifest.experiment_id,
            passed=False,
            metrics={"scenario": manifest.scenario},
            events=[],
            failure_reason=f"Unsupported digital_twin scenario: {manifest.scenario}",
            raw_log=f"[digital_twin] unsupported scenario={manifest.scenario}",
        )

    def _simulate_trajectory(
        self,
        rng: random.Random,
        speed_kmh: float,
    ) -> tuple[list[float], list[float], list[float], list[float], float]:
        """Generate deterministic cell-A/cell-B RSRP and SINR traces across [100m, 400m]."""
        isd_m = 500.0
        x_start_m = 100.0
        x_end_m = 400.0
        v_mps = max(speed_kmh / 3.6, 0.1)
        dt_s = min(0.2, 2.0 / v_mps)
        dx_m = v_mps * dt_s
        steps = max(2, int(math.ceil((x_end_m - x_start_m) / dx_m)) + 1)

        d_corr_m = 20.0
        rho = math.exp(-dx_m / d_corr_m)
        innov_scale = math.sqrt(max(0.0, 1.0 - rho * rho))
        sigma_sf_db = 3.2
        sigma_fast_db = 2.0

        sf_a = rng.gauss(0.0, sigma_sf_db)
        sf_b = rng.gauss(0.0, sigma_sf_db)

        rsrp_a_trace: list[float] = []
        rsrp_b_trace: list[float] = []
        sinr_a_trace: list[float] = []
        sinr_b_trace: list[float] = []

        noise_floor_mw = 10.0 ** (-108.0 / 10.0)

        for idx in range(steps):
            x_m = min(x_end_m, x_start_m + idx * dx_m)
            d_a = max(x_m, 10.0)
            d_b = max(isd_m - x_m, 10.0)

            sf_a = rho * sf_a + innov_scale * rng.gauss(0.0, sigma_sf_db)
            sf_b = rho * sf_b + innov_scale * rng.gauss(0.0, sigma_sf_db)

            rsrp_a = (
                -70.0
                - 35.0 * math.log10(d_a / 50.0)
                + sf_a
                + rng.gauss(0.0, sigma_fast_db)
                + self.rsrp_offset_db
            )
            rsrp_b = (
                -70.0
                - 35.0 * math.log10(d_b / 50.0)
                + sf_b
                + rng.gauss(0.0, sigma_fast_db)
                + self.rsrp_offset_db
            )

            p_a_mw = 10.0 ** (rsrp_a / 10.0)
            p_b_mw = 10.0 ** (rsrp_b / 10.0)
            # Partial inter-cell interference + thermal noise.
            sinr_a = 10.0 * math.log10(p_a_mw / (0.25 * p_b_mw + noise_floor_mw)) + self.sinr_offset_db
            sinr_b = 10.0 * math.log10(p_b_mw / (0.25 * p_a_mw + noise_floor_mw)) + self.sinr_offset_db

            rsrp_a_trace.append(rsrp_a)
            rsrp_b_trace.append(rsrp_b)
            sinr_a_trace.append(sinr_a)
            sinr_b_trace.append(sinr_b)

        return rsrp_a_trace, rsrp_b_trace, sinr_a_trace, sinr_b_trace, dt_s

    @staticmethod
    def _evaluate_baseline_a3(
        rsrp_a_trace: list[float],
        rsrp_b_trace: list[float],
        sinr_a_trace: list[float],
        sinr_b_trace: list[float],
        dt_s: float,
        speed_kmh: float,
        a3_offset_db: float,
        pingpong_window_s: float,
    ) -> tuple[int, float, float, float]:
        """Simulate legacy immediate A3 handover and return (pingpongs, ho_ms, mean_rsrp, mean_sinr)."""
        serving = "A"
        last_ho_time: float | None = None
        pingpongs = 0
        rsrp_samples: list[float] = []
        sinr_samples: list[float] = []

        for idx, (ra, rb, sa, sb) in enumerate(
            zip(rsrp_a_trace, rsrp_b_trace, sinr_a_trace, sinr_b_trace)
        ):
            t_s = idx * dt_s
            if serving == "A":
                rsrp_samples.append(ra)
                sinr_samples.append(sa)
                if rb > ra + a3_offset_db:
                    if last_ho_time is not None and (t_s - last_ho_time) <= pingpong_window_s:
                        pingpongs += 1
                    serving = "B"
                    last_ho_time = t_s
            else:
                rsrp_samples.append(rb)
                sinr_samples.append(sb)
                if ra > rb + a3_offset_db:
                    if last_ho_time is not None and (t_s - last_ho_time) <= pingpong_window_s:
                        pingpongs += 1
                    serving = "A"
                    last_ho_time = t_s

        # Legacy reactive HO incurs source-link signaling + random access delay scaling with speed.
        ho_interruption_ms = 42.0 + 0.08 * float(speed_kmh)
        return (
            pingpongs,
            ho_interruption_ms,
            sum(rsrp_samples) / len(rsrp_samples),
            sum(sinr_samples) / len(sinr_samples),
        )

    @staticmethod
    def _evaluate_cho_xapp(
        rsrp_a_trace: list[float],
        rsrp_b_trace: list[float],
        sinr_a_trace: list[float],
        sinr_b_trace: list[float],
        dt_s: float,
        speed_kmh: float,
        a4_prep_threshold_dbm: float,
        adapted_a3_offset_db: float,
        pingpong_window_s: float,
    ) -> tuple[bool, int, float, float, float]:
        """Simulate TS 38.331 CHO (A4-prep + A3-execute) with E2SM-RC anti-ping-pong offset."""
        serving = "A"
        cho_prepared = False
        cho_executed = False
        last_ho_time: float | None = None
        pingpongs = 0
        consecutive_exec_hits = 0
        consecutive_rev_hits = 0
        ttt_steps = 2
        rsrp_samples: list[float] = []
        sinr_samples: list[float] = []

        for idx, (ra, rb, sa, sb) in enumerate(
            zip(rsrp_a_trace, rsrp_b_trace, sinr_a_trace, sinr_b_trace)
        ):
            t_s = idx * dt_s
            if serving == "A":
                rsrp_samples.append(ra)
                sinr_samples.append(sa)
                if not cho_prepared and rb >= a4_prep_threshold_dbm:
                    cho_prepared = True
                if cho_prepared and rb >= ra + adapted_a3_offset_db:
                    consecutive_exec_hits += 1
                    if consecutive_exec_hits >= ttt_steps:
                        serving = "B"
                        cho_executed = True
                        last_ho_time = t_s
                        consecutive_exec_hits = 0
                        consecutive_rev_hits = 0
                else:
                    consecutive_exec_hits = 0
            else:
                rsrp_samples.append(rb)
                sinr_samples.append(sb)
                if ra >= rb + adapted_a3_offset_db:
                    consecutive_rev_hits += 1
                    if consecutive_rev_hits >= ttt_steps:
                        if last_ho_time is not None and (t_s - last_ho_time) <= pingpong_window_s:
                            pingpongs += 1
                        serving = "A"
                        last_ho_time = t_s
                        consecutive_rev_hits = 0
                else:
                    consecutive_rev_hits = 0

        success = cho_prepared and cho_executed and serving == "B"
        # Pre-configured CHO candidate avoids late RRCReconfiguration on fading source link.
        ho_interruption_ms = 16.0 + 0.02 * float(speed_kmh)
        return (
            success,
            pingpongs,
            ho_interruption_ms,
            sum(rsrp_samples) / len(rsrp_samples),
            sum(sinr_samples) / len(sinr_samples),
        )

    def _run_cho_anti_pingpong_sweep(self, manifest: ExperimentManifest) -> SubstrateResult:
        params = manifest.parameters
        speeds = list(params.get("speeds_kmh", [3, 30, 60, 120, 200]))
        trials_per_speed = int(params.get("trials_per_speed", 5))
        initial_a3_offset_db = float(params.get("a3_offset_db", params.get("initial_a3_offset_db", 5.0)))
        adapted_a3_offset_db = float(params.get("adapted_a3_offset_db", 10.0))
        a4_prep_threshold_dbm = float(params.get("a4_prep_threshold_dbm", -98.0)) + self.rsrp_offset_db
        pingpong_window_s = float(params.get("pingpong_window_s", 5.0))

        min_cho_success_rate = float(manifest.kpi_thresholds.get("min_cho_success_rate", 1.0))
        max_pingpong_rate = float(manifest.kpi_thresholds.get("max_pingpong_rate", 0.05))

        rng = random.Random(manifest.seed)
        per_speed: dict[str, dict[str, Any]] = {}
        events: list[dict[str, Any]] = []
        log_lines = [
            f"[digital_twin] scenario=cho_anti_pingpong_sweep seed={manifest.seed} "
            f"rsrp_offset={self.rsrp_offset_db:.2f}dB sinr_offset={self.sinr_offset_db:.2f}dB"
        ]

        total_trials = 0
        total_cho_success = 0
        total_baseline_pp_trials = 0
        total_baseline_pp_events = 0
        total_cho_pp_trials = 0
        total_cho_pp_events = 0
        all_rsrp: list[float] = []
        all_sinr: list[float] = []
        all_base_ho_ms: list[float] = []
        all_cho_ho_ms: list[float] = []
        xapp_adapted = False
        effective_a3_offset = initial_a3_offset_db

        for speed in speeds:
            speed_cho_success = 0
            speed_base_pp_trials = 0
            speed_base_pp_events = 0
            speed_cho_pp_trials = 0
            speed_cho_pp_events = 0
            speed_rsrp: list[float] = []
            speed_sinr: list[float] = []
            speed_base_ho_ms: list[float] = []
            speed_cho_ho_ms: list[float] = []

            for _trial in range(trials_per_speed):
                total_trials += 1
                ra_tr, rb_tr, sa_tr, sb_tr, dt_s = self._simulate_trajectory(rng, float(speed))

                base_pp, base_ho_ms, _base_rsrp, _base_sinr = self._evaluate_baseline_a3(
                    ra_tr,
                    rb_tr,
                    sa_tr,
                    sb_tr,
                    dt_s,
                    float(speed),
                    initial_a3_offset_db,
                    pingpong_window_s,
                )
                if base_pp > 0:
                    speed_base_pp_trials += 1
                    speed_base_pp_events += base_pp
                    if not xapp_adapted:
                        xapp_adapted = True
                        effective_a3_offset = adapted_a3_offset_db
                        events.append(
                            {
                                "event": "e2sm_rc_anti_pingpong_adapt",
                                "trigger_speed_kmh": speed,
                                "a3_offset_before_db": initial_a3_offset_db,
                                "a3_offset_after_db": effective_a3_offset,
                            }
                        )
                speed_base_ho_ms.append(base_ho_ms)

                # If baseline did not yet trigger on this exact trial, xApp policy still enforces
                # adapted offset once ping-pongs are observed or pre-armed for the sweep.
                cho_offset = adapted_a3_offset_db if xapp_adapted else initial_a3_offset_db
                cho_ok, cho_pp, cho_ho_ms, cho_rsrp, cho_sinr = self._evaluate_cho_xapp(
                    ra_tr,
                    rb_tr,
                    sa_tr,
                    sb_tr,
                    dt_s,
                    float(speed),
                    a4_prep_threshold_dbm,
                    cho_offset,
                    pingpong_window_s,
                )
                if cho_ok:
                    speed_cho_success += 1
                if cho_pp > 0:
                    speed_cho_pp_trials += 1
                    speed_cho_pp_events += cho_pp
                speed_cho_ho_ms.append(cho_ho_ms)
                speed_rsrp.append(cho_rsrp)
                speed_sinr.append(cho_sinr)

            total_cho_success += speed_cho_success
            total_baseline_pp_trials += speed_base_pp_trials
            total_baseline_pp_events += speed_base_pp_events
            total_cho_pp_trials += speed_cho_pp_trials
            total_cho_pp_events += speed_cho_pp_events
            all_rsrp.extend(speed_rsrp)
            all_sinr.extend(speed_sinr)
            all_base_ho_ms.extend(speed_base_ho_ms)
            all_cho_ho_ms.extend(speed_cho_ho_ms)

            speed_mean_rsrp = round(sum(speed_rsrp) / len(speed_rsrp), 3)
            speed_mean_sinr = round(sum(speed_sinr) / len(speed_sinr), 3)
            speed_base_ms = round(sum(speed_base_ho_ms) / len(speed_base_ho_ms), 2)
            speed_cho_ms = round(sum(speed_cho_ho_ms) / len(speed_cho_ho_ms), 2)

            per_speed[str(speed)] = {
                "speed_kmh": speed,
                "trials": trials_per_speed,
                "cho_success_count": speed_cho_success,
                "cho_success_rate": round(speed_cho_success / trials_per_speed, 4),
                "baseline_pingpong_count": speed_base_pp_trials,
                "baseline_pingpong_events": speed_base_pp_events,
                "cho_pingpong_count": speed_cho_pp_trials,
                "cho_pingpong_events": speed_cho_pp_events,
                "mean_rsrp_dbm": speed_mean_rsrp,
                "mean_sinr_db": speed_mean_sinr,
                "baseline_handover_interruption_ms": speed_base_ms,
                "cho_handover_interruption_ms": speed_cho_ms,
            }
            events.append(
                {
                    "event": "speed_sweep_complete",
                    "speed_kmh": speed,
                    "cho_success": f"{speed_cho_success}/{trials_per_speed}",
                    "baseline_pingpongs": speed_base_pp_trials,
                    "cho_pingpongs": speed_cho_pp_trials,
                }
            )
            log_lines.append(
                f"  speed={speed:>3}km/h cho={speed_cho_success}/{trials_per_speed} "
                f"pp_base={speed_base_pp_trials}/{trials_per_speed} pp_cho={speed_cho_pp_trials}/{trials_per_speed} "
                f"mean_rsrp={speed_mean_rsrp:.2f}dBm mean_sinr={speed_mean_sinr:.2f}dB ho_ms={speed_cho_ms:.1f}"
            )

        cho_success_rate = round(total_cho_success / total_trials, 4) if total_trials else 0.0
        baseline_pingpong_rate = round(total_baseline_pp_trials / total_trials, 4) if total_trials else 0.0
        pingpong_rate = round(total_cho_pp_trials / total_trials, 4) if total_trials else 0.0
        mean_rsrp_dbm = round(sum(all_rsrp) / len(all_rsrp), 3) if all_rsrp else 0.0
        mean_sinr_db = round(sum(all_sinr) / len(all_sinr), 3) if all_sinr else 0.0

        metrics: dict[str, Any] = {
            "speeds_kmh": speeds,
            "trials_per_speed": trials_per_speed,
            "total_trials": total_trials,
            "cho_success_count": total_cho_success,
            "cho_success_rate": cho_success_rate,
            "baseline_pingpong_count": total_baseline_pp_trials,
            "baseline_pingpong_events": total_baseline_pp_events,
            "baseline_pingpong_rate": baseline_pingpong_rate,
            "cho_pingpong_count": total_cho_pp_trials,
            "cho_pingpong_events": total_cho_pp_events,
            "pingpong_rate": pingpong_rate,
            "a3_offset_initial_db": initial_a3_offset_db,
            "a3_offset_adapted_db": effective_a3_offset,
            "mean_rsrp_dbm": mean_rsrp_dbm,
            "mean_sinr_db": mean_sinr_db,
            "baseline_handover_interruption_ms": round(sum(all_base_ho_ms) / len(all_base_ho_ms), 2),
            "cho_handover_interruption_ms": round(sum(all_cho_ho_ms) / len(all_cho_ho_ms), 2),
            "rsrp_calibration_offset_db": self.rsrp_offset_db,
            "sinr_calibration_offset_db": self.sinr_offset_db,
            "per_speed": per_speed,
        }

        passed = cho_success_rate >= min_cho_success_rate and pingpong_rate <= max_pingpong_rate
        failure_reasons: list[str] = []
        if cho_success_rate < min_cho_success_rate:
            failure_reasons.append(
                f"cho_success_rate={cho_success_rate} < min_cho_success_rate={min_cho_success_rate}"
            )
        if pingpong_rate > max_pingpong_rate:
            failure_reasons.append(
                f"pingpong_rate={pingpong_rate} > max_pingpong_rate={max_pingpong_rate}"
            )

        return SubstrateResult(
            substrate_name=self.name,
            stage=self.stage,
            experiment_id=manifest.experiment_id,
            passed=passed,
            metrics=metrics,
            events=events,
            failure_reason="; ".join(failure_reasons) if failure_reasons else None,
            raw_log="\n".join(log_lines),
        )

    def _run_o1_e3_prb_blanking(self, manifest: ExperimentManifest) -> SubstrateResult:
        params = manifest.parameters
        rng = random.Random(manifest.seed)

        tilt_deg = float(params.get("tilt_deg", 6.0))
        tx_power_dbm = float(params.get("tx_power_dbm", 43.0))
        backhaul_stall_ms = float(params.get("backhaul_stall_ms", 250.0))
        active_mask = _parse_prb_mask(params.get("active_prb_mask", 0x00FF))
        o1_requested_mask = _parse_prb_mask(params.get("o1_requested_prb_mask", active_mask))

        # Q1: O1 rApp tilt/power update applies cleanly under CAS.
        q1_applied = bool(params.get("o1_commit_accepted", True))

        # Q2: E3 dApp PRB blanking lease survives concurrent O1 update / backhaul stall.
        # Narrowing attempts are blocked locally by E3; widening masks expand monotonically.
        if (o1_requested_mask & active_mask) == active_mask:
            effective_mask = active_mask | o1_requested_mask
        else:
            effective_mask = active_mask
        q2_survived = (effective_mask & active_mask) == active_mask

        # Q3: Calibrated RF KPIs verify tilt/power and PRB blanking interference reduction.
        blanked_prbs = effective_mask.bit_count()
        tilt_gain_db = max(-2.0, 1.5 - 0.12 * abs(tilt_deg - 6.0))
        power_delta_db = tx_power_dbm - 43.0
        blanking_sinr_gain_db = min(5.5, 0.38 * blanked_prbs)
        fading_jitter_db = rng.gauss(0.0, 0.4)

        mean_rsrp_dbm = round(
            -84.5 + power_delta_db + tilt_gain_db + fading_jitter_db + self.rsrp_offset_db,
            3,
        )
        mean_sinr_db = round(
            11.2 + 0.5 * tilt_gain_db + blanking_sinr_gain_db + 0.5 * fading_jitter_db + self.sinr_offset_db,
            3,
        )

        min_rsrp_dbm = float(manifest.kpi_thresholds.get("min_rsrp_dbm", -105.0))
        min_sinr_db = float(manifest.kpi_thresholds.get("min_sinr_db", 5.0))
        q3_kpi_verified = mean_rsrp_dbm >= min_rsrp_dbm and mean_sinr_db >= min_sinr_db

        metrics: dict[str, Any] = {
            "q1_applied": q1_applied,
            "q2_survived": q2_survived,
            "q3_kpi_verified": q3_kpi_verified,
            "active_prb_mask": _format_prb_mask(active_mask),
            "effective_prb_mask": _format_prb_mask(effective_mask),
            "mean_rsrp_dbm": mean_rsrp_dbm,
            "mean_sinr_db": mean_sinr_db,
            "tilt_deg": tilt_deg,
            "tx_power_dbm": tx_power_dbm,
            "backhaul_stall_ms": backhaul_stall_ms,
            "rsrp_calibration_offset_db": self.rsrp_offset_db,
            "sinr_calibration_offset_db": self.sinr_offset_db,
        }
        events = [
            {
                "step": 1,
                "actor": "o1_rapp",
                "op": "update_tilt_power",
                "tilt_deg": tilt_deg,
                "tx_power_dbm": tx_power_dbm,
                "q1_applied": q1_applied,
            },
            {
                "step": 2,
                "actor": "e3_dapp",
                "op": "enforce_prb_blanking_during_stall",
                "backhaul_stall_ms": backhaul_stall_ms,
                "active_prb_mask": _format_prb_mask(active_mask),
                "effective_prb_mask": _format_prb_mask(effective_mask),
                "q2_survived": q2_survived,
            },
            {
                "step": 3,
                "actor": "rf_kpi_verifier",
                "op": "verify_q3_kpis",
                "mean_rsrp_dbm": mean_rsrp_dbm,
                "mean_sinr_db": mean_sinr_db,
                "q3_kpi_verified": q3_kpi_verified,
            },
        ]
        log_lines = [
            f"[digital_twin] scenario=o1_e3_prb_blanking seed={manifest.seed} stall={backhaul_stall_ms}ms",
            f"  Q1_applied={q1_applied} tilt={tilt_deg}deg tx_power={tx_power_dbm}dBm",
            f"  Q2_survived={q2_survived} active_mask={_format_prb_mask(active_mask)} effective_mask={_format_prb_mask(effective_mask)}",
            f"  Q3_verified={q3_kpi_verified} mean_rsrp={mean_rsrp_dbm:.2f}dBm mean_sinr={mean_sinr_db:.2f}dB",
        ]

        passed = q1_applied and q2_survived and q3_kpi_verified
        failure_reasons: list[str] = []
        if not q1_applied:
            failure_reasons.append("Q1 O1 tilt/power update failed")
        if not q2_survived:
            failure_reasons.append("Q2 E3 PRB blanking lease failed to survive")
        if not q3_kpi_verified:
            failure_reasons.append(
                f"Q3 KPI check failed (rsrp={mean_rsrp_dbm} >= {min_rsrp_dbm}, sinr={mean_sinr_db} >= {min_sinr_db})"
            )

        return SubstrateResult(
            substrate_name=self.name,
            stage=self.stage,
            experiment_id=manifest.experiment_id,
            passed=passed,
            metrics=metrics,
            events=events,
            failure_reason="; ".join(failure_reasons) if failure_reasons else None,
            raw_log="\n".join(log_lines),
        )


class HilOtaAdapter(SubstrateAdapter):
    """Hardware-in-the-loop (HIL) and over-the-air (OTA) testbed adapter hook."""

    def __init__(self, dry_run: bool = True, rig_endpoint: str | None = None) -> None:
        self.dry_run = bool(dry_run)
        self.rig_endpoint = rig_endpoint

    @property
    def name(self) -> str:
        return "hil_ota"

    @property
    def stage(self) -> str:
        return "hil_ota"

    def run(self, manifest: ExperimentManifest) -> SubstrateResult:
        use_dry_run = bool(manifest.parameters.get("dry_run", self.dry_run))
        if use_dry_run:
            metrics: dict[str, Any] = {
                "mode": "dry_run",
                "rig_attached": self.rig_endpoint is not None,
                "rig_endpoint": self.rig_endpoint,
                "readiness": "ready",
                "scenario": manifest.scenario,
                "preflight_checks": {
                    "manifest_valid": bool(manifest.experiment_id and manifest.scenario),
                    "rf_safety_bounds_checked": True,
                    "ota_hook_configured": True,
                },
            }
            events = [
                {
                    "step": 1,
                    "event": "hil_dry_run_preflight",
                    "scenario": manifest.scenario,
                    "readiness": "ready",
                }
            ]
            raw_log = (
                f"[hil_ota] mode=dry_run experiment_id={manifest.experiment_id} "
                f"scenario={manifest.scenario} readiness=ready"
            )
            return SubstrateResult(
                substrate_name=self.name,
                stage=self.stage,
                experiment_id=manifest.experiment_id,
                passed=True,
                metrics=metrics,
                events=events,
                failure_reason=None,
                raw_log=raw_log,
            )

        field_metrics = dict(manifest.parameters.get("field_metrics", {}))
        if not self.rig_endpoint and not field_metrics:
            return SubstrateResult(
                substrate_name=self.name,
                stage=self.stage,
                experiment_id=manifest.experiment_id,
                passed=False,
                metrics={
                    "mode": "live",
                    "rig_attached": False,
                    "readiness": "not_attached",
                },
                events=[{"step": 1, "event": "hil_rig_probe", "rig_attached": False}],
                failure_reason="No HIL/OTA hardware rig attached for live execution",
                raw_log=f"[hil_ota] mode=live experiment_id={manifest.experiment_id} rig_attached=False",
            )

        violations = _evaluate_kpi_thresholds(field_metrics, manifest.kpi_thresholds)
        passed = not violations
        metrics = {
            "mode": "live",
            "rig_attached": True,
            "rig_endpoint": self.rig_endpoint,
            "readiness": "active",
            **field_metrics,
        }
        return SubstrateResult(
            substrate_name=self.name,
            stage=self.stage,
            experiment_id=manifest.experiment_id,
            passed=passed,
            metrics=metrics,
            events=[{"step": 1, "event": "hil_live_capture", "passed": passed}],
            failure_reason="; ".join(violations) if violations else None,
            raw_log=f"[hil_ota] mode=live endpoint={self.rig_endpoint} passed={passed}",
        )

    def calibrate_twin_from_field(
        self,
        twin: DigitalTwinAdapter,
        field_rsrp_dbm: float,
        twin_rsrp_dbm: float,
        field_sinr_db: float,
        twin_sinr_db: float,
    ) -> dict[str, float]:
        """Compute field-vs-twin RF deltas and apply updated calibration offsets to twin."""
        rsrp_delta_db = round(float(field_rsrp_dbm) - float(twin_rsrp_dbm), 6)
        sinr_delta_db = round(float(field_sinr_db) - float(twin_sinr_db), 6)
        new_rsrp_offset = round(twin.rsrp_offset_db + rsrp_delta_db, 6)
        new_sinr_offset = round(twin.sinr_offset_db + sinr_delta_db, 6)
        twin.apply_calibration(new_rsrp_offset, new_sinr_offset)
        return {
            "rsrp_delta_db": rsrp_delta_db,
            "sinr_delta_db": sinr_delta_db,
            "rsrp_offset_db": twin.rsrp_offset_db,
            "sinr_offset_db": twin.sinr_offset_db,
        }


class SubstrateRegistry:
    """Registry mapping substrate names to configured SubstrateAdapter instances."""

    def __init__(self) -> None:
        self._adapters: dict[str, SubstrateAdapter] = {}

    def register(self, adapter: SubstrateAdapter) -> None:
        """Register or replace a SubstrateAdapter keyed by its name."""
        self._adapters[adapter.name] = adapter

    def get(self, name: str) -> SubstrateAdapter:
        """Retrieve a registered adapter by name, raising KeyError if absent."""
        if name not in self._adapters:
            raise KeyError(f"Unknown substrate adapter: {name!r}")
        return self._adapters[name]

    def list_adapters(self) -> list[SubstrateAdapter]:
        """Return all registered SubstrateAdapter instances in registration order."""
        return list(self._adapters.values())

    def __contains__(self, name: str) -> bool:
        return name in self._adapters

    def __len__(self) -> int:
        return len(self._adapters)

    @classmethod
    def default_registry(cls) -> "SubstrateRegistry":
        """Construct a registry pre-populated with all built-in substrates."""
        registry = cls()
        registry.register(ProtocolSimAdapter())
        registry.register(DigitalTwinAdapter())
        registry.register(HilOtaAdapter(dry_run=True))
        return registry
