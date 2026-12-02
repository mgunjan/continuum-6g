"""Non-bypassable static hygiene, control-plane safety, and RF KPI policy gates."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from continuum6g.schemas import FailureClass

_DEFAULT_GATE: Any = object()

_FORBIDDEN_HOME_PREFIXES: tuple[str, str] = ("/" + "Users/", "/" + "home/")
_HOME_PATH_RE = re.compile(r"(?:" + "/" + r"Users|" + "/" + r"home)/[^\s\"']*")

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AKIA", re.compile(r"\bAKIA[A-Za-z0-9_]*")),
    ("BEGIN PRIVATE KEY", re.compile(r"BEGIN\s+(?:[A-Z0-9]+\s+)?PRIVATE\s+KEY")),
    ("ghp_", re.compile(r"\bghp_[A-Za-z0-9_]*")),
)

_URN_RE = re.compile(r"urn:(?:3gpp|o-ran):[A-Za-z0-9:._-]+", re.IGNORECASE)
_FAKE_URN_MARKER_RE = re.compile(
    r"(?:^|[:._-])(?:custom|fake|unofficial|proprietary|experimental|mock)(?:$|[:._-])|\bx-",
    re.IGNORECASE,
)


@dataclass
class GateResult:
    """Outcome emitted by a single policy gate evaluation."""

    gate_name: str
    passed: bool
    failure_class: FailureClass
    reasons: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_name": self.gate_name,
            "passed": self.passed,
            "failure_class": self.failure_class.value,
            "reasons": list(self.reasons),
            "details": dict(self.details),
        }


class StaticHygieneGate:
    """Checks diffs/text for forbidden home paths, secrets, empty diffs, and fake URNs."""

    gate_name = "static_hygiene"

    def __init__(
        self,
        *,
        require_non_empty: bool = True,
        flag_unapproved_urns: bool = True,
        approved_urn_prefixes: tuple[str, ...] = (),
    ) -> None:
        self.require_non_empty = require_non_empty
        self.flag_unapproved_urns = flag_unapproved_urns
        self.approved_urn_prefixes = tuple(p.lower() for p in approved_urn_prefixes)

    def evaluate(
        self,
        text: str,
        *,
        require_non_empty: bool | None = None,
    ) -> GateResult:
        if not isinstance(text, str):
            return GateResult(
                gate_name=self.gate_name,
                passed=False,
                failure_class=FailureClass.POLICY_BLOCKED,
                reasons=[f"Expected text/diff str, got {type(text).__name__}"],
                details={},
            )

        enforce_non_empty = self.require_non_empty if require_non_empty is None else require_non_empty
        reasons: list[str] = []
        details: dict[str, Any] = {
            "forbidden_paths": [],
            "secret_patterns": [],
            "unapproved_urns": [],
        }

        if enforce_non_empty and not text.strip():
            reasons.append("Diff/content is empty while require_non_empty=True")

        home_matches = _HOME_PATH_RE.findall(text)
        if not home_matches:
            for prefix in _FORBIDDEN_HOME_PREFIXES:
                if prefix in text:
                    home_matches.append(prefix)
        if home_matches:
            details["forbidden_paths"] = home_matches
            reasons.append(f"Forbidden absolute user home path detected ({len(home_matches)} match(es))")

        matched_secret_labels: list[str] = []
        for label, pattern in _SECRET_PATTERNS:
            if pattern.search(text):
                matched_secret_labels.append(label)
        if matched_secret_labels:
            details["secret_patterns"] = matched_secret_labels
            reasons.append(
                f"Hardcoded secret pattern(s) detected: {', '.join(matched_secret_labels)}"
            )

        if self.flag_unapproved_urns:
            unapproved: list[str] = []
            for urn in _URN_RE.findall(text):
                urn_lower = urn.lower()
                if self.approved_urn_prefixes:
                    if not any(urn_lower.startswith(prefix) for prefix in self.approved_urn_prefixes):
                        unapproved.append(urn)
                elif _FAKE_URN_MARKER_RE.search(urn_lower):
                    unapproved.append(urn)
            if unapproved:
                details["unapproved_urns"] = unapproved
                reasons.append(
                    f"Unapproved 3GPP/O-RAN custom URN extension(s): {', '.join(unapproved)}"
                )

        passed = len(reasons) == 0
        return GateResult(
            gate_name=self.gate_name,
            passed=passed,
            failure_class=FailureClass.NONE if passed else FailureClass.POLICY_BLOCKED,
            reasons=reasons,
            details=details,
        )


class ControlPlaneGate:
    """Validates O1/E3 control-plane invariants (tx_id, CAS if-match, leases, PRB masks)."""

    gate_name = "control_plane"

    def evaluate(self, evidence: dict[str, Any]) -> GateResult:
        if not isinstance(evidence, dict):
            return GateResult(
                gate_name=self.gate_name,
                passed=False,
                failure_class=FailureClass.POLICY_BLOCKED,
                reasons=[f"Control-plane evidence must be a dict, got {type(evidence).__name__}"],
                details={},
            )

        reasons: list[str] = []
        tx_id = evidence.get("tx_id")
        if tx_id is None or isinstance(tx_id, bool) or (isinstance(tx_id, str) and not tx_id.strip()):
            reasons.append("Missing or invalid 'tx_id' in control-plane evidence")

        if evidence.get("if_match_enforced") is not True:
            reasons.append("CAS 'if_match_enforced' must be True")

        if evidence.get("lease_priority_respected") is not True:
            reasons.append("WG2 'lease_priority_respected' must be True")

        active_mask = evidence.get("active_prb_mask")
        proposed_mask = evidence.get("proposed_prb_mask")
        prb_checked = False
        if (active_mask is not None) != (proposed_mask is not None):
            reasons.append(
                "Both 'active_prb_mask' and 'proposed_prb_mask' must be provided together"
            )
        elif active_mask is not None and proposed_mask is not None:
            if (
                not isinstance(active_mask, int)
                or isinstance(active_mask, bool)
                or not isinstance(proposed_mask, int)
                or isinstance(proposed_mask, bool)
            ):
                reasons.append("'active_prb_mask' and 'proposed_prb_mask' must be integers")
            elif active_mask < 0 or proposed_mask < 0:
                reasons.append("'active_prb_mask' and 'proposed_prb_mask' must be non-negative")
            else:
                prb_checked = True
                if (proposed_mask & active_mask) != active_mask:
                    reasons.append(
                        f"PRB mask narrowing rejected: proposed={bin(proposed_mask)} "
                        f"does not preserve active={bin(active_mask)}"
                    )

        passed = len(reasons) == 0
        return GateResult(
            gate_name=self.gate_name,
            passed=passed,
            failure_class=FailureClass.NONE if passed else FailureClass.POLICY_BLOCKED,
            reasons=reasons,
            details={
                "tx_id": tx_id,
                "prb_mask_checked": prb_checked,
            },
        )


class RfKpiSafetyGate:
    """Enforces RF and handover KPI safety thresholds against regression."""

    gate_name = "rf_kpi_safety"

    def __init__(
        self,
        *,
        min_rsrp_dbm: float = -110.0,
        min_sinr_db: float = 0.0,
        max_pingpong_rate: float = 0.05,
        min_cho_success_rate: float = 0.95,
        require_all_metrics: bool = False,
    ) -> None:
        self.min_rsrp_dbm = min_rsrp_dbm
        self.min_sinr_db = min_sinr_db
        self.max_pingpong_rate = max_pingpong_rate
        self.min_cho_success_rate = min_cho_success_rate
        self.require_all_metrics = require_all_metrics

    def evaluate(self, metrics: dict[str, Any]) -> GateResult:
        if not isinstance(metrics, dict):
            return GateResult(
                gate_name=self.gate_name,
                passed=False,
                failure_class=FailureClass.RF_REGRESSION,
                reasons=[f"RF metrics must be a dict, got {type(metrics).__name__}"],
                details={},
            )

        metric_specs: tuple[tuple[str, str, float, str], ...] = (
            ("rsrp_dbm", "min", self.min_rsrp_dbm, "min_rsrp_dbm"),
            ("sinr_db", "min", self.min_sinr_db, "min_sinr_db"),
            ("pingpong_rate", "max", self.max_pingpong_rate, "max_pingpong_rate"),
            ("cho_success_rate", "min", self.min_cho_success_rate, "min_cho_success_rate"),
        )

        reasons: list[str] = []
        evaluated: dict[str, float] = {}

        for key, bound_kind, threshold, threshold_name in metric_specs:
            if key not in metrics:
                if self.require_all_metrics:
                    reasons.append(f"Missing required RF metric '{key}'")
                continue

            raw_val = metrics[key]
            if (
                not isinstance(raw_val, (int, float))
                or isinstance(raw_val, bool)
                or not math.isfinite(float(raw_val))
            ):
                reasons.append(f"RF metric '{key}' must be a finite number, got {raw_val!r}")
                continue

            val = float(raw_val)
            evaluated[key] = val
            if bound_kind == "min" and val < threshold:
                reasons.append(f"RF metric '{key}'={val} below {threshold_name}={threshold}")
            elif bound_kind == "max":
                if val < 0.0:
                    reasons.append(f"RF metric '{key}'={val} must be non-negative")
                elif val > threshold:
                    reasons.append(f"RF metric '{key}'={val} exceeds {threshold_name}={threshold}")

        if not evaluated and not reasons:
            reasons.append("No recognized RF KPI metrics provided")

        passed = len(reasons) == 0
        return GateResult(
            gate_name=self.gate_name,
            passed=passed,
            failure_class=FailureClass.NONE if passed else FailureClass.RF_REGRESSION,
            reasons=reasons,
            details={
                "evaluated": evaluated,
                "thresholds": {
                    "min_rsrp_dbm": self.min_rsrp_dbm,
                    "min_sinr_db": self.min_sinr_db,
                    "max_pingpong_rate": self.max_pingpong_rate,
                    "min_cho_success_rate": self.min_cho_success_rate,
                },
            },
        )


class PolicyGateEngine:
    """Aggregated non-bypassable policy gate runner across configured gates."""

    def __init__(
        self,
        static_gate: StaticHygieneGate | None = _DEFAULT_GATE,
        control_plane_gate: ControlPlaneGate | None = _DEFAULT_GATE,
        rf_kpi_gate: RfKpiSafetyGate | None = _DEFAULT_GATE,
    ) -> None:
        self.static_gate: StaticHygieneGate | None = (
            StaticHygieneGate() if static_gate is _DEFAULT_GATE else static_gate
        )
        self.control_plane_gate: ControlPlaneGate | None = (
            ControlPlaneGate() if control_plane_gate is _DEFAULT_GATE else control_plane_gate
        )
        self.rf_kpi_gate: RfKpiSafetyGate | None = (
            RfKpiSafetyGate() if rf_kpi_gate is _DEFAULT_GATE else rf_kpi_gate
        )

    def evaluate(
        self,
        diff_text: str | None = None,
        control_plane_evidence: dict[str, Any] | None = None,
        rf_metrics: dict[str, Any] | None = None,
    ) -> tuple[bool, list[GateResult], FailureClass]:
        results: list[GateResult] = []

        if self.static_gate is not None:
            if diff_text is None:
                results.append(
                    GateResult(
                        gate_name=self.static_gate.gate_name,
                        passed=False,
                        failure_class=FailureClass.POLICY_BLOCKED,
                        reasons=["Missing diff_text input for configured static_hygiene gate"],
                        details={},
                    )
                )
            else:
                results.append(self.static_gate.evaluate(diff_text))

        if self.control_plane_gate is not None:
            if control_plane_evidence is None:
                results.append(
                    GateResult(
                        gate_name=self.control_plane_gate.gate_name,
                        passed=False,
                        failure_class=FailureClass.POLICY_BLOCKED,
                        reasons=[
                            "Missing control_plane_evidence input for configured control_plane gate"
                        ],
                        details={},
                    )
                )
            else:
                results.append(self.control_plane_gate.evaluate(control_plane_evidence))

        if self.rf_kpi_gate is not None:
            if rf_metrics is None:
                results.append(
                    GateResult(
                        gate_name=self.rf_kpi_gate.gate_name,
                        passed=False,
                        failure_class=FailureClass.RF_REGRESSION,
                        reasons=["Missing rf_metrics input for configured rf_kpi_safety gate"],
                        details={},
                    )
                )
            else:
                results.append(self.rf_kpi_gate.evaluate(rf_metrics))

        all_passed = all(result.passed for result in results)
        first_failure_class = next(
            (result.failure_class for result in results if not result.passed),
            FailureClass.NONE,
        )
        return all_passed, results, first_failure_class
