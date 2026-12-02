"""Schema-first typed contracts and validation for continuum-6g pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum
from typing import Any, TypeVar

T = TypeVar("T", bound="_BaseContract")

VALID_RISK_LEVELS: frozenset[str] = frozenset({"low", "medium", "high"})
VALID_ESTIMATED_TIERS: frozenset[str] = frozenset({"frontier", "fast", "local"})
VALID_VERDICTS: frozenset[str] = frozenset({"PASS", "FAIL", "ESCALATE"})


class FailureClass(str, Enum):
    """Canonical failure taxonomy across synthesis, protocol, RF, and policy gates."""

    NONE = "NONE"
    SPEC_MISMATCH = "SPEC_MISMATCH"
    BUILD_FAIL = "BUILD_FAIL"
    WIRE_FAIL = "WIRE_FAIL"
    RF_REGRESSION = "RF_REGRESSION"
    POLICY_BLOCKED = "POLICY_BLOCKED"


class SchemaValidationError(ValueError):
    """Raised when a pipeline contract fails structural or semantic validation."""


def _require_str(value: Any, field_name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise SchemaValidationError(f"Field '{field_name}' must be a str, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise SchemaValidationError(f"Field '{field_name}' must be a non-empty str")
    return value


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise SchemaValidationError(f"Field '{field_name}' must be a bool, got {type(value).__name__}")
    return value


def _require_int(value: Any, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise SchemaValidationError(f"Field '{field_name}' must be an int, got {type(value).__name__}")
    return value


def _require_str_list(value: Any, field_name: str) -> list[str]:
    if not isinstance(value, list):
        raise SchemaValidationError(f"Field '{field_name}' must be a list[str], got {type(value).__name__}")
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise SchemaValidationError(
                f"Field '{field_name}[{idx}]' must be a non-empty str"
            )
    return value


def _require_str_dict(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SchemaValidationError(f"Field '{field_name}' must be a dict, got {type(value).__name__}")
    for key in value:
        if not isinstance(key, str):
            raise SchemaValidationError(
                f"Field '{field_name}' keys must be str, got {type(key).__name__}"
            )
    return value


def _serialize_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, list):
        return [_serialize_value(item) for item in value]
    if isinstance(value, dict):
        return {k: _serialize_value(v) for k, v in value.items()}
    return value


class _BaseContract:
    """Shared serialization and deserialization helpers for schema contracts."""

    def validate(self) -> None:
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        return {
            f.name: _serialize_value(getattr(self, f.name))
            for f in fields(self)  # type: ignore[arg-type]
        }

    @classmethod
    def _extract_raw_fields(cls: type[T], data: Any) -> dict[str, Any]:
        if not isinstance(data, dict):
            raise SchemaValidationError(
                f"Expected dict for {cls.__name__}.from_dict, got {type(data).__name__}"
            )
        expected = {f.name for f in fields(cls)}  # type: ignore[arg-type]
        missing = sorted(expected - data.keys())
        if missing:
            raise SchemaValidationError(
                f"Missing required field(s) for {cls.__name__}: {', '.join(missing)}"
            )
        extra = sorted(data.keys() - expected)
        if extra:
            raise SchemaValidationError(
                f"Unexpected field(s) for {cls.__name__}: {', '.join(extra)}"
            )
        return {name: data[name] for name in expected}

    @classmethod
    def from_dict(cls: type[T], data: dict[str, Any]) -> T:
        kwargs = cls._extract_raw_fields(data)
        instance = cls(**kwargs)
        instance.validate()
        return instance


@dataclass
class SpecBrief(_BaseContract):
    """Stage 1 output: structured specification intent and verifiable invariants."""

    intent: str
    spec_clauses: list[str]
    target_interfaces: list[str]
    invariants: list[str]
    acceptance_criteria: list[str]

    def validate(self) -> None:
        _require_str(self.intent, "intent")
        _require_str_list(self.spec_clauses, "spec_clauses")
        _require_str_list(self.target_interfaces, "target_interfaces")
        _require_str_list(self.invariants, "invariants")
        _require_str_list(self.acceptance_criteria, "acceptance_criteria")


@dataclass
class ImplementationPlan(_BaseContract):
    """Stage 2 output: repository modification plan, test matrix, and routing tier."""

    target_repo: str
    files_to_modify: list[str]
    test_matrix: list[str]
    risk_level: str
    estimated_tier: str

    def validate(self) -> None:
        _require_str(self.target_repo, "target_repo")
        _require_str_list(self.files_to_modify, "files_to_modify")
        _require_str_list(self.test_matrix, "test_matrix")
        risk = _require_str(self.risk_level, "risk_level")
        if risk not in VALID_RISK_LEVELS:
            raise SchemaValidationError(
                f"Field 'risk_level' must be one of {sorted(VALID_RISK_LEVELS)}, got '{risk}'"
            )
        tier = _require_str(self.estimated_tier, "estimated_tier")
        if tier not in VALID_ESTIMATED_TIERS:
            raise SchemaValidationError(
                f"Field 'estimated_tier' must be one of {sorted(VALID_ESTIMATED_TIERS)}, got '{tier}'"
            )


@dataclass
class PatchArtifact(_BaseContract):
    """Stage 3 output: synthesized patch metadata and SHA-256 diff digest."""

    branch: str
    files_changed: list[str]
    diff_summary: str
    diff_sha256: str
    author_tier: str

    def validate(self) -> None:
        _require_str(self.branch, "branch")
        _require_str_list(self.files_changed, "files_changed")
        _require_str(self.diff_summary, "diff_summary", allow_empty=True)
        _require_str(self.diff_sha256, "diff_sha256")
        _require_str(self.author_tier, "author_tier")


@dataclass
class TestArtifact(_BaseContract):
    """Stage 4 output: substrate execution outcome, metrics, and failure taxonomy."""

    substrate: str
    passed: bool
    exit_code: int
    metrics: dict[str, Any]
    failure_class: FailureClass
    raw_log_excerpt: str

    def validate(self) -> None:
        _require_str(self.substrate, "substrate")
        _require_bool(self.passed, "passed")
        _require_int(self.exit_code, "exit_code")
        _require_str_dict(self.metrics, "metrics")
        if not isinstance(self.failure_class, FailureClass):
            raise SchemaValidationError(
                f"Field 'failure_class' must be a FailureClass, got {type(self.failure_class).__name__}"
            )
        _require_str(self.raw_log_excerpt, "raw_log_excerpt", allow_empty=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TestArtifact:
        kwargs = cls._extract_raw_fields(data)
        raw_fc = kwargs["failure_class"]
        if isinstance(raw_fc, FailureClass):
            parsed_fc = raw_fc
        elif isinstance(raw_fc, str):
            try:
                parsed_fc = FailureClass(raw_fc)
            except ValueError as exc:
                raise SchemaValidationError(
                    f"Invalid failure_class '{raw_fc}'; expected one of {[c.value for c in FailureClass]}"
                ) from exc
        else:
            raise SchemaValidationError(
                f"Field 'failure_class' must be str or FailureClass, got {type(raw_fc).__name__}"
            )
        kwargs["failure_class"] = parsed_fc
        instance = cls(**kwargs)
        instance.validate()
        return instance


@dataclass
class EvidenceScorecard(_BaseContract):
    """Stage 5 output: Q1/Q2/Q3 assurance verdict and KPI verification summary."""

    q1_applied: bool
    q2_survived: bool
    q3_kpi_verified: bool
    kpi_summary: dict[str, Any]
    verdict: str
    recommendations: list[str]

    def validate(self) -> None:
        _require_bool(self.q1_applied, "q1_applied")
        _require_bool(self.q2_survived, "q2_survived")
        _require_bool(self.q3_kpi_verified, "q3_kpi_verified")
        _require_str_dict(self.kpi_summary, "kpi_summary")
        verdict = _require_str(self.verdict, "verdict")
        if verdict not in VALID_VERDICTS:
            raise SchemaValidationError(
                f"Field 'verdict' must be one of {sorted(VALID_VERDICTS)}, got '{verdict}'"
            )
        _require_str_list(self.recommendations, "recommendations")


@dataclass
class IngestRecord(_BaseContract):
    """Stage 6 output: provenance-anchored run ingestion record for knowledge base."""

    run_id: str
    status: str
    chain_root_sha256: str
    lessons_learned: list[str]

    def validate(self) -> None:
        _require_str(self.run_id, "run_id")
        _require_str(self.status, "status")
        _require_str(self.chain_root_sha256, "chain_root_sha256")
        _require_str_list(self.lessons_learned, "lessons_learned")
